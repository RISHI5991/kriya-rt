//! Integration tests for Agent APIs:
//! - Upgraded OpenAI `/v1/chat/completions` (tools, reasoning_effort, tool_calls, developer role)
//! - OpenAI `/v1/responses` (streaming monotonic sequence_number SSE + non-streaming + round-trip)
//! - Anthropic `/v1/messages` & `/v1/messages/count_tokens` (named SSE lifecycle + cache_control +
//!   tool_use/tool_result + thinking + stop_reason precedence)

use axum::body::Body;
use axum::http::{Request, StatusCode};
use futures_util::StreamExt;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tower::ServiceExt;
use vyom_core::tokenizer::TokenizerError;
use vyom_server::server::admission::{EnqueueRequestCmd, ServerHandle, TokenizerService};
use vyom_server::server::{ServerMetrics, create_app};

#[derive(Debug, Clone, Default)]
struct RecordedCall {
    messages: Vec<(String, String)>,
    tools_json: Option<Value>,
    reasoning_effort: Option<String>,
}

#[derive(Clone)]
struct ScriptedMockTokenizer {
    id_to_text: HashMap<u32, String>,
    eos_id: u32,
    start_thinking: bool,
    recorded: Arc<Mutex<Vec<RecordedCall>>>,
}

impl ScriptedMockTokenizer {
    fn new(chunks: &[&str], eos_id: u32, start_thinking: bool) -> (Self, Vec<u32>) {
        let mut id_to_text = HashMap::new();
        let mut ids = Vec::with_capacity(chunks.len());
        for (idx, chunk) in chunks.iter().enumerate() {
            let id = 1000 + idx as u32;
            id_to_text.insert(id, (*chunk).to_string());
            ids.push(id);
        }
        (
            Self {
                id_to_text,
                eos_id,
                start_thinking,
                recorded: Arc::new(Mutex::new(Vec::new())),
            },
            ids,
        )
    }

    fn last_call(&self) -> RecordedCall {
        self.recorded
            .lock()
            .unwrap()
            .last()
            .cloned()
            .expect("expected at least one recorded tokenizer call")
    }
}

impl TokenizerService for ScriptedMockTokenizer {
    fn encode(&self, text: &str, _add_special_tokens: bool) -> Result<Vec<u32>, TokenizerError> {
        let count = text.split_whitespace().count().max(1);
        Ok(vec![1; count])
    }

    fn decode(&self, ids: &[u32], _skip_special_tokens: bool) -> Result<String, TokenizerError> {
        let mut out = String::new();
        for id in ids {
            if let Some(s) = self.id_to_text.get(id) {
                out.push_str(s);
            }
        }
        Ok(out)
    }

    fn encode_chat_messages(
        &self,
        messages: &[(String, String)],
        _add_generation_prompt: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        let count: usize = messages
            .iter()
            .map(|(_, c)| c.split_whitespace().count())
            .sum::<usize>()
            .max(1);
        Ok(vec![1; count])
    }

    fn encode_chat_messages_with_tools(
        &self,
        messages: &[(String, String)],
        tools_json: Option<&Value>,
        reasoning_effort: Option<&str>,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        self.recorded.lock().unwrap().push(RecordedCall {
            messages: messages.to_vec(),
            tools_json: tools_json.cloned(),
            reasoning_effort: reasoning_effort.map(|s| s.to_string()),
        });
        let mut tokens = self.encode_chat_messages(messages, add_generation_prompt)?;
        if tools_json.is_some() {
            tokens.extend_from_slice(&[2, 2, 2]);
        }
        Ok(tokens)
    }

    fn starts_in_thinking(&self, reasoning_effort: Option<&str>) -> bool {
        self.start_thinking
            && !matches!(
                reasoning_effort.map(|s| s.to_ascii_lowercase()).as_deref(),
                Some("none" | "off" | "disabled")
            )
    }

    fn eos_token_id(&self) -> u32 {
        self.eos_id
    }
}

fn make_handle(
    tok: ScriptedMockTokenizer,
    max_prompt: usize,
    max_completion: usize,
    max_concurrent: usize,
) -> (ServerHandle, mpsc::UnboundedReceiver<EnqueueRequestCmd>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let handle = ServerHandle {
        work_tx: tx,
        tokenizer: Arc::new(tok),
        model_name: "vyom-test-agent".to_string(),
        metrics: Arc::new(ServerMetrics::default()),
        max_prompt_tokens: max_prompt,
        max_completion_tokens: max_completion,
        max_concurrent_requests: max_concurrent,
    };
    (handle, rx)
}

fn spawn_token_sender(mut rx: mpsc::UnboundedReceiver<EnqueueRequestCmd>, token_ids: Vec<u32>) {
    tokio::spawn(async move {
        if let Some(cmd) = rx.recv().await {
            for id in token_ids {
                let _ = cmd.token_tx.send(id);
            }
            drop(cmd.token_tx);
        }
    });
}

async fn read_sse_events(res: axum::response::Response) -> Vec<(Option<String>, String)> {
    let mut stream = res.into_body().into_data_stream();
    let mut raw = String::new();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.unwrap();
        raw.push_str(&String::from_utf8_lossy(&bytes));
    }

    let mut events = Vec::new();
    let mut cur_event: Option<String> = None;
    let mut cur_data: Vec<String> = Vec::new();

    for line in raw.lines() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            if !cur_data.is_empty() {
                events.push((cur_event.take(), cur_data.join("\n")));
                cur_data.clear();
            } else {
                cur_event = None;
            }
        } else if let Some(ev) = line.strip_prefix("event:") {
            cur_event = Some(ev.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data:") {
            cur_data.push(data.trim_start().to_string());
        }
    }
    if !cur_data.is_empty() {
        events.push((cur_event.take(), cur_data.join("\n")));
    }
    events
}

// ============================================================================
// OpenAI /v1/chat/completions
// ============================================================================

#[tokio::test]
async fn test_chat_completions_tools_and_reasoning_non_streaming() {
    let (tok, ids) = ScriptedMockTokenizer::new(
        &[
            "<think>",
            "Checking weather",
            "</think>\n",
            "Let me look that up.",
            r#"<tool_call>{"name":"get_weather","arguments":{"city":"Tokyo"}}</tool_call>"#,
        ],
        999,
        false,
    );
    let (handle, rx) = make_handle(tok.clone(), 4096, 512, 8);
    spawn_token_sender(rx, ids);
    let app = create_app(handle);

    let body = serde_json::json!({
        "model": "vyom-test-agent",
        "reasoning_effort": "medium",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
            }
        }],
        "messages": [
            { "role": "developer", "content": [{ "type": "text", "text": "Use tools carefully." }] },
            { "role": "user", "content": "Weather in Tokyo?" },
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_prev",
                    "type": "function",
                    "function": { "name": "ping", "arguments": "{}" }
                }]
            },
            { "role": "tool", "tool_call_id": "call_prev", "content": "pong" }
        ]
    });

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    let recorded = tok.last_call();
    assert_eq!(recorded.messages[0].0, "system");
    assert_eq!(recorded.messages[0].1, "Use tools carefully.");
    assert!(recorded.messages[2].1.contains("<tool_call>"));
    assert_eq!(recorded.messages[3].0, "tool");
    assert!(recorded.tools_json.is_some());
    assert_eq!(recorded.reasoning_effort.as_deref(), Some("medium"));

    let bytes = axum::body::to_bytes(res.into_body(), 16 * 1024)
        .await
        .unwrap();
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        json["choices"][0]["message"]["reasoning_content"],
        "Checking weather"
    );
    assert_eq!(
        json["choices"][0]["message"]["content"],
        "Let me look that up."
    );
    assert_eq!(
        json["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(
        json["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        r#"{"city":"Tokyo"}"#
    );
}

#[tokio::test]
async fn test_chat_completions_tools_streaming_split_tags() {
    let (tok, ids) = ScriptedMockTokenizer::new(
        &[
            "<th",
            "ink>",
            "Plan",
            " with <tool_call>fake</tool_call>",
            "</thi",
            "nk>\n",
            "Hi! ",
            "<tool_",
            "call>{\"name\":\"ls\",",
            "\"arguments\":{\"dir\":\".\"}}</tool_",
            "call>",
        ],
        999,
        false,
    );
    let (handle, rx) = make_handle(tok, 4096, 512, 8);
    spawn_token_sender(rx, ids);
    let app = create_app(handle);

    let body = serde_json::json!({
        "model": "vyom-test-agent",
        "stream": true,
        "stream_options": { "include_usage": true },
        "tools": [{
            "type": "function",
            "function": { "name": "ls", "parameters": { "type": "object" } }
        }],
        "messages": [{ "role": "user", "content": "list files" }]
    });

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    let events = read_sse_events(res).await;
    assert_eq!(events.last().unwrap().1, "[DONE]");

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut finish_reason = None;
    let mut saw_usage = false;

    for (_, data) in events {
        if data == "[DONE]" {
            continue;
        }
        let v: Value = serde_json::from_str(&data).unwrap();
        if v.get("usage").is_some() {
            saw_usage = true;
            continue;
        }
        let delta = &v["choices"][0]["delta"];
        if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
            reasoning.push_str(r);
        }
        if let Some(c) = delta.get("content").and_then(Value::as_str) {
            content.push_str(c);
        }
        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
            tool_calls.extend(tcs.iter().cloned());
        }
        if let Some(fr) = v["choices"][0]["finish_reason"].as_str() {
            finish_reason = Some(fr.to_string());
        }
    }

    assert_eq!(reasoning, "Plan with <tool_call>fake</tool_call>");
    assert_eq!(content, "Hi! ");
    assert!(!content.contains("<tool_call>") && !content.contains("<think>"));
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0]["function"]["name"], "ls");
    assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
    assert!(saw_usage);
}

// ============================================================================
// OpenAI /v1/responses
// ============================================================================

#[tokio::test]
async fn test_responses_api_non_streaming_and_round_trip() {
    let (tok, ids) = ScriptedMockTokenizer::new(
        &[
            "Checking now.",
            r#"<tool_call>{"name":"read_file","arguments":{"path":"README.md"}}</tool_call>"#,
        ],
        999,
        false,
    );
    let (handle, rx) = make_handle(tok.clone(), 4096, 512, 8);
    spawn_token_sender(rx, ids);
    let app = create_app(handle);

    let body = serde_json::json!({
        "model": "vyom-test-agent",
        "instructions": "Be terse.",
        "reasoning": { "effort": "none" },
        "tools": [{
            "type": "function",
            "name": "read_file",
            "description": "Read a file",
            "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
        }],
        "input": [
            { "role": "developer", "content": "Prefer relative paths." },
            { "role": "user", "content": [{ "type": "input_text", "text": "Open README" }] },
            { "type": "function_call", "call_id": "call_1", "name": "ls", "arguments": "{}" },
            { "type": "function_call_output", "call_id": "call_1", "output": "README.md\nCargo.toml" }
        ]
    });

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    let recorded = tok.last_call();
    assert_eq!(recorded.messages[0], ("system".into(), "Be terse.".into()));
    assert_eq!(
        recorded.messages[1],
        ("system".into(), "Prefer relative paths.".into())
    );
    assert!(recorded.messages[3].1.contains("<tool_call>"));
    assert_eq!(recorded.messages[4].0, "tool");
    assert_eq!(recorded.reasoning_effort.as_deref(), Some("none"));

    let bytes = axum::body::to_bytes(res.into_body(), 16 * 1024)
        .await
        .unwrap();
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json["object"], "response");
    assert_eq!(json["status"], "completed");
    assert!(json["id"].as_str().unwrap().starts_with("resp_"));
    let output = json["output"].as_array().unwrap();
    assert_eq!(output.len(), 2);
    assert_eq!(output[0]["type"], "message");
    assert_eq!(output[0]["content"][0]["text"], "Checking now.");
    assert_eq!(output[1]["type"], "function_call");
    assert_eq!(output[1]["name"], "read_file");
    assert_eq!(output[1]["arguments"], r#"{"path":"README.md"}"#);
    assert_eq!(json["usage"]["output_tokens"], 2);
}

#[tokio::test]
async fn test_responses_api_streaming_monotonic_sequence() {
    let (tok, ids) = ScriptedMockTokenizer::new(
        &[
            "Hello ",
            "world",
            r#"<tool_call>{"name":"ping","arguments":{}}</tool_call>"#,
        ],
        999,
        false,
    );
    let (handle, rx) = make_handle(tok, 4096, 512, 8);
    spawn_token_sender(rx, ids);
    let app = create_app(handle);

    let body = serde_json::json!({
        "model": "vyom-test-agent",
        "stream": true,
        "input": "Say hi and ping",
        "tools": [{ "type": "function", "name": "ping", "parameters": { "type": "object" } }]
    });

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(
        res.headers()
            .get("x-content-type-options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    assert_eq!(
        res.headers()
            .get("cache-control")
            .and_then(|v| v.to_str().ok()),
        Some("no-cache, no-transform")
    );
    let events = read_sse_events(res).await;
    let names: Vec<String> = events
        .iter()
        .map(|(ev, _)| ev.clone().unwrap_or_default())
        .collect();

    assert_eq!(
        names,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ]
    );

    for (expected_seq, (_, data)) in events.iter().enumerate() {
        let v: Value = serde_json::from_str(data).unwrap();
        assert_eq!(v["sequence_number"], expected_seq as u64);
    }

    let completed: Value = serde_json::from_str(&events.last().unwrap().1).unwrap();
    assert_eq!(completed["response"]["status"], "completed");
    assert_eq!(completed["response"]["usage"]["output_tokens"], 3);
    assert_eq!(completed["response"]["output"].as_array().unwrap().len(), 2);
}

// ============================================================================
// Anthropic /v1/messages & /v1/messages/count_tokens
// ============================================================================

#[tokio::test]
async fn test_anthropic_non_streaming_tool_use_and_count_tokens() {
    let (tok, ids) = ScriptedMockTokenizer::new(
        &[
            "<think>Need bash</think>\n",
            "Running command.",
            r#"<tool_call>{"name":"bash","arguments":{"cmd":"ls -la"}}</tool_call>"#,
        ],
        999,
        false,
    );
    let (handle, rx) = make_handle(tok.clone(), 4096, 512, 8);
    spawn_token_sender(rx, ids);
    let app = create_app(handle);

    let req_body = serde_json::json!({
        "model": "claude-sonnet-4",
        "max_tokens": 128,
        "system": [{
            "type": "text",
            "text": "You are Claude Code.",
            "cache_control": { "type": "ephemeral" }
        }],
        "thinking": { "type": "enabled", "budget_tokens": 4096 },
        "metadata": { "user_id": "ignored-field" },
        "tools": [{
            "name": "bash",
            "description": "Execute shell command",
            "input_schema": { "type": "object", "properties": { "cmd": { "type": "string" } } },
            "cache_control": { "type": "ephemeral" }
        }],
        "messages": [
            {
                "role": "user",
                "content": [{ "type": "text", "text": "List files", "cache_control": { "type": "ephemeral" } }]
            },
            {
                "role": "assistant",
                "content": [
                    { "type": "thinking", "thinking": "prev" },
                    { "type": "tool_use", "id": "toolu_prev", "name": "pwd", "input": {} }
                ]
            },
            {
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "toolu_prev",
                    "is_error": true,
                    "content": [{ "type": "text", "text": "permission denied" }]
                }]
            }
        ]
    });

    // count_tokens endpoint
    let count_res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages/count_tokens")
                .header("content-type", "application/json")
                .header("anthropic-beta", "prompt-caching-2024-07-31")
                .body(Body::from(req_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(count_res.status(), StatusCode::OK);
    let count_bytes = axum::body::to_bytes(count_res.into_body(), 4096)
        .await
        .unwrap();
    let count_json: Value = serde_json::from_slice(&count_bytes).unwrap();
    assert!(count_json["input_tokens"].as_u64().unwrap() > 0);

    // /v1/messages non-streaming
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .header("anthropic-beta", "interleaved-thinking-2025-05-14")
                .header("anthropic-version", "2023-06-01")
                .body(Body::from(req_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    let recorded = tok.last_call();
    assert_eq!(recorded.reasoning_effort.as_deref(), Some("medium"));
    assert!(
        recorded.messages[3]
            .1
            .contains("<tool_response>\nERROR: permission denied\n</tool_response>")
    );

    let bytes = axum::body::to_bytes(res.into_body(), 16 * 1024)
        .await
        .unwrap();
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json["type"], "message");
    assert_eq!(json["role"], "assistant");
    assert_eq!(json["stop_reason"], "tool_use");
    assert!(json["id"].as_str().unwrap().starts_with("msg_"));
    let content = json["content"].as_array().unwrap();
    assert_eq!(content.len(), 3);
    assert_eq!(content[0]["type"], "thinking");
    assert_eq!(content[0]["thinking"], "Need bash");
    assert_eq!(content[1]["type"], "text");
    assert_eq!(content[1]["text"], "Running command.");
    assert_eq!(content[2]["type"], "tool_use");
    assert!(content[2]["id"].as_str().unwrap().starts_with("toolu_"));
    assert_eq!(content[2]["name"], "bash");
    assert_eq!(content[2]["input"]["cmd"], "ls -la");
}

#[tokio::test]
async fn test_anthropic_streaming_named_sse_lifecycle() {
    let (tok, ids) = ScriptedMockTokenizer::new(
        &[
            "<think>",
            "Plan",
            "</think>\n",
            "Calling tool.",
            r#"<tool_call>{"name":"read","arguments":{"path":"src/lib.rs"}}</tool_call>"#,
        ],
        999,
        false,
    );
    let (handle, rx) = make_handle(tok, 4096, 512, 8);
    spawn_token_sender(rx, ids);
    let app = create_app(handle);

    let req_body = serde_json::json!({
        "model": "claude-sonnet-4",
        "max_tokens": 64,
        "stream": true,
        "thinking": { "type": "enabled", "budget_tokens": 1000 },
        "tools": [{ "name": "read", "input_schema": { "type": "object" } }],
        "messages": [{ "role": "user", "content": "read lib.rs" }]
    });

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(req_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(
        res.headers()
            .get("x-content-type-options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    assert_eq!(
        res.headers()
            .get("cache-control")
            .and_then(|v| v.to_str().ok()),
        Some("no-cache, no-transform")
    );
    let events = read_sse_events(res).await;
    let names: Vec<String> = events
        .iter()
        .map(|(ev, _)| ev.clone().unwrap_or_default())
        .collect();

    assert_eq!(
        names,
        vec![
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
    );

    let delta0: Value = serde_json::from_str(&events[2].1).unwrap();
    assert_eq!(delta0["delta"]["type"], "thinking_delta");
    assert_eq!(delta0["delta"]["thinking"], "Plan");

    let delta1: Value = serde_json::from_str(&events[5].1).unwrap();
    assert_eq!(delta1["delta"]["type"], "text_delta");
    assert_eq!(delta1["delta"]["text"], "Calling tool.");

    let tool_start: Value = serde_json::from_str(&events[7].1).unwrap();
    assert_eq!(tool_start["content_block"]["type"], "tool_use");
    assert_eq!(tool_start["content_block"]["input"], serde_json::json!({}));

    let tool_delta: Value = serde_json::from_str(&events[8].1).unwrap();
    assert_eq!(tool_delta["delta"]["type"], "input_json_delta");
    assert_eq!(
        tool_delta["delta"]["partial_json"],
        r#"{"path":"src/lib.rs"}"#
    );

    let msg_delta: Value = serde_json::from_str(&events[10].1).unwrap();
    assert_eq!(msg_delta["delta"]["stop_reason"], "tool_use");
    assert_eq!(msg_delta["usage"]["output_tokens"], 5);
}

#[tokio::test]
async fn test_anthropic_thinking_disabled_and_stop_reason_precedence() {
    let (tok, ids) = ScriptedMockTokenizer::new(&["one ", "two STOP", " three"], 999, true);
    let (handle, rx) = make_handle(tok.clone(), 4096, 512, 8);
    spawn_token_sender(rx, ids);
    let app = create_app(handle);

    let req_body = serde_json::json!({
        "model": "claude-sonnet-4",
        "max_tokens": 3,
        "thinking": { "type": "disabled" },
        "stop_sequences": ["STOP"],
        "messages": [{ "role": "user", "content": "test" }]
    });

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(req_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(tok.last_call().reasoning_effort.as_deref(), Some("none"));
    let bytes = axum::body::to_bytes(res.into_body(), 4096).await.unwrap();
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    // stop_sequence beats max_tokens
    assert_eq!(json["stop_reason"], "stop_sequence");
    assert_eq!(json["stop_sequence"], "STOP");
    assert_eq!(json["content"][0]["text"], "one two ");

    // Unsupported image block fails closed with Anthropic error envelope
    let (tok2, _) = ScriptedMockTokenizer::new(&[], 999, false);
    let (handle2, _) = make_handle(tok2, 4096, 512, 8);
    let app2 = create_app(handle2);
    let bad_res = app2
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "claude-sonnet-4",
                        "max_tokens": 16,
                        "messages": [{
                            "role": "user",
                            "content": [{ "type": "image", "source": {} }]
                        }]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_res.status(), StatusCode::BAD_REQUEST);
    let err_bytes = axum::body::to_bytes(bad_res.into_body(), 4096)
        .await
        .unwrap();
    let err_json: Value = serde_json::from_slice(&err_bytes).unwrap();
    assert_eq!(err_json["type"], "error");
    assert_eq!(err_json["error"]["type"], "invalid_request_error");
}
