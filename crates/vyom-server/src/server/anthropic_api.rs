//! Anthropic Messages API handlers (`POST /v1/messages` & `POST /v1/messages/count_tokens`).
//!
//! Designed for spec-compliant drop-in use with Claude Code and Anthropic SDKs:
//! - Gracefully ignores unknown headers (e.g. `anthropic-beta`) and extra metadata fields
//!   (e.g. `cache_control` on `system`, content blocks, and tool definitions).
//! - Supports `thinking` config mapping, `tool_use`/`tool_result` multi-turn round-trips,
//!   non-streaming JSON messages, and exact named SSE event lifecycles.

use crate::server::admission::{ActiveGuard, ServerHandle, TokenizerService};
use crate::server::handlers::{
    SamplingParams, StreamingDetokenizer, encode_prompt_with_tools, enqueue_inference,
    extract_text_from_parts, render_tool_call_tag, try_acquire_admission,
};
use crate::server::metrics::ServerMetrics;
use crate::server::tool_parser::{
    AgentOutputParser, ParsedEvent, StopSequenceFilter, normalize_tools_json,
};
use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, Sse},
    },
};
use futures_util::stream;
use serde::Deserialize;
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicTextOrBlocks {
    Text(String),
    Blocks(Vec<Value>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    pub thinking_type: String,
    #[serde(default)]
    pub budget_tokens: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicTextOrBlocks,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessageRequest {
    pub model: String,
    pub max_tokens: usize,
    #[serde(default)]
    pub system: Option<AnthropicTextOrBlocks>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub stream: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicCountTokensRequest {
    pub model: String,
    #[serde(default)]
    pub system: Option<AnthropicTextOrBlocks>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
}

fn anthropic_error(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(serde_json::json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message.into(),
            }
        })),
    )
        .into_response()
}

fn map_thinking_to_effort(thinking: Option<&AnthropicThinkingConfig>) -> Option<&'static str> {
    let cfg = thinking?;
    match cfg.thinking_type.trim().to_ascii_lowercase().as_str() {
        "disabled" => Some("none"),
        "enabled" | "adaptive" => match cfg.budget_tokens {
            Some(b) if b <= 2048 => Some("low"),
            Some(b) if b >= 8192 => Some("high"),
            _ => Some("medium"),
        },
        _ => None,
    }
}

fn convert_anthropic_messages(
    system: Option<AnthropicTextOrBlocks>,
    messages: Vec<AnthropicMessage>,
) -> Result<Vec<(String, String)>, String> {
    let mut pairs = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = system {
        let sys_text = match sys {
            AnthropicTextOrBlocks::Text(s) => s,
            AnthropicTextOrBlocks::Blocks(blocks) => extract_text_from_parts(&blocks),
        };
        if !sys_text.is_empty() {
            pairs.push(("system".to_string(), sys_text));
        }
    }

    for msg in messages {
        let role = msg.role;
        match msg.content {
            AnthropicTextOrBlocks::Text(text) => pairs.push((role, text)),
            AnthropicTextOrBlocks::Blocks(blocks) => {
                let mut parts = Vec::new();
                for block in blocks {
                    let btype = block.get("type").and_then(Value::as_str).unwrap_or("text");
                    match btype {
                        "text" => {
                            if let Some(text) = block.get("text").and_then(Value::as_str) {
                                parts.push(text.to_string());
                            }
                        }
                        "thinking" => {
                            if let Some(t) = block.get("thinking").and_then(Value::as_str)
                                && !t.is_empty()
                            {
                                parts.push(format!("<think>{t}</think>"));
                            }
                        }
                        "redacted_thinking" => {
                            // Safely ignore opaque thinking metadata from multi-turn histories.
                        }
                        "tool_use" => {
                            let Some(name) = block.get("name").and_then(Value::as_str) else {
                                return Err("Anthropic 'tool_use' block missing 'name'".to_string());
                            };
                            let input = block.get("input").unwrap_or(&Value::Null);
                            parts.push(render_tool_call_tag(name, input));
                        }
                        "tool_result" => {
                            let is_error = block
                                .get("is_error")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            let raw_content = match block.get("content") {
                                None | Some(Value::Null) => String::new(),
                                Some(Value::String(s)) => s.clone(),
                                Some(Value::Array(arr)) => extract_text_from_parts(arr),
                                Some(other) => serde_json::to_string(other).unwrap_or_default(),
                            };
                            let inner = if is_error {
                                format!("ERROR: {raw_content}")
                            } else {
                                raw_content
                            };
                            parts.push(format!("<tool_response>\n{inner}\n</tool_response>"));
                        }
                        "image" | "document" => {
                            return Err(format!(
                                "Unsupported Anthropic content block type '{btype}' for text-only model"
                            ));
                        }
                        _ => {
                            if let Some(text) = block.get("text").and_then(Value::as_str) {
                                parts.push(text.to_string());
                            }
                        }
                    }
                }
                pairs.push((role, parts.join("\n")));
            }
        }
    }
    Ok(pairs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenBlockKind {
    Thinking,
    Text,
}

struct AnthropicStreamState {
    rx: mpsc::UnboundedReceiver<u32>,
    tokenizer: Arc<dyn TokenizerService>,
    metrics: Arc<ServerMetrics>,
    _guard: ActiveGuard,
    detok: StreamingDetokenizer,
    stop_filter: StopSequenceFilter,
    parser: AgentOutputParser,
    queue: VecDeque<Event>,
    next_block_idx: usize,
    open_block: Option<(OpenBlockKind, usize)>,
    saw_tool_use: bool,
    completion_tokens: usize,
    max_new: usize,
    last_token_id: Option<u32>,
    eof_sent: bool,
    done: bool,
}

impl AnthropicStreamState {
    fn emit(&mut self, event_name: &str, body: Value) {
        self.queue
            .push_back(Event::default().event(event_name).data(body.to_string()));
    }

    fn close_open_block(&mut self) {
        if let Some((_, idx)) = self.open_block.take() {
            self.emit(
                "content_block_stop",
                serde_json::json!({
                    "type": "content_block_stop",
                    "index": idx,
                }),
            );
        }
    }

    fn handle_parsed_events(&mut self, parsed: Vec<ParsedEvent>) {
        for ev in parsed {
            match ev {
                ParsedEvent::ThinkingDelta(delta) => {
                    if !matches!(self.open_block, Some((OpenBlockKind::Thinking, _))) {
                        self.close_open_block();
                        let idx = self.next_block_idx;
                        self.next_block_idx += 1;
                        self.emit(
                            "content_block_start",
                            serde_json::json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "thinking",
                                    "thinking": "",
                                }
                            }),
                        );
                        self.open_block = Some((OpenBlockKind::Thinking, idx));
                    }
                    if let Some((_, idx)) = self.open_block {
                        self.emit(
                            "content_block_delta",
                            serde_json::json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {
                                    "type": "thinking_delta",
                                    "thinking": delta,
                                }
                            }),
                        );
                    }
                }
                ParsedEvent::TextDelta(delta) => {
                    if !matches!(self.open_block, Some((OpenBlockKind::Text, _))) {
                        self.close_open_block();
                        let idx = self.next_block_idx;
                        self.next_block_idx += 1;
                        self.emit(
                            "content_block_start",
                            serde_json::json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "text",
                                    "text": "",
                                }
                            }),
                        );
                        self.open_block = Some((OpenBlockKind::Text, idx));
                    }
                    if let Some((_, idx)) = self.open_block {
                        self.emit(
                            "content_block_delta",
                            serde_json::json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {
                                    "type": "text_delta",
                                    "text": delta,
                                }
                            }),
                        );
                    }
                }
                ParsedEvent::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => {
                    self.close_open_block();
                    self.saw_tool_use = true;
                    let idx = self.next_block_idx;
                    self.next_block_idx += 1;
                    self.emit(
                        "content_block_start",
                        serde_json::json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": id,
                                "name": name,
                                "input": {},
                            }
                        }),
                    );
                    self.emit(
                        "content_block_delta",
                        serde_json::json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": arguments_json,
                            }
                        }),
                    );
                    self.emit(
                        "content_block_stop",
                        serde_json::json!({
                            "type": "content_block_stop",
                            "index": idx,
                        }),
                    );
                }
            }
        }
    }

    fn emit_finish(&mut self) {
        self.close_open_block();
        let (stop_reason, stop_seq) = compute_stop_reason(
            self.saw_tool_use,
            self.stop_filter.hit_sequence(),
            self.completion_tokens,
            self.max_new,
            self.last_token_id,
            self.tokenizer.eos_token_id(),
        );
        self.emit(
            "message_delta",
            serde_json::json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": stop_seq,
                },
                "usage": {
                    "output_tokens": self.completion_tokens,
                }
            }),
        );
        self.emit(
            "message_stop",
            serde_json::json!({
                "type": "message_stop",
            }),
        );
        self.done = true;
    }
}

/// Computes Anthropic `stop_reason` with exact precedence:
/// `"tool_use"` > `"stop_sequence"` > `"max_tokens"` > `"end_turn"`.
fn compute_stop_reason(
    saw_tool_use: bool,
    hit_stop: Option<&str>,
    completion_tokens: usize,
    max_new: usize,
    last_token_id: Option<u32>,
    eos_token_id: u32,
) -> (&'static str, Option<&str>) {
    if saw_tool_use {
        ("tool_use", None)
    } else if let Some(seq) = hit_stop {
        ("stop_sequence", Some(seq))
    } else if completion_tokens >= max_new && last_token_id != Some(eos_token_id) {
        ("max_tokens", None)
    } else {
        ("end_turn", None)
    }
}

/// `POST /v1/messages/count_tokens` — lightweight token counting for Claude Code.
pub async fn anthropic_count_tokens_handler(
    State(handle): State<ServerHandle>,
    Json(payload): Json<AnthropicCountTokensRequest>,
) -> Response {
    if payload.messages.is_empty() {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Missing required field: 'messages' array must not be empty",
        );
    }
    let pairs = match convert_anthropic_messages(payload.system, payload.messages) {
        Ok(p) => p,
        Err(msg) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let tools_json = payload.tools.as_deref().and_then(normalize_tools_json);
    let reasoning_effort = map_thinking_to_effort(payload.thinking.as_ref());
    match encode_prompt_with_tools(&handle, &pairs, tools_json.as_ref(), reasoning_effort) {
        Ok(tokens) => Json(serde_json::json!({ "input_tokens": tokens.len() })).into_response(),
        Err(msg) => anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    }
}

/// `POST /v1/messages` — Anthropic Messages API handler.
pub async fn anthropic_messages_handler(
    State(handle): State<ServerHandle>,
    Json(payload): Json<AnthropicMessageRequest>,
) -> Response {
    if payload.messages.is_empty() {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Missing required field: 'messages' array must not be empty",
        );
    }

    let max_new = payload.max_tokens;
    if max_new == 0 || max_new > handle.max_completion_tokens {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "Requested max_tokens ({max_new}) must be between 1 and {}",
                handle.max_completion_tokens
            ),
        );
    }

    let guard = match try_acquire_admission(&handle) {
        Ok(g) => g,
        Err(msg) => return anthropic_error(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", msg),
    };

    let pairs = match convert_anthropic_messages(payload.system, payload.messages) {
        Ok(p) => p,
        Err(msg) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let tools_json = payload.tools.as_deref().and_then(normalize_tools_json);
    let tools_enabled = tools_json.is_some();
    let reasoning_effort = map_thinking_to_effort(payload.thinking.as_ref());

    let prompt_tokens =
        match encode_prompt_with_tools(&handle, &pairs, tools_json.as_ref(), reasoning_effort) {
            Ok(t) => t,
            Err(msg) => {
                return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
            }
        };

    let prompt_len = prompt_tokens.len();
    if prompt_len > handle.max_prompt_tokens {
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "Prompt length ({prompt_len} tokens) exceeds server context limit of {}",
                handle.max_prompt_tokens
            ),
        );
    }

    let params = SamplingParams {
        max_new,
        temperature: payload.temperature.unwrap_or(0.0),
        top_p: payload.top_p.unwrap_or(0.95),
        top_k: payload.top_k.unwrap_or(50),
        seed: None,
        repetition_penalty: 1.0,
    };
    let stop_sequences: Vec<String> = payload
        .stop_sequences
        .unwrap_or_default()
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();

    let (mut token_rx, req_id) = match enqueue_inference(&handle, prompt_tokens, params, None) {
        Ok(res) => res,
        Err(()) => {
            return anthropic_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "api_error",
                "Vyom inference worker is unavailable",
            );
        }
    };

    let msg_id = format!("msg_{req_id}");
    let tok_clone = handle.tokenizer.clone();
    let start_in_thinking = tok_clone.starts_in_thinking(reasoning_effort);
    let parser =
        AgentOutputParser::new(start_in_thinking, tools_enabled).with_id_prefix("toolu", req_id);

    if payload.stream.unwrap_or(false) {
        let mut state = AnthropicStreamState {
            rx: token_rx,
            tokenizer: tok_clone,
            metrics: handle.metrics.clone(),
            _guard: guard,
            detok: StreamingDetokenizer::new(6),
            stop_filter: StopSequenceFilter::new(stop_sequences),
            parser,
            queue: VecDeque::new(),
            next_block_idx: 0,
            open_block: None,
            saw_tool_use: false,
            completion_tokens: 0,
            max_new,
            last_token_id: None,
            eof_sent: false,
            done: false,
        };
        state.emit(
            "message_start",
            serde_json::json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": handle.model_name,
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "input_tokens": prompt_len,
                        "output_tokens": 0,
                    }
                }
            }),
        );

        let sse_stream = stream::unfold(state, |mut state| async move {
            loop {
                if let Some(ev) = state.queue.pop_front() {
                    return Some((Ok::<Event, std::convert::Infallible>(ev), state));
                }
                if state.done {
                    return None;
                }
                match state.rx.recv().await {
                    Some(tok_id) => {
                        state
                            .metrics
                            .total_tokens_emitted
                            .fetch_add(1, Ordering::Relaxed);
                        state.completion_tokens += 1;
                        state.last_token_id = Some(tok_id);
                        let piece = state.detok.step(tok_id, &*state.tokenizer);
                        let (safe_piece, stopped) = state.stop_filter.push(&piece);
                        let mut parsed = state.parser.push(&safe_piece);
                        if stopped {
                            parsed.extend(state.parser.finish());
                            state.eof_sent = true;
                        }
                        state.handle_parsed_events(parsed);
                        if stopped {
                            state.emit_finish();
                        }
                    }
                    None => {
                        if !state.eof_sent {
                            state.eof_sent = true;
                            let tail = state.detok.flush(&*state.tokenizer);
                            let (safe_tail, _) = state.stop_filter.push(&tail);
                            let (final_tail, _) = state.stop_filter.finish();
                            let mut parsed = state.parser.push(&safe_tail);
                            parsed.extend(state.parser.push(&final_tail));
                            parsed.extend(state.parser.finish());
                            state.handle_parsed_events(parsed);
                            state.emit_finish();
                        }
                    }
                }
            }
        });
        Sse::new(sse_stream).into_response()
    } else {
        let mut generated_ids = Vec::with_capacity(max_new);
        while let Some(tok_id) = token_rx.recv().await {
            handle
                .metrics
                .total_tokens_emitted
                .fetch_add(1, Ordering::Relaxed);
            generated_ids.push(tok_id);
        }
        let last_token_id = generated_ids.last().copied();
        let mut decoded_text = tok_clone.decode(&generated_ids, true).unwrap_or_default();
        let hit_stop = stop_sequences
            .iter()
            .filter_map(|s| decoded_text.find(s).map(|idx| (idx, s.as_str())))
            .min_by_key(|(idx, _)| *idx)
            .map(|(idx, s)| {
                decoded_text.truncate(idx);
                s
            });

        let mut parser = parser;
        let mut parsed = parser.push(&decoded_text);
        parsed.extend(parser.finish());

        let mut thinking = String::new();
        let mut text = String::new();
        let mut tool_uses = Vec::new();
        for ev in parsed {
            match ev {
                ParsedEvent::ThinkingDelta(t) => thinking.push_str(&t),
                ParsedEvent::TextDelta(t) => text.push_str(&t),
                ParsedEvent::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => {
                    let input_val: Value = serde_json::from_str(&arguments_json)
                        .unwrap_or_else(|_| serde_json::json!({}));
                    tool_uses.push((id, name, input_val));
                }
            }
        }

        let saw_tool_use = !tool_uses.is_empty();
        let mut content_blocks = Vec::new();
        if !thinking.is_empty() {
            content_blocks.push(serde_json::json!({
                "type": "thinking",
                "thinking": thinking,
                "signature": "",
            }));
        }
        if !text.is_empty() || !saw_tool_use {
            content_blocks.push(serde_json::json!({
                "type": "text",
                "text": text,
            }));
        }
        for (id, name, input) in tool_uses {
            content_blocks.push(serde_json::json!({
                "type": "tool_use",
                "id": id,
                "name": name,
                "input": input,
            }));
        }

        let (stop_reason, stop_seq) = compute_stop_reason(
            saw_tool_use,
            hit_stop,
            generated_ids.len(),
            max_new,
            last_token_id,
            tok_clone.eos_token_id(),
        );
        let response = serde_json::json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": handle.model_name,
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": stop_seq,
            "usage": {
                "input_tokens": prompt_len,
                "output_tokens": generated_ids.len(),
            }
        });
        Json(response).into_response()
    }
}
