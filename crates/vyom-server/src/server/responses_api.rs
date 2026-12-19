//! OpenAI Responses API handler (`POST /v1/responses`).
//!
//! Supports string and structured item inputs (including `role: "developer"`,
//! `function_call`, and `function_call_output`), `instructions`, `tools`,
//! `reasoning.effort`, `text.format`, non-streaming JSON responses, and full
//! streaming SSE lifecycles with strictly monotonic `sequence_number`.

use crate::server::admission::{ActiveGuard, ServerHandle, TokenizerService};
use crate::server::handlers::{
    SamplingParams, StopSpec, StreamingDetokenizer, api_error, encode_prompt_with_tools,
    enqueue_inference, extract_text_from_parts, parse_json_response_format, render_tool_call_tag,
    try_acquire_admission,
};
use crate::server::metrics::{ServerMetrics, current_timestamp_us};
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
pub enum ResponsesInput {
    Text(String),
    Items(Vec<Value>),
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesReasoning {
    #[serde(default)]
    pub effort: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesTextConfig {
    #[serde(default)]
    pub format: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesRequest {
    pub model: String,
    pub input: ResponsesInput,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub seed: Option<u32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    pub text: Option<ResponsesTextConfig>,
    #[serde(default)]
    pub stop: Option<StopSpec>,
    #[serde(default)]
    pub stream: Option<bool>,
}

fn value_to_text(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(parts) => extract_text_from_parts(parts),
        Value::Null => String::new(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn convert_responses_input(
    instructions: Option<&str>,
    input: ResponsesInput,
) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    if let Some(sys) = instructions.filter(|s| !s.is_empty()) {
        pairs.push(("system".to_string(), sys.to_string()));
    }

    match input {
        ResponsesInput::Text(text) => {
            if !text.is_empty() {
                pairs.push(("user".to_string(), text));
            }
        }
        ResponsesInput::Items(items) => {
            for item in items {
                let item_type = item
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("message");
                match item_type {
                    "function_call" => {
                        if let Some(name) = item.get("name").and_then(Value::as_str) {
                            let args = item
                                .get("arguments")
                                .or_else(|| item.get("parameters"))
                                .unwrap_or(&Value::Null);
                            pairs.push(("assistant".to_string(), render_tool_call_tag(name, args)));
                        }
                    }
                    "function_call_output" => {
                        let output_text = item.get("output").map(value_to_text).unwrap_or_default();
                        pairs.push(("tool".to_string(), output_text));
                    }
                    "reasoning" => {
                        // Prior reasoning summaries are omitted from prompt injection by default.
                    }
                    _ => {
                        let role = match item.get("role").and_then(Value::as_str).unwrap_or("user")
                        {
                            "developer" => "system",
                            other => other,
                        };
                        let content = item.get("content").map(value_to_text).unwrap_or_default();
                        pairs.push((role.to_string(), content));
                    }
                }
            }
        }
    }
    pairs
}

enum OpenOutputItem {
    Reasoning {
        item_id: String,
        output_index: usize,
        text: String,
    },
    Message {
        item_id: String,
        output_index: usize,
        text: String,
    },
}

struct ResponsesStreamState {
    rx: mpsc::UnboundedReceiver<u32>,
    tokenizer: Arc<dyn TokenizerService>,
    metrics: Arc<ServerMetrics>,
    _guard: ActiveGuard,
    resp_id: String,
    model: String,
    created_at: u64,
    req_id: u64,
    detok: StreamingDetokenizer,
    stop_filter: StopSequenceFilter,
    parser: AgentOutputParser,
    queue: VecDeque<Event>,
    seq: u64,
    prompt_len: usize,
    completion_tokens: usize,
    open_item: Option<OpenOutputItem>,
    completed_outputs: Vec<Value>,
    eof_sent: bool,
    done: bool,
}

impl ResponsesStreamState {
    fn emit(&mut self, event_name: &str, mut body: Value) {
        body["type"] = Value::String(event_name.to_string());
        body["sequence_number"] = Value::from(self.seq);
        self.seq += 1;
        self.queue
            .push_back(Event::default().event(event_name).data(body.to_string()));
    }

    fn close_open_item(&mut self) {
        let Some(open) = self.open_item.take() else {
            return;
        };
        match open {
            OpenOutputItem::Reasoning {
                item_id,
                output_index,
                text,
            } => {
                self.emit(
                    "response.reasoning_summary_text.done",
                    serde_json::json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "summary_index": 0,
                        "text": text,
                    }),
                );
                let item = serde_json::json!({
                    "id": item_id,
                    "type": "reasoning",
                    "summary": [{
                        "type": "summary_text",
                        "text": text,
                    }],
                });
                self.emit(
                    "response.output_item.done",
                    serde_json::json!({
                        "output_index": output_index,
                        "item": item,
                    }),
                );
                self.completed_outputs.push(item);
            }
            OpenOutputItem::Message {
                item_id,
                output_index,
                text,
            } => {
                self.emit(
                    "response.output_text.done",
                    serde_json::json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    }),
                );
                let part = serde_json::json!({
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                });
                self.emit(
                    "response.content_part.done",
                    serde_json::json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part,
                    }),
                );
                let item = serde_json::json!({
                    "id": item_id,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [part],
                });
                self.emit(
                    "response.output_item.done",
                    serde_json::json!({
                        "output_index": output_index,
                        "item": item,
                    }),
                );
                self.completed_outputs.push(item);
            }
        }
    }

    fn handle_parsed_events(&mut self, parsed: Vec<ParsedEvent>) {
        for ev in parsed {
            match ev {
                ParsedEvent::ThinkingDelta(delta) => {
                    if !matches!(self.open_item, Some(OpenOutputItem::Reasoning { .. })) {
                        self.close_open_item();
                        let output_index = self.completed_outputs.len();
                        let item_id = format!("rs_{}_{}", self.req_id, output_index);
                        self.emit(
                            "response.output_item.added",
                            serde_json::json!({
                                "output_index": output_index,
                                "item": {
                                    "id": item_id,
                                    "type": "reasoning",
                                    "summary": [],
                                }
                            }),
                        );
                        self.open_item = Some(OpenOutputItem::Reasoning {
                            item_id,
                            output_index,
                            text: String::new(),
                        });
                    }
                    if let Some(OpenOutputItem::Reasoning {
                        item_id,
                        output_index,
                        text,
                    }) = self.open_item.as_mut()
                    {
                        text.push_str(&delta);
                        let item_id = item_id.clone();
                        let output_index = *output_index;
                        self.emit(
                            "response.reasoning_summary_text.delta",
                            serde_json::json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "summary_index": 0,
                                "delta": delta,
                            }),
                        );
                    }
                }
                ParsedEvent::TextDelta(delta) => {
                    if !matches!(self.open_item, Some(OpenOutputItem::Message { .. })) {
                        self.close_open_item();
                        let output_index = self.completed_outputs.len();
                        let item_id = format!("msg_{}_{}", self.req_id, output_index);
                        self.emit(
                            "response.output_item.added",
                            serde_json::json!({
                                "output_index": output_index,
                                "item": {
                                    "id": item_id,
                                    "type": "message",
                                    "status": "in_progress",
                                    "role": "assistant",
                                    "content": [],
                                }
                            }),
                        );
                        self.emit(
                            "response.content_part.added",
                            serde_json::json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "content_index": 0,
                                "part": {
                                    "type": "output_text",
                                    "text": "",
                                    "annotations": [],
                                }
                            }),
                        );
                        self.open_item = Some(OpenOutputItem::Message {
                            item_id,
                            output_index,
                            text: String::new(),
                        });
                    }
                    if let Some(OpenOutputItem::Message {
                        item_id,
                        output_index,
                        text,
                    }) = self.open_item.as_mut()
                    {
                        text.push_str(&delta);
                        let item_id = item_id.clone();
                        let output_index = *output_index;
                        self.emit(
                            "response.output_text.delta",
                            serde_json::json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "content_index": 0,
                                "delta": delta,
                            }),
                        );
                    }
                }
                ParsedEvent::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => {
                    self.close_open_item();
                    let output_index = self.completed_outputs.len();
                    let item_id = format!("fc_{}_{}", self.req_id, output_index);
                    self.emit(
                        "response.output_item.added",
                        serde_json::json!({
                            "output_index": output_index,
                            "item": {
                                "id": item_id,
                                "type": "function_call",
                                "status": "in_progress",
                                "call_id": id,
                                "name": name,
                                "arguments": "",
                            }
                        }),
                    );
                    self.emit(
                        "response.function_call_arguments.delta",
                        serde_json::json!({
                            "item_id": item_id,
                            "output_index": output_index,
                            "delta": arguments_json,
                        }),
                    );
                    self.emit(
                        "response.function_call_arguments.done",
                        serde_json::json!({
                            "item_id": item_id,
                            "output_index": output_index,
                            "arguments": arguments_json,
                        }),
                    );
                    let completed_item = serde_json::json!({
                        "id": item_id,
                        "type": "function_call",
                        "status": "completed",
                        "call_id": id,
                        "name": name,
                        "arguments": arguments_json,
                    });
                    self.emit(
                        "response.output_item.done",
                        serde_json::json!({
                            "output_index": output_index,
                            "item": completed_item,
                        }),
                    );
                    self.completed_outputs.push(completed_item);
                }
            }
        }
    }

    fn emit_completed(&mut self) {
        self.close_open_item();
        let output = self.completed_outputs.clone();
        let response_obj = serde_json::json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "completed",
            "model": self.model,
            "output": output,
            "usage": {
                "input_tokens": self.prompt_len,
                "output_tokens": self.completion_tokens,
                "total_tokens": self.prompt_len + self.completion_tokens,
            }
        });
        self.emit(
            "response.completed",
            serde_json::json!({ "response": response_obj }),
        );
        self.done = true;
    }
}

/// `POST /v1/responses` — OpenAI Responses API handler.
pub async fn responses_handler(
    State(handle): State<ServerHandle>,
    Json(payload): Json<ResponsesRequest>,
) -> Response {
    let mut pairs = convert_responses_input(payload.instructions.as_deref(), payload.input);
    if pairs.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "Missing required field: 'input' must not be empty",
            "invalid_request_error",
            Some("missing_required_field"),
            Some("input"),
        );
    }

    let max_new = payload.max_output_tokens.unwrap_or(256);
    if max_new > handle.max_completion_tokens {
        return api_error(
            StatusCode::BAD_REQUEST,
            format!(
                "Requested max_output_tokens ({max_new}) exceeds server maximum of {}",
                handle.max_completion_tokens
            ),
            "invalid_request_error",
            Some("parameter_above_maximum"),
            Some("max_output_tokens"),
        );
    }

    let json_constraint = match payload.text.as_ref().and_then(|t| t.format.as_ref()) {
        Some(fmt) => match parse_json_response_format(fmt, true) {
            Ok(c) => c,
            Err(msg) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    msg,
                    "invalid_request_error",
                    Some("invalid_response_format"),
                    Some("text.format"),
                );
            }
        },
        None => None,
    };
    let json_mode = json_constraint.is_some();

    let guard = match try_acquire_admission(&handle) {
        Ok(g) => g,
        Err(msg) => {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                msg,
                "rate_limit_error",
                Some("queue_full"),
                None,
            );
        }
    };

    if json_mode {
        const JSON_HINT: &str = "You must respond strictly with a valid JSON object without markdown fences or extra commentary.";
        if let Some((_, sys)) = pairs.iter_mut().find(|(r, _)| r == "system") {
            sys.push('\n');
            sys.push_str(JSON_HINT);
        } else {
            pairs.insert(0, ("system".to_string(), JSON_HINT.to_string()));
        }
    }

    let reasoning_effort = payload.reasoning.as_ref().and_then(|r| r.effort.as_deref());
    let tools_json = payload.tools.as_deref().and_then(normalize_tools_json);
    let tools_enabled = tools_json.is_some();

    let prompt_tokens =
        match encode_prompt_with_tools(&handle, &pairs, tools_json.as_ref(), reasoning_effort) {
            Ok(t) => t,
            Err(msg) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    msg,
                    "invalid_request_error",
                    Some("tokenization_failed"),
                    Some("input"),
                );
            }
        };

    let prompt_len = prompt_tokens.len();
    if prompt_len > handle.max_prompt_tokens {
        return api_error(
            StatusCode::BAD_REQUEST,
            format!(
                "Prompt length ({prompt_len} tokens) exceeds server context limit of {}",
                handle.max_prompt_tokens
            ),
            "invalid_request_error",
            Some("context_length_exceeded"),
            Some("input"),
        );
    }

    let params = SamplingParams {
        max_new,
        temperature: payload.temperature.unwrap_or(0.0),
        top_p: payload.top_p.unwrap_or(0.95),
        top_k: payload.top_k.unwrap_or(50),
        seed: payload.seed,
        repetition_penalty: payload.repetition_penalty.unwrap_or(1.0).clamp(0.5, 2.0),
    };
    let stop_sequences = payload.stop.map(StopSpec::into_vec).unwrap_or_default();

    let (mut token_rx, req_id) =
        match enqueue_inference(&handle, prompt_tokens, params, json_constraint) {
            Ok(res) => res,
            Err(()) => {
                return api_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Vyom inference worker is unavailable",
                    "server_error",
                    None,
                    None,
                );
            }
        };

    let created_at = current_timestamp_us() / 1_000_000;
    let resp_id = format!("resp_{req_id}");
    let tok_clone = handle.tokenizer.clone();
    let start_in_thinking = tok_clone.starts_in_thinking(reasoning_effort);
    let parser = AgentOutputParser::new(start_in_thinking, tools_enabled)
        .with_raw_json_fallback(!json_mode)
        .with_id_prefix("call", req_id);

    if payload.stream.unwrap_or(false) {
        let mut state = ResponsesStreamState {
            rx: token_rx,
            tokenizer: tok_clone,
            metrics: handle.metrics.clone(),
            _guard: guard,
            resp_id: resp_id.clone(),
            model: handle.model_name.clone(),
            created_at,
            req_id,
            detok: StreamingDetokenizer::new(6),
            stop_filter: StopSequenceFilter::new(stop_sequences),
            parser,
            queue: VecDeque::new(),
            seq: 0,
            prompt_len,
            completion_tokens: 0,
            open_item: None,
            completed_outputs: Vec::new(),
            eof_sent: false,
            done: false,
        };
        let initial_resp = serde_json::json!({
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": "in_progress",
            "model": handle.model_name,
            "output": [],
        });
        state.emit(
            "response.created",
            serde_json::json!({ "response": initial_resp }),
        );
        state.emit(
            "response.in_progress",
            serde_json::json!({ "response": initial_resp }),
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
                        let piece = state.detok.step(tok_id, &*state.tokenizer);
                        let (safe_piece, stopped) = state.stop_filter.push(&piece);
                        let mut parsed = state.parser.push(&safe_piece);
                        if stopped {
                            parsed.extend(state.parser.finish());
                            state.eof_sent = true;
                        }
                        state.handle_parsed_events(parsed);
                        if stopped {
                            state.emit_completed();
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
                            state.emit_completed();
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
        let mut decoded_text = tok_clone.decode(&generated_ids, true).unwrap_or_default();
        if let Some(cut_idx) = stop_sequences
            .iter()
            .filter_map(|s| decoded_text.find(s))
            .min()
        {
            decoded_text.truncate(cut_idx);
        }

        let mut parser = parser;
        let mut parsed = parser.push(&decoded_text);
        parsed.extend(parser.finish());

        let mut thinking = String::new();
        let mut text = String::new();
        let mut tool_calls = Vec::new();
        for ev in parsed {
            match ev {
                ParsedEvent::ThinkingDelta(t) => thinking.push_str(&t),
                ParsedEvent::TextDelta(t) => text.push_str(&t),
                ParsedEvent::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => tool_calls.push((id, name, arguments_json)),
            }
        }

        let mut output = Vec::new();
        if !thinking.is_empty() {
            let idx = output.len();
            output.push(serde_json::json!({
                "id": format!("rs_{req_id}_{idx}"),
                "type": "reasoning",
                "summary": [{ "type": "summary_text", "text": thinking }],
            }));
        }
        if !text.is_empty() || tool_calls.is_empty() {
            let idx = output.len();
            output.push(serde_json::json!({
                "id": format!("msg_{req_id}_{idx}"),
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                }],
            }));
        }
        for (call_id, name, arguments_json) in tool_calls {
            let idx = output.len();
            output.push(serde_json::json!({
                "id": format!("fc_{req_id}_{idx}"),
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": name,
                "arguments": arguments_json,
            }));
        }

        let completion_len = generated_ids.len();
        let response = serde_json::json!({
            "id": resp_id,
            "object": "response",
            "created_at": created_at,
            "status": "completed",
            "model": handle.model_name,
            "output": output,
            "usage": {
                "input_tokens": prompt_len,
                "output_tokens": completion_len,
                "total_tokens": prompt_len + completion_len,
            }
        });
        Json(response).into_response()
    }
}
