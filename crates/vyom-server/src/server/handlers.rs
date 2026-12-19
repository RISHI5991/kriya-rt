//! HTTP Handlers for Health, Metrics, and OpenAI-Compatible Chat Completions.

use crate::server::admission::{ActiveGuard, EnqueueRequestCmd, ServerHandle, TokenizerService};
use crate::server::metrics::current_timestamp_us;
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
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use tokio::sync::mpsc;
use vyom_core::json_schema::JsonSchemaConstraint;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopSpec {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSpec {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopSpec::Single(s) => vec![s],
            StopSpec::Multiple(v) => v,
        }
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect()
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ChatContent {
    Text(String),
    Parts(Vec<Value>),
}

impl ChatContent {
    pub fn into_text(self) -> String {
        match self {
            ChatContent::Text(s) => s,
            ChatContent::Parts(parts) => extract_text_from_parts(&parts),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub seed: Option<u32>,
    #[serde(default)]
    pub stop: Option<StopSpec>,
    pub repetition_penalty: Option<f32>,
    pub response_format: Option<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub stream_options: Option<Value>,
    pub stream: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: String,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub seed: Option<u32>,
    #[serde(default)]
    pub stop: Option<StopSpec>,
    pub repetition_penalty: Option<f32>,
    pub stream: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<ChatContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolCallResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Serialize)]
pub struct AssistantMessageResponse {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallResponse>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: UsageStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct Choice {
    pub index: usize,
    pub message: AssistantMessageResponse,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct UsageStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SamplingParams {
    pub max_new: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u32>,
    pub repetition_penalty: f32,
}

pub async fn health_handler() -> impl IntoResponse {
    Json(serde_json::json!({ "engine": "Vyom", "status": "ok" }))
}

pub async fn dashboard_handler() -> impl IntoResponse {
    (
        [(axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8")],
        include_str!("dashboard.html"),
    )
}

pub async fn telemetry_handler(State(handle): State<ServerHandle>) -> impl IntoResponse {
    use crate::server::metrics::ServerMetrics;

    let m = &handle.metrics;
    let uptime_seconds = m.start_time.elapsed().as_secs();
    let active_requests = m.active_requests.load(Ordering::Relaxed);
    let total_requests = m.total_requests.load(Ordering::Relaxed);
    let prompt_tokens_total = m.total_prompt_tokens.load(Ordering::Relaxed);
    let completion_tokens_total = m.total_tokens_emitted.load(Ordering::Relaxed);
    let radix_cache_hit_tokens = m.radix_prefix_hits_tokens.load(Ordering::Relaxed);
    let radix_total_prompt_tokens = m.radix_prefix_total_prompt_tokens.load(Ordering::Relaxed);
    let radix_cache_hit_ratio = if radix_total_prompt_tokens == 0 {
        0.0
    } else {
        (radix_cache_hit_tokens as f64) / (radix_total_prompt_tokens as f64)
    };
    let ssd_cache_hit_blocks = m.ssd_cache_hit_blocks.load(Ordering::Relaxed);
    let decode_tok_s = ServerMetrics::get_f64(&m.last_decode_tok_s_bits);
    let ttft_ms = ServerMetrics::get_f64(&m.last_ttft_ms_bits);
    let spec_acceptance_rate = ServerMetrics::get_f64(&m.spec_acceptance_rate_bits);
    let spec_mean_tokens_per_step = ServerMetrics::get_f64(&m.spec_mean_tokens_per_step_bits);
    let memory_weights_bytes = m.memory_weights_bytes.load(Ordering::Relaxed);
    let memory_draft_bytes = m.memory_draft_bytes.load(Ordering::Relaxed);
    let memory_scratch_bytes = m.memory_scratch_bytes.load(Ordering::Relaxed);
    let memory_kv_bytes = m.memory_kv_bytes.load(Ordering::Relaxed);
    let memory_total_bytes = memory_weights_bytes
        .saturating_add(memory_draft_bytes)
        .saturating_add(memory_scratch_bytes)
        .saturating_add(memory_kv_bytes);
    let memory_working_set_bytes = m.memory_working_set_bytes.load(Ordering::Relaxed);
    let kv_format = if m.kv_quant_int8.load(Ordering::Relaxed) {
        "INT8"
    } else {
        "BF16"
    };

    Json(serde_json::json!({
        "engine": "Vyom",
        "version": env!("CARGO_PKG_VERSION"),
        "model": handle.model_name,
        "uptime_seconds": uptime_seconds,
        "active_requests": active_requests,
        "total_requests": total_requests,
        "prompt_tokens_total": prompt_tokens_total,
        "completion_tokens_total": completion_tokens_total,
        "decode_tok_s": decode_tok_s,
        "ttft_ms": ttft_ms,
        "radix_cache_hit_ratio": radix_cache_hit_ratio,
        "radix_cache_hit_tokens": radix_cache_hit_tokens,
        "ssd_cache_hit_blocks": ssd_cache_hit_blocks,
        "spec_acceptance_rate": spec_acceptance_rate,
        "spec_mean_tokens_per_step": spec_mean_tokens_per_step,
        "memory_weights_bytes": memory_weights_bytes,
        "memory_draft_bytes": memory_draft_bytes,
        "memory_scratch_bytes": memory_scratch_bytes,
        "memory_kv_bytes": memory_kv_bytes,
        "memory_total_bytes": memory_total_bytes,
        "memory_working_set_bytes": memory_working_set_bytes,
        "kv_format": kv_format,
    }))
}

pub async fn models_handler(State(handle): State<ServerHandle>) -> impl IntoResponse {
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": handle.model_name,
            "object": "model",
            "created": current_timestamp_us() / 1_000_000,
            "owned_by": "vyom-rt"
        }]
    }))
}

pub async fn metrics_handler(State(handle): State<ServerHandle>) -> impl IntoResponse {
    let uptime = handle.metrics.start_time.elapsed().as_secs();
    let active = handle.metrics.active_requests.load(Ordering::Relaxed);
    let total_reqs = handle.metrics.total_requests.load(Ordering::Relaxed);
    let total_emitted = handle.metrics.total_tokens_emitted.load(Ordering::Relaxed);
    let total_prompt = handle.metrics.total_prompt_tokens.load(Ordering::Relaxed);
    let rejected = handle.metrics.rejected_requests.load(Ordering::Relaxed);
    let depth2_active = if handle
        .metrics
        .pipeline_depth2_active
        .load(Ordering::Relaxed)
    {
        1
    } else {
        0
    };
    let radix_hit_tokens = handle
        .metrics
        .radix_prefix_hits_tokens
        .load(Ordering::Relaxed);
    let radix_total_prompt_tokens = handle
        .metrics
        .radix_prefix_total_prompt_tokens
        .load(Ordering::Relaxed);
    let radix_hit_ratio = if radix_total_prompt_tokens == 0 {
        0.0
    } else {
        (radix_hit_tokens as f64) / (radix_total_prompt_tokens as f64)
    };
    let ssd_hit_blocks = handle.metrics.ssd_cache_hit_blocks.load(Ordering::Relaxed);
    let metrics_text = format!(
        "# HELP vyom_engine_info Engine metadata\n\
         # TYPE vyom_engine_info gauge\n\
         vyom_engine_info{{engine=\"Vyom\",arch=\"macOS-Metal\"}} 1\n\
         # HELP vyom_server_uptime_seconds Server uptime in seconds\n\
         # TYPE vyom_server_uptime_seconds counter\n\
         vyom_server_uptime_seconds {}\n\
         # HELP vyom_active_requests Currently in-flight inference requests\n\
         # TYPE vyom_active_requests gauge\n\
         vyom_active_requests {}\n\
         # HELP vyom_requests_total Total number of received inference requests\n\
         # TYPE vyom_requests_total counter\n\
         vyom_requests_total {}\n\
         # HELP vyom_prompt_tokens_total Total prompt tokens processed\n\
         # TYPE vyom_prompt_tokens_total counter\n\
         vyom_prompt_tokens_total {}\n\
         # HELP vyom_completion_tokens_total Total completion tokens emitted\n\
         # TYPE vyom_completion_tokens_total counter\n\
         vyom_completion_tokens_total {}\n\
         # HELP vyom_rejected_requests_total Total requests rejected due to admission limits\n\
         # TYPE vyom_rejected_requests_total counter\n\
         vyom_rejected_requests_total {}\n\
         # HELP vyom_pipeline_depth2_active Depth-2 Lookahead pipelining flag\n\
         # TYPE vyom_pipeline_depth2_active gauge\n\
         vyom_pipeline_depth2_active {}\n\
         # HELP vyom_radix_cache_hit_tokens_total Total prompt tokens served from the Radix prefix cache\n\
         # TYPE vyom_radix_cache_hit_tokens_total counter\n\
         vyom_radix_cache_hit_tokens_total {}\n\
         # HELP vyom_radix_cache_hit_ratio Ratio of prompt tokens served from the Radix prefix cache\n\
         # TYPE vyom_radix_cache_hit_ratio gauge\n\
         vyom_radix_cache_hit_ratio {:.6}\n\
         # HELP vyom_ssd_cache_hit_blocks_total Total KV cache blocks restored from persistent SSD prefix cache\n\
         # TYPE vyom_ssd_cache_hit_blocks_total counter\n\
         vyom_ssd_cache_hit_blocks_total {}\n",
        uptime,
        active,
        total_reqs,
        total_prompt,
        total_emitted,
        rejected,
        depth2_active,
        radix_hit_tokens,
        radix_hit_ratio,
        ssd_hit_blocks
    );
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        metrics_text,
    )
}

#[inline]
pub(crate) fn api_error(
    status: StatusCode,
    message: impl Into<String>,
    err_type: &str,
    code: Option<&str>,
    param: Option<&str>,
) -> Response {
    let mut err = serde_json::json!({
        "message": message.into(),
        "type": err_type,
    });
    if let Some(c) = code {
        err["code"] = Value::String(c.to_string());
    }
    if let Some(p) = param {
        err["param"] = Value::String(p.to_string());
    }
    (status, Json(serde_json::json!({ "error": err }))).into_response()
}

/// Atomically reserves a concurrency slot using CAS to prevent TOCTOU races.
pub(crate) fn try_acquire_admission(handle: &ServerHandle) -> Result<ActiveGuard, String> {
    let mut current = handle.metrics.active_requests.load(Ordering::Relaxed);
    loop {
        if current >= handle.max_concurrent_requests {
            handle
                .metrics
                .rejected_requests
                .fetch_add(1, Ordering::Relaxed);
            return Err(format!(
                "Server admission queue saturated ({current} active requests >= limit {})",
                handle.max_concurrent_requests
            ));
        }
        match handle.metrics.active_requests.compare_exchange_weak(
            current,
            current + 1,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return Ok(ActiveGuard(handle.metrics.clone())),
            Err(actual) => current = actual,
        }
    }
}

pub(crate) fn encode_prompt_with_tools(
    handle: &ServerHandle,
    pairs: &[(String, String)],
    tools_json: Option<&Value>,
    reasoning_effort: Option<&str>,
) -> Result<Vec<u32>, String> {
    match handle.tokenizer.encode_chat_messages_with_tools(
        pairs,
        tools_json,
        reasoning_effort,
        true,
    ) {
        Ok(t) if !t.is_empty() => Ok(t),
        _ => handle
            .tokenizer
            .encode(pairs.last().map(|m| m.1.as_str()).unwrap_or(""), false)
            .map_err(|e| format!("Failed to encode chat prompt tokens: {e}")),
    }
}

/// Parses OpenAI `response_format` (Chat Completions) or `text.format` (Responses API)
/// into an optional [`JsonSchemaConstraint`], failing closed on malformed or unknown formats.
pub(crate) fn parse_json_response_format(
    fmt: &Value,
    allow_flat_schema: bool,
) -> Result<Option<JsonSchemaConstraint>, String> {
    let fmt_obj = fmt
        .as_object()
        .ok_or_else(|| "format specification must be a JSON object".to_string())?;
    let fmt_type = fmt_obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| "format specification missing string field 'type'".to_string())?;
    match fmt_type {
        "text" => Ok(None),
        "json_object" => Ok(Some(JsonSchemaConstraint::any_json_object())),
        "json_schema" => {
            let schema = if allow_flat_schema {
                fmt_obj.get("schema").or_else(|| {
                    fmt_obj
                        .get("json_schema")
                        .and_then(Value::as_object)
                        .and_then(|inner| inner.get("schema"))
                })
            } else {
                fmt_obj
                    .get("json_schema")
                    .and_then(Value::as_object)
                    .and_then(|inner| inner.get("schema"))
            };
            let schema = schema.ok_or_else(|| {
                if allow_flat_schema {
                    "json_schema format requires a 'schema' object (or nested 'json_schema.schema')"
                        .to_string()
                } else {
                    "json_schema format requires a nested 'json_schema.schema' object".to_string()
                }
            })?;
            let constraint = JsonSchemaConstraint::from_schema(schema)?;
            Ok(Some(constraint))
        }
        other => Err(format!(
            "unsupported response format type '{other}': expected 'text', 'json_object', or 'json_schema'"
        )),
    }
}

pub(crate) fn enqueue_inference(
    handle: &ServerHandle,
    prompt_tokens: Vec<u32>,
    params: SamplingParams,
    json_constraint: Option<JsonSchemaConstraint>,
) -> Result<(mpsc::UnboundedReceiver<u32>, u64), ()> {
    let prompt_len = prompt_tokens.len();
    handle
        .metrics
        .total_requests
        .fetch_add(1, Ordering::Relaxed);
    handle
        .metrics
        .total_prompt_tokens
        .fetch_add(prompt_len as u64, Ordering::Relaxed);

    let req_id: u64 = rand::random();
    let (token_tx, token_rx) = mpsc::unbounded_channel();
    handle
        .work_tx
        .send(EnqueueRequestCmd {
            req_id,
            prompt_tokens,
            max_new_tokens: params.max_new,
            temperature: params.temperature,
            top_p: params.top_p,
            top_k: params.top_k,
            seed: params.seed,
            repetition_penalty: params.repetition_penalty,
            json_constraint,
            token_tx,
        })
        .map_err(|_| ())?;
    Ok((token_rx, req_id))
}

pub(crate) fn extract_text_from_parts(parts: &[Value]) -> String {
    let mut out = String::new();
    for part in parts {
        if let Some(s) = part.as_str() {
            out.push_str(s);
            continue;
        }
        if let Some(text) = part.get("text").and_then(Value::as_str) {
            out.push_str(text);
        }
    }
    out
}

pub(crate) fn render_tool_call_tag(name: &str, args: &Value) -> String {
    let args_value = match args {
        Value::String(s) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| args.clone()),
        other => other.clone(),
    };
    let payload = serde_json::json!({
        "name": name,
        "arguments": args_value,
    });
    let json = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
    format!("<tool_call>\n{json}\n</tool_call>")
}

fn convert_openai_messages(messages: Vec<ChatMessage>) -> Vec<(String, String)> {
    let mut pairs = Vec::with_capacity(messages.len());
    for msg in messages {
        let role = match msg.role.as_str() {
            "developer" => "system".to_string(),
            other => other.to_string(),
        };
        let mut content = msg.content.map(ChatContent::into_text).unwrap_or_default();
        if role == "assistant"
            && let Some(calls) = msg.tool_calls
        {
            for call in calls {
                let func = call.get("function").unwrap_or(&call);
                if let Some(name) = func.get("name").and_then(Value::as_str) {
                    let args = func
                        .get("arguments")
                        .or_else(|| func.get("parameters"))
                        .unwrap_or(&Value::Null);
                    if !content.is_empty() {
                        content.push('\n');
                    }
                    content.push_str(&render_tool_call_tag(name, args));
                }
            }
        }
        pairs.push((role, content));
    }
    pairs
}

/// StreamingDetokenizer provides O(1) sliding-window detokenization for SSE streaming.
///
/// It maintains a sliding window of recent tokens (typically 4..=6 tokens),
/// detecting and holding back incomplete multi-byte UTF-8 sequences (indicated by trailing U+FFFD),
/// suppressing window sliding while multi-byte characters are pending, and using UTF-8 char boundary
/// slicing to emit clean incremental string deltas.
#[derive(Debug, Clone)]
pub struct StreamingDetokenizer {
    tokens: Vec<u32>,
    window_emitted_bytes: usize,
    window_size: usize,
}

impl StreamingDetokenizer {
    /// Creates a new `StreamingDetokenizer` with the specified sliding window size.
    /// Recommended window size is 6 (clamped between 4 and 6).
    pub fn new(window_size: usize) -> Self {
        Self {
            tokens: Vec::with_capacity(12),
            window_emitted_bytes: 0,
            window_size: window_size.clamp(4, 6),
        }
    }

    /// Number of tokens currently held in the sliding window.
    pub fn window_tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Configured sliding window size W.
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// Ingests a new token ID, returning the incremental UTF-8 string delta.
    pub fn step(&mut self, tok_id: u32, tokenizer: &dyn TokenizerService) -> String {
        self.tokens.push(tok_id);

        let raw_text = tokenizer.decode(&self.tokens, true).unwrap_or_default();
        let ends_with_replacement = raw_text.ends_with('\u{FFFD}');
        let valid_text = if ends_with_replacement {
            raw_text.trim_end_matches('\u{FFFD}')
        } else {
            &raw_text
        };

        let piece = if valid_text.len() > self.window_emitted_bytes {
            let safe_idx = if valid_text.is_char_boundary(self.window_emitted_bytes) {
                self.window_emitted_bytes
            } else {
                valid_text
                    .char_indices()
                    .map(|(i, _)| i)
                    .find(|&i| i >= self.window_emitted_bytes)
                    .unwrap_or(valid_text.len())
            };
            let delta = valid_text[safe_idx..].to_string();
            self.window_emitted_bytes = valid_text.len();
            delta
        } else {
            String::new()
        };

        // Slide window only when no incomplete UTF-8 sequence is pending,
        // so that multi-byte code points are never split across window boundaries.
        if !ends_with_replacement && self.tokens.len() > self.window_size {
            let drop_count = self.tokens.len() - self.window_size;
            self.tokens.drain(0..drop_count);
            let new_text = tokenizer.decode(&self.tokens, true).unwrap_or_default();
            let new_valid = if new_text.ends_with('\u{FFFD}') {
                new_text.trim_end_matches('\u{FFFD}')
            } else {
                &new_text
            };
            self.window_emitted_bytes = new_valid.len();
        }

        piece
    }

    /// Flushes any remaining un-emitted text on stream completion.
    pub fn flush(&mut self, tokenizer: &dyn TokenizerService) -> String {
        if self.tokens.is_empty() {
            return String::new();
        }
        let full_text = tokenizer.decode(&self.tokens, true).unwrap_or_default();
        if full_text.len() > self.window_emitted_bytes {
            let safe_idx = if full_text.is_char_boundary(self.window_emitted_bytes) {
                self.window_emitted_bytes
            } else {
                full_text
                    .char_indices()
                    .map(|(i, _)| i)
                    .find(|&i| i >= self.window_emitted_bytes)
                    .unwrap_or(full_text.len())
            };
            let piece = full_text[safe_idx..].to_string();
            self.window_emitted_bytes = full_text.len();
            piece
        } else {
            String::new()
        }
    }
}

struct ChatStreamState {
    rx: mpsc::UnboundedReceiver<u32>,
    tokenizer: std::sync::Arc<dyn TokenizerService>,
    id: u64,
    metrics: std::sync::Arc<crate::server::metrics::ServerMetrics>,
    _guard: ActiveGuard,
    detok: StreamingDetokenizer,
    stop_filter: StopSequenceFilter,
    parser: AgentOutputParser,
    queue: VecDeque<Event>,
    prompt_len: usize,
    completion_tokens: usize,
    tool_call_index: usize,
    include_usage: bool,
    eof_sent: bool,
    done: bool,
}

fn push_parsed_events_openai(
    state: &mut ChatStreamState,
    parsed: Vec<ParsedEvent>,
    finish_reason: Option<&str>,
) {
    for ev in parsed {
        let delta = match ev {
            ParsedEvent::ThinkingDelta(text) => serde_json::json!({ "reasoning_content": text }),
            ParsedEvent::TextDelta(text) => serde_json::json!({ "content": text }),
            ParsedEvent::ToolCall {
                id,
                name,
                arguments_json,
            } => {
                let idx = state.tool_call_index;
                state.tool_call_index += 1;
                serde_json::json!({
                    "tool_calls": [{
                        "index": idx,
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arguments_json,
                        }
                    }]
                })
            }
        };
        let chunk = serde_json::json!({
            "id": format!("chatcmpl-{}", state.id),
            "object": "chat.completion.chunk",
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": serde_json::Value::Null,
            }]
        });
        state
            .queue
            .push_back(Event::default().data(chunk.to_string()));
    }
    if let Some(reason) = finish_reason {
        let chunk = serde_json::json!({
            "id": format!("chatcmpl-{}", state.id),
            "object": "chat.completion.chunk",
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": reason,
            }]
        });
        state
            .queue
            .push_back(Event::default().data(chunk.to_string()));
    }
}

pub(crate) fn sse_response<S>(sse_stream: S) -> Response
where
    S: futures_util::Stream<Item = Result<Event, std::convert::Infallible>> + Send + 'static,
{
    let mut resp = Sse::new(sse_stream).into_response();
    resp.headers_mut().insert(
        axum::http::header::X_CONTENT_TYPE_OPTIONS,
        axum::http::HeaderValue::from_static("nosniff"),
    );
    resp.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-cache, no-transform"),
    );
    resp
}

pub async fn chat_completions_handler(
    State(handle): State<ServerHandle>,
    Json(payload): Json<ChatCompletionRequest>,
) -> Response {
    if payload.messages.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "Missing required field: 'messages' array must not be empty",
            "invalid_request_error",
            Some("missing_required_field"),
            Some("messages"),
        );
    }

    let max_new = payload
        .max_tokens
        .or(payload.max_completion_tokens)
        .unwrap_or(16);
    if max_new > handle.max_completion_tokens {
        return api_error(
            StatusCode::BAD_REQUEST,
            format!(
                "Requested max_tokens ({max_new}) exceeds server maximum of {}",
                handle.max_completion_tokens
            ),
            "invalid_request_error",
            Some("parameter_above_maximum"),
            Some("max_tokens"),
        );
    }

    let json_constraint = match payload.response_format.as_ref() {
        Some(fmt) => match parse_json_response_format(fmt, false) {
            Ok(c) => c,
            Err(msg) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    msg,
                    "invalid_request_error",
                    Some("invalid_response_format"),
                    Some("response_format"),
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

    let params = SamplingParams {
        max_new,
        temperature: payload.temperature.unwrap_or(0.0),
        top_p: payload.top_p.unwrap_or(0.95),
        top_k: payload.top_k.unwrap_or(50),
        seed: payload.seed,
        repetition_penalty: payload.repetition_penalty.unwrap_or(1.0).clamp(0.5, 2.0),
    };
    let stop_sequences = payload.stop.map(StopSpec::into_vec).unwrap_or_default();
    let include_usage = payload
        .stream_options
        .as_ref()
        .and_then(|v| v.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let tools_json = payload.tools.as_deref().and_then(normalize_tools_json);
    let tools_enabled = tools_json.is_some();
    let reasoning_effort = payload.reasoning_effort.as_deref();

    let mut pairs = convert_openai_messages(payload.messages);
    if json_mode {
        const JSON_HINT: &str = "You must respond strictly with a valid JSON object without markdown fences or extra commentary.";
        if let Some((_, sys)) = pairs.iter_mut().find(|(r, _)| r == "system") {
            sys.push('\n');
            sys.push_str(JSON_HINT);
        } else {
            pairs.insert(0, ("system".to_string(), JSON_HINT.to_string()));
        }
    }

    let prompt_tokens =
        match encode_prompt_with_tools(&handle, &pairs, tools_json.as_ref(), reasoning_effort) {
            Ok(t) => t,
            Err(msg) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    msg,
                    "invalid_request_error",
                    Some("tokenization_failed"),
                    Some("messages"),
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
            Some("messages"),
        );
    }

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

    let tok_clone = handle.tokenizer.clone();
    let metrics_clone = handle.metrics.clone();
    let start_in_thinking = tok_clone.starts_in_thinking(reasoning_effort);
    let parser = AgentOutputParser::new(start_in_thinking, tools_enabled)
        .with_raw_json_fallback(!json_mode)
        .with_id_prefix("call", req_id);

    if payload.stream.unwrap_or(false) {
        let initial = ChatStreamState {
            rx: token_rx,
            tokenizer: tok_clone,
            id: req_id,
            metrics: metrics_clone,
            _guard: guard,
            detok: StreamingDetokenizer::new(6),
            stop_filter: StopSequenceFilter::new(stop_sequences),
            parser,
            queue: VecDeque::new(),
            prompt_len,
            completion_tokens: 0,
            tool_call_index: 0,
            include_usage,
            eof_sent: false,
            done: false,
        };
        let sse_stream = stream::unfold(initial, |mut state| async move {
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
                        let finish_reason = if stopped {
                            parsed.extend(state.parser.finish());
                            state.eof_sent = true;
                            if state.tool_call_index > 0
                                || parsed
                                    .iter()
                                    .any(|e| matches!(e, ParsedEvent::ToolCall { .. }))
                            {
                                Some("tool_calls")
                            } else {
                                Some("stop")
                            }
                        } else {
                            None
                        };
                        push_parsed_events_openai(&mut state, parsed, finish_reason);
                        if stopped {
                            if state.include_usage {
                                let usage_chunk = serde_json::json!({
                                    "id": format!("chatcmpl-{}", state.id),
                                    "object": "chat.completion.chunk",
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": state.prompt_len,
                                        "completion_tokens": state.completion_tokens,
                                        "total_tokens": state.prompt_len + state.completion_tokens,
                                    }
                                });
                                state
                                    .queue
                                    .push_back(Event::default().data(usage_chunk.to_string()));
                            }
                            state.queue.push_back(Event::default().data("[DONE]"));
                            state.done = true;
                        }
                    }
                    None => {
                        if !state.eof_sent {
                            state.eof_sent = true;
                            let tail = state.detok.flush(&*state.tokenizer);
                            let (safe_tail, stopped) = state.stop_filter.push(&tail);
                            let (final_tail, stopped2) = state.stop_filter.finish();
                            let mut parsed = state.parser.push(&safe_tail);
                            parsed.extend(state.parser.push(&final_tail));
                            parsed.extend(state.parser.finish());
                            let has_tools = state.tool_call_index > 0
                                || parsed
                                    .iter()
                                    .any(|e| matches!(e, ParsedEvent::ToolCall { .. }));
                            let finish_reason = if has_tools {
                                Some("tool_calls")
                            } else if stopped || stopped2 {
                                Some("stop")
                            } else {
                                None
                            };
                            push_parsed_events_openai(&mut state, parsed, finish_reason);
                            if state.include_usage {
                                let usage_chunk = serde_json::json!({
                                    "id": format!("chatcmpl-{}", state.id),
                                    "object": "chat.completion.chunk",
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": state.prompt_len,
                                        "completion_tokens": state.completion_tokens,
                                        "total_tokens": state.prompt_len + state.completion_tokens,
                                    }
                                });
                                state
                                    .queue
                                    .push_back(Event::default().data(usage_chunk.to_string()));
                            }
                        }
                        state.queue.push_back(Event::default().data("[DONE]"));
                        state.done = true;
                    }
                }
            }
        });
        sse_response(sse_stream)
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
        let mut events = parser.push(&decoded_text);
        events.extend(parser.finish());

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        for ev in events {
            match ev {
                ParsedEvent::ThinkingDelta(t) => reasoning.push_str(&t),
                ParsedEvent::TextDelta(t) => content.push_str(&t),
                ParsedEvent::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => tool_calls.push(ToolCallResponse {
                    id,
                    call_type: "function".to_string(),
                    function: ToolCallFunction {
                        name,
                        arguments: arguments_json,
                    },
                }),
            }
        }

        let finish_reason = if !tool_calls.is_empty() {
            "tool_calls"
        } else {
            "stop"
        };
        let msg_content = if !content.is_empty() || tool_calls.is_empty() {
            Some(content)
        } else {
            None
        };

        let response = ChatCompletionResponse {
            id: format!("chatcmpl-{req_id}"),
            object: "chat.completion".to_string(),
            created: current_timestamp_us() / 1_000_000,
            model: handle.model_name.clone(),
            choices: vec![Choice {
                index: 0,
                message: AssistantMessageResponse {
                    role: "assistant".to_string(),
                    content: msg_content,
                    reasoning_content: if reasoning.is_empty() {
                        None
                    } else {
                        Some(reasoning)
                    },
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(tool_calls)
                    },
                },
                finish_reason: finish_reason.to_string(),
            }],
            usage: UsageStats {
                prompt_tokens: prompt_len,
                completion_tokens: generated_ids.len(),
                total_tokens: prompt_len + generated_ids.len(),
            },
        };
        Json(response).into_response()
    }
}

pub async fn completions_handler(
    State(handle): State<ServerHandle>,
    Json(payload): Json<CompletionRequest>,
) -> Response {
    if payload.prompt.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "Missing required field: 'prompt' must not be empty",
            "invalid_request_error",
            Some("missing_required_field"),
            Some("prompt"),
        );
    }
    let chat_req = ChatCompletionRequest {
        model: payload.model,
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: Some(ChatContent::Text(payload.prompt)),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }],
        max_tokens: payload.max_tokens,
        max_completion_tokens: None,
        temperature: payload.temperature,
        top_p: payload.top_p,
        top_k: payload.top_k,
        seed: payload.seed,
        stop: payload.stop,
        repetition_penalty: payload.repetition_penalty,
        response_format: None,
        tools: None,
        tool_choice: None,
        reasoning_effort: None,
        stream_options: None,
        stream: payload.stream,
    };
    chat_completions_handler(State(handle), Json(chat_req)).await
}
