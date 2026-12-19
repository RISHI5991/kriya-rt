//! Zero-regex streaming parser for reasoning (`<think>...</think>`) and tool calls
//! (`<tool_call>...</tool_call>` plus optional raw JSON function calls).
//!
//! Also provides shared helpers for stop-sequence filtering and normalizing tool
//! definitions across OpenAI Chat, OpenAI Responses, and Anthropic Messages schemas.

use serde_json::Value;

const OPEN_THINK: &str = "<think>";
const CLOSE_THINK: &str = "</think>";
const OPEN_TOOL_CALL: &str = "<tool_call>";
const CLOSE_TOOL_CALL: &str = "</tool_call>";
const MAX_RAW_JSON_CANDIDATE_BYTES: usize = 64 * 1024;

/// Typed streaming event produced by [`AgentOutputParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedEvent {
    ThinkingDelta(String),
    TextDelta(String),
    ToolCall {
        id: String,
        name: String,
        arguments_json: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Normal,
    InThinking,
    InToolCall,
    InRawJsonCandidate,
}

/// Stateful, zero-regex streaming parser for agent completions.
///
/// Guarantees:
/// - Partial XML tag prefixes (e.g. `<t`, `<tool_`, `</thi`) are held back across chunk
///   boundaries so raw control tags never leak to clients.
/// - While inside `<think>...</think>` (`InThinking`), **only** `</think>` exits thinking
///   mode; `<tool_call>` tags and JSON objects inside thinking traces are emitted strictly
///   as [`ParsedEvent::ThinkingDelta`].
/// - Malformed `<tool_call>` payloads fail closed by emitting raw text rather than
///   fabricating invalid tool invocations.
#[derive(Debug, Clone)]
pub struct AgentOutputParser {
    state: ParserState,
    buf: String,
    tools_enabled: bool,
    raw_json_fallback: bool,
    emitted_visible_text: bool,
    saw_tool_call_tag: bool,
    trim_leading_newlines: bool,
    id_prefix: String,
    req_id: u64,
    next_call_idx: usize,
}

impl AgentOutputParser {
    pub fn new(start_in_thinking: bool, tools_enabled: bool) -> Self {
        Self {
            state: if start_in_thinking {
                ParserState::InThinking
            } else {
                ParserState::Normal
            },
            buf: String::new(),
            tools_enabled,
            raw_json_fallback: tools_enabled,
            emitted_visible_text: false,
            saw_tool_call_tag: false,
            trim_leading_newlines: false,
            id_prefix: "call".to_string(),
            req_id: 0,
            next_call_idx: 0,
        }
    }

    pub fn with_raw_json_fallback(mut self, enabled: bool) -> Self {
        self.raw_json_fallback = self.tools_enabled && enabled;
        self
    }

    pub fn with_id_prefix(mut self, prefix: &str, req_id: u64) -> Self {
        self.id_prefix = prefix.to_string();
        self.req_id = req_id;
        self
    }

    /// Consumes a detokenized text delta and returns all ready [`ParsedEvent`]s.
    pub fn push(&mut self, delta: &str) -> Vec<ParsedEvent> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(delta);
        let mut events = Vec::new();
        self.drain(&mut events, false);
        events
    }

    /// Flushes any buffered partial text or open blocks on EOS / stop sequence.
    pub fn finish(&mut self) -> Vec<ParsedEvent> {
        let mut events = Vec::new();
        self.drain(&mut events, true);
        events
    }

    fn make_call_id(&mut self, explicit: Option<String>) -> String {
        let idx = self.next_call_idx;
        self.next_call_idx += 1;
        if let Some(id) = explicit.filter(|s| !s.trim().is_empty()) {
            return id;
        }
        if self.req_id == 0 {
            format!("{}_{idx}", self.id_prefix)
        } else {
            format!("{}_{}_{idx}", self.id_prefix, self.req_id)
        }
    }

    fn emit_text(&mut self, text: String, events: &mut Vec<ParsedEvent>) {
        if text.is_empty() {
            return;
        }
        if !text.trim().is_empty() {
            self.emitted_visible_text = true;
        }
        events.push(ParsedEvent::TextDelta(text));
    }

    fn drain(&mut self, events: &mut Vec<ParsedEvent>, eof: bool) {
        loop {
            match self.state {
                ParserState::InThinking => {
                    // Guard: ONLY </think> exits thinking mode; ignore <tool_call> and {...}.
                    if let Some(pos) = self.buf.find(CLOSE_THINK) {
                        if pos > 0 {
                            let think_part = self.buf[..pos].to_string();
                            events.push(ParsedEvent::ThinkingDelta(think_part));
                        }
                        self.buf.drain(..pos + CLOSE_THINK.len());
                        self.state = ParserState::Normal;
                        self.trim_leading_newlines = true;
                        continue;
                    }
                    if eof {
                        if !self.buf.is_empty() {
                            let tail = std::mem::take(&mut self.buf);
                            events.push(ParsedEvent::ThinkingDelta(tail));
                        }
                        break;
                    }
                    let hold = longest_partial_tag_suffix(&self.buf, &[CLOSE_THINK]);
                    let safe = self.buf.len() - hold;
                    if safe > 0 {
                        let emit = self.buf[..safe].to_string();
                        self.buf.drain(..safe);
                        events.push(ParsedEvent::ThinkingDelta(emit));
                    }
                    break;
                }

                ParserState::InToolCall => {
                    if let Some(pos) = self.buf.find(CLOSE_TOOL_CALL) {
                        let raw_body = self.buf[..pos].to_string();
                        self.buf.drain(..pos + CLOSE_TOOL_CALL.len());
                        self.state = ParserState::Normal;
                        if let Some((explicit_id, name, arguments_json)) =
                            parse_tool_call_json(&raw_body)
                        {
                            let id = self.make_call_id(explicit_id);
                            events.push(ParsedEvent::ToolCall {
                                id,
                                name,
                                arguments_json,
                            });
                        } else {
                            let raw = format!("{OPEN_TOOL_CALL}{raw_body}{CLOSE_TOOL_CALL}");
                            self.emit_text(raw, events);
                        }
                        continue;
                    }
                    if eof {
                        if !self.buf.is_empty() {
                            let raw_body = std::mem::take(&mut self.buf);
                            if let Some((explicit_id, name, arguments_json)) =
                                parse_tool_call_json(&raw_body)
                            {
                                let id = self.make_call_id(explicit_id);
                                events.push(ParsedEvent::ToolCall {
                                    id,
                                    name,
                                    arguments_json,
                                });
                            } else {
                                let raw = format!("{OPEN_TOOL_CALL}{raw_body}");
                                self.emit_text(raw, events);
                            }
                        }
                        self.state = ParserState::Normal;
                    }
                    break;
                }

                ParserState::InRawJsonCandidate => {
                    let trimmed = self.buf.trim_start();
                    if self.buf.len() > MAX_RAW_JSON_CANDIDATE_BYTES {
                        let flushed = std::mem::take(&mut self.buf);
                        self.state = ParserState::Normal;
                        self.emit_text(flushed, events);
                        continue;
                    }
                    if trimmed.is_empty() {
                        if eof {
                            let flushed = std::mem::take(&mut self.buf);
                            self.state = ParserState::Normal;
                            self.emit_text(flushed, events);
                        }
                        break;
                    }
                    if !looks_like_json_tool_call_prefix(trimmed) {
                        self.raw_json_fallback = false;
                        self.state = ParserState::Normal;
                        continue;
                    }
                    if let Some((end_idx, candidate)) = extract_complete_raw_json_object(trimmed) {
                        let leading_ws = self.buf.len() - trimmed.len();
                        let consumed = leading_ws + end_idx;
                        if let Some((explicit_id, name, arguments_json)) =
                            parse_tool_call_json(candidate)
                        {
                            self.buf.drain(..consumed);
                            self.state = ParserState::Normal;
                            let id = self.make_call_id(explicit_id);
                            events.push(ParsedEvent::ToolCall {
                                id,
                                name,
                                arguments_json,
                            });
                            continue;
                        }
                        // Complete JSON/fence, not a tool call -> emit as normal text.
                        let text = self.buf[..consumed].to_string();
                        self.buf.drain(..consumed);
                        self.state = ParserState::Normal;
                        self.emit_text(text, events);
                        continue;
                    }
                    if eof {
                        let raw = std::mem::take(&mut self.buf);
                        self.state = ParserState::Normal;
                        if let Some((explicit_id, name, arguments_json)) =
                            parse_tool_call_json(&raw)
                        {
                            let id = self.make_call_id(explicit_id);
                            events.push(ParsedEvent::ToolCall {
                                id,
                                name,
                                arguments_json,
                            });
                        } else {
                            self.emit_text(raw, events);
                        }
                    }
                    break;
                }

                ParserState::Normal => {
                    if self.trim_leading_newlines {
                        let trimmed_len =
                            self.buf.len() - self.buf.trim_start_matches(['\r', '\n']).len();
                        if trimmed_len > 0 {
                            self.buf.drain(..trimmed_len);
                        }
                        if !self.buf.is_empty() {
                            self.trim_leading_newlines = false;
                        } else {
                            break;
                        }
                    }

                    let think_pos = self.buf.find(OPEN_THINK);
                    let tool_pos = if self.tools_enabled {
                        self.buf.find(OPEN_TOOL_CALL)
                    } else {
                        None
                    };

                    let next_tag = match (think_pos, tool_pos) {
                        (Some(t), Some(c)) => {
                            if t <= c {
                                Some((t, OPEN_THINK, ParserState::InThinking))
                            } else {
                                Some((c, OPEN_TOOL_CALL, ParserState::InToolCall))
                            }
                        }
                        (Some(t), None) => Some((t, OPEN_THINK, ParserState::InThinking)),
                        (None, Some(c)) => Some((c, OPEN_TOOL_CALL, ParserState::InToolCall)),
                        (None, None) => None,
                    };

                    if let Some((pos, tag, next_state)) = next_tag {
                        if pos > 0 {
                            let prefix = self.buf[..pos].to_string();
                            self.buf.drain(..pos + tag.len());
                            self.emit_text(prefix, events);
                        } else {
                            self.buf.drain(..tag.len());
                        }
                        if next_state == ParserState::InToolCall {
                            self.saw_tool_call_tag = true;
                        }
                        self.state = next_state;
                        continue;
                    }

                    // Optional raw/Llama JSON tool-call detection when no text or <tool_call>
                    // tag has been emitted yet.
                    if self.raw_json_fallback
                        && !self.saw_tool_call_tag
                        && !self.emitted_visible_text
                    {
                        let trimmed = self.buf.trim_start();
                        if !trimmed.is_empty()
                            && (trimmed.starts_with('{') || trimmed.starts_with('`'))
                            && looks_like_json_tool_call_prefix(trimmed)
                        {
                            self.state = ParserState::InRawJsonCandidate;
                            continue;
                        }
                    }

                    if eof {
                        if !self.buf.is_empty() {
                            let tail = std::mem::take(&mut self.buf);
                            self.emit_text(tail, events);
                        }
                        break;
                    }

                    let needles: &[&str] = if self.tools_enabled {
                        &[OPEN_THINK, OPEN_TOOL_CALL]
                    } else {
                        &[OPEN_THINK]
                    };
                    let hold = longest_partial_tag_suffix(&self.buf, needles);
                    let safe = self.buf.len() - hold;
                    if safe > 0 {
                        let emit = self.buf[..safe].to_string();
                        self.buf.drain(..safe);
                        self.emit_text(emit, events);
                    }
                    break;
                }
            }
        }
    }
}

/// Returns the byte length of the longest suffix of `haystack` that is a strict
/// prefix of any tag in `needles`. All needles must be pure ASCII.
fn longest_partial_tag_suffix(haystack: &str, needles: &[&str]) -> usize {
    let bytes = haystack.as_bytes();
    let mut best = 0usize;
    for needle in needles {
        let nb = needle.as_bytes();
        let max_len = bytes.len().min(nb.len().saturating_sub(1));
        for len in (1..=max_len).rev() {
            if len <= best {
                break;
            }
            if bytes[bytes.len() - len..] == nb[..len] {
                best = len;
                break;
            }
        }
    }
    best
}

fn looks_like_json_tool_call_prefix(trimmed: &str) -> bool {
    if trimmed.starts_with('{') {
        let compact: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
        let allowed = [
            "{\"name\":",
            "{\"function\":",
            "{\"type\":\"function\"",
            "{\"id\":",
        ];
        allowed
            .iter()
            .any(|p| p.starts_with(&compact) || compact.starts_with(p))
    } else if trimmed.starts_with('`') {
        let fence_json = "```json";
        let fence_plain = "```{";
        let compact: String = trimmed.chars().take(12).collect();
        fence_json.starts_with(&compact)
            || compact.starts_with(fence_json)
            || fence_plain.starts_with(&compact)
            || (compact.starts_with("```")
                && trimmed.len() >= 3
                && trimmed[3..].trim_start().starts_with('{'))
    } else {
        false
    }
}

/// Extracts a complete standalone JSON object (optionally wrapped in ``` / ```json fences).
/// Returns `(bytes_consumed_from_trimmed, json_slice_inside)`.
fn extract_complete_raw_json_object(trimmed: &str) -> Option<(usize, &str)> {
    if let Some(after_fence) = trimmed.strip_prefix("```") {
        let body_start = if let Some(rest) = after_fence.strip_prefix("json") {
            3 + 4 + (rest.len() - rest.trim_start().len())
        } else {
            3 + (after_fence.len() - after_fence.trim_start().len())
        };
        let rest = trimmed.get(body_start..)?;
        if !rest.starts_with('{') {
            return None;
        }
        let close = rest.find("```")?;
        let consumed = body_start + close + 3;
        return Some((consumed, rest[..close].trim()));
    }

    if !trimmed.starts_with('{') {
        return None;
    }
    let bytes = trimmed.as_bytes();
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some((i + 1, &trimmed[..=i]));
                }
            }
            _ => {}
        }
    }
    None
}

/// Parses a tool-call JSON body into `(optional_id, function_name, arguments_json_string)`.
///
/// Supports:
/// - Qwen/Hermes: `{"name": "...", "arguments": {...}}` or stringified `"arguments"`
/// - Llama 3: `{"name": "...", "parameters": {...}}`
/// - OpenAI nested: `{"id": "...", "type": "function", "function": {"name": "...", "arguments": {...}}}`
pub fn parse_tool_call_json(raw: &str) -> Option<(Option<String>, String, String)> {
    let mut trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let rest = rest.strip_prefix("json").unwrap_or(rest).trim();
        trimmed = rest.strip_suffix("```").unwrap_or(rest).trim();
    }
    let val: Value = serde_json::from_str(trimmed).ok()?;
    let obj = val.as_object()?;

    let explicit_id = obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string());

    let (target, require_args_key) =
        if let Some(func) = obj.get("function").and_then(Value::as_object) {
            (func, false)
        } else {
            (obj, true)
        };

    let name = target
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())?
        .to_string();

    let args_val = target.get("arguments").or_else(|| target.get("parameters"));
    if require_args_key && args_val.is_none() {
        return None;
    }

    let arguments_json = match args_val {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) => {
            let st = s.trim();
            if st.is_empty() {
                "{}".to_string()
            } else if let Ok(parsed) = serde_json::from_str::<Value>(st) {
                serde_json::to_string(&parsed).unwrap_or_else(|_| "{}".to_string())
            } else {
                serde_json::to_string(s).unwrap_or_else(|_| "{}".to_string())
            }
        }
        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
    };

    Some((explicit_id, name, arguments_json))
}

/// Normalizes OpenAI Chat, OpenAI Responses (flat), and Anthropic tool definitions
/// into a uniform Qwen/Hermes `<tools>` JSON array.
pub fn normalize_tools_json(tools: &[Value]) -> Option<Value> {
    let mut normalized = Vec::with_capacity(tools.len());
    for tool in tools {
        let Some(obj) = tool.as_object() else {
            continue;
        };
        if let Some(func) = obj.get("function").and_then(Value::as_object) {
            let Some(name) = func.get("name").and_then(Value::as_str) else {
                continue;
            };
            let description = func
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            let parameters = func
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({ "type": "object", "properties": {} }));
            normalized.push(serde_json::json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                }
            }));
        } else if let Some(name) = obj.get("name").and_then(Value::as_str) {
            let description = obj.get("description").and_then(Value::as_str).unwrap_or("");
            let parameters = obj
                .get("parameters")
                .or_else(|| obj.get("input_schema"))
                .cloned()
                .unwrap_or_else(|| serde_json::json!({ "type": "object", "properties": {} }));
            normalized.push(serde_json::json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                }
            }));
        }
    }
    if normalized.is_empty() {
        None
    } else {
        Some(Value::Array(normalized))
    }
}

/// Streaming stop-sequence filter shared across all completion APIs.
#[derive(Debug, Clone)]
pub struct StopSequenceFilter {
    stops: Vec<String>,
    max_stop_len: usize,
    pending: String,
    hit: Option<String>,
}

impl StopSequenceFilter {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_stop_len,
            pending: String::new(),
            hit: None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    pub fn hit_sequence(&self) -> Option<&str> {
        self.hit.as_deref()
    }

    /// Feeds a detokenized delta, returning `(safe_text_to_emit, stop_was_hit)`.
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        if self.hit.is_some() {
            return (String::new(), true);
        }
        if self.max_stop_len == 0 {
            return (piece.to_string(), false);
        }
        self.pending.push_str(piece);
        if let Some((cut_idx, stop)) = self
            .stops
            .iter()
            .filter_map(|s| self.pending.find(s).map(|idx| (idx, s)))
            .min_by_key(|(idx, _)| *idx)
        {
            let emit = self.pending[..cut_idx].to_string();
            self.hit = Some(stop.clone());
            self.pending.clear();
            return (emit, true);
        }
        let safe_keep = self.max_stop_len.saturating_sub(1);
        if self.pending.len() > safe_keep {
            let mut split = self.pending.len() - safe_keep;
            while split > 0 && !self.pending.is_char_boundary(split) {
                split -= 1;
            }
            let out = self.pending[..split].to_string();
            self.pending.drain(..split);
            (out, false)
        } else {
            (String::new(), false)
        }
    }

    /// Flushes remaining buffered text on stream completion.
    pub fn finish(&mut self) -> (String, bool) {
        if self.hit.is_some() || self.pending.is_empty() {
            return (String::new(), self.hit.is_some());
        }
        if let Some((cut_idx, stop)) = self
            .stops
            .iter()
            .filter_map(|s| self.pending.find(s).map(|idx| (idx, s)))
            .min_by_key(|(idx, _)| *idx)
        {
            let emit = self.pending[..cut_idx].to_string();
            self.hit = Some(stop.clone());
            self.pending.clear();
            return (emit, true);
        }
        (std::mem::take(&mut self.pending), false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_text(events: &[ParsedEvent]) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::TextDelta(t) => Some(t.as_str()),
                _ => None,
            })
            .collect()
    }

    fn collect_thinking(events: &[ParsedEvent]) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::ThinkingDelta(t) => Some(t.as_str()),
                _ => None,
            })
            .collect()
    }

    fn collect_tools(events: &[ParsedEvent]) -> Vec<(String, String, String)> {
        events
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => Some((id.clone(), name.clone(), arguments_json.clone())),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn test_split_chunk_think_and_text() {
        let mut p = AgentOutputParser::new(false, true);
        let mut events = Vec::new();
        for ch in "<think>Step 1: check.</think>\nFinal answer!".chars() {
            let mut s = [0u8; 4];
            events.extend(p.push(ch.encode_utf8(&mut s)));
        }
        events.extend(p.finish());

        assert_eq!(collect_thinking(&events), "Step 1: check.");
        assert_eq!(collect_text(&events), "Final answer!");
        assert!(collect_tools(&events).is_empty());
    }

    #[test]
    fn test_start_in_thinking_ignores_tool_call_and_json_inside_think() {
        let mut p = AgentOutputParser::new(true, true).with_id_prefix("call", 42);
        let mut events = Vec::new();
        let input = "I might use <tool_call>{\"name\":\"bad\",\"arguments\":{}}</tool_call> or {\"name\":\"nope\",\"arguments\":{}}.</think>\nOk calling now.<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>";
        for chunk in input.as_bytes().chunks(5) {
            events.extend(p.push(std::str::from_utf8(chunk).unwrap()));
        }
        events.extend(p.finish());

        assert_eq!(
            collect_thinking(&events),
            "I might use <tool_call>{\"name\":\"bad\",\"arguments\":{}}</tool_call> or {\"name\":\"nope\",\"arguments\":{}}."
        );
        assert_eq!(collect_text(&events), "Ok calling now.");
        let tools = collect_tools(&events);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].0, "call_42_0");
        assert_eq!(tools[0].1, "read_file");
        assert_eq!(tools[0].2, r#"{"path":"a.rs"}"#);
    }

    #[test]
    fn test_split_chunk_multiple_sequential_tool_calls() {
        let mut p = AgentOutputParser::new(false, true).with_id_prefix("toolu", 7);
        let input = r#"<tool_call>{"name":"ls","arguments":{"dir":"."}}</tool_call><tool_call>{"name":"cat","arguments":"{\"file\":\"main.rs\"}"}</tool_call>"#;
        let mut events = Vec::new();
        for chunk in input.as_bytes().chunks(3) {
            events.extend(p.push(std::str::from_utf8(chunk).unwrap()));
        }
        events.extend(p.finish());

        assert_eq!(collect_text(&events), "");
        let tools = collect_tools(&events);
        assert_eq!(tools.len(), 2);
        assert_eq!(
            tools[0],
            ("toolu_7_0".into(), "ls".into(), r#"{"dir":"."}"#.into())
        );
        assert_eq!(
            tools[1],
            (
                "toolu_7_1".into(),
                "cat".into(),
                r#"{"file":"main.rs"}"#.into()
            )
        );
    }

    #[test]
    fn test_non_tag_lt_passthrough_and_partial_flush() {
        let mut p = AgentOutputParser::new(false, true);
        let mut events = Vec::new();
        events.extend(p.push("if a < b && x<5 { <div>ok</div> } <to"));
        let before_finish = collect_text(&events);
        assert_eq!(before_finish, "if a < b && x<5 { <div>ok</div> } ");
        events.extend(p.finish());
        assert_eq!(
            collect_text(&events),
            "if a < b && x<5 { <div>ok</div> } <to"
        );
    }

    #[test]
    fn test_raw_json_and_llama_parameters_variant() {
        let mut p = AgentOutputParser::new(false, true).with_id_prefix("call", 99);
        let mut events = Vec::new();
        events.extend(p.push(r#"{"name":"search","parameters":{"q":"rust"}}"#));
        events.extend(p.finish());
        let tools = collect_tools(&events);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].1, "search");
        assert_eq!(tools[0].2, r#"{"q":"rust"}"#);

        // Disabled raw JSON fallback leaves JSON as visible text
        let mut p_json = AgentOutputParser::new(false, true).with_raw_json_fallback(false);
        let mut events2 = Vec::new();
        events2.extend(p_json.push(r#"{"name":"search","parameters":{"q":"rust"}}"#));
        events2.extend(p_json.finish());
        assert!(collect_tools(&events2).is_empty());
        assert_eq!(
            collect_text(&events2),
            r#"{"name":"search","parameters":{"q":"rust"}}"#
        );
    }

    #[test]
    fn test_malformed_tool_call_fails_closed_to_text() {
        let mut p = AgentOutputParser::new(false, true);
        let mut events = Vec::new();
        events.extend(p.push("<tool_call>not valid json</tool_call>"));
        events.extend(p.finish());
        assert!(collect_tools(&events).is_empty());
        assert_eq!(
            collect_text(&events),
            "<tool_call>not valid json</tool_call>"
        );
    }

    #[test]
    fn test_stop_sequence_filter() {
        let mut f = StopSequenceFilter::new(vec!["STOP!".to_string()]);
        let (a, h1) = f.push("hello ST");
        assert!(!h1);
        let (b, h2) = f.push("OP! trailing");
        assert!(h2);
        assert_eq!(format!("{a}{b}"), "hello ");
        assert_eq!(f.hit_sequence(), Some("STOP!"));
    }
}
