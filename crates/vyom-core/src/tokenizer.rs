//! Hugging Face BPE tokenizer wrapper for Vyom.
//!
//! Provides a thin wrapper around the `tokenizers` crate for loading
//! `tokenizer.json` files from model checkpoint directories, encoding
//! chat messages, and decoding token IDs back to text.

use std::path::Path;
use std::sync::{Arc, OnceLock};
use thiserror::Error;
use tokenizers::Tokenizer;

#[derive(Error, Debug)]
pub enum TokenizerError {
    #[error("Failed to load Hugging Face tokenizer.json: {0}")]
    LoadError(String),
    #[error("Token encoding failed: {0}")]
    EncodeError(String),
    #[error("Token decoding failed: {0}")]
    DecodeError(String),
}

pub struct VyomTokenizer {
    inner: Tokenizer,
    pub eos_token_id: u32,
    vocab_token_bytes_cache: OnceLock<Arc<Vec<Vec<u8>>>>,
}

impl VyomTokenizer {
    pub fn from_checkpoint_dir<P: AsRef<Path>>(dir: P) -> Result<Self, TokenizerError> {
        let tokenizer_path = dir.as_ref().join("tokenizer.json");
        Self::from_file(tokenizer_path)
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, TokenizerError> {
        let inner =
            Tokenizer::from_file(path).map_err(|e| TokenizerError::LoadError(e.to_string()))?;

        let eos_token_id = [
            "<｜end▁of▁sentence｜>",
            "<|im_end|>",
            "<|eot_id|>",
            "<|endoftext|>",
            "</s>",
        ]
        .into_iter()
        .find_map(|t| inner.token_to_id(t))
        .unwrap_or(151_645);

        Ok(Self {
            inner,
            eos_token_id,
            vocab_token_bytes_cache: OnceLock::new(),
        })
    }

    fn is_spark(&self) -> bool {
        self.inner.token_to_id("<｜start▁of▁sentence｜>").is_some()
            && self.inner.token_to_id("<|Bot|>").is_some()
    }

    fn is_qwen(&self) -> bool {
        self.inner.token_to_id("<|im_start|>").is_some()
    }

    /// Returns true if the chat template opens an unclosed `<think>` tag for the
    /// assistant generation prefix under the requested `reasoning_effort`.
    pub fn starts_in_thinking(&self, reasoning_effort: Option<&str>) -> bool {
        self.is_spark() && !is_reasoning_disabled(reasoning_effort)
    }

    pub fn format_chat_prompt(
        &self,
        messages: &[(String, String)],
        add_generation_prompt: bool,
    ) -> String {
        let is_llama3 = self.inner.token_to_id("<|start_header_id|>").is_some();
        let is_qwen = self.is_qwen();
        let is_gemma = self.inner.token_to_id("<start_of_turn>").is_some();
        let is_mistral = self.inner.token_to_id("[INST]").is_some();
        let is_spark = self.is_spark();

        let mut formatted = String::new();
        if is_spark {
            let initial_system = messages
                .first()
                .filter(|(role, _)| role == "system")
                .map(|(_, content)| content.as_str());
            formatted.push_str("<｜start▁of▁sentence｜><|System|>\nyou are a helpful assistant.");
            if let Some(sys) = initial_system
                && !sys.is_empty()
            {
                formatted.push_str("\n\n");
                formatted.push_str(sys);
            }
            formatted.push_str("<｜end▁of▁sentence｜>");

            for (idx, (role, content)) in messages.iter().enumerate() {
                if role == "system" {
                    if idx > 0 {
                        formatted.push_str(&format!(
                            "<｜start▁of▁sentence｜><|System|>\n{content}<｜end▁of▁sentence｜>"
                        ));
                    }
                } else if role == "user" {
                    formatted.push_str(&format!(
                        "<｜start▁of▁sentence｜><|User|>{content}<｜end▁of▁sentence｜>"
                    ));
                } else if role == "assistant" {
                    formatted.push_str(&format!(
                        "<｜start▁of▁sentence｜><|Bot|></think>{content}<｜end▁of▁sentence｜>"
                    ));
                }
            }
            if add_generation_prompt {
                formatted.push_str("<｜start▁of▁sentence｜><|Bot|><think>");
            }
        } else if is_llama3 {
            if self.inner.token_to_id("<|begin_of_text|>").is_some() {
                formatted.push_str("<|begin_of_text|>");
            }
            for (role, content) in messages {
                formatted.push_str(&format!(
                    "<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
                ));
            }
            if add_generation_prompt {
                formatted.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
        } else if is_qwen {
            for (role, content) in messages {
                formatted.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
            }
            if add_generation_prompt {
                formatted.push_str("<|im_start|>assistant\n");
            }
        } else if is_gemma {
            if self.inner.token_to_id("<bos>").is_some() {
                formatted.push_str("<bos>");
            }
            for (role, content) in messages {
                let role_display = if role == "assistant" {
                    "model"
                } else {
                    role.as_str()
                };
                formatted.push_str(&format!(
                    "<start_of_turn>{role_display}\n{content}<end_of_turn>\n"
                ));
            }
            if add_generation_prompt {
                formatted.push_str("<start_of_turn>model\n");
            }
        } else if is_mistral {
            if self.inner.token_to_id("<s>").is_some() {
                formatted.push_str("<s>");
            }
            for (role, content) in messages {
                if role == "user" {
                    formatted.push_str(&format!("[INST] {content} [/INST]"));
                } else if role == "assistant" {
                    formatted.push_str(&format!(" {content}</s>"));
                } else {
                    formatted.push_str(&format!("[INST] <<SYS>>\n{content}\n<</SYS>>\n\n"));
                }
            }
        } else {
            for (role, content) in messages {
                formatted.push_str(&format!("{role}: {content}\n"));
            }
            if add_generation_prompt {
                formatted.push_str("assistant: ");
            }
        }
        formatted
    }

    /// Formats a chat prompt with optional `<tools>` system injection, multi-turn
    /// `tool`/`tool_result` `<tool_response>` wrapping, and `reasoning_effort`
    /// prefix control (e.g., closing `<think></think>` when reasoning is disabled).
    pub fn format_chat_prompt_with_tools(
        &self,
        messages: &[(String, String)],
        tools_json: Option<&serde_json::Value>,
        reasoning_effort: Option<&str>,
        add_generation_prompt: bool,
    ) -> String {
        let mut normalized: Vec<(String, String)> = Vec::with_capacity(messages.len() + 1);
        for (role, content) in messages {
            match role.as_str() {
                "developer" => normalized.push(("system".to_string(), content.clone())),
                "tool" | "tool_result" => {
                    normalized.push(("user".to_string(), wrap_tool_response_content(content)));
                }
                _ => normalized.push((role.clone(), content.clone())),
            }
        }

        if let Some(tools_block) = tools_json.and_then(build_tools_system_block) {
            if let Some((_, sys)) = normalized.first_mut().filter(|(r, _)| r == "system") {
                if !sys.is_empty() {
                    sys.push_str("\n\n");
                }
                sys.push_str(&tools_block);
            } else {
                normalized.insert(0, ("system".to_string(), tools_block));
            }
        }

        let mut formatted = self.format_chat_prompt(&normalized, add_generation_prompt);
        if add_generation_prompt && is_reasoning_disabled(reasoning_effort) {
            if self.is_spark() {
                if formatted.ends_with("<think>") {
                    formatted.push_str("</think>");
                }
            } else if self.is_qwen() {
                formatted.push_str("<think>\n\n</think>\n\n");
            }
        }
        formatted
    }

    pub fn encode_chat_messages(
        &self,
        messages: &[(String, String)],
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        let formatted = self.format_chat_prompt(messages, add_generation_prompt);
        self.encode(&formatted, false)
    }

    pub fn encode_chat_messages_with_tools(
        &self,
        messages: &[(String, String)],
        tools_json: Option<&serde_json::Value>,
        reasoning_effort: Option<&str>,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        let formatted = self.format_chat_prompt_with_tools(
            messages,
            tools_json,
            reasoning_effort,
            add_generation_prompt,
        );
        self.encode(&formatted, false)
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, TokenizerError> {
        let encoding = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| TokenizerError::EncodeError(e.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(
        &self,
        token_ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, TokenizerError> {
        self.inner
            .decode(token_ids, skip_special_tokens)
            .map_err(|e| TokenizerError::DecodeError(e.to_string()))
    }

    /// Lazily decodes and caches each vocabulary token ID into its UTF-8 byte sequence.
    ///
    /// Special tokens (where `skip_special_tokens = true` yields an empty string),
    /// `eos_token_id`, decode errors, and isolated partial multi-byte UTF-8 fragments
    /// (containing `'\u{FFFD}'`) are stored as empty `Vec<u8>` so constrained decoding
    /// never emits them inside JSON values (`eos_token_id` is explicitly unmasked only
    /// when the constraint FSM reports `is_complete()`).
    ///
    /// Never allocates until called, preserving `< 50 ms` cold boot when unconstrained.
    pub fn vocab_token_bytes(&self) -> Arc<Vec<Vec<u8>>> {
        self.vocab_token_bytes_cache
            .get_or_init(|| {
                let vocab_size = self.inner.get_vocab_size(true);
                let mut table = Vec::with_capacity(vocab_size);
                for id in 0..vocab_size {
                    let tok_id = id as u32;
                    if tok_id == self.eos_token_id {
                        table.push(Vec::new());
                        continue;
                    }
                    let is_special = matches!(
                        self.inner.decode(&[tok_id], true),
                        Ok(s) if s.is_empty()
                    );
                    if is_special {
                        table.push(Vec::new());
                        continue;
                    }
                    let bytes = match self.inner.decode(&[tok_id], false) {
                        Ok(s) if !s.contains('\u{FFFD}') => s.into_bytes(),
                        _ => Vec::new(),
                    };
                    table.push(bytes);
                }
                Arc::new(table)
            })
            .clone()
    }
}

fn is_reasoning_disabled(reasoning_effort: Option<&str>) -> bool {
    matches!(
        reasoning_effort
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("none" | "off" | "disabled")
    )
}

fn wrap_tool_response_content(content: &str) -> String {
    let trimmed = content.trim();
    if trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>") {
        trimmed.to_string()
    } else {
        format!("<tool_response>\n{content}\n</tool_response>")
    }
}

fn build_tools_system_block(tools_json: &serde_json::Value) -> Option<String> {
    let tool_lines = match tools_json {
        serde_json::Value::Null => return None,
        serde_json::Value::Array(arr) => {
            if arr.is_empty() {
                return None;
            }
            arr.iter()
                .map(|t| serde_json::to_string(t).unwrap_or_default())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("\n")
        }
        other => serde_json::to_string(other).ok()?,
    };
    if tool_lines.is_empty() {
        return None;
    }
    Some(format!(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n{tool_lines}\n</tools>\n\n\
         For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
         <tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn create_test_tokenizer(special_tokens: &[&str]) -> VyomTokenizer {
        let vocab: serde_json::Value = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": special_tokens.iter().enumerate().map(|(id, t)| {
                serde_json::json!({
                    "id": id + 1,
                    "content": t,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })
            }).collect::<Vec<_>>(),
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Whitespace"
            },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {
                    "hello": 100,
                    "world": 101,
                    "<|im_end|>": 151645
                },
                "merges": []
            }
        });

        let mut file = NamedTempFile::new().unwrap();
        file.write_all(serde_json::to_string(&vocab).unwrap().as_bytes())
            .unwrap();
        VyomTokenizer::from_file(file.path()).unwrap()
    }

    #[test]
    fn test_chatml_prompt_formatting() {
        let tok = create_test_tokenizer(&["<|im_start|>", "<|im_end|>"]);
        let messages = vec![
            ("system".to_string(), "You are helpful.".to_string()),
            ("user".to_string(), "Hello".to_string()),
        ];
        let formatted = tok.format_chat_prompt(&messages, true);
        assert_eq!(
            formatted,
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        );
        assert!(!formatted.contains("elson"));
    }

    #[test]
    fn test_llama3_prompt_formatting() {
        let tok = create_test_tokenizer(&[
            "<|begin_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
        ]);
        let messages = vec![("user".to_string(), "Hello".to_string())];
        let formatted = tok.format_chat_prompt(&messages, true);
        assert_eq!(
            formatted,
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }

    #[test]
    fn test_fallback_prompt_formatting() {
        let tok = create_test_tokenizer(&[]);
        let messages = vec![("user".to_string(), "Hello".to_string())];
        let formatted = tok.format_chat_prompt(&messages, true);
        assert_eq!(formatted, "user: Hello\nassistant: ");
        assert!(!formatted.contains("elson"));
    }

    #[test]
    fn test_gemma_prompt_formatting() {
        let tok = create_test_tokenizer(&["<bos>", "<start_of_turn>", "<end_of_turn>"]);
        let messages = vec![
            ("user".to_string(), "Hello".to_string()),
            ("assistant".to_string(), "Hi!".to_string()),
        ];
        let formatted = tok.format_chat_prompt(&messages, true);
        assert_eq!(
            formatted,
            "<bos><start_of_turn>user\nHello<end_of_turn>\n<start_of_turn>model\nHi!<end_of_turn>\n<start_of_turn>model\n"
        );
        assert!(!formatted.contains("elson"));
    }

    #[test]
    fn test_mistral_prompt_formatting() {
        let tok = create_test_tokenizer(&["<s>", "[INST]"]);
        let messages = vec![("user".to_string(), "Hello".to_string())];
        let formatted = tok.format_chat_prompt(&messages, false);
        assert_eq!(formatted, "<s>[INST] Hello [/INST]");
        assert!(!formatted.contains("elson"));
    }

    #[test]
    fn test_spark_prompt_and_eos() {
        let tok = create_test_tokenizer(&[
            "<｜start▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<|System|>",
            "<|User|>",
            "<|Bot|>",
        ]);
        assert_eq!(
            Some(tok.eos_token_id),
            tok.inner.token_to_id("<｜end▁of▁sentence｜>")
        );
        let messages = vec![("user".to_string(), "Hello".to_string())];
        let formatted = tok.format_chat_prompt(&messages, true);
        assert_eq!(
            formatted,
            "<｜start▁of▁sentence｜><|System|>\nyou are a helpful assistant.<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|User|>Hello<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|><think>"
        );
        assert!(tok.starts_in_thinking(None));
        assert!(tok.starts_in_thinking(Some("medium")));
        assert!(!tok.starts_in_thinking(Some("none")));
    }

    #[test]
    fn test_tools_injection_and_reasoning_none() {
        let qwen = create_test_tokenizer(&["<|im_start|>", "<|im_end|>"]);
        let spark = create_test_tokenizer(&[
            "<｜start▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<|System|>",
            "<|User|>",
            "<|Bot|>",
        ]);
        let llama = create_test_tokenizer(&[
            "<|begin_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
        ]);

        let tools = serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather",
                    "parameters": {
                        "type": "object",
                        "properties": { "city": { "type": "string" } },
                        "required": ["city"]
                    }
                }
            }
        ]);

        let msgs = vec![
            ("developer".to_string(), "Be concise.".to_string()),
            ("user".to_string(), "Weather in SF?".to_string()),
            (
                "assistant".to_string(),
                "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}\n</tool_call>"
                    .to_string(),
            ),
            ("tool".to_string(), "{\"temp\":65}".to_string()),
            (
                "tool_result".to_string(),
                "<tool_response>\n{\"ok\":true}\n</tool_response>".to_string(),
            ),
        ];

        let qwen_prompt =
            qwen.format_chat_prompt_with_tools(&msgs, Some(&tools), Some("none"), true);
        assert!(qwen_prompt.contains("<|im_start|>system\nBe concise.\n\n# Tools"));
        assert!(qwen_prompt.contains("<tools>\n{\"function\":"));
        assert!(qwen_prompt.contains("<tool_call>\n{\"name\":"));
        assert!(qwen_prompt.contains(
            "<|im_start|>user\n<tool_response>\n{\"temp\":65}\n</tool_response><|im_end|>"
        ));
        assert_eq!(qwen_prompt.matches("<tool_response>").count(), 2);
        assert!(qwen_prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        // Default None reasoning_effort keeps Qwen prompt unchanged from format_chat_prompt
        let plain_msgs = vec![("user".to_string(), "Hi".to_string())];
        assert_eq!(
            qwen.format_chat_prompt_with_tools(&plain_msgs, None, None, true),
            qwen.format_chat_prompt(&plain_msgs, true)
        );
        assert!(!qwen.starts_in_thinking(None));

        let spark_prompt =
            spark.format_chat_prompt_with_tools(&plain_msgs, Some(&tools), Some("none"), true);
        assert!(spark_prompt.contains("<|System|>\nyou are a helpful assistant.\n\n# Tools"));
        assert!(spark_prompt.ends_with("<｜start▁of▁sentence｜><|Bot|><think></think>"));

        let llama_prompt = llama.format_chat_prompt_with_tools(&msgs, Some(&tools), None, true);
        assert!(
            llama_prompt
                .contains("<|start_header_id|>system<|end_header_id|>\n\nBe concise.\n\n# Tools")
        );
        assert!(llama_prompt.contains("<|start_header_id|>user<|end_header_id|>\n\n<tool_response>\n{\"temp\":65}\n</tool_response><|eot_id|>"));
    }
}
