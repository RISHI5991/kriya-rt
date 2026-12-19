//! End-to-end Metal GPU integration test for Step 6B JSON Schema Constrained Decoding.
//!
//! Runs real Metal GPU generation (`EngineRuntime::new_synthetic` + `orca_batch_worker_loop`
//! + deterministic JSON-capable BPE `VyomTokenizer`) through both:
//! - `POST /v1/chat/completions` (`response_format: {"type": "json_schema", ...}`)
//! - `POST /v1/responses` (`text.format: {"type": "json_schema", ...}` flat & nested)
//!
//! Also verifies fail-closed HTTP `400 invalid_request_error` responses on malformed schemas
//! and unknown `format.type` values.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc;
use tower::ServiceExt;
use vyom_core::descriptor::{
    ActivationVariant, AttentionMaskVariant, ChannelMixerDescriptor, LayerDescriptor,
    ModelArchDescriptor, NormVariant, PhaseRoutingPolicy, PositionalEncoding,
    SequenceMixerDescriptor,
};
use vyom_core::tensor::DType;
use vyom_core::tokenizer::VyomTokenizer;
use vyom_server::runtime::{EngineRuntime, orca_batch_worker_loop};
use vyom_server::server::admission::ServerHandle;
use vyom_server::server::create_app;

fn workspace_kernels_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("kernels")
        .join("metal")
}

/// Builds a compact, deterministic JSON-capable BPE tokenizer with `"decoder": {"type": "Fuse"}`
/// so single-token decoding preserves exact raw UTF-8 bytes without inserted spaces.
fn build_json_bpe_tokenizer() -> (Arc<VyomTokenizer>, u32) {
    let tokens: Vec<&str> = vec![
        "<unk>",        // 0
        "<|im_start|>", // 1 (special)
        "<|im_end|>",   // 2 (special, EOS)
        "{",            // 3
        "}",            // 4
        "[",            // 5
        "]",            // 6
        ":",            // 7
        ",",            // 8
        " ",            // 9
        "\"status\"",   // 10
        "\"count\"",    // 11
        "\"tags\"",     // 12
        "\"meta\"",     // 13
        "\"valid\"",    // 14
        "\"ok\"",       // 15
        "\"err\"",      // 16
        "\"a\"",        // 17
        "\"b\"",        // 18
        "true",         // 19
        "false",        // 20
        "null",         // 21
        "0",            // 22
        "1",            // 23
        "2",            // 24
        "3",            // 25
        "4",            // 26
        "5",            // 27
        "6",            // 28
        "7",            // 29
        "8",            // 30
        "9",            // 31
        "hello",        // 32 (non-JSON distractor)
        "world",        // 33 (non-JSON distractor)
        "assistant",    // 34
        "user",         // 35
        "system",       // 36
        "\n",           // 37
        "oops",         // 38 (non-JSON distractor)
        "markdown",     // 39 (non-JSON distractor)
    ];

    let mut vocab = serde_json::Map::new();
    for (idx, tok) in tokens.iter().enumerate() {
        vocab.insert((*tok).to_string(), json!(idx));
    }
    let added_tokens = json!([
        {
            "id": 1,
            "content": "<|im_start|>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        },
        {
            "id": 2,
            "content": "<|im_end|>",
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }
    ]);

    let tokenizer_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": { "type": "Fuse" },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": "<unk>",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab,
            "merges": []
        }
    });

    let tmp_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        tmp_file.path(),
        serde_json::to_string(&tokenizer_json).unwrap(),
    )
    .unwrap();
    let tok = Arc::new(VyomTokenizer::from_file(tmp_file.path()).unwrap());
    assert_eq!(tok.eos_token_id, 2);
    (tok, tokens.len() as u32)
}

fn make_synthetic_descriptor(vocab_size: u32) -> ModelArchDescriptor {
    let rms = NormVariant::RmsNorm {
        eps: 1e-6,
        zero_centered_unit_offset: false,
    };
    let layers = (0..2)
        .map(|layer_idx| LayerDescriptor {
            layer_idx,
            attn_norm: rms,
            seq_mixer: SequenceMixerDescriptor::GroupedQueryAttention {
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 128,
                pos_encoding: PositionalEncoding::RoPE {
                    theta: 1_000_000.0,
                    rotary_dim: 128,
                    interleaved: false,
                    scaling_factor: 1.0,
                },
                mask_variant: AttentionMaskVariant::Causal,
                qk_norm: None,
                qkv_bias: true,
                attn_logit_softcap: None,
                split_k_decode_threshold: 128,
            },
            post_attn_norm: None,
            ffn_norm: rms,
            channel_mixer: ChannelMixerDescriptor::DenseMlp {
                intermediate_size: 1024,
                activation: ActivationVariant::SwiGLU,
                use_bias: false,
            },
            post_ffn_norm: None,
        })
        .collect();

    ModelArchDescriptor {
        family: "qwen2".into(),
        model_name: "synthetic-json-schema".into(),
        vocab_size,
        hidden_size: 512,
        max_position_embeddings: 1024,
        weight_dtype: DType::Q4Group64,
        tie_word_embeddings: false,
        final_norm: rms,
        final_logit_softcap: None,
        attn_output_gate: None,
        phase_policy: PhaseRoutingPolicy::default(),
        layers,
    }
}

fn test_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "status": { "type": "string", "enum": ["ok", "err"] },
            "count": { "type": "integer" },
            "tags": { "type": "array", "items": { "type": "string" } },
            "meta": {
                "type": "object",
                "properties": {
                    "valid": { "type": "boolean" }
                },
                "required": ["valid"],
                "additionalProperties": false
            }
        },
        "required": ["status", "count", "tags", "meta"],
        "additionalProperties": false
    })
}

fn assert_matches_test_schema(val: &Value, label: &str) {
    let obj = val
        .as_object()
        .unwrap_or_else(|| panic!("{label}: expected JSON object, got {val}"));
    let expected_keys: BTreeSet<&str> = ["status", "count", "tags", "meta"].into_iter().collect();
    let actual_keys: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
    assert_eq!(
        actual_keys, expected_keys,
        "{label}: object keys mismatch (additionalProperties: false): got {val}"
    );

    let status = obj["status"]
        .as_str()
        .unwrap_or_else(|| panic!("{label}: 'status' must be string, got {}", obj["status"]));
    assert!(
        status == "ok" || status == "err",
        "{label}: 'status' must be in [\"ok\", \"err\"], got {status:?}"
    );

    assert!(
        obj["count"].is_i64() || obj["count"].is_u64(),
        "{label}: 'count' must be integer, got {}",
        obj["count"]
    );

    let tags = obj["tags"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}: 'tags' must be array, got {}", obj["tags"]));
    for (i, item) in tags.iter().enumerate() {
        assert!(
            item.is_string(),
            "{label}: 'tags[{i}]' must be string, got {item}"
        );
    }

    let meta = obj["meta"]
        .as_object()
        .unwrap_or_else(|| panic!("{label}: 'meta' must be object, got {}", obj["meta"]));
    let meta_keys: BTreeSet<&str> = meta.keys().map(String::as_str).collect();
    let expected_meta_keys: BTreeSet<&str> = ["valid"].into_iter().collect();
    assert_eq!(
        meta_keys, expected_meta_keys,
        "{label}: 'meta' keys mismatch (additionalProperties: false): got {}",
        obj["meta"]
    );
    assert!(
        meta["valid"].is_boolean(),
        "{label}: 'meta.valid' must be boolean, got {}",
        meta["valid"]
    );
}

#[tokio::test]
async fn test_metal_json_schema_constrained_chat_and_responses() {
    let require_metal = std::env::var("VYOM_REQUIRE_METAL").ok().as_deref() == Some("1");
    let (tokenizer, vocab_size) = build_json_bpe_tokenizer();
    let descriptor = make_synthetic_descriptor(vocab_size);
    let kernels_dir = workspace_kernels_dir();

    let runtime = match EngineRuntime::new_synthetic(descriptor, &kernels_dir, tokenizer.clone()) {
        Ok(rt) => rt,
        Err(err) if !require_metal => {
            eprintln!("Skipping Metal JSON Schema E2E test (no Metal device): {err}");
            return;
        }
        Err(err) => panic!("Metal required but EngineRuntime::new_synthetic failed: {err}"),
    };

    let metrics = runtime.metrics.clone();
    let (work_tx, work_rx) = mpsc::unbounded_channel();
    tokio::spawn(orca_batch_worker_loop(runtime, work_rx));

    let handle = ServerHandle {
        work_tx,
        tokenizer,
        model_name: "synthetic-json-schema".into(),
        metrics,
        max_prompt_tokens: 512,
        max_completion_tokens: 512,
        max_concurrent_requests: 8,
    };
    let app = create_app(handle);
    let schema = test_schema();

    // 1. /v1/chat/completions with response_format.json_schema
    let chat_body = json!({
        "model": "synthetic-json-schema",
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 256,
        "temperature": 0.9,
        "repetition_penalty": 1.4,
        "seed": 42,
        "stream": false,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "status_report",
                "strict": true,
                "schema": schema
            }
        }
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(chat_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let payload: Value = serde_json::from_slice(&bytes).unwrap();
    let content = payload["choices"][0]["message"]["content"]
        .as_str()
        .expect("chat completion must contain assistant content string");
    assert!(
        content.trim_start().starts_with('{'),
        "prefill first token must be constrained to '{{', got: {content:?}"
    );
    let parsed_chat: Value = serde_json::from_str(content)
        .unwrap_or_else(|e| panic!("chat content is not valid JSON ({e}): {content:?}"));
    assert_matches_test_schema(&parsed_chat, "/v1/chat/completions");

    // 2. /v1/responses with flat text.format.schema
    let responses_body = json!({
        "model": "synthetic-json-schema",
        "input": "hello world",
        "max_output_tokens": 256,
        "temperature": 0.9,
        "repetition_penalty": 1.4,
        "seed": 42,
        "stream": false,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "status_report",
                "strict": true,
                "schema": schema
            }
        }
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(responses_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let payload: Value = serde_json::from_slice(&bytes).unwrap();
    let text = payload["output"][0]["content"][0]["text"]
        .as_str()
        .expect("responses output must contain output_text");
    assert!(
        text.trim_start().starts_with('{'),
        "responses prefill first token must be constrained to '{{', got: {text:?}"
    );
    let parsed_resp: Value = serde_json::from_str(text)
        .unwrap_or_else(|e| panic!("responses text is not valid JSON ({e}): {text:?}"));
    assert_matches_test_schema(&parsed_resp, "/v1/responses (flat)");

    // 3. /v1/responses with nested text.format.json_schema.schema fallback
    let responses_nested_body = json!({
        "model": "synthetic-json-schema",
        "input": "hello world",
        "max_output_tokens": 256,
        "temperature": 0.9,
        "repetition_penalty": 1.4,
        "seed": 7,
        "stream": false,
        "text": {
            "format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status_report",
                    "strict": true,
                    "schema": schema
                }
            }
        }
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(responses_nested_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let payload: Value = serde_json::from_slice(&bytes).unwrap();
    let text_nested = payload["output"][0]["content"][0]["text"]
        .as_str()
        .expect("nested responses output must contain output_text");
    let parsed_nested: Value = serde_json::from_str(text_nested)
        .unwrap_or_else(|e| panic!("nested responses text invalid JSON ({e}): {text_nested:?}"));
    assert_matches_test_schema(&parsed_nested, "/v1/responses (nested)");

    // 4. Fail-closed HTTP 400 on malformed schema (/v1/chat/completions)
    let bad_chat = json!({
        "model": "synthetic-json-schema",
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "bad",
                "schema": { "type": "bogus_type" }
            }
        }
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(bad_chat.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let err_json: Value = serde_json::from_slice(
        &axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(err_json["error"]["type"], "invalid_request_error");

    // 5. Fail-closed HTTP 400 on malformed schema AND unknown format.type (/v1/responses)
    for bad_fmt in [
        json!({
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {},
                "required": ["missing"],
                "additionalProperties": false
            }
        }),
        json!({ "type": "xml_schema" }),
    ] {
        let bad_resp = json!({
            "model": "synthetic-json-schema",
            "input": "hello",
            "text": { "format": bad_fmt }
        });
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(bad_resp.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let err_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(err_json["error"]["type"], "invalid_request_error");
    }
}
