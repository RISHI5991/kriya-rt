//! End-to-End Metal Numerical Exactness Proof for Step 5A Cross-Turn Radix Prefix Caching.
//!
//! Verifies 100% token-for-token greedy parity against fresh cold runs across:
//! - Cold 128-token prompt -> finish -> exact 128-token replay (`matched = 112`)
//! - `+32`-token turn append (`matched = 128`)
//! - `+1`-token turn append (`remaining == 1` edge case at `start_pos = 128`, `is_prefill == true`)
//! - Aborted request before prefill never pollutes Radix cache
//! - Both D=128 Qwen-style (BF16 KV & INT8 KV) and D=256 Spark-style sliding window (BF16 KV & INT8 KV)
//! - Prometheus `/metrics` telemetry (`vyom_radix_cache_hit_tokens_total` & `vyom_radix_cache_hit_ratio`).

use axum::body::Body;
use axum::http::{Request, StatusCode};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use tokio::sync::mpsc;
use tower::ServiceExt;
use vyom_core::descriptor::{
    ActivationVariant, AttentionMaskVariant, AttentionOutputGateMode, ChannelMixerDescriptor,
    LayerDescriptor, ModelArchDescriptor, NormVariant, PhaseRoutingPolicy, PositionalEncoding,
    SequenceMixerDescriptor,
};
use vyom_core::tensor::DType;
use vyom_core::tokenizer::VyomTokenizer;
use vyom_scheduler::orca_engine::InferenceRequest;
use vyom_server::runtime::EngineRuntime;
use vyom_server::server::admission::{ActiveStreamState, ServerHandle};
use vyom_server::server::metrics::ServerMetrics;
use vyom_server::server::router::create_app;

fn workspace_kernels_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("kernels")
        .join("metal")
}

fn build_synthetic_tokenizer(vocab_size: usize) -> Arc<VyomTokenizer> {
    let mut vocab = serde_json::Map::new();
    vocab.insert("<unk>".to_string(), serde_json::json!(0));
    vocab.insert("<|im_end|>".to_string(), serde_json::json!(vocab_size + 10));
    for i in 1..vocab_size {
        vocab.insert(format!("t{i}"), serde_json::json!(i));
    }
    let tokenizer_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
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
    static TOK_TMP_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let seq = TOK_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_path = std::env::temp_dir().join(format!(
        "vyom_radix_tok_{vocab_size}_{}_{seq}.json",
        std::process::id()
    ));
    std::fs::write(&tmp_path, serde_json::to_string(&tokenizer_json).unwrap()).unwrap();
    let tok = Arc::new(VyomTokenizer::from_file(&tmp_path).unwrap());
    let _ = std::fs::remove_file(&tmp_path);
    tok
}

fn make_qwen_d128_descriptor(vocab_size: u32) -> ModelArchDescriptor {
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
        model_name: "synthetic-qwen-d128-radix".into(),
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

fn make_spark_d256_sliding_descriptor(vocab_size: u32) -> ModelArchDescriptor {
    let rms = NormVariant::RmsNorm {
        eps: 1e-6,
        zero_centered_unit_offset: false,
    };
    let layers = (0..4)
        .map(|layer_idx| {
            let is_full = (layer_idx + 1) % 4 == 0;
            LayerDescriptor {
                layer_idx,
                attn_norm: rms,
                seq_mixer: SequenceMixerDescriptor::GroupedQueryAttention {
                    num_q_heads: 4,
                    num_kv_heads: 2,
                    head_dim: 256,
                    pos_encoding: if is_full {
                        PositionalEncoding::RoPE {
                            theta: 5_000_000.0,
                            rotary_dim: 64,
                            interleaved: false,
                            scaling_factor: 1.0,
                        }
                    } else {
                        PositionalEncoding::RoPE {
                            theta: 10_000.0,
                            rotary_dim: 256,
                            interleaved: false,
                            scaling_factor: 1.0,
                        }
                    },
                    mask_variant: if is_full {
                        AttentionMaskVariant::Causal
                    } else {
                        AttentionMaskVariant::SlidingWindowCausal { window_size: 64 }
                    },
                    qk_norm: None,
                    qkv_bias: false,
                    attn_logit_softcap: Some(30.0),
                    split_k_decode_threshold: 128,
                },
                post_attn_norm: None,
                ffn_norm: rms,
                channel_mixer: ChannelMixerDescriptor::DenseMlp {
                    intermediate_size: 2048,
                    activation: ActivationVariant::GeGLU,
                    use_bias: false,
                },
                post_ffn_norm: None,
            }
        })
        .collect();

    ModelArchDescriptor {
        family: "spark2_5".into(),
        model_name: "synthetic-spark-d256-radix".into(),
        vocab_size,
        hidden_size: 1024,
        max_position_embeddings: 1024,
        weight_dtype: DType::Q4Group64,
        tie_word_embeddings: true,
        final_norm: rms,
        final_logit_softcap: None,
        attn_output_gate: Some(AttentionOutputGateMode::Sigmoid),
        phase_policy: PhaseRoutingPolicy::default(),
        layers,
    }
}

async fn run_greedy_tokens(
    runtime: &mut EngineRuntime,
    req_id: u64,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
) -> Vec<u32> {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let sentinel_eos = runtime.descriptor.vocab_size + 100;
    runtime.scheduler.submit_request(InferenceRequest::new(
        req_id,
        prompt_tokens.to_vec(),
        max_new_tokens,
        sentinel_eos,
        0,
    ));
    let mut active_streams = HashMap::new();
    active_streams.insert(
        req_id,
        ActiveStreamState {
            tx,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: Some(7),
            repetition_penalty: 1.0,
            start_pos: 0,
        },
    );
    let mut out = Vec::with_capacity(max_new_tokens);
    while active_streams.contains_key(&req_id) {
        if !runtime.step_orca_iteration(&mut active_streams).await {
            break;
        }
        while let Ok(tok) = rx.try_recv() {
            out.push(tok);
        }
    }
    while let Ok(tok) = rx.try_recv() {
        out.push(tok);
    }
    out
}

async fn verify_radix_exactness_for_config(
    desc: ModelArchDescriptor,
    kv_quant_int8: bool,
    seed_mul: u32,
    seed_add: u32,
) {
    let shader_dir = workspace_kernels_dir();
    let tokenizer = build_synthetic_tokenizer(desc.vocab_size as usize);

    let prompt_128: Vec<u32> = (0..128u32)
        .map(|i| (i * seed_mul + seed_add) % (desc.vocab_size - 2) + 1)
        .collect();
    let mut prompt_plus_32 = prompt_128.clone();
    for i in 0..32u32 {
        prompt_plus_32.push(((i + 128) * (seed_mul + 2) + seed_add) % (desc.vocab_size - 2) + 1);
    }
    let mut prompt_plus_1 = prompt_128.clone();
    prompt_plus_1.push((seed_mul * 13 + seed_add) % (desc.vocab_size - 2) + 1);

    let gen_tokens = 24usize;

    // 1. Fresh cold baselines (independent EngineRuntime per prompt).
    let Ok(mut cold_rt_128) =
        EngineRuntime::new_synthetic(desc.clone(), &shader_dir, tokenizer.clone())
    else {
        if std::env::var("VYOM_REQUIRE_METAL").is_ok() {
            panic!("VYOM_REQUIRE_METAL set without Metal GPU");
        }
        return;
    };
    cold_rt_128.set_kv_quant_int8(kv_quant_int8).unwrap();
    let cold_128_out = run_greedy_tokens(&mut cold_rt_128, 10, &prompt_128, gen_tokens).await;
    assert_eq!(cold_128_out.len(), gen_tokens);

    let mut cold_rt_plus_32 =
        EngineRuntime::new_synthetic(desc.clone(), &shader_dir, tokenizer.clone()).unwrap();
    cold_rt_plus_32.set_kv_quant_int8(kv_quant_int8).unwrap();
    let cold_plus_32_out =
        run_greedy_tokens(&mut cold_rt_plus_32, 11, &prompt_plus_32, gen_tokens).await;
    assert_eq!(cold_plus_32_out.len(), gen_tokens);

    let mut cold_rt_plus_1 =
        EngineRuntime::new_synthetic(desc.clone(), &shader_dir, tokenizer.clone()).unwrap();
    cold_rt_plus_1.set_kv_quant_int8(kv_quant_int8).unwrap();
    let cold_plus_1_out =
        run_greedy_tokens(&mut cold_rt_plus_1, 12, &prompt_plus_1, gen_tokens).await;
    assert_eq!(cold_plus_1_out.len(), gen_tokens);

    // 2. Single persistent EngineRuntime exercising cross-turn Radix prefix reuse & compute-skipping.
    let mut cached_rt =
        EngineRuntime::new_synthetic(desc.clone(), &shader_dir, tokenizer.clone()).unwrap();
    cached_rt.set_kv_quant_int8(kv_quant_int8).unwrap();
    let metrics = Arc::new(ServerMetrics::default());
    cached_rt.attach_metrics(metrics.clone());

    // Turn 1: Cold 128-token prompt -> finishes and leaves 8 full blocks in evictable LRU pool.
    let turn1_out = run_greedy_tokens(&mut cached_rt, 100, &prompt_128, gen_tokens).await;
    assert_eq!(turn1_out, cold_128_out);
    assert_eq!(metrics.radix_prefix_hits_tokens.load(Ordering::Relaxed), 0);
    assert_eq!(
        metrics
            .radix_prefix_total_prompt_tokens
            .load(Ordering::Relaxed),
        128
    );

    // Turn 2: Exact 128-token replay (matches 112 tokens = N - 16; runs final 16 tokens).
    let turn2_out = run_greedy_tokens(&mut cached_rt, 200, &prompt_128, gen_tokens).await;
    assert_eq!(
        turn2_out, cold_128_out,
        "Exact 128-token replay diverged from cold baseline (model={}, int8={})",
        desc.model_name, kv_quant_int8
    );
    assert_eq!(
        metrics.radix_prefix_hits_tokens.load(Ordering::Relaxed),
        112
    );
    assert_eq!(
        metrics
            .radix_prefix_total_prompt_tokens
            .load(Ordering::Relaxed),
        256
    );

    // Turn 3: +32-token turn append (matches all 128 tokens; runs only 32 tokens).
    let turn3_out = run_greedy_tokens(&mut cached_rt, 300, &prompt_plus_32, gen_tokens).await;
    assert_eq!(
        turn3_out, cold_plus_32_out,
        "+32-token append diverged from cold baseline (model={}, int8={})",
        desc.model_name, kv_quant_int8
    );
    assert_eq!(
        metrics.radix_prefix_hits_tokens.load(Ordering::Relaxed),
        240
    );
    assert_eq!(
        metrics
            .radix_prefix_total_prompt_tokens
            .load(Ordering::Relaxed),
        416
    );

    // Turn 4: +1-token turn append (`remaining == 1`, `start_pos == 128`, `is_prefill == true`).
    let turn4_out = run_greedy_tokens(&mut cached_rt, 400, &prompt_plus_1, gen_tokens).await;
    assert_eq!(
        turn4_out, cold_plus_1_out,
        "+1-token (remaining == 1) append diverged from cold baseline (model={}, int8={})",
        desc.model_name, kv_quant_int8
    );
    assert_eq!(
        metrics.radix_prefix_hits_tokens.load(Ordering::Relaxed),
        368
    );
    assert_eq!(
        metrics
            .radix_prefix_total_prompt_tokens
            .load(Ordering::Relaxed),
        545
    );

    // Abort an unexecuted request before prefill to verify zero Radix pollution.
    let mut poisoned_prompt: Vec<u32> = vec![desc.vocab_size - 1; 64];
    poisoned_prompt[0] = 3;
    cached_rt.scheduler.submit_request(InferenceRequest::new(
        150,
        poisoned_prompt.clone(),
        4,
        desc.vocab_size + 100,
        0,
    ));
    let _ = cached_rt.scheduler.schedule_next_iteration().unwrap();
    cached_rt.scheduler.abort_request(150).unwrap();
    let mut probe_poison = poisoned_prompt;
    probe_poison.push(4);
    assert_eq!(
        cached_rt
            .scheduler
            .kv_manager
            .allocate_sequence(151, &probe_poison)
            .unwrap(),
        0,
        "Aborted prefill must never enter the Radix tree"
    );
    cached_rt.scheduler.kv_manager.free_sequence(151).unwrap();

    // Verify /metrics Prometheus exposition reflects Radix hit counters & ratio.
    let (work_tx, _work_rx) = mpsc::unbounded_channel();
    let app = create_app(ServerHandle {
        work_tx,
        tokenizer,
        model_name: desc.model_name.clone(),
        metrics,
        max_prompt_tokens: 8192,
        max_completion_tokens: 4096,
        max_concurrent_requests: 16,
    });
    let res = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = axum::body::to_bytes(res.into_body(), 8192).await.unwrap();
    let text = String::from_utf8_lossy(&body);
    assert!(
        text.contains("vyom_radix_cache_hit_tokens_total 368"),
        "Expected vyom_radix_cache_hit_tokens_total 368 in:\n{text}"
    );
    assert!(
        text.contains("vyom_radix_cache_hit_ratio 0.675229"),
        "Expected vyom_radix_cache_hit_ratio 0.675229 in:\n{text}"
    );
}

#[tokio::test]
async fn test_radix_prefix_cache_exactness_d128_qwen_bf16_and_int8() {
    let desc = make_qwen_d128_descriptor(64);
    verify_radix_exactness_for_config(desc.clone(), false, 7, 11).await;
    verify_radix_exactness_for_config(desc, true, 7, 11).await;
}

#[tokio::test]
async fn test_radix_prefix_cache_exactness_d256_spark_sliding_bf16_and_int8() {
    let desc = make_spark_d256_sliding_descriptor(64);
    verify_radix_exactness_for_config(desc.clone(), false, 5, 3).await;
    verify_radix_exactness_for_config(desc, true, 5, 3).await;
}
