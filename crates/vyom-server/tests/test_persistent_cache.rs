//! End-to-End Metal Restart Persistence Proof for Step 5B:
//! - Elastic MemoryBudgetPlan + MetalExecutor scratch/KV sizing
//! - Content-Addressed Persistent SSD Radix Prefix Cache across EngineRuntime restarts
//! - 100% token-for-token greedy output exactness on BOTH BF16 KV and INT8 KV
//! - Exact replay + `+32` append (via RAM+SSD and cold-RAM direct SSD restore)
//! - Tight-VRAM Guardrail #1 test (free_list empty while extending RAM prefix from SSD)
//! - `/metrics` `vyom_ssd_cache_hit_blocks_total` exposition & BF16/INT8 key isolation.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use tempfile::TempDir;
use tokio::sync::mpsc;
use tower::ServiceExt;
use vyom_core::descriptor::{
    ActivationVariant, AttentionMaskVariant, AttentionOutputGateMode, ChannelMixerDescriptor,
    LayerDescriptor, ModelArchDescriptor, NormVariant, PhaseRoutingPolicy, PositionalEncoding,
    SequenceMixerDescriptor,
};
use vyom_core::hardware::{
    DEFAULT_KV_BLOCK_TOKENS, MemoryBudgetInputs, MemoryBudgetPlan,
    estimate_descriptor_weight_bytes, kv_bytes_per_block,
};
use vyom_core::tensor::DType;
use vyom_core::tokenizer::VyomTokenizer;
use vyom_metal::encoder::MetalExecutor;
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
    let tmp = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(tmp.path(), serde_json::to_string(&tokenizer_json).unwrap()).unwrap();
    Arc::new(VyomTokenizer::from_file(tmp.path()).unwrap())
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
        model_name: "synthetic-qwen-d128-ssd".into(),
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
        model_name: "synthetic-spark-d256-ssd".into(),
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
            json_constraint: None,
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

async fn verify_ssd_restart_persistence(
    desc: ModelArchDescriptor,
    cache_dir: &std::path::Path,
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
    let mut prompt_plus_32_fresh_tail = prompt_128.clone();
    for i in 0..32u32 {
        prompt_plus_32_fresh_tail
            .push(((i + 256) * (seed_mul + 5) + seed_add + 1) % (desc.vocab_size - 2) + 1);
    }

    let gen_tokens = 24usize;
    let max_disk_bytes = 256 * 1024 * 1024;

    // 1. Fresh cold baselines (no SSD cache).
    let Ok(mut cold_rt_128) = EngineRuntime::new_synthetic_with_options(
        desc.clone(),
        &shader_dir,
        tokenizer.clone(),
        512,
        kv_quant_int8,
    ) else {
        if std::env::var("VYOM_REQUIRE_METAL").is_ok() {
            panic!("VYOM_REQUIRE_METAL set without Metal GPU");
        }
        return;
    };
    let cold_128_out = run_greedy_tokens(&mut cold_rt_128, 10, &prompt_128, gen_tokens).await;
    assert_eq!(cold_128_out.len(), gen_tokens);

    let mut cold_rt_plus_32 = EngineRuntime::new_synthetic_with_options(
        desc.clone(),
        &shader_dir,
        tokenizer.clone(),
        512,
        kv_quant_int8,
    )
    .unwrap();
    let cold_plus_32_out =
        run_greedy_tokens(&mut cold_rt_plus_32, 11, &prompt_plus_32, gen_tokens).await;
    assert_eq!(cold_plus_32_out.len(), gen_tokens);

    let mut cold_rt_plus_32_fresh = EngineRuntime::new_synthetic_with_options(
        desc.clone(),
        &shader_dir,
        tokenizer.clone(),
        512,
        kv_quant_int8,
    )
    .unwrap();
    let cold_plus_32_fresh_out = run_greedy_tokens(
        &mut cold_rt_plus_32_fresh,
        12,
        &prompt_plus_32_fresh_tail,
        gen_tokens,
    )
    .await;
    assert_eq!(cold_plus_32_fresh_out.len(), gen_tokens);

    // 2. EngineRuntime #1 with persistent SSD cache: cold prefill & decode on 128-token prompt.
    let mut rt1 = EngineRuntime::new_synthetic_with_options(
        desc.clone(),
        &shader_dir,
        tokenizer.clone(),
        512,
        kv_quant_int8,
    )
    .unwrap();
    rt1.enable_persistent_cache(cache_dir, max_disk_bytes)
        .unwrap();
    let rt1_out = run_greedy_tokens(&mut rt1, 100, &prompt_128, gen_tokens).await;
    assert_eq!(rt1_out, cold_128_out);
    assert_eq!(rt1.ssd_cache_hit_blocks, 0);

    // Completely drop Runtime #1 (all GPU buffers & RAM Radix tree destroyed).
    drop(rt1);

    // 3. Fresh EngineRuntime #2 pointing at the SAME cache_dir: exact replay + `+32` append.
    let mut rt2 = EngineRuntime::new_synthetic_with_options(
        desc.clone(),
        &shader_dir,
        tokenizer.clone(),
        512,
        kv_quant_int8,
    )
    .unwrap();
    let metrics2 = Arc::new(ServerMetrics::default());
    rt2.attach_metrics(metrics2.clone());
    rt2.enable_persistent_cache(cache_dir, max_disk_bytes)
        .unwrap();

    let rt2_replay_out = run_greedy_tokens(&mut rt2, 200, &prompt_128, gen_tokens).await;
    assert_eq!(
        rt2_replay_out, cold_128_out,
        "Restart SSD exact 128-token replay diverged (model={}, int8={})",
        desc.model_name, kv_quant_int8
    );
    assert_eq!(
        rt2.ssd_cache_hit_blocks, 7,
        "Expected 7 blocks (112 tokens) restored from SSD for 128-token replay"
    );
    assert_eq!(metrics2.ssd_cache_hit_blocks.load(Ordering::Relaxed), 7);

    let rt2_append_out = run_greedy_tokens(&mut rt2, 201, &prompt_plus_32, gen_tokens).await;
    assert_eq!(
        rt2_append_out, cold_plus_32_out,
        "Restart +32 append on Runtime #2 diverged (model={}, int8={})",
        desc.model_name, kv_quant_int8
    );

    // Verify /metrics Prometheus exposition reports vyom_ssd_cache_hit_blocks_total.
    let (work_tx, _work_rx) = mpsc::unbounded_channel();
    let app = create_app(ServerHandle {
        work_tx,
        tokenizer: tokenizer.clone(),
        model_name: desc.model_name.clone(),
        metrics: metrics2,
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
        text.contains("vyom_ssd_cache_hit_blocks_total 7"),
        "Expected vyom_ssd_cache_hit_blocks_total 7 in:\n{text}"
    );
    drop(rt2);

    // 4. Fresh EngineRuntime #3 pointing at the SAME cache_dir: cold RAM `+32` append with a fresh
    // suffix restores all 8 blocks (128 tokens) of `prompt_128` directly from SSD.
    let mut rt3 = EngineRuntime::new_synthetic_with_options(
        desc.clone(),
        &shader_dir,
        tokenizer.clone(),
        512,
        kv_quant_int8,
    )
    .unwrap();
    rt3.enable_persistent_cache(cache_dir, max_disk_bytes)
        .unwrap();
    let rt3_append_out =
        run_greedy_tokens(&mut rt3, 300, &prompt_plus_32_fresh_tail, gen_tokens).await;
    assert_eq!(
        rt3_append_out, cold_plus_32_fresh_out,
        "Cold-RAM EngineRuntime #3 SSD +32 append diverged (model={}, int8={})",
        desc.model_name, kv_quant_int8
    );
    assert_eq!(
        rt3.ssd_cache_hit_blocks, 8,
        "Expected all 8 blocks (128 tokens) restored from SSD for +32 append"
    );
    drop(rt3);

    // 5. Fresh EngineRuntime #4 replaying the 160-token prompt saved by Runtime #2 restores all 9 blocks (144 tokens).
    let mut rt4 = EngineRuntime::new_synthetic_with_options(
        desc.clone(),
        &shader_dir,
        tokenizer,
        512,
        kv_quant_int8,
    )
    .unwrap();
    rt4.enable_persistent_cache(cache_dir, max_disk_bytes)
        .unwrap();
    let rt4_replay_out = run_greedy_tokens(&mut rt4, 400, &prompt_plus_32, gen_tokens).await;
    assert_eq!(
        rt4_replay_out, cold_plus_32_out,
        "Cold-RAM EngineRuntime #4 SSD 160-tok replay diverged (model={}, int8={})",
        desc.model_name, kv_quant_int8
    );
    assert_eq!(
        rt4.ssd_cache_hit_blocks, 9,
        "Expected 9 blocks (144 tokens) restored from SSD for 160-token replay"
    );
}

#[tokio::test]
async fn test_persistent_ssd_cache_restart_d128_qwen_bf16_and_int8() {
    let tmp = TempDir::new().unwrap();
    let desc = make_qwen_d128_descriptor(64);
    // Share ONE cache_dir across BF16 and INT8 to also prove zero cross-precision key collision!
    verify_ssd_restart_persistence(desc.clone(), tmp.path(), false, 7, 11).await;
    verify_ssd_restart_persistence(desc, tmp.path(), true, 7, 11).await;
}

#[tokio::test]
async fn test_persistent_ssd_cache_restart_d256_spark_sliding_bf16_and_int8() {
    let tmp = TempDir::new().unwrap();
    let desc = make_spark_d256_sliding_descriptor(64);
    verify_ssd_restart_persistence(desc.clone(), tmp.path(), false, 5, 3).await;
    verify_ssd_restart_persistence(desc, tmp.path(), true, 5, 3).await;
}

#[tokio::test]
async fn test_ssd_restore_pins_existing_ram_blocks_under_full_pool_pressure() {
    // Guardrail 1 E2E Metal test:
    // Pool has 16 blocks. Prompt 128 tokens (8 blocks) + unrelated 128 tokens (8 blocks) fill all 16
    // blocks (`free_list` empty, 16 evictable). When a third prompt appends +32 tokens onto the
    // first prompt and restores block 8 (not in RAM, on SSD), pinning `0..ram_blocks` prevents
    // `allocate_block_or_evict()` from evicting any ancestor block `0..8`!
    let tmp = TempDir::new().unwrap();
    let shader_dir = workspace_kernels_dir();
    let desc = make_qwen_d128_descriptor(64);
    let tokenizer = build_synthetic_tokenizer(desc.vocab_size as usize);

    let prompt_a: Vec<u32> = (0..128u32).map(|i| (i * 7 + 11) % 62 + 1).collect();
    let mut prompt_a_ext = prompt_a.clone();
    prompt_a_ext.extend((0..32u32).map(|i| ((i + 128) * 9 + 11) % 62 + 1)); // 160 tok = 10 blocks
    let prompt_b: Vec<u32> = (0..128u32).map(|i| (i * 13 + 3) % 62 + 1).collect();

    let Ok(mut cold_ext) = EngineRuntime::new_synthetic_with_options(
        desc.clone(),
        &shader_dir,
        tokenizer.clone(),
        16,
        false,
    ) else {
        if std::env::var("VYOM_REQUIRE_METAL").is_ok() {
            panic!("VYOM_REQUIRE_METAL set without Metal GPU");
        }
        return;
    };
    let expected_out = run_greedy_tokens(&mut cold_ext, 1, &prompt_a_ext, 8).await;

    // Populate SSD with prompt_a_ext (10 blocks)
    let mut pop_rt = EngineRuntime::new_synthetic_with_options(
        desc.clone(),
        &shader_dir,
        tokenizer.clone(),
        16,
        false,
    )
    .unwrap();
    pop_rt
        .enable_persistent_cache(tmp.path(), 64 * 1024 * 1024)
        .unwrap();
    assert_eq!(
        run_greedy_tokens(&mut pop_rt, 2, &prompt_a_ext, 8).await,
        expected_out
    );
    drop(pop_rt);

    // Bounded 16-block runtime:
    // Run prompt_b (8 blocks, oldest) then prompt_a (8 blocks, newer) -> free_list == 0, evictable == 16.
    // Then append `prompt_a_ext` (+32 tokens): RAM has 8 blocks (0..8) of prompt_a, SSD has block 8,
    // and restoring block 8 MUST evict prompt_b without touching prompt_a's 0..8 RAM blocks!
    let mut rt =
        EngineRuntime::new_synthetic_with_options(desc.clone(), &shader_dir, tokenizer, 16, false)
            .unwrap();
    rt.enable_persistent_cache(tmp.path(), 64 * 1024 * 1024)
        .unwrap();
    let _ = run_greedy_tokens(&mut rt, 10, &prompt_b, 1).await;
    let _ = run_greedy_tokens(&mut rt, 11, &prompt_a, 1).await;
    assert_eq!(rt.scheduler.kv_manager.gpu_allocator.num_free_blocks(), 0);
    assert_eq!(
        rt.scheduler.kv_manager.gpu_allocator.num_evictable_blocks(),
        16
    );

    let out = run_greedy_tokens(&mut rt, 12, &prompt_a_ext, 8).await;
    assert_eq!(out, expected_out);
    assert!(
        rt.ssd_cache_hit_blocks >= 1,
        "Expected block 8 restored from SSD while RAM blocks 0..8 stayed pinned"
    );
}

#[test]
fn test_memory_budget_plan_integrates_with_executor_scratch_and_kv_bytes() {
    let desc = make_spark_d256_sliding_descriptor(131_072);
    let scratch = MetalExecutor::estimate_scratch_bytes(&desc, 8192);
    let weights = estimate_descriptor_weight_bytes(&desc);
    let bf16_bpb = kv_bytes_per_block(&desc, DEFAULT_KV_BLOCK_TOKENS, false);
    let int8_bpb = kv_bytes_per_block(&desc, DEFAULT_KV_BLOCK_TOKENS, true);

    assert!(scratch > 0);
    assert!(weights > 0);
    assert!(int8_bpb < bf16_bpb);

    let plan = MemoryBudgetPlan::plan(&MemoryBudgetInputs {
        host_unified_memory_bytes: 16 * 1024 * 1024 * 1024,
        recommended_working_set_bytes: 14 * 1024 * 1024 * 1024,
        model_weight_bytes: weights,
        draft_weight_bytes: 0,
        scratch_bytes: scratch,
        kv_bytes_per_block: int8_bpb,
        kv_quant_int8: true,
        max_memory_override: None,
        max_context_override: Some(16_384),
    })
    .unwrap();
    assert_eq!(plan.num_kv_blocks, 16_384 / 16);
    assert_eq!(plan.max_context_tokens, 16_384);
}
