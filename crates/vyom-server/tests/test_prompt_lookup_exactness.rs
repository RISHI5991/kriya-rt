//! Greedy Exactness Proof Integration Tests for Step 4B 1-Pass Speculative Decoding.
//!
//! Proves that single-pass speculative decoding with `--prompt-lookup` produces 100%
//! token-for-token identical greedy output over 128+ tokens compared to standard M=1
//! autoregressive decode across:
//! - D=128 Qwen-style (SwiGLU, qkv_bias=true) on BF16 KV and INT8 KV
//! - D=256 Spark-style (GeGLU, attn_output_gate=Sigmoid, sliding_window=64, partial RoPE)
//!   on BF16 KV and INT8 KV.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc;
use vyom_core::descriptor::{
    ActivationVariant, AttentionMaskVariant, AttentionOutputGateMode, ChannelMixerDescriptor,
    LayerDescriptor, ModelArchDescriptor, NormVariant, PhaseRoutingPolicy, PositionalEncoding,
    SequenceMixerDescriptor,
};
use vyom_core::tensor::DType;
use vyom_core::tokenizer::VyomTokenizer;
use vyom_scheduler::orca_engine::InferenceRequest;
use vyom_server::runtime::EngineRuntime;
use vyom_server::server::admission::ActiveStreamState;
use vyom_speculate::prompt_lookup::PromptLookupDrafter;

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
    let tmp_path = std::env::temp_dir().join(format!(
        "vyom_exactness_tok_{vocab_size}_{}.json",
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
        model_name: "synthetic-qwen-d128".into(),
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
    // Mix sliding-window + full-attention with partial RoPE (rotary_dim = 64 on head_dim = 256)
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
        model_name: "synthetic-spark-d256".into(),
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
    prompt_tokens: &[u32],
    max_new_tokens: usize,
) -> Vec<u32> {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let req_id = 4242u64;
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

async fn verify_exactness_for_config(
    desc: ModelArchDescriptor,
    kv_quant_int8: bool,
    seed_mul: u32,
    seed_add: u32,
) {
    let shader_dir = workspace_kernels_dir();
    let tokenizer = build_synthetic_tokenizer(desc.vocab_size as usize);

    // Build an initial prompt and run baseline first so we can embed real baseline
    // substrings in a second prompt — guaranteeing repeated n-grams trigger multi-token
    // prompt-lookup acceptance across a full 140-token generation!
    let mut seed_prompt = Vec::with_capacity(32);
    for i in 0..32u32 {
        seed_prompt.push((i * seed_mul + seed_add) % (desc.vocab_size - 2) + 1);
    }
    let Ok(mut probe_rt) =
        EngineRuntime::new_synthetic(desc.clone(), &shader_dir, tokenizer.clone())
    else {
        if std::env::var("VYOM_REQUIRE_METAL").is_ok() {
            panic!("VYOM_REQUIRE_METAL set without Metal GPU");
        }
        return;
    };
    probe_rt.set_kv_quant_int8(kv_quant_int8).unwrap();
    let probe_out = run_greedy_tokens(&mut probe_rt, &seed_prompt, 48).await;

    let mut prompt = seed_prompt.clone();
    prompt.extend_from_slice(&probe_out[..24]);
    prompt.extend_from_slice(&seed_prompt);
    prompt.extend_from_slice(&probe_out[..24]);

    let target_gen = 140usize;
    let mut base_rt = EngineRuntime::new_synthetic(desc.clone(), &shader_dir, tokenizer.clone())
        .expect("baseline synthetic runtime");
    base_rt.set_kv_quant_int8(kv_quant_int8).unwrap();
    let baseline_tokens = run_greedy_tokens(&mut base_rt, &prompt, target_gen).await;
    assert_eq!(baseline_tokens.len(), target_gen);

    let mut spec_rt = EngineRuntime::new_synthetic(desc.clone(), &shader_dir, tokenizer).unwrap();
    spec_rt.set_kv_quant_int8(kv_quant_int8).unwrap();
    spec_rt.prompt_lookup = Some(PromptLookupDrafter::default());
    let spec_tokens = run_greedy_tokens(&mut spec_rt, &prompt, target_gen).await;

    assert_eq!(
        spec_tokens, baseline_tokens,
        "1-pass --prompt-lookup diverged from standard greedy decode (model={}, kv_quant_int8={})",
        desc.model_name, kv_quant_int8
    );
    assert!(
        spec_rt.spec_steps > 0 && spec_rt.total_accepted > 0,
        "Expected speculative steps > 0 and accepted drafts > 0 for model={} (kv_quant_int8={}), got steps={}, drafted={}, accepted={}",
        desc.model_name,
        kv_quant_int8,
        spec_rt.spec_steps,
        spec_rt.total_drafted,
        spec_rt.total_accepted
    );
}

#[tokio::test]
async fn test_prompt_lookup_1pass_greedy_exactness_d128_qwen_bf16_and_int8() {
    let desc = make_qwen_d128_descriptor(64);
    verify_exactness_for_config(desc.clone(), false, 7, 11).await;
    verify_exactness_for_config(desc, true, 7, 11).await;
}

#[tokio::test]
async fn test_prompt_lookup_1pass_greedy_exactness_d256_spark_sliding_bf16_and_int8() {
    let desc = make_spark_d256_sliding_descriptor(64);
    verify_exactness_for_config(desc.clone(), false, 5, 3).await;
    verify_exactness_for_config(desc, true, 5, 3).await;
}
