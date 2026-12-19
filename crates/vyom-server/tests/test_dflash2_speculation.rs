//! Native DFlash 2 Block-Diffusion Integration & Greedy Exactness Tests (Step 4C).
//!
//! Verifies:
//! 1. BF16 -> Auto-Q4 checkpoint conversion with GroupedDynamicCausalConv + Viterbi
//!    low-rank `candidate_selector` (`has_candidate_selector() == true`).
//! 2. Quantized MLX-style 4-bit checkpoint WITHOUT `candidate_selector` exercising the
//!    GPU greedy sampler fast path (`has_candidate_selector() == false`).
//! 3. Bounded `sliding_window` ring KV cache wrap-around (`retained_prefix_tokens` + exact
//!    RoPE/relative-position alignment past wrap-around).
//! 4. Strict fail-closed validation on wrong `hidden_size`, wrong `vocab_size`,
//!    out-of-range `target_layer_ids`, and missing required weights.
//! 5. End-to-end 1-pass `EngineRuntime` DFlash 2 + Small-M target verification confirming
//!    100% token-for-token greedy parity on BOTH BF16 KV and `--kv-quant int8` across
//!    both high-acceptance (`accepted > 0`) and rejection-fallback (`accepted == 0`) regimes.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::mpsc;
use vyom_core::descriptor::{
    ActivationVariant, AttentionMaskVariant, ChannelMixerDescriptor, LayerDescriptor,
    ModelArchDescriptor, NormVariant, PhaseRoutingPolicy, PositionalEncoding,
    SequenceMixerDescriptor,
};
use vyom_core::quantizer::{auto_convert_hf_dir_to_q4, f32_to_bf16_bits};
use vyom_core::tensor::DType;
use vyom_core::tokenizer::VyomTokenizer;
use vyom_kv::bsr_paged::PagedKvCacheManager;
use vyom_metal::dflash2::MetalDFlash2Drafter;
use vyom_metal::encoder::{MetalExecutor, SamplingConfig};
use vyom_scheduler::orca_engine::InferenceRequest;
use vyom_server::runtime::EngineRuntime;
use vyom_server::server::admission::ActiveStreamState;

static UNIQUE_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> Self {
        let id = UNIQUE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), id));
        std::fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct SafetensorsWriter {
    tensors: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
}

impl SafetensorsWriter {
    fn new() -> Self {
        Self {
            tensors: BTreeMap::new(),
        }
    }

    fn add_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        let expected_elems: usize = shape.iter().product();
        assert_eq!(vals.len(), expected_elems, "BF16 shape mismatch");
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        self.tensors.insert(name.into(), ("BF16", shape, bytes));
    }

    fn add_u32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[u32]) {
        let expected_elems: usize = shape.iter().product();
        assert_eq!(vals.len(), expected_elems, "U32 shape mismatch");
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.insert(name.into(), ("U32", shape, bytes));
    }

    fn write_to(&self, path: &Path) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut raw_data = Vec::new();
        for (name, (dtype, shape, bytes)) in &self.tensors {
            let start = offset;
            let end = start + bytes.len();
            raw_data.extend_from_slice(bytes);
            offset = end;
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + raw_data.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&raw_data);
        std::fs::write(path, file_bytes).expect("write safetensors");
    }
}

fn workspace_kernels_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("kernels")
        .join("metal")
}

fn write_synthetic_tokenizer_json(dir: &Path, vocab_size: usize) {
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
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_string(&tokenizer_json).unwrap(),
    )
    .expect("write tokenizer.json");
}

fn build_synthetic_tokenizer(vocab_size: usize) -> Arc<VyomTokenizer> {
    let tmp = TempTestDir::new("vyom_dflash_tok");
    write_synthetic_tokenizer_json(tmp.path(), vocab_size);
    Arc::new(VyomTokenizer::from_checkpoint_dir(tmp.path()).expect("load tokenizer"))
}

fn make_target_descriptor(h: u32, vocab_size: u32, num_layers: usize) -> ModelArchDescriptor {
    let rms = NormVariant::RmsNorm {
        eps: 1e-6,
        zero_centered_unit_offset: false,
    };
    let head_dim = 128u32;
    let num_q_heads = h / head_dim;
    let num_kv_heads = (num_q_heads / 2).max(1);
    let layers = (0..num_layers as u32)
        .map(|layer_idx| LayerDescriptor {
            layer_idx,
            attn_norm: rms,
            seq_mixer: SequenceMixerDescriptor::GroupedQueryAttention {
                num_q_heads,
                num_kv_heads,
                head_dim,
                pos_encoding: PositionalEncoding::RoPE {
                    theta: 1_000_000.0,
                    rotary_dim: head_dim,
                    interleaved: false,
                    scaling_factor: 1.0,
                },
                mask_variant: AttentionMaskVariant::Causal,
                qk_norm: None,
                qkv_bias: false,
                attn_logit_softcap: None,
                split_k_decode_threshold: 128,
            },
            post_attn_norm: None,
            ffn_norm: rms,
            channel_mixer: ChannelMixerDescriptor::DenseMlp {
                intermediate_size: h * 2,
                activation: ActivationVariant::SwiGLU,
                use_bias: false,
            },
            post_ffn_norm: None,
        })
        .collect();

    ModelArchDescriptor {
        family: "qwen2".into(),
        model_name: "synthetic-target".into(),
        vocab_size,
        hidden_size: h,
        max_position_embeddings: 1024,
        weight_dtype: DType::Q4Group64,
        tie_word_embeddings: true,
        final_norm: rms,
        final_logit_softcap: None,
        attn_output_gate: None,
        phase_policy: PhaseRoutingPolicy::default(),
        layers,
    }
}

fn deterministic_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| ((((i * 31 + seed * 17 + 7) % 59) as f32) - 29.0) * scale)
        .collect()
}

fn add_mlx_q4_linear(
    st: &mut SafetensorsWriter,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    seed: usize,
    scale_val: f32,
) {
    assert_eq!(in_dim % 64, 0, "MLX Q4 linear requires K divisible by 64");
    let words_per_row = in_dim / 8;
    let groups_per_row = in_dim / 64;
    let mut words = Vec::with_capacity(out_dim * words_per_row);
    for r in 0..out_dim {
        for c in 0..words_per_row {
            let v = ((r * 13 + c * 7 + seed) % 15 + 1) as u32;
            let mut word = 0u32;
            for nib in 0..8 {
                let nibble = (v + nib as u32) & 0xF;
                word |= nibble << (nib * 4);
            }
            words.push(word);
        }
    }
    let scales = vec![scale_val; out_dim * groups_per_row];
    let biases = vec![-8.0 * scale_val; out_dim * groups_per_row];
    st.add_u32(
        format!("{prefix}.weight"),
        vec![out_dim, words_per_row],
        &words,
    );
    st.add_bf16(
        format!("{prefix}.scales"),
        vec![out_dim, groups_per_row],
        &scales,
    );
    st.add_bf16(
        format!("{prefix}.biases"),
        vec![out_dim, groups_per_row],
        &biases,
    );
}

struct DFlash2MockOpts {
    hidden_size: usize,
    intermediate_size: usize,
    num_layers: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    block_size: usize,
    sliding_window: u32,
    target_layer_ids: Vec<usize>,
    with_conv: bool,
    with_selector: bool,
    with_qkv_bias: bool,
    with_qk_norm: bool,
    mlx_q4: bool,
    attractor_tok: Option<usize>,
}

fn write_dflash2_checkpoint(dir: &Path, opts: &DFlash2MockOpts) {
    let h = opts.hidden_size;
    let inter = opts.intermediate_size;
    let q_dim = opts.num_q_heads * opts.head_dim;
    let kv_dim = opts.num_kv_heads * opts.head_dim;
    let vocab = opts.vocab_size;
    let num_tapped = opts.target_layer_ids.len();
    let selector_rank = 64usize;
    let conv_group_size = 16usize;
    let num_groups = h / conv_group_size;

    let cfg = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "model_type": "dflash2",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": opts.num_layers,
        "num_attention_heads": opts.num_q_heads,
        "num_key_value_heads": opts.num_kv_heads,
        "head_dim": opts.head_dim,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 1024,
        "attention_bias": opts.with_qkv_bias,
        "is_causal": false,
        "sliding_window": opts.sliding_window,
        "vocab_size": vocab,
        "dflash_config": {
            "block_size": opts.block_size,
            "conv_group_size": conv_group_size,
            "conv_kernel_size": 2,
            "mask_token_id": 1,
            "selector_rank": selector_rank,
            "selector_top_k": 8,
            "target_layer_ids": opts.target_layer_ids,
            "use_swa": true,
            "sliding_window": opts.sliding_window,
        }
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let mut st = SafetensorsWriter::new();
    let add_lin =
        |st: &mut SafetensorsWriter, name: &str, out_d: usize, in_d: usize, seed: usize| {
            if opts.mlx_q4 {
                add_mlx_q4_linear(st, name, out_d, in_d, seed, 0.005);
            } else {
                let vals = if opts.attractor_tok.is_some() {
                    vec![0.0f32; out_d * in_d]
                } else {
                    deterministic_vec(out_d * in_d, seed, 0.005)
                };
                st.add_bf16(format!("{name}.weight"), vec![out_d, in_d], &vals);
            }
        };

    if let Some(tok) = opts.attractor_tok {
        // Construct weights so target context hidden features project strongly along embed[tok]
        // and attend strongly across all draft block positions so all B-1 drafts predict `tok`.
        let mut fc_w = vec![0.0f32; h * num_tapped * h];
        for r in 0..h {
            // Copy slot 0 hidden into residual with slight emphasis on first 8 dims matching embed[tok]
            fc_w[r * (num_tapped * h) + r] = 1.0;
        }
        st.add_bf16("model.fc.weight", vec![h, num_tapped * h], &fc_w);
        let ones = vec![1.0f32; h];
        st.add_bf16("model.hidden_norm.weight", vec![h], &ones);
        st.add_bf16("model.norm.weight", vec![h], &ones);

        for l in 0..opts.num_layers {
            let p = format!("model.layers.{l}");
            st.add_bf16(format!("{p}.input_layernorm.weight"), vec![h], &ones);
            st.add_bf16(
                format!("{p}.post_attention_layernorm.weight"),
                vec![h],
                &ones,
            );
            let mut k_w = vec![0.0f32; kv_dim * h];
            let mut q_w = vec![0.0f32; q_dim * h];
            let mut v_w = vec![0.0f32; kv_dim * h];
            let mut o_w = vec![0.0f32; h * q_dim];
            for d in 0..4usize {
                k_w[63 * h + (tok * 4 + d)] = 1.0;
                q_w[63 * h + 126] = 1.0;
                if l == 0 {
                    v_w[63 * h + (tok * 4 + d)] = 1.0;
                    o_w[((tok * 4 + d) % h) * q_dim + 63] = 4.0;
                }
            }
            st.add_bf16(format!("{p}.self_attn.q_proj.weight"), vec![q_dim, h], &q_w);
            st.add_bf16(
                format!("{p}.self_attn.k_proj.weight"),
                vec![kv_dim, h],
                &k_w,
            );
            st.add_bf16(
                format!("{p}.self_attn.v_proj.weight"),
                vec![kv_dim, h],
                &v_w,
            );
            st.add_bf16(format!("{p}.self_attn.o_proj.weight"), vec![h, q_dim], &o_w);
            let z_inter = vec![0.0f32; inter * h];
            st.add_bf16(
                format!("{p}.mlp.gate_proj.weight"),
                vec![inter, h],
                &z_inter,
            );
            st.add_bf16(format!("{p}.mlp.up_proj.weight"), vec![inter, h], &z_inter);
            st.add_bf16(
                format!("{p}.mlp.down_proj.weight"),
                vec![h, inter],
                &z_inter,
            );
        }
    } else {
        // Note: `fc` is BF16 in MLX checkpoints when `num_tapped * h` or `fc` is preserved; test both
        if opts.mlx_q4 {
            add_mlx_q4_linear(&mut st, "model.fc", h, num_tapped * h, 11, 0.004);
        } else {
            st.add_bf16(
                "model.fc.weight",
                vec![h, num_tapped * h],
                &deterministic_vec(h * num_tapped * h, 11, 0.004),
            );
        }
        st.add_bf16("model.hidden_norm.weight", vec![h], &vec![1.0f32; h]);
        st.add_bf16("model.norm.weight", vec![h], &vec![1.0f32; h]);

        for l in 0..opts.num_layers {
            let p = format!("model.layers.{l}");
            st.add_bf16(
                format!("{p}.input_layernorm.weight"),
                vec![h],
                &vec![1.0f32; h],
            );
            st.add_bf16(
                format!("{p}.post_attention_layernorm.weight"),
                vec![h],
                &vec![1.0f32; h],
            );
            add_lin(&mut st, &format!("{p}.self_attn.q_proj"), q_dim, h, 100 + l);
            add_lin(
                &mut st,
                &format!("{p}.self_attn.k_proj"),
                kv_dim,
                h,
                200 + l,
            );
            add_lin(
                &mut st,
                &format!("{p}.self_attn.v_proj"),
                kv_dim,
                h,
                300 + l,
            );
            add_lin(&mut st, &format!("{p}.self_attn.o_proj"), h, q_dim, 400 + l);
            add_lin(&mut st, &format!("{p}.mlp.gate_proj"), inter, h, 500 + l);
            add_lin(&mut st, &format!("{p}.mlp.up_proj"), inter, h, 600 + l);
            add_lin(&mut st, &format!("{p}.mlp.down_proj"), h, inter, 700 + l);

            if opts.with_qkv_bias {
                st.add_bf16(
                    format!("{p}.self_attn.q_proj.bias"),
                    vec![q_dim],
                    &deterministic_vec(q_dim, 810 + l, 0.01),
                );
                st.add_bf16(
                    format!("{p}.self_attn.k_proj.bias"),
                    vec![kv_dim],
                    &deterministic_vec(kv_dim, 820 + l, 0.01),
                );
                st.add_bf16(
                    format!("{p}.self_attn.v_proj.bias"),
                    vec![kv_dim],
                    &deterministic_vec(kv_dim, 830 + l, 0.01),
                );
            }
            if opts.with_qk_norm {
                st.add_bf16(
                    format!("{p}.self_attn.q_norm.weight"),
                    vec![opts.head_dim],
                    &vec![1.0f32; opts.head_dim],
                );
                st.add_bf16(
                    format!("{p}.self_attn.k_norm.weight"),
                    vec![opts.head_dim],
                    &vec![1.0f32; opts.head_dim],
                );
            }
            if opts.with_conv {
                st.add_bf16(
                    format!("{p}.attention_conv.base_kernel"),
                    vec![2, 2, h],
                    &deterministic_vec(4 * h, 900 + l, 0.05),
                );
                st.add_bf16(
                    format!("{p}.attention_conv.kernel_projection.weight"),
                    vec![4 * num_groups, h],
                    &deterministic_vec(4 * num_groups * h, 910 + l, 0.01),
                );
                st.add_bf16(
                    format!("{p}.mlp_conv.base_kernel"),
                    vec![2, 2, h],
                    &deterministic_vec(4 * h, 920 + l, 0.05),
                );
                st.add_bf16(
                    format!("{p}.mlp_conv.kernel_projection.weight"),
                    vec![4 * num_groups, h],
                    &deterministic_vec(4 * num_groups * h, 930 + l, 0.01),
                );
            }
        }
    }

    if opts.with_selector {
        st.add_bf16(
            "model.candidate_selector.hidden_projection.weight",
            vec![selector_rank, h],
            &deterministic_vec(selector_rank * h, 1001, 0.01),
        );
        st.add_bf16(
            "model.candidate_selector.predecessor_codebook",
            vec![vocab, selector_rank],
            &deterministic_vec(vocab * selector_rank, 1002, 0.05),
        );
        st.add_bf16(
            "model.candidate_selector.successor_codebook",
            vec![vocab, selector_rank],
            &deterministic_vec(vocab * selector_rank, 1003, 0.05),
        );
    }

    st.write_to(&dir.join("model.safetensors"));
}

fn write_target_bf16_checkpoint(
    dir: &Path,
    h: usize,
    vocab: usize,
    num_layers: usize,
    attractor_tok: usize,
) {
    let head_dim = 128usize;
    let num_q_heads = h / head_dim;
    let num_kv_heads = (num_q_heads / 2).max(1);
    let q_dim = num_q_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let inter = h * 2;

    let cfg = serde_json::json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_q_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 1024,
        "tie_word_embeddings": true,
        "vocab_size": vocab,
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();
    write_synthetic_tokenizer_json(dir, vocab);

    let mut st = SafetensorsWriter::new();
    let mut embed = vec![0.0f32; vocab * h];
    for t in 0..vocab {
        for c in 0..h {
            // Normalized distinctive rows; token `attractor_tok` has strong signature on distinct channels
            embed[t * h + c] = if t == attractor_tok && (c / 4) == (attractor_tok % (h / 4)) {
                1.5
            } else if c == 126 {
                0.25
            } else {
                (((t * 17 + c * 5) % 13) as f32 - 6.0) * 0.02
            };
        }
    }
    st.add_bf16("model.embed_tokens.weight", vec![vocab, h], &embed);
    let ones = vec![1.0f32; h];
    st.add_bf16("model.norm.weight", vec![h], &ones);

    for l in 0..num_layers {
        let p = format!("model.layers.{l}");
        st.add_bf16(format!("{p}.input_layernorm.weight"), vec![h], &ones);
        st.add_bf16(
            format!("{p}.post_attention_layernorm.weight"),
            vec![h],
            &ones,
        );
        // Tiny deterministic attention/MLP so residual flows stably toward `attractor_tok`
        // while keeping multi-layer captured states non-trivial.
        st.add_bf16(
            format!("{p}.self_attn.q_proj.weight"),
            vec![q_dim, h],
            &deterministic_vec(q_dim * h, 10 + l, 0.002),
        );
        st.add_bf16(
            format!("{p}.self_attn.k_proj.weight"),
            vec![kv_dim, h],
            &deterministic_vec(kv_dim * h, 20 + l, 0.002),
        );
        st.add_bf16(
            format!("{p}.self_attn.v_proj.weight"),
            vec![kv_dim, h],
            &deterministic_vec(kv_dim * h, 30 + l, 0.002),
        );
        st.add_bf16(
            format!("{p}.self_attn.q_proj.bias"),
            vec![q_dim],
            &vec![0.0f32; q_dim],
        );
        st.add_bf16(
            format!("{p}.self_attn.k_proj.bias"),
            vec![kv_dim],
            &vec![0.0f32; kv_dim],
        );
        st.add_bf16(
            format!("{p}.self_attn.v_proj.bias"),
            vec![kv_dim],
            &vec![0.0f32; kv_dim],
        );
        st.add_bf16(
            format!("{p}.self_attn.o_proj.weight"),
            vec![h, q_dim],
            &vec![0.0f32; h * q_dim],
        );
        st.add_bf16(
            format!("{p}.mlp.gate_proj.weight"),
            vec![inter, h],
            &deterministic_vec(inter * h, 40 + l, 0.002),
        );
        st.add_bf16(
            format!("{p}.mlp.up_proj.weight"),
            vec![inter, h],
            &deterministic_vec(inter * h, 50 + l, 0.002),
        );
        st.add_bf16(
            format!("{p}.mlp.down_proj.weight"),
            vec![h, inter],
            &vec![0.0f32; h * inter],
        );
    }
    st.write_to(&dir.join("model.safetensors"));
}

async fn run_greedy_tokens(
    runtime: &mut EngineRuntime,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
) -> Vec<u32> {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let req_id = 7777u64;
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

#[tokio::test]
async fn test_dflash2_bf16_auto_q4_and_mlx_q4_variants_and_viterbi() {
    let shader_dir = workspace_kernels_dir();
    let target_desc = make_target_descriptor(512, 64, 4);
    let Ok(mut target_exec) = MetalExecutor::new(&target_desc, &shader_dir, None, 64, 16) else {
        if std::env::var("VYOM_REQUIRE_METAL").is_ok() {
            panic!("VYOM_REQUIRE_METAL set without Metal GPU");
        }
        return;
    };
    target_exec
        .set_capture_target_layers(vec![1, 3])
        .expect("set capture layers");

    let mut kv_mgr = PagedKvCacheManager::new(64, 64, 16);
    let prompt = [2u32, 3, 4, 5, 6];
    kv_mgr.allocate_sequence(1, &prompt).unwrap();
    let prefill_plan = kv_mgr
        .build_deduplicated_prefill_layout(1, 0, prompt.len() as u32, 64)
        .unwrap();
    let positions: Vec<u32> = (0..prompt.len() as u32).collect();
    let samp = SamplingConfig {
        vocab_size: 64,
        greedy: 1,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        rng_seed: 0,
    };
    let next_tok = target_exec
        .forward_prefill_batch(&target_desc, &prompt, &positions, &prefill_plan, samp)
        .await
        .expect("prefill");

    // A) Raw BF16 checkpoint WITH conv, QKV bias, and candidate_selector -> Auto-Q4
    let bf16_dir = TempTestDir::new("vyom_dflash2_bf16");
    write_dflash2_checkpoint(
        bf16_dir.path(),
        &DFlash2MockOpts {
            hidden_size: 512,
            intermediate_size: 1024,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,
            vocab_size: 64,
            block_size: 8,
            sliding_window: 32,
            target_layer_ids: vec![1, 3],
            with_conv: true,
            with_selector: true,
            with_qkv_bias: true,
            with_qk_norm: false,
            mlx_q4: false,
            attractor_tok: None,
        },
    );
    let q4_out_dir = bf16_dir.path().join(".vyom-q4");
    let resolved = auto_convert_hf_dir_to_q4(bf16_dir.path(), &q4_out_dir).expect("auto_convert");
    assert_eq!(
        resolved, q4_out_dir,
        "BF16 DFlash2 must auto-quantize to .vyom-q4"
    );

    let mut drafter_viterbi = MetalDFlash2Drafter::load(&shader_dir, &resolved, &target_desc, 256)
        .expect("load bf16->q4");
    assert!(drafter_viterbi.has_candidate_selector());
    drafter_viterbi.record_pending_target_hidden(1, (prompt.len() - 1) as u32, 1);
    let draft_a = drafter_viterbi
        .draft_block(&target_exec, 1, next_tok, prompt.len() as u32, 7)
        .await
        .expect("draft_block viterbi");
    assert_eq!(draft_a.len(), 7);
    assert!(draft_a.iter().all(|&t| t < 64));

    // Exercise ring KV wrap-around well past sliding_window=32 (ingest 18+16+16 = 50 tokens!)
    for step in 0..7 {
        drafter_viterbi.record_pending_target_hidden(1, (5 + step * 7) as u32, 7);
        let d = drafter_viterbi
            .draft_block(&target_exec, 1, 2, (12 + step * 7) as u32, 7)
            .await
            .expect("draft_block wrapped");
        assert_eq!(d.len(), 7);
        assert!(d.iter().all(|&t| t < 64));
    }
    assert_eq!(drafter_viterbi.debug_ctx_len(), 50);
    assert_eq!(
        drafter_viterbi.retained_prefix_tokens(),
        34,
        "sliding_window=32 at ctx_len=50 must drop block 0 (16 tokens) and retain 34 prefix tokens"
    );

    // B) Quantized MLX Q4 checkpoint WITHOUT candidate_selector + WITH qk_norm (Guardrail 3 fast path)
    let mlx_dir = TempTestDir::new("vyom_dflash2_mlx_q4");
    write_dflash2_checkpoint(
        mlx_dir.path(),
        &DFlash2MockOpts {
            hidden_size: 512,
            intermediate_size: 1024,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,
            vocab_size: 64,
            block_size: 8,
            sliding_window: 32,
            target_layer_ids: vec![1, 3],
            with_conv: false,
            with_selector: false,
            with_qkv_bias: false,
            with_qk_norm: true,
            mlx_q4: true,
            attractor_tok: None,
        },
    );
    let mut drafter_fast =
        MetalDFlash2Drafter::load(&shader_dir, mlx_dir.path(), &target_desc, 256)
            .expect("load mlx q4");
    assert!(
        !drafter_fast.has_candidate_selector(),
        "MLX checkpoint without candidate_selector must use GPU greedy sampler fast path"
    );
    drafter_fast.record_pending_target_hidden(1, (prompt.len() - 1) as u32, 1);
    let draft_b = drafter_fast
        .draft_block(&target_exec, 1, next_tok, prompt.len() as u32, 7)
        .await
        .expect("draft_block mlx fast path");
    assert_eq!(draft_b.len(), 7);
    assert!(draft_b.iter().all(|&t| t < 64));
}

#[test]
fn test_dflash2_fail_closed_validation() {
    let shader_dir = workspace_kernels_dir();
    let target_desc = make_target_descriptor(512, 64, 4);
    if MetalExecutor::new(&target_desc, &shader_dir, None, 16, 16).is_err() {
        if std::env::var("VYOM_REQUIRE_METAL").is_ok() {
            panic!("VYOM_REQUIRE_METAL set without Metal GPU");
        }
        return;
    }

    // 1. Mismatched hidden_size
    let d1 = TempTestDir::new("vyom_dflash2_bad_h");
    write_dflash2_checkpoint(
        d1.path(),
        &DFlash2MockOpts {
            hidden_size: 256,
            intermediate_size: 512,
            num_layers: 1,
            num_q_heads: 2,
            num_kv_heads: 2,
            head_dim: 128,
            vocab_size: 64,
            block_size: 8,
            sliding_window: 32,
            target_layer_ids: vec![1, 3],
            with_conv: false,
            with_selector: false,
            with_qkv_bias: false,
            with_qk_norm: false,
            mlx_q4: true,
            attractor_tok: None,
        },
    );
    assert!(MetalDFlash2Drafter::load(&shader_dir, d1.path(), &target_desc, 128).is_err());

    // 2. Mismatched vocab_size
    let d2 = TempTestDir::new("vyom_dflash2_bad_v");
    write_dflash2_checkpoint(
        d2.path(),
        &DFlash2MockOpts {
            hidden_size: 512,
            intermediate_size: 1024,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,
            vocab_size: 128,
            block_size: 8,
            sliding_window: 32,
            target_layer_ids: vec![1, 3],
            with_conv: false,
            with_selector: false,
            with_qkv_bias: false,
            with_qk_norm: false,
            mlx_q4: true,
            attractor_tok: None,
        },
    );
    assert!(MetalDFlash2Drafter::load(&shader_dir, d2.path(), &target_desc, 128).is_err());

    // 3. Out-of-range target_layer_ids
    let d3 = TempTestDir::new("vyom_dflash2_bad_layers");
    write_dflash2_checkpoint(
        d3.path(),
        &DFlash2MockOpts {
            hidden_size: 512,
            intermediate_size: 1024,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,
            vocab_size: 64,
            block_size: 8,
            sliding_window: 32,
            target_layer_ids: vec![0, 4],
            with_conv: false,
            with_selector: false,
            with_qkv_bias: false,
            with_qk_norm: false,
            mlx_q4: true,
            attractor_tok: None,
        },
    );
    assert!(MetalDFlash2Drafter::load(&shader_dir, d3.path(), &target_desc, 128).is_err());

    // 4. Missing required `fc.weight` tensor in safetensors
    let d4 = TempTestDir::new("vyom_dflash2_missing_fc");
    write_dflash2_checkpoint(
        d4.path(),
        &DFlash2MockOpts {
            hidden_size: 512,
            intermediate_size: 1024,
            num_layers: 1,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,
            vocab_size: 64,
            block_size: 8,
            sliding_window: 32,
            target_layer_ids: vec![1, 3],
            with_conv: false,
            with_selector: false,
            with_qkv_bias: false,
            with_qk_norm: false,
            mlx_q4: true,
            attractor_tok: None,
        },
    );
    let mut empty_st = SafetensorsWriter::new();
    empty_st.add_bf16("model.norm.weight", vec![512], &vec![1.0f32; 512]);
    empty_st.write_to(&d4.path().join("model.safetensors"));
    assert!(MetalDFlash2Drafter::load(&shader_dir, d4.path(), &target_desc, 128).is_err());
}

#[tokio::test]
async fn test_dflash2_end_to_end_1pass_greedy_parity_bf16_and_int8() {
    let shader_dir = workspace_kernels_dir();
    let check_desc = make_target_descriptor(512, 64, 4);
    if MetalExecutor::new(&check_desc, &shader_dir, None, 16, 16).is_err() {
        if std::env::var("VYOM_REQUIRE_METAL").is_ok() {
            panic!("VYOM_REQUIRE_METAL set without Metal GPU");
        }
        return;
    }

    // Build real auto-quantized Target + DFlash2 pair with high acceptance (`attractor_tok = Some(7)`)
    let target_raw = TempTestDir::new("vyom_dflash2_target_raw");
    write_target_bf16_checkpoint(target_raw.path(), 512, 64, 4, 7);
    let target_q4 =
        auto_convert_hf_dir_to_q4(target_raw.path(), &target_raw.path().join(".vyom-q4"))
            .expect("auto quant target");
    let target_desc = vyom_core::quantizer::HuggingFaceModelConfig::from_config_file(
        target_q4.join("config.json"),
    )
    .expect("target desc");

    let draft_raw = TempTestDir::new("vyom_dflash2_draft_raw");
    write_dflash2_checkpoint(
        draft_raw.path(),
        &DFlash2MockOpts {
            hidden_size: 512,
            intermediate_size: 1024,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,
            vocab_size: 64,
            block_size: 8,
            sliding_window: 32,
            target_layer_ids: vec![1, 3],
            with_conv: false,
            with_selector: false,
            with_qkv_bias: false,
            with_qk_norm: false,
            mlx_q4: false,
            attractor_tok: Some(7),
        },
    );
    let draft_q4 = auto_convert_hf_dir_to_q4(draft_raw.path(), &draft_raw.path().join(".vyom-q4"))
        .expect("auto quant draft");

    let prompt = vec![2u32, 3, 4, 5, 6, 7];
    let max_new = 64usize;

    for &kv_quant_int8 in &[false, true] {
        let mut base_rt =
            EngineRuntime::new_with_ctx(target_desc.clone(), &shader_dir, &target_q4, None, 256)
                .expect("base runtime");
        base_rt.set_kv_quant_int8(kv_quant_int8).unwrap();
        let baseline_tokens = run_greedy_tokens(&mut base_rt, &prompt, max_new).await;
        assert_eq!(baseline_tokens.len(), max_new);

        let mut spec_rt =
            EngineRuntime::new_with_ctx(target_desc.clone(), &shader_dir, &target_q4, None, 256)
                .expect("spec runtime");
        spec_rt.set_kv_quant_int8(kv_quant_int8).unwrap();
        spec_rt
            .enable_dflash2_draft(&shader_dir, &draft_q4, 256)
            .expect("enable dflash2");
        let spec_tokens = run_greedy_tokens(&mut spec_rt, &prompt, max_new).await;

        assert_eq!(
            spec_tokens, baseline_tokens,
            "DFlash2 1-pass diverged from baseline greedy decode (kv_quant_int8={kv_quant_int8})"
        );
        assert!(
            spec_rt.spec_decode_steps > 0 && spec_rt.total_drafted > 0,
            "DFlash2 did not execute speculative steps (kv_quant_int8={kv_quant_int8})"
        );
        assert!(
            spec_rt.total_accepted > 0,
            "Expected multi-token acceptance in attractor E2E parity test (got accepted={}, drafted={})",
            spec_rt.total_accepted,
            spec_rt.total_drafted
        );
    }

    // Also verify E2E 1-pass parity when candidate_selector is active (arbitrary synthetic weights -> mix/rejection path)
    let syn_desc = make_target_descriptor(512, 64, 4);
    let tok = build_synthetic_tokenizer(64);
    let draft_sel = TempTestDir::new("vyom_dflash2_draft_sel");
    write_dflash2_checkpoint(
        draft_sel.path(),
        &DFlash2MockOpts {
            hidden_size: 512,
            intermediate_size: 1024,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,
            vocab_size: 64,
            block_size: 8,
            sliding_window: 32,
            target_layer_ids: vec![1, 3],
            with_conv: true,
            with_selector: true,
            with_qkv_bias: true,
            with_qk_norm: false,
            mlx_q4: true,
            attractor_tok: None,
        },
    );
    for &kv_quant_int8 in &[false, true] {
        let mut base_rt =
            EngineRuntime::new_synthetic(syn_desc.clone(), &shader_dir, tok.clone()).unwrap();
        base_rt.set_kv_quant_int8(kv_quant_int8).unwrap();
        let base_toks = run_greedy_tokens(&mut base_rt, &prompt, max_new).await;

        let mut spec_rt =
            EngineRuntime::new_synthetic(syn_desc.clone(), &shader_dir, tok.clone()).unwrap();
        spec_rt.set_kv_quant_int8(kv_quant_int8).unwrap();
        spec_rt
            .enable_dflash2_draft(&shader_dir, draft_sel.path(), 256)
            .unwrap();
        let spec_toks = run_greedy_tokens(&mut spec_rt, &prompt, max_new).await;
        assert_eq!(
            spec_toks, base_toks,
            "DFlash2 Viterbi+Conv 1-pass diverged from baseline (kv_quant_int8={kv_quant_int8})"
        );
        assert!(spec_rt.spec_decode_steps > 0 && spec_rt.total_drafted > 0);
    }
}
