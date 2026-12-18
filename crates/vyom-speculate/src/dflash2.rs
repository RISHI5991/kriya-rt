//! DFlash 2 Block-Diffusion Speculative Draft Configuration & Viterbi Candidate Path Selector.
//!
//! Supports Apache-2.0 `incoai/*-DFlash2` and `mlx-community/*-DFlash2-4bit` configurations
//! with strict fail-closed validation against the target `ModelArchDescriptor`.

use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;
use vyom_core::descriptor::{
    ActivationVariant, AttentionMaskVariant, ChannelMixerDescriptor, LayerDescriptor,
    ModelArchDescriptor, NormVariant, PhaseRoutingPolicy, PositionalEncoding,
    SequenceMixerDescriptor,
};
use vyom_core::quantizer::bf16_bits_to_f32;
use vyom_core::tensor::DType;

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum DFlash2Error {
    #[error("Failed to read DFlash2 config: {0}")]
    Io(String),
    #[error("Invalid DFlash2 config.json: {0}")]
    InvalidConfig(String),
    #[error("DFlash2 draft model incompatible with target model: {0}")]
    TargetMismatch(String),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DFlash2SubConfig {
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    #[serde(default = "default_conv_group_size")]
    pub conv_group_size: usize,
    #[serde(default = "default_conv_kernel_size")]
    pub conv_kernel_size: usize,
    pub mask_token_id: u32,
    #[serde(default = "default_selector_rank")]
    pub selector_rank: usize,
    #[serde(default = "default_selector_top_k")]
    pub selector_top_k: usize,
    #[serde(default)]
    pub target_layer_ids: Vec<usize>,
    #[serde(default)]
    pub use_swa: Option<bool>,
    #[serde(default)]
    pub swa_window_size: Option<u32>,
    #[serde(default)]
    pub sliding_window: Option<u32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DFlash2Config {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default = "default_model_type")]
    pub model_type: String,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_hidden_layers: u32,
    pub num_attention_heads: u32,
    #[serde(default)]
    pub num_key_value_heads: Option<u32>,
    #[serde(default)]
    pub head_dim: Option<u32>,
    #[serde(default)]
    pub hidden_act: Option<String>,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: u32,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub is_causal: Option<bool>,
    #[serde(default)]
    pub sliding_window: Option<u32>,
    pub vocab_size: u32,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    pub dflash_config: DFlash2SubConfig,
}

fn default_model_type() -> String {
    "dflash2".to_string()
}
fn default_block_size() -> usize {
    8
}
fn default_conv_group_size() -> usize {
    16
}
fn default_conv_kernel_size() -> usize {
    2
}
fn default_selector_rank() -> usize {
    256
}
fn default_selector_top_k() -> usize {
    16
}
fn default_rms_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    1_000_000.0
}
fn default_max_pos() -> u32 {
    131_072
}

impl DFlash2Config {
    /// Parses a `DFlash2DraftModel` `config.json` strictly and validates schema invariants.
    pub fn from_config_file<P: AsRef<Path>>(path: P) -> Result<Self, DFlash2Error> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| DFlash2Error::Io(format!("{}: {e}", path.as_ref().display())))?;
        Self::from_json_bytes(&bytes)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, DFlash2Error> {
        let cfg: Self = serde_json::from_slice(bytes)
            .map_err(|e| DFlash2Error::InvalidConfig(e.to_string()))?;
        cfg.validate_self()?;
        Ok(cfg)
    }

    #[inline]
    pub fn effective_num_kv_heads(&self) -> u32 {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    #[inline]
    pub fn effective_head_dim(&self) -> u32 {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads.max(1))
    }

    #[inline]
    pub fn effective_sliding_window(&self) -> u32 {
        let raw = self
            .sliding_window
            .or(self.dflash_config.sliding_window)
            .or(self.dflash_config.swa_window_size)
            .unwrap_or(2048);
        if self.dflash_config.use_swa == Some(false) {
            0
        } else {
            raw
        }
    }

    #[inline]
    pub fn is_causal_effective(&self) -> bool {
        self.is_causal.unwrap_or(false)
    }

    pub fn validate_self(&self) -> Result<(), DFlash2Error> {
        if !self.architectures.iter().any(|a| a == "DFlash2DraftModel") {
            return Err(DFlash2Error::InvalidConfig(format!(
                "expected architecture 'DFlash2DraftModel', found {:?}",
                self.architectures
            )));
        }
        if self.hidden_size == 0 || self.vocab_size == 0 || self.num_hidden_layers == 0 {
            return Err(DFlash2Error::InvalidConfig(
                "hidden_size, vocab_size, and num_hidden_layers must be non-zero".into(),
            ));
        }
        let nqh = self.num_attention_heads;
        let nkvh = self.effective_num_kv_heads();
        let hd = self.effective_head_dim();
        if nqh == 0 || nkvh == 0 || nqh % nkvh != 0 {
            return Err(DFlash2Error::InvalidConfig(format!(
                "invalid GQA head counts: num_attention_heads={nqh}, num_key_value_heads={nkvh}"
            )));
        }
        if hd == 0 || hd % 2 != 0 {
            return Err(DFlash2Error::InvalidConfig(format!(
                "invalid head_dim={hd}; must be non-zero and even"
            )));
        }
        if self.dflash_config.block_size < 2 || self.dflash_config.block_size > 16 {
            return Err(DFlash2Error::InvalidConfig(format!(
                "dflash_config.block_size={} must be in 2..=16",
                self.dflash_config.block_size
            )));
        }
        if self.dflash_config.conv_kernel_size != 2 {
            return Err(DFlash2Error::InvalidConfig(format!(
                "dflash_config.conv_kernel_size={} is unsupported (expected 2)",
                self.dflash_config.conv_kernel_size
            )));
        }
        let g = self.dflash_config.conv_group_size;
        if g == 0 || (self.hidden_size as usize) % g != 0 {
            return Err(DFlash2Error::InvalidConfig(format!(
                "dflash_config.conv_group_size={g} must evenly divide hidden_size={}",
                self.hidden_size
            )));
        }
        if self.dflash_config.selector_top_k == 0 || self.dflash_config.selector_top_k > 16 {
            return Err(DFlash2Error::InvalidConfig(format!(
                "dflash_config.selector_top_k={} must be in 1..=16",
                self.dflash_config.selector_top_k
            )));
        }
        if self.dflash_config.selector_rank == 0 || self.dflash_config.selector_rank > 256 {
            return Err(DFlash2Error::InvalidConfig(format!(
                "dflash_config.selector_rank={} must be in 1..=256",
                self.dflash_config.selector_rank
            )));
        }
        if self.dflash_config.target_layer_ids.is_empty() {
            return Err(DFlash2Error::InvalidConfig(
                "dflash_config.target_layer_ids must not be empty".into(),
            ));
        }
        if self.dflash_config.mask_token_id >= self.vocab_size {
            return Err(DFlash2Error::InvalidConfig(format!(
                "dflash_config.mask_token_id={} exceeds vocab_size={}",
                self.dflash_config.mask_token_id, self.vocab_size
            )));
        }
        Ok(())
    }

    /// Fail-closed validation checking compatibility with the target model.
    pub fn validate_against_target(
        &self,
        target: &ModelArchDescriptor,
    ) -> Result<(), DFlash2Error> {
        self.validate_self()?;
        if self.hidden_size != target.hidden_size {
            return Err(DFlash2Error::TargetMismatch(format!(
                "draft hidden_size ({}) != target hidden_size ({})",
                self.hidden_size, target.hidden_size
            )));
        }
        if self.vocab_size != target.vocab_size {
            return Err(DFlash2Error::TargetMismatch(format!(
                "draft vocab_size ({}) != target vocab_size ({})",
                self.vocab_size, target.vocab_size
            )));
        }
        for &lid in &self.dflash_config.target_layer_ids {
            if lid >= target.layers.len() {
                return Err(DFlash2Error::TargetMismatch(format!(
                    "target_layer_ids entry {} is out of range for target with {} layers",
                    lid,
                    target.layers.len()
                )));
            }
        }
        Ok(())
    }

    /// Converts the DFlash 2 backbone configuration into a `ModelArchDescriptor` for shared kernel/RoPE helpers.
    pub fn into_arch_descriptor(&self) -> ModelArchDescriptor {
        let rms = NormVariant::RmsNorm {
            eps: self.rms_norm_eps,
            zero_centered_unit_offset: self.model_type.contains("gemma"),
        };
        let activation = match self.hidden_act.as_deref() {
            Some("gelu" | "gelu_pytorch_tanh") => ActivationVariant::GeGLU,
            Some("relu") => ActivationVariant::ReLU,
            _ => ActivationVariant::SwiGLU,
        };
        let head_dim = self.effective_head_dim();
        let num_kv_heads = self.effective_num_kv_heads();
        let swa = self.effective_sliding_window();
        let mask_variant = if swa > 0 {
            AttentionMaskVariant::SlidingWindowCausal { window_size: swa }
        } else {
            AttentionMaskVariant::Causal
        };
        let uses_qk_norm = self.model_type.contains("qwen3");
        let rotary_dim = self
            .rope_parameters
            .as_ref()
            .and_then(|v| v.get("partial_rotary_factor"))
            .or_else(|| {
                self.rope_scaling
                    .as_ref()
                    .and_then(|v| v.get("partial_rotary_factor"))
            })
            .and_then(|f| f.as_f64())
            .map(|f| (((head_dim as f32 * f as f32).round() as u32).max(2)) & !1)
            .unwrap_or(head_dim);
        let rope_scaling = self
            .rope_scaling
            .as_ref()
            .and_then(|v| v.get("factor"))
            .and_then(|f| f.as_f64())
            .map(|f| f as f32)
            .unwrap_or(1.0);

        let layers = (0..self.num_hidden_layers)
            .map(|layer_idx| LayerDescriptor {
                layer_idx,
                attn_norm: rms,
                seq_mixer: SequenceMixerDescriptor::GroupedQueryAttention {
                    num_q_heads: self.num_attention_heads,
                    num_kv_heads,
                    head_dim,
                    pos_encoding: PositionalEncoding::RoPE {
                        theta: self.rope_theta,
                        rotary_dim,
                        interleaved: false,
                        scaling_factor: rope_scaling,
                    },
                    mask_variant,
                    qk_norm: if uses_qk_norm { Some(rms) } else { None },
                    qkv_bias: self.attention_bias,
                    attn_logit_softcap: None,
                    split_k_decode_threshold: 32_768,
                },
                post_attn_norm: None,
                ffn_norm: rms,
                channel_mixer: ChannelMixerDescriptor::DenseMlp {
                    intermediate_size: self.intermediate_size,
                    activation,
                    use_bias: false,
                },
                post_ffn_norm: None,
            })
            .collect();

        ModelArchDescriptor {
            family: self.model_type.clone(),
            model_name: format!("DFlash2-{}", self.model_type),
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            max_position_embeddings: self.max_position_embeddings,
            weight_dtype: DType::Q4Group64,
            tie_word_embeddings: true,
            final_norm: rms,
            final_logit_softcap: None,
            attn_output_gate: None,
            phase_policy: PhaseRoutingPolicy::default(),
            layers,
        }
    }
}

/// Computes exact normalized log-probability top-K `(token_id, log_prob)` candidates
/// for one logit vector `[vocab_size]`.
pub fn top_k_log_probs(logits: &[f32], top_k: usize) -> Vec<(u32, f32)> {
    let k = top_k.clamp(1, 16).min(logits.len());
    if k == 0 {
        return Vec::new();
    }
    let max_val = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_val.is_finite() {
        return vec![(0, 0.0)];
    }

    let mut sum_exp = 0.0f64;
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        sum_exp += ((v - max_val) as f64).exp();
        let tid = idx as u32;
        if best.len() < k {
            best.push((tid, v));
            if best.len() == k {
                best.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            }
        } else if v > best[k - 1].1 {
            best[k - 1] = (tid, v);
            let mut pos = k - 1;
            while pos > 0 && best[pos].1 > best[pos - 1].1 {
                best.swap(pos, pos - 1);
                pos -= 1;
            }
        }
    }
    best.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let lse = max_val + (sum_exp.max(1e-12) as f32).ln();
    for item in &mut best {
        item.1 -= lse;
    }
    best
}

#[inline]
fn bilinear_codebook_score(pred_bf16: &[u16], h_proj: &[f32], succ_bf16: &[u16]) -> f32 {
    let rank = h_proj.len().min(pred_bf16.len()).min(succ_bf16.len());
    let mut sum = 0.0f32;
    for r in 0..rank {
        let a = bf16_bits_to_f32(pred_bf16[r]);
        let b = bf16_bits_to_f32(succ_bf16[r]);
        sum = a.mul_add(h_proj[r] * b, sum);
    }
    sum
}

/// Runs exact Viterbi dynamic programming over per-position top-K `(token_id, log_prob)`
/// shortlists combined with adjacent-pair bilinear transition scores:
///   `score(p, prev -> cur) = unary_log_prob(p, cur) + <pred[prev] * h_proj[p], succ[cur]>`
///
/// When codebook/projection slices are unavailable for any token, smoothly falls back
/// to unary log-probs (reducing to per-position argmax when no selector tensors exist).
pub fn viterbi_select_path<'a>(
    first_prev_tok: u32,
    unary_topk: &[Vec<(u32, f32)>],
    projected_hidden: &[Vec<f32>],
    pred_lookup: &impl Fn(u32) -> Option<&'a [u16]>,
    succ_lookup: &impl Fn(u32) -> Option<&'a [u16]>,
) -> Vec<u32> {
    let num_pos = unary_topk.len();
    if num_pos == 0 {
        return Vec::new();
    }
    if projected_hidden.len() != num_pos {
        return unary_topk
            .iter()
            .filter_map(|c| c.first().map(|&(t, _)| t))
            .collect();
    }

    let k0 = unary_topk[0].len();
    if k0 == 0 {
        return Vec::new();
    }

    let mut prev_dp = vec![f32::NEG_INFINITY; k0];
    let first_pred = pred_lookup(first_prev_tok);
    for (k, &(tok, log_p)) in unary_topk[0].iter().enumerate() {
        let trans = match (first_pred, succ_lookup(tok)) {
            (Some(pv), Some(sv)) => bilinear_codebook_score(pv, &projected_hidden[0], sv),
            _ => 0.0,
        };
        prev_dp[k] = log_p + trans;
    }

    let mut backptrs: Vec<Vec<usize>> = Vec::with_capacity(num_pos.saturating_sub(1));
    for p in 1..num_pos {
        let kp = unary_topk[p].len();
        if kp == 0 {
            return unary_topk[..p]
                .iter()
                .filter_map(|c| c.first().map(|&(t, _)| t))
                .collect();
        }
        let mut cur_dp = vec![f32::NEG_INFINITY; kp];
        let mut bp = vec![0usize; kp];
        for (k, &(cur_tok, log_p)) in unary_topk[p].iter().enumerate() {
            let cur_succ = succ_lookup(cur_tok);
            let mut best_score = f32::NEG_INFINITY;
            let mut best_prev = 0usize;
            for (pk, &(prev_tok, _)) in unary_topk[p - 1].iter().enumerate() {
                let trans = match (pred_lookup(prev_tok), cur_succ) {
                    (Some(pv), Some(sv)) => bilinear_codebook_score(pv, &projected_hidden[p], sv),
                    _ => 0.0,
                };
                let cand = prev_dp[pk] + log_p + trans;
                if cand > best_score {
                    best_score = cand;
                    best_prev = pk;
                }
            }
            cur_dp[k] = best_score;
            bp[k] = best_prev;
        }
        backptrs.push(bp);
        prev_dp = cur_dp;
    }

    let mut cur_k = prev_dp
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(idx, _)| idx)
        .unwrap_or(0);

    let mut chosen = vec![0u32; num_pos];
    for p in (0..num_pos).rev() {
        chosen[p] = unary_topk[p][cur_k].0;
        if p > 0 {
            cur_k = backptrs[p - 1][cur_k];
        }
    }
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;
    use vyom_core::quantizer::f32_to_bf16_bits;

    fn sample_config_json(hidden: u32, vocab: u32, target_layers: &[usize]) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3_dflash",
            "hidden_size": hidden,
            "intermediate_size": hidden * 2,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": hidden / 4,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "is_causal": false,
            "sliding_window": 2048,
            "vocab_size": vocab,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": vocab - 1,
                "selector_rank": 4,
                "selector_top_k": 4,
                "target_layer_ids": target_layers
            }
        }))
        .unwrap()
    }

    #[test]
    fn test_dflash2_config_rejects_mismatched_target_fail_closed() {
        let cfg = DFlash2Config::from_json_bytes(&sample_config_json(64, 1024, &[0, 1])).unwrap();
        let mut target = cfg.into_arch_descriptor();
        assert!(cfg.validate_against_target(&target).is_ok());

        target.hidden_size = 128;
        assert!(cfg.validate_against_target(&target).is_err());

        target.hidden_size = 64;
        target.vocab_size = 2048;
        assert!(cfg.validate_against_target(&target).is_err());

        target.vocab_size = 1024;
        let bad_layer_cfg =
            DFlash2Config::from_json_bytes(&sample_config_json(64, 1024, &[0, 99])).unwrap();
        assert!(bad_layer_cfg.validate_against_target(&target).is_err());
    }

    #[test]
    fn test_dflash2_viterbi_selector_matches_brute_force_and_argmax_fallback() {
        // Without selector codebooks -> reduces cleanly to per-position argmax
        let unary = vec![
            vec![(10, -0.2), (11, -0.5)],
            vec![(20, -0.1), (21, -0.3)],
            vec![(30, -0.4), (31, -0.6)],
        ];
        let h_proj = vec![vec![1.0, 1.0], vec![1.0, 1.0], vec![1.0, 1.0]];
        let none_fn = |_: u32| -> Option<&[u16]> { None };
        assert_eq!(
            viterbi_select_path(5, &unary, &h_proj, &none_fn, &none_fn),
            vec![10, 20, 30]
        );

        // With codebooks favoring coherent path 5 -> 11 -> 21 -> 31 over unary best 10 -> 20 -> 30
        let f = |v: [f32; 2]| [f32_to_bf16_bits(v[0]), f32_to_bf16_bits(v[1])];
        let mut table: std::collections::HashMap<u32, [u16; 2]> = std::collections::HashMap::new();
        table.insert(5, f([1.5, 0.0]));
        table.insert(10, f([0.0, 0.0]));
        table.insert(11, f([1.5, 0.0]));
        table.insert(20, f([0.0, 0.0]));
        table.insert(21, f([1.5, 0.0]));
        table.insert(30, f([0.0, 0.0]));
        table.insert(31, f([1.5, 0.0]));

        let lookup = |tok: u32| -> Option<&[u16]> { table.get(&tok).map(|s| &s[..]) };
        let selected = viterbi_select_path(5, &unary, &h_proj, &lookup, &lookup);

        // Brute-force verify best 3-step sequence
        let mut best_path = Vec::new();
        let mut best_score = f32::NEG_INFINITY;
        for &(t0, l0) in &unary[0] {
            let s0 =
                l0 + bilinear_codebook_score(lookup(5).unwrap(), &h_proj[0], lookup(t0).unwrap());
            for &(t1, l1) in &unary[1] {
                let s1 = s0
                    + l1
                    + bilinear_codebook_score(lookup(t0).unwrap(), &h_proj[1], lookup(t1).unwrap());
                for &(t2, l2) in &unary[2] {
                    let s2 = s1
                        + l2
                        + bilinear_codebook_score(
                            lookup(t1).unwrap(),
                            &h_proj[2],
                            lookup(t2).unwrap(),
                        );
                    if s2 > best_score {
                        best_score = s2;
                        best_path = vec![t0, t1, t2];
                    }
                }
            }
        }
        assert_eq!(selected, vec![11, 21, 31]);
        assert_eq!(selected, best_path);
    }
}
