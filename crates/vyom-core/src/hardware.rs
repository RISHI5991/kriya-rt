//! Universal Apple Silicon Hardware Profiler & Auto-Tuner (M1 → M5, Air → Ultra).
//!
//! Dynamically configures SIMD matrix paths, Split-K thresholds, ANE offload,
//! and PowerInfer hot/cold expert budgets based on exact chip capabilities.

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn sysctlbyname(
        name: *const std::os::raw::c_char,
        oldp: *mut std::ffi::c_void,
        oldlenp: *mut usize,
        newp: *const std::ffi::c_void,
        newlen: usize,
    ) -> std::os::raw::c_int;
}

/// Queries actual macOS Unified Memory (`hw.memsize` via `sysctlbyname`) in bytes.
/// Falls back to 16 GiB only if `sysctlbyname` fails or on non-macOS targets.
pub fn detect_host_unified_memory_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut mem_bytes: u64 = 0;
        let mut size = std::mem::size_of::<u64>();
        let key = b"hw.memsize\0";
        let rc = unsafe {
            sysctlbyname(
                key.as_ptr() as *const std::os::raw::c_char,
                (&mut mem_bytes as *mut u64).cast(),
                &mut size,
                std::ptr::null(),
                0,
            )
        };
        if rc == 0 && size == std::mem::size_of::<u64>() && mem_bytes > 0 {
            return mem_bytes;
        }
    }
    16 * 1024 * 1024 * 1024
}

/// Apple GPU family classification spanning M1 through M5.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AppleGpuFamily {
    /// M1 / M1 Pro / M1 Max / M1 Ultra (FP16 simdgroup_matrix, no native BF16)
    Apple7,
    /// M2 / M2 Pro / M2 Max / M2 Ultra (Native BF16 + SIMD shift/fill)
    Apple8,
    /// M3 & M4 series (Dynamic Caching + 64-bit Atomics)
    Apple9,
    /// M5 series (Metal 4 Neural Accelerators / Tensor Ops)
    Apple10,
}

/// Mac hardware form factor determining GPU core count and thermal envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MacFormFactor {
    /// 8-10 GPU cores, passive/light cooling, 100-153 GB/s bandwidth
    AirOrBase,
    /// 14-20 GPU cores, active cooling, 200-273 GB/s bandwidth
    Pro,
    /// 30-40 GPU cores, 400-546 GB/s bandwidth
    Max,
    /// 60-80 GPU cores, 800+ GB/s bandwidth
    Ultra,
}

/// Detected hardware capabilities for the current Apple Silicon chip.
#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub chip_name: String,
    pub gpu_family: AppleGpuFamily,
    pub form_factor: MacFormFactor,
    pub gpu_core_count: u32,
    pub unified_memory_bytes: u64,
    pub max_working_set_bytes: u64,
    pub supports_native_bf16: bool,
    pub supports_dynamic_caching: bool,
    pub supports_metal4_tensor_ops: bool,
}

/// Tuned execution policy generated from hardware profiling and model size analysis.
#[derive(Debug, Clone)]
pub struct TunedExecutionPolicy {
    pub use_bf16_kernels: bool,
    pub use_metal4_tensor_prefill: bool,
    pub prefill_chunk_size: u32,
    pub decode_amortize_steps: u32,
    pub gqa_split_k_threshold: u32,
    pub gqa_split_k_partitions: u32,
    /// Fraction of MoE experts pinned in wired GPU memory (1.0 = all in GPU, <1.0 = PowerInfer CPU-GPU hybrid)
    pub gpu_hot_expert_ratio: f32,
    pub compress_kv_cache_q4: bool,
    /// When true, streams layer weights asynchronously from SSD via double-buffered GPU layer slots.
    pub enable_layer_streaming: bool,
}

impl HardwareProfile {
    /// Constructs a hardware profile from detected chip properties.
    pub fn detect(
        chip_name: &str,
        gpu_family: AppleGpuFamily,
        gpu_core_count: u32,
        unified_memory_bytes: u64,
    ) -> Self {
        let form_factor = match gpu_core_count {
            0..=12 => MacFormFactor::AirOrBase,
            13..=24 => MacFormFactor::Pro,
            25..=48 => MacFormFactor::Max,
            _ => MacFormFactor::Ultra,
        };

        // Reserve 20% on Air/Base or 12% on Pro/Max/Ultra for macOS WindowServer & OS overhead
        let usable_ratio = match form_factor {
            MacFormFactor::AirOrBase => 0.80,
            _ => 0.88,
        };
        let max_working_set_bytes = (unified_memory_bytes as f64 * usable_ratio) as u64;

        Self {
            chip_name: chip_name.to_string(),
            gpu_family,
            form_factor,
            gpu_core_count,
            unified_memory_bytes,
            max_working_set_bytes,
            supports_native_bf16: gpu_family >= AppleGpuFamily::Apple8,
            supports_dynamic_caching: gpu_family >= AppleGpuFamily::Apple9,
            supports_metal4_tensor_ops: gpu_family >= AppleGpuFamily::Apple10,
        }
    }

    /// Auto-detects hardware profile and GPU family from chip name string (e.g. from `Device::name()`).
    pub fn detect_from_chip_name(chip_name: &str, unified_memory_bytes: u64) -> Self {
        let (gpu_family, gpu_core_count) = if chip_name.contains("M1") {
            if chip_name.contains("Ultra") {
                (AppleGpuFamily::Apple7, 64)
            } else if chip_name.contains("Max") {
                (AppleGpuFamily::Apple7, 32)
            } else if chip_name.contains("Pro") {
                (AppleGpuFamily::Apple7, 16)
            } else {
                (AppleGpuFamily::Apple7, 8)
            }
        } else if chip_name.contains("M2") {
            if chip_name.contains("Ultra") {
                (AppleGpuFamily::Apple8, 76)
            } else if chip_name.contains("Max") {
                (AppleGpuFamily::Apple8, 38)
            } else if chip_name.contains("Pro") {
                (AppleGpuFamily::Apple8, 19)
            } else {
                (AppleGpuFamily::Apple8, 10)
            }
        } else if chip_name.contains("M3") || chip_name.contains("M4") {
            if chip_name.contains("Ultra") {
                (AppleGpuFamily::Apple9, 80)
            } else if chip_name.contains("Max") {
                (AppleGpuFamily::Apple9, 40)
            } else if chip_name.contains("Pro") {
                (AppleGpuFamily::Apple9, 18)
            } else {
                (AppleGpuFamily::Apple9, 10)
            }
        } else {
            (AppleGpuFamily::Apple8, 10)
        };

        Self::detect(chip_name, gpu_family, gpu_core_count, unified_memory_bytes)
    }

    /// Generates an optimal execution policy for any combination of Mac hardware and model size.
    pub fn tune_for_model(&self, model_weight_bytes: u64) -> TunedExecutionPolicy {
        // On Max/Ultra (40-80 cores), trigger Split-K attention much earlier (4K context)
        // so all GPU cores participate in single-sequence decoding.
        let (gqa_split_k_threshold, gqa_split_k_partitions) = match self.form_factor {
            MacFormFactor::AirOrBase => (32_768, 4),
            MacFormFactor::Pro => (16_384, 8),
            MacFormFactor::Max => (8_192, 16),
            MacFormFactor::Ultra => (4_096, 32),
        };

        // Bounded prefill chunk size keeps intermediate activations inside L2/SLC cache
        let prefill_chunk_size = match self.form_factor {
            MacFormFactor::AirOrBase => 512,
            MacFormFactor::Pro => 1024,
            MacFormFactor::Max | MacFormFactor::Ultra => 2048,
        };

        // If the model weights exceed 75% of the safe GPU working set (e.g., running a 26B/35B
        // MoE model on a 16GB/24GB MacBook Air), activate PowerInfer hot/cold expert splitting
        // and FlexGen 4-bit KV cache compression.
        let memory_budget_after_kv = (self.max_working_set_bytes as f64 * 0.82) as u64;
        let enable_layer_streaming = model_weight_bytes > memory_budget_after_kv;
        let (gpu_hot_expert_ratio, compress_kv_cache_q4) = if enable_layer_streaming {
            let ratio =
                (memory_budget_after_kv as f32 / model_weight_bytes as f32).clamp(0.25, 0.95);
            (ratio, true)
        } else {
            (1.0, false)
        };

        TunedExecutionPolicy {
            use_bf16_kernels: self.supports_native_bf16,
            use_metal4_tensor_prefill: self.supports_metal4_tensor_ops,
            prefill_chunk_size,
            decode_amortize_steps: if self.form_factor == MacFormFactor::AirOrBase {
                2
            } else {
                4
            },
            gqa_split_k_threshold,
            gqa_split_k_partitions,
            gpu_hot_expert_ratio,
            compress_kv_cache_q4,
            enable_layer_streaming,
        }
    }
}

/// Default tokens per physical KV block.
pub const DEFAULT_KV_BLOCK_TOKENS: u32 = 16;

/// Minimum physical KV blocks required so at least 1024 tokens fit safely.
pub const MIN_KV_BLOCKS: u32 = 64;

/// Default maximum context ceiling (tokens) when `--max-context` / `--ctx-size` is omitted.
pub const DEFAULT_AUTO_MAX_CONTEXT_TOKENS: u32 = 32_768;

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const GIB: u64 = 1024 * MIB;
const TIB: u64 = 1024 * GIB;

/// Parses human-readable byte sizes such as `"6G"`, `"4096M"`, `"8192"`, `"32K"`, or `"1.5GiB"`.
///
/// Suffixes (`K`/`KB`/`KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB`, `T`/`TB`/`TiB`) use binary powers
/// of `1024` matching Apple Silicon unified memory conventions. `"0"` parses cleanly to `0`.
pub fn parse_byte_size(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("byte size cannot be empty".into());
    }

    let split_idx = trimmed
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(trimmed.len());
    let (num_str, suffix_str) = trimmed.split_at(split_idx);
    if num_str.is_empty() || num_str == "." {
        return Err(format!("invalid numeric byte size '{raw}'"));
    }

    let suffix = suffix_str.trim().to_ascii_lowercase();
    let mult: u64 = match suffix.as_str() {
        "" | "b" => 1,
        "k" | "kb" | "kib" => KIB,
        "m" | "mb" | "mib" => MIB,
        "g" | "gb" | "gib" => GIB,
        "t" | "tb" | "tib" => TIB,
        _ => {
            return Err(format!(
                "unsupported size suffix '{suffix_str}' in '{raw}' (expected B, K, M, G, or T)"
            ));
        }
    };

    if num_str.contains('.') {
        if num_str.matches('.').count() > 1 {
            return Err(format!("invalid decimal byte size '{raw}'"));
        }
        let val: f64 = num_str
            .parse()
            .map_err(|_| format!("invalid decimal byte size '{raw}'"))?;
        if !val.is_finite() || val < 0.0 {
            return Err(format!("invalid byte size '{raw}'"));
        }
        let scaled = (val * (mult as f64)).round();
        if !scaled.is_finite() || scaled < 0.0 || scaled > (u64::MAX as f64) {
            return Err(format!("byte size '{raw}' overflows u64"));
        }
        Ok(scaled as u64)
    } else {
        let base: u64 = num_str
            .parse()
            .map_err(|_| format!("invalid integer byte size '{raw}'"))?;
        base.checked_mul(mult)
            .ok_or_else(|| format!("byte size '{raw}' overflows u64"))
    }
}

/// Exact KV cache payload bytes per physical block across all GQA layers,
/// accounting for BF16 (2 B/elem) vs INT8 (1 B/elem + `half` K/V scales).
pub fn kv_bytes_per_block(
    desc: &crate::descriptor::ModelArchDescriptor,
    block_size_tokens: u32,
    kv_quant_int8: bool,
) -> u64 {
    let elem_bytes = if kv_quant_int8 { 1u64 } else { 2u64 };
    let blk = block_size_tokens as u64;
    let mut total = 0u64;
    for layer in &desc.layers {
        if let crate::descriptor::SequenceMixerDescriptor::GroupedQueryAttention {
            num_kv_heads,
            head_dim,
            ..
        } = layer.seq_mixer
        {
            let kv_dim = (num_kv_heads as u64) * (head_dim as u64);
            // K + V data tensors
            total = total.saturating_add(2 * blk * kv_dim * elem_bytes);
            if kv_quant_int8 {
                // K + V per-token-per-head `half` (2 B) scales
                total = total.saturating_add(2 * blk * (num_kv_heads as u64) * 2);
            }
        }
    }
    total
}

/// Estimates static model weight bytes from descriptor tensor shapes when no checkpoint files exist.
pub fn estimate_descriptor_weight_bytes(desc: &crate::descriptor::ModelArchDescriptor) -> u64 {
    let h = desc.hidden_size as u64;
    let v = desc.vocab_size as u64;
    let mut total = desc.weight_dtype.byte_size_for_elements((v * h) as usize) as u64;
    if !desc.tie_word_embeddings {
        total =
            total.saturating_add(desc.weight_dtype.byte_size_for_elements((v * h) as usize) as u64);
    }
    total = total.saturating_add(h * 2); // final_norm BF16

    for layer in &desc.layers {
        total = total.saturating_add(h * 4); // attn_norm + ffn_norm BF16
        match layer.seq_mixer {
            crate::descriptor::SequenceMixerDescriptor::GroupedQueryAttention {
                num_q_heads,
                num_kv_heads,
                head_dim,
                ..
            } => {
                let q_dim = (num_q_heads as u64) * (head_dim as u64);
                let kv_dim = (num_kv_heads as u64) * (head_dim as u64);
                let elems = (q_dim * h) + 2 * (kv_dim * h) + (h * q_dim);
                total =
                    total.saturating_add(
                        desc.weight_dtype.byte_size_for_elements(elems as usize) as u64
                    );
                if desc.attn_output_gate.is_some() {
                    total = total.saturating_add(
                        desc.weight_dtype
                            .byte_size_for_elements(((num_q_heads as u64) * h) as usize)
                            as u64,
                    );
                }
            }
            crate::descriptor::SequenceMixerDescriptor::GatedDeltaNetRecurrence {
                num_heads,
                head_key_dim,
                head_val_dim,
                ..
            } => {
                let qkv_dim =
                    (num_heads as u64) * (2 * (head_key_dim as u64) + (head_val_dim as u64));
                let out_dim = (num_heads as u64) * (head_val_dim as u64);
                let elems = (qkv_dim * h) + (h * out_dim);
                total =
                    total.saturating_add(
                        desc.weight_dtype.byte_size_for_elements(elems as usize) as u64
                    );
            }
        }
        match layer.channel_mixer {
            crate::descriptor::ChannelMixerDescriptor::DenseMlp {
                intermediate_size, ..
            } => {
                let inter = intermediate_size as u64;
                let elems = 3 * inter * h;
                total =
                    total.saturating_add(
                        desc.weight_dtype.byte_size_for_elements(elems as usize) as u64
                    );
            }
            crate::descriptor::ChannelMixerDescriptor::SparseMoE {
                num_total_experts,
                expert_intermediate_size,
                shared_expert_intermediate_size,
                ..
            } => {
                let inter = expert_intermediate_size as u64;
                let elems = (num_total_experts as u64) * 3 * inter * h
                    + shared_expert_intermediate_size.unwrap_or(0) as u64 * 3 * h;
                total =
                    total.saturating_add(
                        desc.weight_dtype.byte_size_for_elements(elems as usize) as u64
                    );
            }
        }
    }
    total
}

/// Computes exact checkpoint weight bytes on disk from `.safetensors` shards in `checkpoint_dir`,
/// falling back to [`estimate_descriptor_weight_bytes`] if no safetensors files exist.
pub fn estimate_checkpoint_weight_bytes(
    checkpoint_dir: &std::path::Path,
    desc: &crate::descriptor::ModelArchDescriptor,
) -> u64 {
    let index_path = checkpoint_dir.join("model.safetensors.index.json");
    if index_path.is_file()
        && let Ok(bytes) = std::fs::read(&index_path)
        && let Ok(index) =
            serde_json::from_slice::<crate::safetensors_loader::SafetensorsIndexJson>(&bytes)
    {
        let unique: std::collections::BTreeSet<String> = index.weight_map.into_values().collect();
        let sum: u64 = unique
            .into_iter()
            .filter_map(|shard| std::fs::metadata(checkpoint_dir.join(shard)).ok())
            .map(|m| m.len())
            .sum();
        if sum > 0 {
            return sum;
        }
    }

    let single = checkpoint_dir.join("model.safetensors");
    if let Ok(meta) = std::fs::metadata(&single)
        && meta.len() > 0
    {
        return meta.len();
    }

    if let Ok(entries) = std::fs::read_dir(checkpoint_dir) {
        let sum: u64 = entries
            .flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .filter_map(|e| e.metadata().ok())
            .map(|m| m.len())
            .sum();
        if sum > 0 {
            return sum;
        }
    }

    estimate_descriptor_weight_bytes(desc)
}

/// Inputs to [`MemoryBudgetPlan::plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudgetInputs {
    pub host_unified_memory_bytes: u64,
    pub recommended_working_set_bytes: u64,
    pub model_weight_bytes: u64,
    pub draft_weight_bytes: u64,
    pub scratch_bytes: u64,
    pub kv_bytes_per_block: u64,
    pub kv_quant_int8: bool,
    pub max_memory_override: Option<u64>,
    pub max_context_override: Option<u32>,
}

/// Elastic 8–24 GB Apple Silicon Working-Set Memory Plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryBudgetPlan {
    pub host_unified_memory_bytes: u64,
    pub recommended_working_set_bytes: u64,
    pub min_os_headroom_bytes: u64,
    pub effective_budget_bytes: u64,
    pub model_weight_bytes: u64,
    pub draft_weight_bytes: u64,
    pub scratch_bytes: u64,
    pub kv_bytes_per_block: u64,
    pub kv_quant_int8: bool,
    pub num_kv_blocks: u32,
    pub max_context_tokens: u32,
    pub kv_pool_bytes: u64,
    pub total_planned_bytes: u64,
    pub headroom_bytes: u64,
}

impl MemoryBudgetPlan {
    /// Minimum OS headroom reserved per unified-memory tier:
    /// - `<= 8 GiB`: `1.5 GiB`
    /// - `16–20 GiB` (covers 16 GB & 18 GB Macs): `2.5 GiB`
    /// - `24+ GB`: `3.0 GiB`
    #[inline]
    pub const fn min_os_headroom_for_host(host_unified_memory_bytes: u64) -> u64 {
        if host_unified_memory_bytes <= 8 * GIB {
            GIB + (GIB / 2) // 1.5 GiB
        } else if host_unified_memory_bytes <= 20 * GIB {
            2 * GIB + (GIB / 2) // 2.5 GiB
        } else {
            3 * GIB // 3.0 GiB
        }
    }

    /// Computes a fail-closed working-set budget and auto-sizes `num_kv_blocks`
    /// between `MIN_KV_BLOCKS` (64) and `max_context.div_ceil(16)`.
    pub fn plan(inputs: &MemoryBudgetInputs) -> Result<Self, String> {
        let min_os_headroom_bytes =
            Self::min_os_headroom_for_host(inputs.host_unified_memory_bytes);
        let host_usable = inputs
            .host_unified_memory_bytes
            .saturating_sub(min_os_headroom_bytes);
        let physical_budget = if inputs.recommended_working_set_bytes > 0 {
            host_usable.min(inputs.recommended_working_set_bytes)
        } else {
            host_usable
        };
        let effective_budget_bytes = match inputs.max_memory_override {
            Some(user_cap) => physical_budget.min(user_cap),
            None => physical_budget,
        };

        let fixed_bytes = inputs
            .model_weight_bytes
            .saturating_add(inputs.draft_weight_bytes)
            .saturating_add(inputs.scratch_bytes);
        let min_kv_bytes = (MIN_KV_BLOCKS as u64).saturating_mul(inputs.kv_bytes_per_block);
        let min_required_bytes = fixed_bytes.saturating_add(min_kv_bytes);

        if min_required_bytes > effective_budget_bytes {
            let deficit = min_required_bytes - effective_budget_bytes;
            let kv_label = if inputs.kv_quant_int8 { "INT8" } else { "BF16" };
            let cap_source = if let Some(user_cap) = inputs.max_memory_override
                && user_cap <= physical_budget
            {
                format!("--max-memory ({:.2} GiB)", user_cap as f64 / GIB as f64)
            } else {
                format!(
                    "physical safe budget ({:.2} GiB; host {:.2} GiB minus {:.2} GiB OS headroom, Metal working set {:.2} GiB)",
                    physical_budget as f64 / GIB as f64,
                    inputs.host_unified_memory_bytes as f64 / GIB as f64,
                    min_os_headroom_bytes as f64 / GIB as f64,
                    inputs.recommended_working_set_bytes as f64 / GIB as f64,
                )
            };
            return Err(format!(
                "Insufficient memory budget for minimum {} context ({} KV blocks, {}): \
                 required {:.2} GiB (weights {:.2} GiB + draft {:.2} GiB + scratch {:.0} MiB + min KV {:.2} GiB) \
                 exceeds effective budget {:.2} GiB from {} by {:.2} GiB. \
                 Try enabling `--kv-quant int8`, raising `--max-memory`, or using a smaller model.",
                MIN_KV_BLOCKS * DEFAULT_KV_BLOCK_TOKENS,
                MIN_KV_BLOCKS,
                kv_label,
                min_required_bytes as f64 / GIB as f64,
                inputs.model_weight_bytes as f64 / GIB as f64,
                inputs.draft_weight_bytes as f64 / GIB as f64,
                inputs.scratch_bytes as f64 / MIB as f64,
                min_kv_bytes as f64 / GIB as f64,
                effective_budget_bytes as f64 / GIB as f64,
                cap_source,
                deficit as f64 / GIB as f64,
            ));
        }

        let max_ctx = inputs
            .max_context_override
            .unwrap_or(DEFAULT_AUTO_MAX_CONTEXT_TOKENS);
        let ceiling_blocks = max_ctx.div_ceil(DEFAULT_KV_BLOCK_TOKENS).max(MIN_KV_BLOCKS);

        let remaining_for_kv = effective_budget_bytes - fixed_bytes;
        let num_kv_blocks = match remaining_for_kv.checked_div(inputs.kv_bytes_per_block) {
            Some(fitting_blocks) => fitting_blocks
                .min(ceiling_blocks as u64)
                .clamp(MIN_KV_BLOCKS as u64, u32::MAX as u64)
                as u32,
            None => ceiling_blocks,
        };

        let max_context_tokens = num_kv_blocks.saturating_mul(DEFAULT_KV_BLOCK_TOKENS);
        let kv_pool_bytes = (num_kv_blocks as u64).saturating_mul(inputs.kv_bytes_per_block);
        let total_planned_bytes = fixed_bytes.saturating_add(kv_pool_bytes);
        let headroom_bytes = inputs
            .host_unified_memory_bytes
            .saturating_sub(total_planned_bytes);

        Ok(Self {
            host_unified_memory_bytes: inputs.host_unified_memory_bytes,
            recommended_working_set_bytes: inputs.recommended_working_set_bytes,
            min_os_headroom_bytes,
            effective_budget_bytes,
            model_weight_bytes: inputs.model_weight_bytes,
            draft_weight_bytes: inputs.draft_weight_bytes,
            scratch_bytes: inputs.scratch_bytes,
            kv_bytes_per_block: inputs.kv_bytes_per_block,
            kv_quant_int8: inputs.kv_quant_int8,
            num_kv_blocks,
            max_context_tokens,
            kv_pool_bytes,
            total_planned_bytes,
            headroom_bytes,
        })
    }

    /// Concise 1-line startup memory plan summary.
    pub fn summary_line(&self) -> String {
        let kv_fmt = if self.kv_quant_int8 { "INT8" } else { "BF16" };
        let scratch_mib = self.scratch_bytes.div_ceil(MIB);
        format!(
            "[Vyom MemoryPlan] Weights: {:.2} GiB | Draft: {:.2} GiB | Scratch: {} MiB | KV Pool: {} blocks ({} tok, {}) | Headroom: {:.2} GiB",
            self.model_weight_bytes as f64 / GIB as f64,
            self.draft_weight_bytes as f64 / GIB as f64,
            scratch_mib,
            self.num_kv_blocks,
            self.max_context_tokens,
            kv_fmt,
            self.headroom_bytes as f64 / GIB as f64,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_m1_air_profile() {
        let profile = HardwareProfile::detect(
            "Apple M1",
            AppleGpuFamily::Apple7,
            8,
            8 * 1024 * 1024 * 1024, // 8 GB
        );
        assert_eq!(profile.form_factor, MacFormFactor::AirOrBase);
        assert!(!profile.supports_native_bf16);
        assert!(!profile.supports_dynamic_caching);
        assert!(!profile.supports_metal4_tensor_ops);

        let policy = profile.tune_for_model(4 * 1024 * 1024 * 1024); // 4 GB model
        assert!(!policy.use_bf16_kernels);
        assert_eq!(policy.prefill_chunk_size, 512);
        assert_eq!(policy.decode_amortize_steps, 2);
        assert_eq!(policy.gqa_split_k_threshold, 32_768);
    }

    #[test]
    fn test_m4_max_profile() {
        let profile = HardwareProfile::detect(
            "Apple M4 Max",
            AppleGpuFamily::Apple9,
            40,
            128 * 1024 * 1024 * 1024, // 128 GB
        );
        assert_eq!(profile.form_factor, MacFormFactor::Max);
        assert!(profile.supports_native_bf16);
        assert!(profile.supports_dynamic_caching);
        assert!(!profile.supports_metal4_tensor_ops);

        let policy = profile.tune_for_model(20 * 1024 * 1024 * 1024); // 20 GB model
        assert!(policy.use_bf16_kernels);
        assert_eq!(policy.prefill_chunk_size, 2048);
        assert_eq!(policy.decode_amortize_steps, 4);
        assert_eq!(policy.gqa_split_k_threshold, 8_192);
        assert_eq!(policy.gpu_hot_expert_ratio, 1.0);
        assert!(!policy.compress_kv_cache_q4);
    }

    #[test]
    fn test_memory_pressure_triggers_hybrid() {
        let profile = HardwareProfile::detect(
            "Apple M2 Air",
            AppleGpuFamily::Apple8,
            10,
            16 * 1024 * 1024 * 1024, // 16 GB
        );
        // Model weights larger than usable GPU budget
        let policy = profile.tune_for_model(14 * 1024 * 1024 * 1024); // 14 GB model
        assert!(policy.gpu_hot_expert_ratio < 1.0);
        assert!(policy.compress_kv_cache_q4);
    }

    #[test]
    fn test_detect_from_chip_name_apple7_m1() {
        let profile = HardwareProfile::detect_from_chip_name("Apple M1", 8 * 1024 * 1024 * 1024);
        assert_eq!(profile.gpu_family, AppleGpuFamily::Apple7);
        assert_eq!(profile.gpu_core_count, 8);
        assert!(!profile.supports_native_bf16);

        let policy = profile.tune_for_model(2 * 1024 * 1024 * 1024);
        assert!(
            !policy.use_bf16_kernels,
            "M1 must NOT use BF16 kernels (native FP16 required)"
        );
    }

    #[test]
    fn test_detect_from_chip_name_apple9_m4() {
        let profile =
            HardwareProfile::detect_from_chip_name("Apple M4 Max", 64 * 1024 * 1024 * 1024);
        assert_eq!(profile.gpu_family, AppleGpuFamily::Apple9);
        assert_eq!(profile.gpu_core_count, 40);
        assert!(profile.supports_native_bf16);
    }

    #[test]
    fn test_detect_host_unified_memory_bytes_reasonable() {
        let mem = super::detect_host_unified_memory_bytes();
        assert!(
            mem >= 4 * 1024 * 1024 * 1024,
            "Expected >= 4 GB unified memory, got {mem}"
        );
    }

    #[test]
    fn test_parse_byte_size_variants() {
        assert_eq!(parse_byte_size("6G").unwrap(), 6 * GIB);
        assert_eq!(parse_byte_size("6g").unwrap(), 6 * GIB);
        assert_eq!(parse_byte_size("6GiB").unwrap(), 6 * GIB);
        assert_eq!(parse_byte_size("4096M").unwrap(), 4096 * MIB);
        assert_eq!(parse_byte_size("4096mb").unwrap(), 4096 * MIB);
        assert_eq!(parse_byte_size("8192").unwrap(), 8192);
        assert_eq!(parse_byte_size("32K").unwrap(), 32 * KIB);
        assert_eq!(parse_byte_size("1.5G").unwrap(), GIB + GIB / 2);
        assert_eq!(parse_byte_size("0").unwrap(), 0);
        assert_eq!(parse_byte_size(" 2T ").unwrap(), 2 * TIB);
        assert!(parse_byte_size("").is_err());
        assert!(parse_byte_size("-4G").is_err());
        assert!(parse_byte_size("10X").is_err());
        assert!(parse_byte_size("abc").is_err());
    }

    #[test]
    fn test_kv_bytes_per_block_bf16_vs_int8() {
        let desc = crate::descriptor::ModelArchDescriptor::spark_x2_6_4b();
        // 36 GQA layers * (4 kv_heads * 256 head_dim) = 1024 kv_dim per layer
        // BF16: 36 * 2(K+V) * 16 * 1024 * 2 = 2_359_296 B
        let bf16_bpb = kv_bytes_per_block(&desc, 16, false);
        assert_eq!(bf16_bpb, 36 * 2 * 16 * 1024 * 2);

        // INT8: data = 36 * 2 * 16 * 1024 * 1 + scales = 36 * 2 * 16 * 4 * 2
        let int8_bpb = kv_bytes_per_block(&desc, 16, true);
        assert_eq!(int8_bpb, (36 * 2 * 16 * 1024) + (36 * 2 * 16 * 4 * 2));
        assert!(int8_bpb < bf16_bpb * 55 / 100);
    }

    #[test]
    fn test_memory_budget_plan_8gb_int8_vs_bf16() {
        let desc = crate::descriptor::ModelArchDescriptor::spark_x2_6_4b();
        let host_8g = 8 * GIB;
        let rec_ws = 5_726 * MIB; // typical macOS 8 GB Metal recommendedMaxWorkingSetSize
        let weights = 3 * GIB + 512 * MIB; // 3.5 GiB model weights
        let scratch = 256 * MIB;

        let bf16_plan = MemoryBudgetPlan::plan(&MemoryBudgetInputs {
            host_unified_memory_bytes: host_8g,
            recommended_working_set_bytes: rec_ws,
            model_weight_bytes: weights,
            draft_weight_bytes: 0,
            scratch_bytes: scratch,
            kv_bytes_per_block: kv_bytes_per_block(&desc, 16, false),
            kv_quant_int8: false,
            max_memory_override: None,
            max_context_override: None,
        })
        .expect("8 GB BF16 plan should fit >= 64 blocks");

        let int8_plan = MemoryBudgetPlan::plan(&MemoryBudgetInputs {
            host_unified_memory_bytes: host_8g,
            recommended_working_set_bytes: rec_ws,
            model_weight_bytes: weights,
            draft_weight_bytes: 0,
            scratch_bytes: scratch,
            kv_bytes_per_block: kv_bytes_per_block(&desc, 16, true),
            kv_quant_int8: true,
            max_memory_override: None,
            max_context_override: None,
        })
        .expect("8 GB INT8 plan should fit ~2x context");

        assert!(bf16_plan.min_os_headroom_bytes >= GIB + GIB / 2);
        assert!(bf16_plan.headroom_bytes >= GIB + GIB / 2);
        assert!(int8_plan.headroom_bytes >= GIB + GIB / 2);
        assert!(bf16_plan.num_kv_blocks >= MIN_KV_BLOCKS);
        assert!(
            int8_plan.num_kv_blocks >= (bf16_plan.num_kv_blocks * 19) / 10,
            "INT8 should unlock ~2x context on 8 GB Macs (bf16={}, int8={})",
            bf16_plan.num_kv_blocks,
            int8_plan.num_kv_blocks
        );
        let summary = int8_plan.summary_line();
        assert!(summary.contains("[Vyom MemoryPlan]"));
        assert!(summary.contains("INT8"));
    }

    #[test]
    fn test_memory_budget_plan_16gb_and_24gb_profiles_with_overrides() {
        let desc = crate::descriptor::ModelArchDescriptor::llama_3_2_3b();
        let bpb = kv_bytes_per_block(&desc, 16, false);

        // 16 GB Mac reserves >= 2.5 GiB OS headroom and hits full 32K ceiling cleanly
        let plan_16g = MemoryBudgetPlan::plan(&MemoryBudgetInputs {
            host_unified_memory_bytes: 16 * GIB,
            recommended_working_set_bytes: 14 * GIB,
            model_weight_bytes: 2 * GIB + 300 * MIB,
            draft_weight_bytes: 200 * MIB,
            scratch_bytes: 200 * MIB,
            kv_bytes_per_block: bpb,
            kv_quant_int8: false,
            max_memory_override: None,
            max_context_override: None,
        })
        .unwrap();
        assert_eq!(plan_16g.min_os_headroom_bytes, 2 * GIB + GIB / 2);
        assert_eq!(plan_16g.num_kv_blocks, 32_768 / 16);
        assert!(plan_16g.headroom_bytes >= 2 * GIB + GIB / 2);

        // 24 GB Mac reserves >= 3.0 GiB OS headroom; --max-memory 6G caps effective budget
        let plan_24g_capped = MemoryBudgetPlan::plan(&MemoryBudgetInputs {
            host_unified_memory_bytes: 24 * GIB,
            recommended_working_set_bytes: 22 * GIB,
            model_weight_bytes: 4 * GIB,
            draft_weight_bytes: 0,
            scratch_bytes: 256 * MIB,
            kv_bytes_per_block: bpb,
            kv_quant_int8: false,
            max_memory_override: Some(6 * GIB),
            max_context_override: Some(16_384),
        })
        .unwrap();
        assert_eq!(plan_24g_capped.min_os_headroom_bytes, 3 * GIB);
        assert_eq!(plan_24g_capped.effective_budget_bytes, 6 * GIB);
        assert!(plan_24g_capped.total_planned_bytes <= 6 * GIB);
        assert!(plan_24g_capped.num_kv_blocks >= MIN_KV_BLOCKS);
        assert!(plan_24g_capped.num_kv_blocks <= 16_384 / 16);
    }

    #[test]
    fn test_memory_budget_plan_fails_closed_when_budget_too_small() {
        let desc = crate::descriptor::ModelArchDescriptor::spark_x2_6_4b();
        let bpb = kv_bytes_per_block(&desc, 16, false);

        // Explicit --max-memory override too small for weights + 64 blocks
        let err = MemoryBudgetPlan::plan(&MemoryBudgetInputs {
            host_unified_memory_bytes: 16 * GIB,
            recommended_working_set_bytes: 14 * GIB,
            model_weight_bytes: 2 * GIB + 512 * MIB,
            draft_weight_bytes: 0,
            scratch_bytes: 128 * MIB,
            kv_bytes_per_block: bpb,
            kv_quant_int8: false,
            max_memory_override: Some(2 * GIB),
            max_context_override: None,
        })
        .unwrap_err();
        assert!(err.contains("--max-memory"));
        assert!(err.contains("Insufficient memory budget"));
        assert!(err.contains("64 KV blocks"));

        // Physical budget too small on 8 GB Mac for an oversized 7 GiB model
        let phys_err = MemoryBudgetPlan::plan(&MemoryBudgetInputs {
            host_unified_memory_bytes: 8 * GIB,
            recommended_working_set_bytes: 5_726 * MIB,
            model_weight_bytes: 7 * GIB,
            draft_weight_bytes: 0,
            scratch_bytes: 256 * MIB,
            kv_bytes_per_block: bpb,
            kv_quant_int8: false,
            max_memory_override: None,
            max_context_override: None,
        })
        .unwrap_err();
        assert!(phys_err.contains("physical safe budget"));
    }
}
