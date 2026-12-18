//! Native Metal Execution Runtime for DFlash 2 Block-Diffusion Draft Models.
//!
//! Features:
//! - Reuses the target model's frozen `embed_tokens` and `lm_head` directly on GPU (`0 MB` duplicated vocab).
//! - Supports both auto-quantized `Q4_G64` / `BF16` checkpoints and MLX affine 4-bit / 8-bit triplets.
//! - Runs all draft transformer layers in a single Metal command buffer over `block_size` tokens.
//! - Maintains a bounded `sliding_window` ring KV cache with exact absolute-RoPE + retained-relative attention positions.
//! - Supports `GroupedDynamicCausalConv` (`dflash2_two_tap_conv_bf16`) when conv tensors are present.
//! - Uses GPU greedy sampling when `candidate_selector` weights are absent, or full logits + Viterbi DP when present.

use crate::encoder::{
    ActivationParams, DFlash2ConvParams, MetalError, MetalExecutor, ModelGpuWeights,
    QuantizedWeightFormat, RopeKvWriteParams, SamplingConfig, ScatterAcceptedKvEntry,
    ScatterAcceptedKvParams, TreeVerifyGqaParams,
};
use crate::pipeline_cache::{MetalPipelineCache, PipelineConstantsConfig};
use bytemuck::Zeroable;
use metal::{Buffer, ComputeCommandEncoderRef, Device, MTLResourceOptions, MTLSize};
use std::path::Path;
use std::sync::Arc;
use vyom_core::descriptor::{
    ActivationVariant, ChannelMixerDescriptor, ModelArchDescriptor, NormVariant,
    PositionalEncoding, SequenceMixerDescriptor,
};
use vyom_core::quantizer::bf16_bits_to_f32;
use vyom_core::safetensors_loader::ShardedCheckpointLoader;
use vyom_core::tensor::BlockQ4Group64;
use vyom_speculate::dflash2::{DFlash2Config, top_k_log_probs, viterbi_select_path};

#[derive(Clone)]
pub(crate) enum DFlashLinearWeight {
    Quantized {
        weight: Buffer,
        scales: Option<Buffer>,
        format: QuantizedWeightFormat,
    },
    Bf16(Buffer),
}

struct ConvSideWeights {
    base_kernel: Buffer, // [2, 2, H] BF16 -> 4 * H ushorts (side 0 tap 0/1, side 1 tap 0/1)
    kernel_projection: DFlashLinearWeight, // [4 * num_groups, H]
}

struct DFlash2LayerWeights {
    attn_norm: Buffer,
    ffn_norm: Buffer,
    q_proj: DFlashLinearWeight,
    k_proj: DFlashLinearWeight,
    v_proj: DFlashLinearWeight,
    qkv_proj: Option<(Buffer, Option<Buffer>, QuantizedWeightFormat)>,
    o_proj: DFlashLinearWeight,
    q_bias: Buffer,
    k_bias: Buffer,
    v_bias: Buffer,
    qkv_bias: Buffer,
    has_qkv_bias: bool,
    q_norm: Buffer,
    k_norm: Buffer,
    has_qk_norm: bool,
    gate_proj: DFlashLinearWeight,
    up_proj: DFlashLinearWeight,
    down_proj: DFlashLinearWeight,
    attention_conv: Option<ConvSideWeights>,
    mlp_conv: Option<ConvSideWeights>,
}

struct SelectorWeights {
    rank: usize,
    hidden_projection: DFlashLinearWeight, // [rank, H]
    predecessor_codebook_bf16: Buffer,     // [vocab_size, rank] BF16
    successor_codebook_bf16: Buffer,       // [vocab_size, rank] BF16
}

/// GPU-resident DFlash 2 parallel block-diffusion draft runtime.
pub struct MetalDFlash2Drafter {
    pub config: DFlash2Config,
    pub descriptor: ModelArchDescriptor,
    pipeline_cache: MetalPipelineCache,
    fc: DFlashLinearWeight,
    hidden_norm: Buffer,
    final_norm: Buffer,
    layers: Vec<DFlash2LayerWeights>,
    selector: Option<SelectorWeights>,
    _loader: Arc<ShardedCheckpointLoader>,

    // Bounded sliding-window paged ring KV cache (`[num_layers, ring_blocks, 16, kv_dim]` BF16)
    kv_cache_k_buf: Buffer,
    kv_cache_v_buf: Buffer,
    layer_kv_stride_bytes: u64,
    ring_blocks: u32,
    ctx_len: u32,
    active_req_id: Option<u64>,

    // Pre-allocated small-M (`block_size <= 16`) and context-ingestion (`<= 16`) scratch buffers
    ctx_fc_buf: Buffer,
    ctx_proj_buf: Buffer,
    ctx_k_buf: Buffer,
    ctx_v_buf: Buffer,
    ctx_positions_buf: Buffer,
    ctx_scatter_entries_buf: Buffer,
    draft_tokens_buf: Buffer,
    draft_abs_pos_buf: Buffer,
    verify_rel_pos_buf: Buffer,
    draft_tree_mask_buf: Buffer,
    page_indices_buf: Buffer,
    residual_buf: Buffer,
    norm_out_buf: Buffer,
    q_buf: Buffer,
    k_buf: Buffer,
    v_buf: Buffer,
    attn_out_buf: Buffer,
    proj_out_buf: Buffer,
    gate_buf: Buffer,
    up_buf: Buffer,
    mlp_hidden_buf: Buffer,
    conv_dyn_buf: Buffer,
    conv_tmp_buf: Buffer,
    partial_attn_out_buf: Buffer,
    partial_attn_lse_buf: Buffer,
    logits_buf: Buffer,
    sampled_token_buf: Buffer,
    sampler_partial_vals_buf: Buffer,
    sampler_partial_idxs_buf: Buffer,
    selector_proj_buf: Option<Buffer>,
    dummy_buf: Buffer,
    rope_cos_sin_table_buf: Buffer,
    rope_max_seq_len: u32,
    /// Pending newly committed target tokens waiting to be ingested into draft KV on next draft call:
    /// `(req_id, abs_start_pos_of_row_0, num_rows)` (rows live in `target_exec.captured_hidden_buf`).
    pending_ctx: Option<(u64, u32, usize)>,
}

impl MetalDFlash2Drafter {
    /// Loads a `DFlash2DraftModel` checkpoint directory (supports both Q4 auto-converted,
    /// unquantized BF16/F16/F32, and MLX affine 4-bit/8-bit `.safetensors`), validating all
    /// dimensions and target layer bindings fail-closed.
    pub fn load<P: AsRef<Path>>(
        shader_dir: &Path,
        draft_checkpoint_dir: P,
        target_descriptor: &ModelArchDescriptor,
        max_ctx_tokens: u32,
    ) -> Result<Self, MetalError> {
        let ckpt_dir = draft_checkpoint_dir.as_ref();
        let config = DFlash2Config::from_config_file(ckpt_dir.join("config.json"))
            .map_err(|e| MetalError::UnsupportedProductionConfiguration(e.to_string()))?;
        config
            .validate_against_target(target_descriptor)
            .map_err(|e| MetalError::UnsupportedProductionConfiguration(e.to_string()))?;

        let mut descriptor = config.into_arch_descriptor();
        let device = Device::system_default().ok_or_else(|| {
            MetalError::DeviceInitFailed("No Apple Silicon Metal GPU found".into())
        })?;
        let loader = Arc::new(ShardedCheckpointLoader::open_directory(ckpt_dir)?);
        let shared = MTLResourceOptions::StorageModeShared;

        let h = config.hidden_size as usize;
        let vocab = config.vocab_size as usize;
        let num_tapped = config.dflash_config.target_layer_ids.len();
        let block_size = config.dflash_config.block_size;
        let num_groups = h / config.dflash_config.conv_group_size;
        let num_q_heads = config.num_attention_heads as usize;
        let num_kv_heads = config.effective_num_kv_heads() as usize;
        let head_dim = config.effective_head_dim() as usize;
        let q_dim = num_q_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let inter = config.intermediate_size as usize;

        let fc_prefix =
            Self::resolve_existing_prefix(&loader, &["model.fc", "fc"]).ok_or_else(|| {
                MetalError::UnsupportedProductionConfiguration(
                    "DFlash2 checkpoint missing required tensor 'fc.weight'".into(),
                )
            })?;
        let fc = Self::load_linear_weight(&loader, &device, &fc_prefix, &[h, num_tapped * h])?;

        let hidden_norm = Self::load_bf16_1d_any(
            &loader,
            &device,
            &["model.hidden_norm.weight", "hidden_norm.weight"],
            h,
            "hidden_norm.weight",
        )?;
        let final_norm = Self::load_bf16_1d_any(
            &loader,
            &device,
            &["model.norm.weight", "norm.weight"],
            h,
            "norm.weight",
        )?;

        let layer_root_prefix = if Self::prefix_exists(&loader, "model.layers.0.self_attn.q_proj")
            || Self::prefix_exists(&loader, "model.layers.0.input_layernorm.weight")
        {
            "model.layers"
        } else {
            "layers"
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers as usize);
        let mut any_qkv_bias = false;
        let mut any_qk_norm = false;

        for idx in 0..config.num_hidden_layers as usize {
            let p = format!("{layer_root_prefix}.{idx}");
            let attn_norm =
                Self::load_bf16_1d(&loader, &device, &format!("{p}.input_layernorm.weight"), h)?;
            let ffn_norm = Self::load_bf16_1d(
                &loader,
                &device,
                &format!("{p}.post_attention_layernorm.weight"),
                h,
            )?;

            let q_proj = Self::load_linear_weight(
                &loader,
                &device,
                &format!("{p}.self_attn.q_proj"),
                &[q_dim, h],
            )?;
            let k_proj = Self::load_linear_weight(
                &loader,
                &device,
                &format!("{p}.self_attn.k_proj"),
                &[kv_dim, h],
            )?;
            let v_proj = Self::load_linear_weight(
                &loader,
                &device,
                &format!("{p}.self_attn.v_proj"),
                &[kv_dim, h],
            )?;
            let out_prefix = if Self::prefix_exists(&loader, &format!("{p}.self_attn.out_proj")) {
                format!("{p}.self_attn.out_proj")
            } else {
                format!("{p}.self_attn.o_proj")
            };
            let o_proj = Self::load_linear_weight(&loader, &device, &out_prefix, &[h, q_dim])?;

            // Optional consolidated raw Q4 QKV when separate q/k/v are native BlockQ4Group64 triplets/Q4
            let qkv_proj =
                Self::try_consolidate_qkv_q4(&loader, &device, &p, &[q_dim, h], &[kv_dim, h])?;

            let q_bias_opt = ModelGpuWeights::bind_bf16_buffer(
                &loader,
                &device,
                &format!("{p}.self_attn.q_proj.bias"),
                None,
            )?;
            let k_bias_opt = ModelGpuWeights::bind_bf16_buffer(
                &loader,
                &device,
                &format!("{p}.self_attn.k_proj.bias"),
                None,
            )?;
            let v_bias_opt = ModelGpuWeights::bind_bf16_buffer(
                &loader,
                &device,
                &format!("{p}.self_attn.v_proj.bias"),
                None,
            )?;
            let has_qkv_bias = config.attention_bias
                || q_bias_opt.is_some()
                || k_bias_opt.is_some()
                || v_bias_opt.is_some();
            let (q_bias, k_bias, v_bias, qkv_bias) = if has_qkv_bias {
                let qb = Self::load_bf16_1d(
                    &loader,
                    &device,
                    &format!("{p}.self_attn.q_proj.bias"),
                    q_dim,
                )?;
                let kb = Self::load_bf16_1d(
                    &loader,
                    &device,
                    &format!("{p}.self_attn.k_proj.bias"),
                    kv_dim,
                )?;
                let vb = Self::load_bf16_1d(
                    &loader,
                    &device,
                    &format!("{p}.self_attn.v_proj.bias"),
                    kv_dim,
                )?;
                let mut combined = Vec::with_capacity((q_dim + 2 * kv_dim) * 2);
                for b in [&qb, &kb, &vb] {
                    let s = unsafe {
                        std::slice::from_raw_parts(b.contents() as *const u8, b.length() as usize)
                    };
                    combined.extend_from_slice(s);
                }
                let qkv_b = device.new_buffer_with_data(
                    combined.as_ptr() as *const _,
                    combined.len() as u64,
                    shared,
                );
                any_qkv_bias = true;
                (qb, kb, vb, qkv_b)
            } else {
                let dummy = device.new_buffer(4, shared);
                (dummy.clone(), dummy.clone(), dummy.clone(), dummy)
            };

            let qn_opt = Self::load_bf16_1d_opt(
                &loader,
                &device,
                &format!("{p}.self_attn.q_norm.weight"),
                head_dim,
            )?;
            let kn_opt = Self::load_bf16_1d_opt(
                &loader,
                &device,
                &format!("{p}.self_attn.k_norm.weight"),
                head_dim,
            )?;
            if qn_opt.is_some() != kn_opt.is_some() {
                return Err(MetalError::UnsupportedProductionConfiguration(format!(
                    "DFlash2 layer {idx} has partial q_norm/k_norm tensors"
                )));
            }
            let has_qk_norm = qn_opt.is_some();
            let (q_norm, k_norm) = if let (Some(qn), Some(kn)) = (qn_opt, kn_opt) {
                any_qk_norm = true;
                (qn, kn)
            } else {
                let dummy = device.new_buffer(4, shared);
                (dummy.clone(), dummy)
            };

            let gate_proj = Self::load_linear_weight(
                &loader,
                &device,
                &format!("{p}.mlp.gate_proj"),
                &[inter, h],
            )?;
            let up_proj = Self::load_linear_weight(
                &loader,
                &device,
                &format!("{p}.mlp.up_proj"),
                &[inter, h],
            )?;
            let down_proj = Self::load_linear_weight(
                &loader,
                &device,
                &format!("{p}.mlp.down_proj"),
                &[h, inter],
            )?;

            let attention_conv = Self::try_load_conv_side(
                &loader,
                &device,
                &format!("{p}.attention_conv"),
                h,
                num_groups,
            )?;
            let mlp_conv = Self::try_load_conv_side(
                &loader,
                &device,
                &format!("{p}.mlp_conv"),
                h,
                num_groups,
            )?;

            layers.push(DFlash2LayerWeights {
                attn_norm,
                ffn_norm,
                q_proj,
                k_proj,
                v_proj,
                qkv_proj,
                o_proj,
                q_bias,
                k_bias,
                v_bias,
                qkv_bias,
                has_qkv_bias,
                q_norm,
                k_norm,
                has_qk_norm,
                gate_proj,
                up_proj,
                down_proj,
                attention_conv,
                mlp_conv,
            });
        }

        // Sync discovered QKV bias / QK norm flags into descriptor for function-constant specialization
        let rms = NormVariant::RmsNorm {
            eps: config.rms_norm_eps,
            zero_centered_unit_offset: config.model_type.contains("gemma"),
        };
        for l in &mut descriptor.layers {
            if let SequenceMixerDescriptor::GroupedQueryAttention {
                qkv_bias, qk_norm, ..
            } = &mut l.seq_mixer
            {
                *qkv_bias = any_qkv_bias;
                *qk_norm = if any_qk_norm { Some(rms) } else { None };
            }
        }

        let selector = Self::try_load_selector(&loader, &device, &config, h, vocab)?;
        let selector_proj_buf = selector
            .as_ref()
            .map(|sel| device.new_buffer((block_size * sel.rank * 2).max(256) as u64, shared));

        let mut pipeline_cache = MetalPipelineCache::from_shader_dir(device.clone(), shader_dir)?;
        pipeline_cache.set_default_constants(PipelineConstantsConfig::from_descriptor(&descriptor));
        for kernel in [
            "embedding_lookup_q4_g64",
            "embedding_lookup_q8_g64",
            "rms_norm_bf16",
            "fused_residual_add_rms_norm_bf16",
            "residual_add_bf16",
            "fused_gated_activation_bf16",
            "apply_rope_inplace",
            "scatter_accepted_kv_bf16",
            "dflash2_two_tap_conv_bf16",
            "bf16_linear_gemm",
            "gpu_token_sampler_stage1",
            "gpu_token_sampler_stage2",
        ] {
            let _ = pipeline_cache.get_or_compile(kernel)?;
        }

        let swa = config.effective_sliding_window();
        let ring_blocks = if swa > 0 {
            (swa.div_ceil(16) + 2).max(4)
        } else {
            max_ctx_tokens.div_ceil(16).max(64)
        };
        let layer_kv_bytes = ((ring_blocks as usize * 16 * kv_dim * 2).div_ceil(256) * 256) as u64;
        let total_kv_bytes = (layer_kv_bytes as usize * layers.len().max(1)).max(256);

        let alloc = |bytes: usize| device.new_buffer(bytes.max(256) as u64, shared);

        let rope_max_seq_len = max_ctx_tokens
            .max(4096)
            .min(config.max_position_embeddings.max(1));
        let rotary_dim = match descriptor.layers[0].seq_mixer {
            SequenceMixerDescriptor::GroupedQueryAttention {
                pos_encoding: PositionalEncoding::RoPE { rotary_dim, .. },
                ..
            } => rotary_dim.max(2),
            _ => head_dim as u32,
        };
        let rope_cos_sin_table_buf =
            Self::build_rope_table(&device, config.rope_theta, rotary_dim, rope_max_seq_len);

        let draft_q_bytes = block_size * q_dim * 2;
        let draft_kv_bytes = block_size * kv_dim * 2;
        let ctx_kv_bytes = 16 * kv_dim * 2;

        Ok(Self {
            config,
            descriptor,
            pipeline_cache,
            fc,
            hidden_norm,
            final_norm,
            layers,
            selector,
            _loader: loader,
            kv_cache_k_buf: alloc(total_kv_bytes),
            kv_cache_v_buf: alloc(total_kv_bytes),
            layer_kv_stride_bytes: layer_kv_bytes,
            ring_blocks,
            ctx_len: 0,
            active_req_id: None,
            ctx_fc_buf: alloc(16 * h * 2),
            ctx_proj_buf: alloc(16 * h * 2),
            ctx_k_buf: alloc(ctx_kv_bytes),
            ctx_v_buf: alloc(ctx_kv_bytes),
            ctx_positions_buf: alloc(16 * 4),
            ctx_scatter_entries_buf: alloc(16 * std::mem::size_of::<ScatterAcceptedKvEntry>()),
            draft_tokens_buf: alloc(16 * 4),
            draft_abs_pos_buf: alloc(16 * 4),
            verify_rel_pos_buf: alloc(16 * 4),
            draft_tree_mask_buf: alloc(16 * 16),
            page_indices_buf: alloc((ring_blocks as usize + 4) * 4),
            residual_buf: alloc(block_size * h * 2),
            norm_out_buf: alloc(block_size * h * 2),
            q_buf: alloc(draft_q_bytes),
            k_buf: alloc(draft_kv_bytes),
            v_buf: alloc(draft_kv_bytes),
            attn_out_buf: alloc(draft_q_bytes),
            proj_out_buf: alloc(block_size * h * 2),
            gate_buf: alloc(block_size * inter * 2),
            up_buf: alloc(block_size * inter * 2),
            mlp_hidden_buf: alloc(block_size * inter * 2),
            conv_dyn_buf: alloc(block_size * 4 * num_groups * 2),
            conv_tmp_buf: alloc(block_size * h * 2),
            partial_attn_out_buf: alloc(16 * num_q_heads * 16 * head_dim.max(128) * 4),
            partial_attn_lse_buf: alloc(16 * num_q_heads * 16 * 4),
            logits_buf: alloc((block_size - 1).max(1) * vocab * 2),
            sampled_token_buf: alloc(64),
            sampler_partial_vals_buf: alloc(64 * 4),
            sampler_partial_idxs_buf: alloc(64 * 4),
            selector_proj_buf,
            dummy_buf: alloc(256),
            rope_cos_sin_table_buf,
            rope_max_seq_len,
            pending_ctx: None,
        })
    }

    /// Records verified target hidden rows (`0..num_rows` in `target_exec.captured_hidden_buf`)
    /// corresponding to target positions `abs_start_pos .. abs_start_pos + num_rows`.
    pub fn record_pending_target_hidden(
        &mut self,
        req_id: u64,
        abs_start_pos: u32,
        num_rows: usize,
    ) {
        if num_rows == 0 {
            return;
        }
        if self.active_req_id != Some(req_id) {
            self.ctx_len = 0;
            self.active_req_id = Some(req_id);
        }
        self.pending_ctx = Some((req_id, abs_start_pos, num_rows.min(16)));
    }

    /// Advances or trims the bounded sliding-window draft KV context cursor cleanly on acceptance/rollback.
    pub fn advance_or_trim_ctx(&mut self, new_ctx_len: u32) {
        if new_ctx_len < self.ctx_len {
            self.ctx_len = new_ctx_len;
        }
    }

    /// Resets per-request DFlash 2 context tracking cleanly on request completion/abort.
    pub fn reset_request(&mut self, req_id: u64) {
        if self.active_req_id == Some(req_id) {
            self.active_req_id = None;
            self.ctx_len = 0;
            self.pending_ctx = None;
        }
    }

    #[inline]
    pub fn retained_prefix_tokens(&self) -> u32 {
        let swa = self.config.effective_sliding_window();
        let total_blocks = self.ctx_len.div_ceil(16);
        let swa_drop = if swa > 0 && self.ctx_len > swa {
            (self.ctx_len - swa) / 16
        } else {
            0
        };
        let cap_drop = total_blocks.saturating_sub(self.ring_blocks.saturating_sub(1));
        let drop_blocks = swa_drop.max(cap_drop);
        self.ctx_len.saturating_sub(drop_blocks * 16)
    }

    /// Executes a single-pass parallel DFlash 2 draft forward over `block_size` tokens
    /// (`[last_verified_tok, mask_token_id * (block_size - 1)]`) using the target's frozen
    /// `embed_tokens`, `lm_head`, and `captured_hidden_buf`, returning `<= max_draft` draft tokens.
    pub async fn draft_block(
        &mut self,
        target_exec: &MetalExecutor,
        req_id: u64,
        last_verified_tok: u32,
        block_start_pos: u32,
        max_draft: usize,
    ) -> Result<Vec<u32>, MetalError> {
        let block_size = self.config.dflash_config.block_size;
        let num_draft = (block_size - 1).min(max_draft);
        if num_draft == 0 {
            return Ok(Vec::new());
        }

        if self.active_req_id != Some(req_id) {
            self.active_req_id = Some(req_id);
            self.ctx_len = 0;
        }

        let pending = self
            .pending_ctx
            .take()
            .filter(|&(r, _, n)| r == req_id && n > 0);
        let (pending_abs_start, num_new_ctx) = pending.map(|(_, s, n)| (s, n)).unwrap_or((0, 0));

        if num_new_ctx > 0 && target_exec.captured_hidden_buf.is_none() {
            return Err(MetalError::InvalidExecutionInput(
                "DFlash2 requires target captured_hidden_buf (call set_capture_target_layers)"
                    .into(),
            ));
        }

        let h = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let num_tapped = self.config.dflash_config.target_layer_ids.len() as u32;
        let num_groups = h / (self.config.dflash_config.conv_group_size as u32);
        let swa = self.config.effective_sliding_window();

        // Build ring-KV scatter entries + sliding-window retained page list on CPU cleanly.
        let mut ctx_positions = [0u32; 16];
        let mut scatter_entries = [ScatterAcceptedKvEntry::zeroed(); 16];
        for i in 0..num_new_ctx {
            let log_pos = self.ctx_len + i as u32;
            let phys_blk = (log_pos / 16) % self.ring_blocks;
            let slot_in_blk = log_pos % 16;
            ctx_positions[i] = pending_abs_start + i as u32;
            scatter_entries[i] = ScatterAcceptedKvEntry {
                tree_node_idx: i as u32,
                phys_blk_id: phys_blk,
                slot_in_blk,
                _pad: 0,
            };
        }

        let new_ctx_len = self.ctx_len + num_new_ctx as u32;
        let total_logical_blocks = new_ctx_len.div_ceil(16);
        let swa_drop = if swa > 0 && new_ctx_len > swa {
            (new_ctx_len - swa) / 16
        } else {
            0
        };
        let cap_drop = total_logical_blocks.saturating_sub(self.ring_blocks.saturating_sub(1));
        let drop_blocks = swa_drop.max(cap_drop);
        let retained_prefix_tokens = new_ctx_len.saturating_sub(drop_blocks * 16);
        let prefix_kv_blocks = total_logical_blocks.saturating_sub(drop_blocks);
        let prefix_last_len = if retained_prefix_tokens == 0 {
            0
        } else {
            let r = retained_prefix_tokens % 16;
            if r == 0 { 16 } else { r }
        };
        let page_indices: Vec<i32> = (drop_blocks..total_logical_blocks)
            .map(|b| (b % self.ring_blocks) as i32)
            .collect();

        let mut draft_tokens = [self.config.dflash_config.mask_token_id; 16];
        draft_tokens[0] = last_verified_tok;
        let mut draft_abs_pos = [0u32; 16];
        let mut verify_rel_pos = [0u32; 16];
        for i in 0..block_size {
            draft_abs_pos[i] = block_start_pos + i as u32;
            verify_rel_pos[i] = retained_prefix_tokens + i as u32;
        }
        let is_causal = self.config.is_causal_effective();
        let mut mask_u8 = vec![1u8; block_size * block_size];
        if is_causal {
            for r in 0..block_size {
                for c in (r + 1)..block_size {
                    mask_u8[r * block_size + c] = 0;
                }
            }
        }

        unsafe {
            if num_new_ctx > 0 {
                std::ptr::copy_nonoverlapping(
                    ctx_positions.as_ptr(),
                    self.ctx_positions_buf.contents() as *mut u32,
                    num_new_ctx,
                );
                std::ptr::copy_nonoverlapping(
                    scatter_entries.as_ptr(),
                    self.ctx_scatter_entries_buf.contents() as *mut ScatterAcceptedKvEntry,
                    num_new_ctx,
                );
            }
            if !page_indices.is_empty() {
                std::ptr::copy_nonoverlapping(
                    page_indices.as_ptr(),
                    self.page_indices_buf.contents() as *mut i32,
                    page_indices.len(),
                );
            }
            std::ptr::copy_nonoverlapping(
                draft_tokens.as_ptr(),
                self.draft_tokens_buf.contents() as *mut u32,
                block_size,
            );
            std::ptr::copy_nonoverlapping(
                draft_abs_pos.as_ptr(),
                self.draft_abs_pos_buf.contents() as *mut u32,
                block_size,
            );
            std::ptr::copy_nonoverlapping(
                verify_rel_pos.as_ptr(),
                self.verify_rel_pos_buf.contents() as *mut u32,
                block_size,
            );
            std::ptr::copy_nonoverlapping(
                mask_u8.as_ptr(),
                self.draft_tree_mask_buf.contents() as *mut u8,
                mask_u8.len(),
            );
        }

        let cmd_buf = target_exec.command_queue.new_command_buffer();
        let enc = cmd_buf.new_compute_command_encoder();

        // Step A: Embed draft block tokens `[last_verified_tok, mask * (B - 1)]` via frozen target embed_tokens.
        if let Err(err) = MetalExecutor::encode_embedding_lookup(
            &mut self.pipeline_cache,
            enc,
            &target_exec.weights,
            &self.draft_tokens_buf,
            &self.residual_buf,
            block_size as u32,
            h,
            h.div_ceil(64),
        ) {
            enc.end_encoding();
            return Err(err);
        }

        // Step B: Project newly captured target hidden features -> fc + hidden_norm -> ctx_proj_buf.
        if num_new_ctx > 0 {
            let cap_buf = target_exec.captured_hidden_buf.as_ref().unwrap();
            if let Err(err) = Self::encode_dflash_linear(
                &mut self.pipeline_cache,
                enc,
                &self.fc,
                cap_buf,
                0,
                &self.ctx_fc_buf,
                num_new_ctx as u32,
                h,
                num_tapped * h,
            ) {
                enc.end_encoding();
                return Err(err);
            }
            if let Err(err) = MetalExecutor::encode_rmsnorm(
                &mut self.pipeline_cache,
                enc,
                &self.ctx_fc_buf,
                0,
                &self.hidden_norm,
                &self.ctx_proj_buf,
                num_new_ctx as u32,
                h,
                &self.descriptor.final_norm,
            ) {
                enc.end_encoding();
                return Err(err);
            }
        }

        // Step C: Execute all draft transformer layers in ONE command buffer.
        let rope_pso = match self.pipeline_cache.get_or_compile("apply_rope_inplace") {
            Ok(p) => p,
            Err(err) => {
                enc.end_encoding();
                return Err(err);
            }
        };

        for l_idx in 0..self.layers.len() {
            let layer_desc = &self.descriptor.layers[l_idx];
            let lw = &self.layers[l_idx];
            let layer_kv_offset = (l_idx as u64) * self.layer_kv_stride_bytes;
            let eps = match layer_desc.attn_norm {
                NormVariant::RmsNorm { eps, .. } | NormVariant::LayerNorm { eps, .. } => eps,
            };

            let SequenceMixerDescriptor::GroupedQueryAttention {
                num_q_heads,
                num_kv_heads,
                head_dim,
                pos_encoding,
                ..
            } = layer_desc.seq_mixer
            else {
                enc.end_encoding();
                return Err(MetalError::InvalidExecutionInput(
                    "DFlash2 draft layer must use GQA".into(),
                ));
            };
            let q_dim = num_q_heads * head_dim;
            let kv_dim = num_kv_heads * head_dim;
            let (rope_theta, rotary_dim) = match pos_encoding {
                PositionalEncoding::RoPE {
                    theta, rotary_dim, ..
                } => (theta, rotary_dim),
                PositionalEncoding::None => (10_000.0, 0),
            };
            let (rope_table, rope_len) = MetalExecutor::select_rope_table(
                &self.rope_cos_sin_table_buf,
                self.rope_max_seq_len,
                &None,
                rope_theta,
                rotary_dim,
            );

            // C1: Project new target context K/V, apply RoPE at absolute positions, scatter into ring KV.
            if num_new_ctx > 0 {
                if let Err(err) = Self::encode_dflash_linear(
                    &mut self.pipeline_cache,
                    enc,
                    &lw.k_proj,
                    &self.ctx_proj_buf,
                    0,
                    &self.ctx_k_buf,
                    num_new_ctx as u32,
                    kv_dim,
                    h,
                ) {
                    enc.end_encoding();
                    return Err(err);
                }
                if let Err(err) = Self::encode_dflash_linear(
                    &mut self.pipeline_cache,
                    enc,
                    &lw.v_proj,
                    &self.ctx_proj_buf,
                    0,
                    &self.ctx_v_buf,
                    num_new_ctx as u32,
                    kv_dim,
                    h,
                ) {
                    enc.end_encoding();
                    return Err(err);
                }
                let ctx_rope_params = RopeKvWriteParams {
                    num_q_heads: 0,
                    num_kv_heads,
                    head_dim,
                    rotary_dim,
                    block_size_tokens: 16,
                    apply_qk_norm: u32::from(lw.has_qk_norm),
                    rms_eps: eps,
                    rope_theta,
                    max_seq_len: rope_len,
                    has_table: 1,
                    _pad0: 0,
                    _pad1: 0,
                };
                enc.set_compute_pipeline_state(&rope_pso);
                enc.set_buffer(0, Some(&self.dummy_buf), 0);
                enc.set_buffer(1, Some(&self.ctx_k_buf), 0);
                enc.set_buffer(2, Some(&self.ctx_positions_buf), 0);
                enc.set_buffer(3, Some(&lw.q_norm), 0);
                enc.set_buffer(4, Some(&lw.k_norm), 0);
                enc.set_bytes(
                    11,
                    std::mem::size_of::<RopeKvWriteParams>() as u64,
                    &ctx_rope_params as *const _ as *const _,
                );
                enc.set_buffer(12, Some(rope_table), 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(num_kv_heads as u64, num_new_ctx as u64, 1),
                    MTLSize::new(32, 1, 1),
                );

                let scatter_params = ScatterAcceptedKvParams {
                    num_accepted: num_new_ctx as u32,
                    num_kv_heads,
                    head_dim,
                    block_size_tokens: 16,
                    src_node_stride: kv_dim,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                if let Err(err) = MetalExecutor::encode_scatter_accepted_kv(
                    &mut self.pipeline_cache,
                    enc,
                    false,
                    &self.ctx_k_buf,
                    0,
                    &self.ctx_v_buf,
                    0,
                    &self.kv_cache_k_buf,
                    &self.kv_cache_v_buf,
                    layer_kv_offset,
                    &self.dummy_buf,
                    &self.dummy_buf,
                    0,
                    &self.ctx_scatter_entries_buf,
                    &scatter_params,
                ) {
                    enc.end_encoding();
                    return Err(err);
                }
            }

            // C2: Pre-Attention RMSNorm on draft block [block_size, H]
            if let Err(err) = MetalExecutor::encode_rmsnorm(
                &mut self.pipeline_cache,
                enc,
                &self.residual_buf,
                0,
                &lw.attn_norm,
                &self.norm_out_buf,
                block_size as u32,
                h,
                &layer_desc.attn_norm,
            ) {
                enc.end_encoding();
                return Err(err);
            }

            // Optional attention_conv (pre-side)
            if let Some(conv) = lw.attention_conv.as_ref()
                && let Err(err) = Self::encode_dynamic_conv_prepare(
                    &mut self.pipeline_cache,
                    enc,
                    conv,
                    &self.norm_out_buf,
                    &self.conv_dyn_buf,
                    &self.conv_tmp_buf,
                    &self.dummy_buf,
                    block_size as u32,
                    h,
                    self.config.dflash_config.conv_group_size as u32,
                    num_groups,
                )
            {
                enc.end_encoding();
                return Err(err);
            }
            let attn_in_buf = if lw.attention_conv.is_some() {
                &self.conv_tmp_buf
            } else {
                &self.norm_out_buf
            };

            // C3: Draft Q/K/V projections
            if let Some((qkv_w, qkv_s, qkv_fmt)) = lw.qkv_proj.as_ref() {
                if let Err(err) = MetalExecutor::encode_consolidated_qkv(
                    &mut self.pipeline_cache,
                    enc,
                    qkv_w,
                    qkv_s.as_ref(),
                    *qkv_fmt,
                    attn_in_buf,
                    0,
                    &self.q_buf,
                    &self.k_buf,
                    &self.v_buf,
                    &lw.qkv_bias,
                    lw.has_qkv_bias,
                    block_size as u32,
                    h,
                    q_dim,
                    kv_dim,
                    &self.dummy_buf,
                    &self.dummy_buf,
                    &self.dummy_buf,
                    &lw.q_bias,
                    &lw.k_bias,
                    &lw.v_bias,
                ) {
                    enc.end_encoding();
                    return Err(err);
                }
            } else {
                let bq = lw.has_qkv_bias.then_some(&lw.q_bias);
                let bk = lw.has_qkv_bias.then_some(&lw.k_bias);
                let bv = lw.has_qkv_bias.then_some(&lw.v_bias);
                if let Err(err) = Self::encode_dflash_linear_with_bias(
                    &mut self.pipeline_cache,
                    enc,
                    &lw.q_proj,
                    bq,
                    attn_in_buf,
                    0,
                    &self.q_buf,
                    block_size as u32,
                    q_dim,
                    h,
                )
                .and_then(|_| {
                    Self::encode_dflash_linear_with_bias(
                        &mut self.pipeline_cache,
                        enc,
                        &lw.k_proj,
                        bk,
                        attn_in_buf,
                        0,
                        &self.k_buf,
                        block_size as u32,
                        kv_dim,
                        h,
                    )
                })
                .and_then(|_| {
                    Self::encode_dflash_linear_with_bias(
                        &mut self.pipeline_cache,
                        enc,
                        &lw.v_proj,
                        bv,
                        attn_in_buf,
                        0,
                        &self.v_buf,
                        block_size as u32,
                        kv_dim,
                        h,
                    )
                }) {
                    enc.end_encoding();
                    return Err(err);
                }
            }

            // C4: Apply RoPE in-place using ABSOLUTE draft positions `[block_start_pos .. block_start_pos + block_size]`
            let draft_rope_params = RopeKvWriteParams {
                num_q_heads,
                num_kv_heads,
                head_dim,
                rotary_dim,
                block_size_tokens: 16,
                apply_qk_norm: u32::from(lw.has_qk_norm),
                rms_eps: eps,
                rope_theta,
                max_seq_len: rope_len,
                has_table: 1,
                _pad0: 0,
                _pad1: 0,
            };
            enc.set_compute_pipeline_state(&rope_pso);
            enc.set_buffer(0, Some(&self.q_buf), 0);
            enc.set_buffer(1, Some(&self.k_buf), 0);
            enc.set_buffer(2, Some(&self.draft_abs_pos_buf), 0);
            enc.set_buffer(3, Some(&lw.q_norm), 0);
            enc.set_buffer(4, Some(&lw.k_norm), 0);
            enc.set_bytes(
                11,
                std::mem::size_of::<RopeKvWriteParams>() as u64,
                &draft_rope_params as *const _ as *const _,
            );
            enc.set_buffer(12, Some(rope_table), 0);
            enc.dispatch_thread_groups(
                MTLSize::new((num_q_heads + num_kv_heads) as u64, block_size as u64, 1),
                MTLSize::new(32, 1, 1),
            );

            // C5: Shared-KV bidirectional-block + sliding-window-ring attention using
            // RETAINED-PREFIX-RELATIVE positions `[retained_prefix_tokens .. retained_prefix_tokens + block_size]`!
            let attn_params = TreeVerifyGqaParams {
                num_tree_nodes: block_size as u32,
                num_q_heads,
                num_kv_heads,
                head_dim,
                block_size_tokens: 16,
                prefix_kv_blocks,
                prefix_last_len,
                sm_scale: 1.0 / (head_dim as f32).sqrt(),
                logit_softcap: 0.0,
                sliding_window: swa,
                prefix_total_tokens: retained_prefix_tokens,
                num_splits: 0,
            };
            if let Err(err) = MetalExecutor::encode_verify_small_m_attention(
                &mut self.pipeline_cache,
                enc,
                false,
                &self.q_buf,
                &self.k_buf,
                &self.v_buf,
                &self.kv_cache_k_buf,
                &self.kv_cache_v_buf,
                layer_kv_offset,
                &self.dummy_buf,
                &self.dummy_buf,
                0,
                &self.page_indices_buf,
                &self.draft_tree_mask_buf,
                &self.verify_rel_pos_buf,
                &self.attn_out_buf,
                &self.partial_attn_out_buf,
                &self.partial_attn_lse_buf,
                &attn_params,
            ) {
                enc.end_encoding();
                return Err(err);
            }

            // C6: O projection + optional post attention_conv + Residual Add & FFN RMSNorm
            if let Err(err) = Self::encode_dflash_linear(
                &mut self.pipeline_cache,
                enc,
                &lw.o_proj,
                &self.attn_out_buf,
                0,
                &self.proj_out_buf,
                block_size as u32,
                h,
                q_dim,
            ) {
                enc.end_encoding();
                return Err(err);
            }
            if let Some(conv) = lw.attention_conv.as_ref()
                && let Err(err) = Self::encode_dynamic_conv_finish(
                    &mut self.pipeline_cache,
                    enc,
                    conv,
                    &self.proj_out_buf,
                    &self.conv_dyn_buf,
                    &self.conv_tmp_buf,
                    &self.dummy_buf,
                    block_size as u32,
                    h,
                    self.config.dflash_config.conv_group_size as u32,
                    num_groups,
                )
            {
                enc.end_encoding();
                return Err(err);
            }
            let attn_post_buf = if lw.attention_conv.is_some() {
                &self.conv_tmp_buf
            } else {
                &self.proj_out_buf
            };
            if let Err(err) = MetalExecutor::encode_fused_residual_add_rmsnorm(
                &mut self.pipeline_cache,
                enc,
                &self.residual_buf,
                attn_post_buf,
                &lw.ffn_norm,
                &self.norm_out_buf,
                block_size as u32,
                h,
                &layer_desc.ffn_norm,
            ) {
                enc.end_encoding();
                return Err(err);
            }

            // C7: Optional mlp_conv (pre) + Dense MLP + optional mlp_conv (post) + Residual Add
            if let Some(conv) = lw.mlp_conv.as_ref()
                && let Err(err) = Self::encode_dynamic_conv_prepare(
                    &mut self.pipeline_cache,
                    enc,
                    conv,
                    &self.norm_out_buf,
                    &self.conv_dyn_buf,
                    &self.conv_tmp_buf,
                    &self.dummy_buf,
                    block_size as u32,
                    h,
                    self.config.dflash_config.conv_group_size as u32,
                    num_groups,
                )
            {
                enc.end_encoding();
                return Err(err);
            }
            let mlp_in_buf = if lw.mlp_conv.is_some() {
                &self.conv_tmp_buf
            } else {
                &self.norm_out_buf
            };

            let ChannelMixerDescriptor::DenseMlp {
                intermediate_size,
                activation,
                ..
            } = layer_desc.channel_mixer
            else {
                enc.end_encoding();
                return Err(MetalError::InvalidExecutionInput(
                    "DFlash2 draft layer must use DenseMlp".into(),
                ));
            };
            if let Err(err) = Self::encode_dflash_mlp(
                &mut self.pipeline_cache,
                enc,
                lw,
                mlp_in_buf,
                &self.gate_buf,
                &self.up_buf,
                &self.mlp_hidden_buf,
                &self.proj_out_buf,
                block_size as u32,
                h,
                intermediate_size,
                activation,
            ) {
                enc.end_encoding();
                return Err(err);
            }
            if let Some(conv) = lw.mlp_conv.as_ref()
                && let Err(err) = Self::encode_dynamic_conv_finish(
                    &mut self.pipeline_cache,
                    enc,
                    conv,
                    &self.proj_out_buf,
                    &self.conv_dyn_buf,
                    &self.conv_tmp_buf,
                    &self.dummy_buf,
                    block_size as u32,
                    h,
                    self.config.dflash_config.conv_group_size as u32,
                    num_groups,
                )
            {
                enc.end_encoding();
                return Err(err);
            }
            let mlp_post_buf = if lw.mlp_conv.is_some() {
                &self.conv_tmp_buf
            } else {
                &self.proj_out_buf
            };
            if let Err(err) = MetalExecutor::encode_residual_add(
                &mut self.pipeline_cache,
                enc,
                &self.residual_buf,
                mlp_post_buf,
                block_size as u32,
                h,
            ) {
                enc.end_encoding();
                return Err(err);
            }
        }

        // Step D: Final RMSNorm -> frozen target LM head on draft positions `1..num_draft+1`
        if let Err(err) = MetalExecutor::encode_rmsnorm(
            &mut self.pipeline_cache,
            enc,
            &self.residual_buf,
            0,
            &self.final_norm,
            &self.norm_out_buf,
            block_size as u32,
            h,
            &self.descriptor.final_norm,
        ) {
            enc.end_encoding();
            return Err(err);
        }

        let (lm_w, lm_s) = if let (Some(a), Some(s)) = (
            target_exec.weights.lm_head_aligned.as_ref(),
            target_exec.weights.lm_head_scales.as_ref(),
        ) {
            (a, Some(s))
        } else {
            (&target_exec.weights.lm_head, None)
        };
        let draft_hidden_byte_offset = (h as usize * std::mem::size_of::<u16>()) as u64;
        if let Err(err) = MetalExecutor::encode_linear_typed(
            &mut self.pipeline_cache,
            enc,
            lm_w,
            lm_s,
            target_exec.weights.lm_head_format,
            &self.norm_out_buf,
            draft_hidden_byte_offset,
            &self.logits_buf,
            num_draft as u32,
            vocab,
            h,
        ) {
            enc.end_encoding();
            return Err(err);
        }

        if let (Some(sel), Some(sel_proj_buf)) =
            (self.selector.as_ref(), self.selector_proj_buf.as_ref())
        {
            if let Err(err) = Self::encode_dflash_linear(
                &mut self.pipeline_cache,
                enc,
                &sel.hidden_projection,
                &self.norm_out_buf,
                draft_hidden_byte_offset,
                sel_proj_buf,
                num_draft as u32,
                sel.rank as u32,
                h,
            ) {
                enc.end_encoding();
                return Err(err);
            }
            enc.end_encoding();
            let wait = MetalExecutor::commit_and_prepare_wait(cmd_buf);
            MetalExecutor::wait_for_committed_gpu(cmd_buf, wait).await?;

            self.ctx_len = new_ctx_len;

            let v_usize = vocab as usize;
            let raw_logits = target_exec.read_u16_slice_as_f32_from_buffer(
                &self.logits_buf,
                0,
                num_draft * v_usize,
            );
            let unary_topk: Vec<Vec<(u32, f32)>> = raw_logits
                .chunks_exact(v_usize)
                .map(|row| top_k_log_probs(row, self.config.dflash_config.selector_top_k))
                .collect();
            let h_proj_flat = target_exec.read_u16_slice_as_f32_from_buffer(
                sel_proj_buf,
                0,
                num_draft * sel.rank,
            );
            let h_proj: Vec<Vec<f32>> = h_proj_flat
                .chunks_exact(sel.rank)
                .map(|c| c.to_vec())
                .collect();

            let rank = sel.rank;
            let pred_slice = unsafe {
                std::slice::from_raw_parts(
                    sel.predecessor_codebook_bf16.contents() as *const u16,
                    v_usize * rank,
                )
            };
            let succ_slice = unsafe {
                std::slice::from_raw_parts(
                    sel.successor_codebook_bf16.contents() as *const u16,
                    v_usize * rank,
                )
            };
            let pred_lookup = |tok: u32| -> Option<&[u16]> {
                let start = (tok as usize).checked_mul(rank)?;
                pred_slice.get(start..start + rank)
            };
            let succ_lookup = |tok: u32| -> Option<&[u16]> {
                let start = (tok as usize).checked_mul(rank)?;
                succ_slice.get(start..start + rank)
            };
            return Ok(viterbi_select_path(
                last_verified_tok,
                &unary_topk,
                &h_proj,
                &pred_lookup,
                &succ_lookup,
            ));
        }

        // Guardrail 3 Fast Path: when candidate_selector is absent, run GPU greedy sampler directly.
        let pso1 = match self
            .pipeline_cache
            .get_or_compile("gpu_token_sampler_stage1")
        {
            Ok(p) => p,
            Err(err) => {
                enc.end_encoding();
                return Err(err);
            }
        };
        let pso2 = match self
            .pipeline_cache
            .get_or_compile("gpu_token_sampler_stage2")
        {
            Ok(p) => p,
            Err(err) => {
                enc.end_encoding();
                return Err(err);
            }
        };
        let samp = SamplingConfig {
            vocab_size: vocab,
            greedy: 1,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            rng_seed: 0,
        };
        let num_chunks = 64u32;
        for i in 0..num_draft {
            let logits_off = (i * vocab as usize * std::mem::size_of::<u16>()) as u64;
            let sample_off = (i * std::mem::size_of::<u32>()) as u64;
            enc.set_compute_pipeline_state(&pso1);
            enc.set_buffer(0, Some(&self.logits_buf), logits_off);
            enc.set_buffer(1, Some(&self.sampler_partial_vals_buf), 0);
            enc.set_buffer(2, Some(&self.sampler_partial_idxs_buf), 0);
            enc.set_bytes(
                3,
                std::mem::size_of::<SamplingConfig>() as u64,
                &samp as *const _ as *const _,
            );
            enc.dispatch_thread_groups(
                MTLSize::new(num_chunks as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );

            enc.set_compute_pipeline_state(&pso2);
            enc.set_buffer(0, Some(&self.sampler_partial_vals_buf), 0);
            enc.set_buffer(1, Some(&self.sampler_partial_idxs_buf), 0);
            enc.set_buffer(2, Some(&self.sampled_token_buf), sample_off);
            enc.set_bytes(3, 4, &num_chunks as *const u32 as *const _);
            enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(64, 1, 1));
        }

        enc.end_encoding();
        let wait = MetalExecutor::commit_and_prepare_wait(cmd_buf);
        MetalExecutor::wait_for_committed_gpu(cmd_buf, wait).await?;

        self.ctx_len = new_ctx_len;

        let mut tokens = Vec::with_capacity(num_draft);
        for i in 0..num_draft {
            tokens.push(target_exec.read_u32_from_buffer(&self.sampled_token_buf, i * 4));
        }
        Ok(tokens)
    }

    // ========================================================================
    // Internal Weight Loaders & Encoder Helpers
    // ========================================================================

    fn prefix_exists(loader: &ShardedCheckpointLoader, prefix: &str) -> bool {
        loader.get_tensor(&format!("{prefix}.weight")).is_ok() || loader.get_tensor(prefix).is_ok()
    }

    fn resolve_existing_prefix(
        loader: &ShardedCheckpointLoader,
        candidates: &[&str],
    ) -> Option<String> {
        candidates
            .iter()
            .find(|&&c| Self::prefix_exists(loader, c))
            .map(|&s| s.to_string())
    }

    fn load_bf16_1d(
        loader: &ShardedCheckpointLoader,
        device: &Device,
        name: &str,
        expected_len: usize,
    ) -> Result<Buffer, MetalError> {
        ModelGpuWeights::bind_bf16_buffer(loader, device, name, Some(expected_len))?.ok_or_else(
            || MetalError::UnsupportedProductionConfiguration(format!("Missing tensor {name}")),
        )
    }

    fn load_bf16_1d_opt(
        loader: &ShardedCheckpointLoader,
        device: &Device,
        name: &str,
        expected_len: usize,
    ) -> Result<Option<Buffer>, MetalError> {
        let Some(buf) = ModelGpuWeights::bind_bf16_buffer(loader, device, name, None)? else {
            return Ok(None);
        };
        if (buf.length() as usize) != expected_len * 2 {
            return Err(MetalError::UnsupportedProductionConfiguration(format!(
                "Tensor '{name}' byte length {} does not match expected [{}]",
                buf.length(),
                expected_len
            )));
        }
        Ok(Some(buf))
    }

    fn load_bf16_1d_any(
        loader: &ShardedCheckpointLoader,
        device: &Device,
        candidates: &[&str],
        expected_len: usize,
        label: &str,
    ) -> Result<Buffer, MetalError> {
        for name in candidates {
            if let Some(buf) = Self::load_bf16_1d_opt(loader, device, name, expected_len)? {
                return Ok(buf);
            }
        }
        Err(MetalError::UnsupportedProductionConfiguration(format!(
            "DFlash2 checkpoint missing required tensor '{label}'"
        )))
    }

    fn load_bf16_nd(
        loader: &ShardedCheckpointLoader,
        device: &Device,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Option<Buffer>, MetalError> {
        let w_key = format!("{name}.weight");
        let view = match loader
            .get_tensor(&w_key)
            .or_else(|_| loader.get_tensor(name))
        {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        if view.descriptor.shape != expected_shape {
            return Err(MetalError::UnsupportedProductionConfiguration(format!(
                "Tensor '{name}' shape {:?} does not match expected {:?}",
                view.descriptor.shape, expected_shape
            )));
        }
        let shared = MTLResourceOptions::StorageModeShared;
        if view.descriptor.dtype == vyom_core::tensor::DType::BF16 {
            Ok(Some(ModelGpuWeights::bind_buffer_zero_copy_or_copy(
                device, view.data, shared,
            )))
        } else {
            let bf16 = ModelGpuWeights::tensor_view_to_bf16_bytes(&view)?;
            Ok(Some(device.new_buffer_with_data(
                bf16.as_ptr() as *const _,
                bf16.len() as u64,
                shared,
            )))
        }
    }

    fn load_linear_weight(
        loader: &ShardedCheckpointLoader,
        device: &Device,
        prefix: &str,
        expected_shape: &[usize],
    ) -> Result<DFlashLinearWeight, MetalError> {
        if let Some((weight, scales, format)) = ModelGpuWeights::bind_quantized_split_buffer(
            loader,
            device,
            prefix,
            Some(expected_shape),
        )? {
            return Ok(DFlashLinearWeight::Quantized {
                weight,
                scales,
                format,
            });
        }
        if let Some(buf) = Self::load_bf16_nd(loader, device, prefix, expected_shape)? {
            return Ok(DFlashLinearWeight::Bf16(buf));
        }
        Err(MetalError::UnsupportedProductionConfiguration(format!(
            "DFlash2 checkpoint missing or invalid projection '{prefix}' (expected {:?})",
            expected_shape
        )))
    }

    fn try_consolidate_qkv_q4(
        loader: &ShardedCheckpointLoader,
        device: &Device,
        layer_prefix: &str,
        q_shape: &[usize],
        kv_shape: &[usize],
    ) -> Result<Option<(Buffer, Option<Buffer>, QuantizedWeightFormat)>, MetalError> {
        let qp = match ModelGpuWeights::bind_q4_buffer(
            loader,
            device,
            &format!("{layer_prefix}.self_attn.q_proj"),
            Some(q_shape),
        ) {
            Ok(Some(b)) => b,
            _ => return Ok(None),
        };
        let kp = match ModelGpuWeights::bind_q4_buffer(
            loader,
            device,
            &format!("{layer_prefix}.self_attn.k_proj"),
            Some(kv_shape),
        ) {
            Ok(Some(b)) => b,
            _ => return Ok(None),
        };
        let vp = match ModelGpuWeights::bind_q4_buffer(
            loader,
            device,
            &format!("{layer_prefix}.self_attn.v_proj"),
            Some(kv_shape),
        ) {
            Ok(Some(b)) => b,
            _ => return Ok(None),
        };

        let qb =
            unsafe { std::slice::from_raw_parts(qp.contents() as *const u8, qp.length() as usize) };
        let kb =
            unsafe { std::slice::from_raw_parts(kp.contents() as *const u8, kp.length() as usize) };
        let vb =
            unsafe { std::slice::from_raw_parts(vp.contents() as *const u8, vp.length() as usize) };
        let mut combined = Vec::with_capacity(qb.len() + kb.len() + vb.len());
        combined.extend_from_slice(qb);
        combined.extend_from_slice(kb);
        combined.extend_from_slice(vb);
        if combined.len() % std::mem::size_of::<BlockQ4Group64>() != 0 {
            return Ok(None);
        }
        let shared = MTLResourceOptions::StorageModeShared;
        let blocks: &[BlockQ4Group64] = bytemuck::cast_slice(&combined);
        let (split_qs, split_sb) = BlockQ4Group64::split_slice(blocks);
        let qs_bytes: &[u8] = bytemuck::cast_slice(&split_qs);
        let sb_bytes: &[u8] = bytemuck::cast_slice(&split_sb);
        Ok(Some((
            device.new_buffer_with_data(
                qs_bytes.as_ptr() as *const _,
                qs_bytes.len() as u64,
                shared,
            ),
            Some(device.new_buffer_with_data(
                sb_bytes.as_ptr() as *const _,
                sb_bytes.len() as u64,
                shared,
            )),
            QuantizedWeightFormat::Q4G64,
        )))
    }

    fn try_load_conv_side(
        loader: &ShardedCheckpointLoader,
        device: &Device,
        prefix: &str,
        h: usize,
        num_groups: usize,
    ) -> Result<Option<ConvSideWeights>, MetalError> {
        let base_key = format!("{prefix}.base_kernel");
        let proj_prefix = format!("{prefix}.kernel_projection");
        let has_base = loader.get_tensor(&base_key).is_ok();
        let has_proj = Self::prefix_exists(loader, &proj_prefix);
        if !has_base && !has_proj {
            return Ok(None);
        }
        if !has_base || !has_proj {
            return Err(MetalError::UnsupportedProductionConfiguration(format!(
                "DFlash2 conv block '{prefix}' must define both base_kernel and kernel_projection"
            )));
        }
        let base_kernel =
            Self::load_bf16_nd(loader, device, &base_key, &[2, 2, h])?.ok_or_else(|| {
                MetalError::UnsupportedProductionConfiguration(format!(
                    "Missing conv tensor '{base_key}'"
                ))
            })?;
        let kernel_projection =
            Self::load_linear_weight(loader, device, &proj_prefix, &[4 * num_groups, h])?;
        Ok(Some(ConvSideWeights {
            base_kernel,
            kernel_projection,
        }))
    }

    fn try_load_selector(
        loader: &ShardedCheckpointLoader,
        device: &Device,
        cfg: &DFlash2Config,
        h: usize,
        vocab: usize,
    ) -> Result<Option<SelectorWeights>, MetalError> {
        let rank = cfg.dflash_config.selector_rank;
        let Some(sel_prefix) = Self::resolve_existing_prefix(
            loader,
            &[
                "model.candidate_selector.hidden_projection",
                "candidate_selector.hidden_projection",
            ],
        ) else {
            return Ok(None);
        };
        let base_sel = sel_prefix.trim_end_matches(".hidden_projection");
        let hidden_projection = Self::load_linear_weight(loader, device, &sel_prefix, &[rank, h])?;
        let predecessor_codebook_bf16 = Self::load_bf16_nd(
            loader,
            device,
            &format!("{base_sel}.predecessor_codebook"),
            &[vocab, rank],
        )?
        .ok_or_else(|| {
            MetalError::UnsupportedProductionConfiguration(format!(
                "Missing '{base_sel}.predecessor_codebook'"
            ))
        })?;
        let successor_codebook_bf16 = Self::load_bf16_nd(
            loader,
            device,
            &format!("{base_sel}.successor_codebook"),
            &[vocab, rank],
        )?
        .ok_or_else(|| {
            MetalError::UnsupportedProductionConfiguration(format!(
                "Missing '{base_sel}.successor_codebook'"
            ))
        })?;

        Ok(Some(SelectorWeights {
            rank,
            hidden_projection,
            predecessor_codebook_bf16,
            successor_codebook_bf16,
        }))
    }

    fn build_rope_table(device: &Device, theta: f32, r_dim: u32, max_seq: u32) -> Buffer {
        let half_rot = (r_dim / 2).max(1);
        let mut table = Vec::with_capacity((max_seq * half_rot * 2) as usize);
        for pos in 0..max_seq {
            for pair_i in 0..half_rot {
                let freq_exp = (2.0 * pair_i as f32) / (r_dim as f32);
                let angle = (pos as f32) * theta.powf(-freq_exp);
                table.push(angle.cos());
                table.push(angle.sin());
            }
        }
        device.new_buffer_with_data(
            table.as_ptr() as *const _,
            (table.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dflash_linear(
        pipeline_cache: &mut MetalPipelineCache,
        enc: &ComputeCommandEncoderRef,
        weight: &DFlashLinearWeight,
        input_buf: &Buffer,
        input_byte_offset: u64,
        output_buf: &Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), MetalError> {
        match weight {
            DFlashLinearWeight::Quantized {
                weight,
                scales,
                format,
            } => MetalExecutor::encode_linear_typed(
                pipeline_cache,
                enc,
                weight,
                scales.as_ref(),
                *format,
                input_buf,
                input_byte_offset,
                output_buf,
                m,
                n,
                k,
            ),
            DFlashLinearWeight::Bf16(weight_buf) => MetalExecutor::encode_bf16_linear(
                pipeline_cache,
                enc,
                weight_buf,
                None,
                input_buf,
                input_byte_offset,
                output_buf,
                m,
                n,
                k,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dflash_linear_with_bias(
        pipeline_cache: &mut MetalPipelineCache,
        enc: &ComputeCommandEncoderRef,
        weight: &DFlashLinearWeight,
        bias: Option<&Buffer>,
        input_buf: &Buffer,
        input_byte_offset: u64,
        output_buf: &Buffer,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), MetalError> {
        match weight {
            DFlashLinearWeight::Bf16(weight_buf) => MetalExecutor::encode_bf16_linear(
                pipeline_cache,
                enc,
                weight_buf,
                bias,
                input_buf,
                input_byte_offset,
                output_buf,
                m,
                n,
                k,
            ),
            DFlashLinearWeight::Quantized { .. } => {
                Self::encode_dflash_linear(
                    pipeline_cache,
                    enc,
                    weight,
                    input_buf,
                    input_byte_offset,
                    output_buf,
                    m,
                    n,
                    k,
                )?;
                if let Some(bias_buf) = bias {
                    let pso = pipeline_cache.get_or_compile("add_bias_bf16")?;
                    let p = crate::encoder::AddBiasParams {
                        num_tokens: m,
                        hidden_size: n,
                    };
                    enc.set_compute_pipeline_state(&pso);
                    enc.set_buffer(0, Some(output_buf), 0);
                    enc.set_buffer(1, Some(bias_buf), 0);
                    enc.set_bytes(
                        2,
                        std::mem::size_of::<crate::encoder::AddBiasParams>() as u64,
                        &p as *const _ as *const _,
                    );
                    enc.dispatch_thread_groups(
                        MTLSize::new(n.div_ceil(256).max(1) as u64, m as u64, 1),
                        MTLSize::new(256, 1, 1),
                    );
                }
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dflash_mlp(
        pipeline_cache: &mut MetalPipelineCache,
        enc: &ComputeCommandEncoderRef,
        lw: &DFlash2LayerWeights,
        input_buf: &Buffer,
        gate_buf: &Buffer,
        up_buf: &Buffer,
        mlp_hidden_buf: &Buffer,
        proj_out_buf: &Buffer,
        num_tokens: u32,
        h: u32,
        inter: u32,
        activation: ActivationVariant,
    ) -> Result<(), MetalError> {
        if let (
            DFlashLinearWeight::Quantized {
                weight: gw,
                scales: gs,
                format: gfmt,
            },
            DFlashLinearWeight::Quantized {
                weight: uw,
                scales: us,
                format: ufmt,
            },
            DFlashLinearWeight::Quantized {
                weight: dw,
                scales: ds,
                format: dfmt,
            },
        ) = (&lw.gate_proj, &lw.up_proj, &lw.down_proj)
        {
            let tmp_layer = crate::encoder::LayerGpuBuffers {
                attn_norm: lw.attn_norm.clone(),
                q_proj: dw.clone(),
                k_proj: dw.clone(),
                v_proj: dw.clone(),
                qkv_proj: dw.clone(),
                qkv_scales: None,
                qkv_format: dfmt.to_owned(),
                q_bias: lw.q_bias.clone(),
                k_bias: lw.k_bias.clone(),
                v_bias: lw.v_bias.clone(),
                qkv_bias: lw.qkv_bias.clone(),
                g_proj: None,
                g_proj_scales: None,
                g_proj_format: dfmt.to_owned(),
                o_proj: dw.clone(),
                o_proj_scales: ds.clone(),
                o_proj_format: *dfmt,
                q_norm: lw.q_norm.clone(),
                k_norm: lw.k_norm.clone(),
                post_attn_norm: None,
                ffn_norm: lw.ffn_norm.clone(),
                post_ffn_norm: None,
                gate_proj: gw.clone(),
                gate_proj_scales: gs.clone(),
                gate_proj_format: *gfmt,
                up_proj: uw.clone(),
                up_proj_scales: us.clone(),
                up_proj_format: *ufmt,
                down_proj: dw.clone(),
                down_proj_scales: ds.clone(),
                down_proj_format: *dfmt,
                moe_router_gate: dw.clone(),
            };
            // Always run out-of-place `num_tokens >= 2` path (writes proj_out_buf; safe since block_size >= 2).
            return MetalExecutor::encode_dense_mlp(
                pipeline_cache,
                enc,
                &tmp_layer,
                input_buf,
                gate_buf,
                up_buf,
                mlp_hidden_buf,
                proj_out_buf,
                proj_out_buf,
                num_tokens,
                h,
                inter,
                activation,
            );
        }

        Self::encode_dflash_linear(
            pipeline_cache,
            enc,
            &lw.gate_proj,
            input_buf,
            0,
            gate_buf,
            num_tokens,
            inter,
            h,
        )?;
        Self::encode_dflash_linear(
            pipeline_cache,
            enc,
            &lw.up_proj,
            input_buf,
            0,
            up_buf,
            num_tokens,
            inter,
            h,
        )?;
        let act_pso = pipeline_cache.get_or_compile("fused_gated_activation_bf16")?;
        let act_params = ActivationParams {
            num_elements: num_tokens * inter,
            variant: match activation {
                ActivationVariant::SwiGLU => 0,
                ActivationVariant::GeGLU => 1,
                ActivationVariant::ReLU => 2,
            },
        };
        enc.set_compute_pipeline_state(&act_pso);
        enc.set_buffer(0, Some(gate_buf), 0);
        enc.set_buffer(1, Some(up_buf), 0);
        enc.set_buffer(2, Some(mlp_hidden_buf), 0);
        enc.set_bytes(
            3,
            std::mem::size_of::<ActivationParams>() as u64,
            &act_params as *const _ as *const _,
        );
        enc.dispatch_thread_groups(
            MTLSize::new((num_tokens * inter).div_ceil(256) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
        Self::encode_dflash_linear(
            pipeline_cache,
            enc,
            &lw.down_proj,
            mlp_hidden_buf,
            0,
            proj_out_buf,
            num_tokens,
            h,
            inter,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dynamic_conv_prepare(
        pipeline_cache: &mut MetalPipelineCache,
        enc: &ComputeCommandEncoderRef,
        conv: &ConvSideWeights,
        x_buf: &Buffer,
        dyn_buf: &Buffer,
        out_buf: &Buffer,
        dummy_buf: &Buffer,
        num_tokens: u32,
        h: u32,
        conv_group_size: u32,
        num_groups: u32,
    ) -> Result<(), MetalError> {
        Self::encode_dflash_linear(
            pipeline_cache,
            enc,
            &conv.kernel_projection,
            x_buf,
            0,
            dyn_buf,
            num_tokens,
            4 * num_groups,
            h,
        )?;
        let base_stride_bytes = (h as u64) * 2;
        let params = DFlash2ConvParams {
            num_tokens,
            hidden_size: h,
            conv_group_size,
            num_groups,
            has_prev_state: 0,
            has_base_kernel: 1,
            k_row_stride: 4 * num_groups,
            k0_offset: 0,
            k1_offset: num_groups,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        MetalExecutor::encode_dflash2_two_tap_conv_bf16(
            pipeline_cache,
            enc,
            x_buf,
            Some(dummy_buf),
            dyn_buf,
            dyn_buf,
            Some(&conv.base_kernel),
            0,
            Some(&conv.base_kernel),
            base_stride_bytes,
            out_buf,
            &params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dynamic_conv_finish(
        pipeline_cache: &mut MetalPipelineCache,
        enc: &ComputeCommandEncoderRef,
        conv: &ConvSideWeights,
        x_buf: &Buffer,
        dyn_buf: &Buffer,
        out_buf: &Buffer,
        dummy_buf: &Buffer,
        num_tokens: u32,
        h: u32,
        conv_group_size: u32,
        num_groups: u32,
    ) -> Result<(), MetalError> {
        let base_stride_bytes = (h as u64) * 2;
        let params = DFlash2ConvParams {
            num_tokens,
            hidden_size: h,
            conv_group_size,
            num_groups,
            has_prev_state: 0,
            has_base_kernel: 1,
            k_row_stride: 4 * num_groups,
            k0_offset: 2 * num_groups,
            k1_offset: 3 * num_groups,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        MetalExecutor::encode_dflash2_two_tap_conv_bf16(
            pipeline_cache,
            enc,
            x_buf,
            Some(dummy_buf),
            dyn_buf,
            dyn_buf,
            Some(&conv.base_kernel),
            2 * base_stride_bytes,
            Some(&conv.base_kernel),
            3 * base_stride_bytes,
            out_buf,
            &params,
        )
    }

    /// Reads the current bounded KV ring tensor values for tests verifying sliding-window wrap-around.
    pub fn debug_ctx_len(&self) -> u32 {
        self.ctx_len
    }

    /// Reads raw float values from BF16 codebook helper (for testing).
    pub fn has_candidate_selector(&self) -> bool {
        self.selector.is_some()
    }

    pub fn selector_score_check(bits: u16) -> f32 {
        bf16_bits_to_f32(bits)
    }
}
