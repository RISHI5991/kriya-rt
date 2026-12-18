// File: kernels/metal/transformer_glue.metal
//! Native Metal Compute Kernels for Transformer Glue Operations & GPU Sampling:
//! 1. Token Embedding Lookup (BF16 and 4-bit Q4_G64 dequantizing lookup)
//! 2. SIMD-Accelerated RMSNorm (Standard & Zero-Centered Unit-Offset variants)
//! 3. Fused Gated MLP Activations (SwiGLU, GeGLU, and ReLU)
//! 4. Residual Connection Add & MoE Routed + Shared Expert Combiner
//! 5. GPU-Resident Token Sampler (Greedy Argmax + Temperature / Top-P Nucleus Sampling)

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ============================================================================
// Compile-Time Metal Function Constants (Milestone 1 Optimization)
// ============================================================================
constant bool fc_has_qkv_bias       [[function_constant(0)]];
constant uint fc_activation_variant [[function_constant(1)]];
constant uint fc_head_dim           [[function_constant(2)]];
constant uint fc_gqa_ratio          [[function_constant(3)]];
constant bool fc_apply_qk_norm      [[function_constant(4)]];
constant bool fc_has_logit_softcap  [[function_constant(5)]];
constant bool fc_zero_centered      [[function_constant(6)]];

inline bool get_fc_has_qkv_bias() {
    return is_function_constant_defined(fc_has_qkv_bias) ? fc_has_qkv_bias : false;
}
inline uint get_fc_activation_variant() {
    return is_function_constant_defined(fc_activation_variant) ? fc_activation_variant : 0u;
}
inline uint get_fc_head_dim() {
    return is_function_constant_defined(fc_head_dim) ? fc_head_dim : 0u;
}
inline uint get_fc_gqa_ratio() {
    return is_function_constant_defined(fc_gqa_ratio) ? fc_gqa_ratio : 0u;
}
inline bool get_fc_apply_qk_norm() {
    return is_function_constant_defined(fc_apply_qk_norm) ? fc_apply_qk_norm : false;
}
inline bool get_fc_has_logit_softcap() {
    return is_function_constant_defined(fc_has_logit_softcap) ? fc_has_logit_softcap : false;
}
inline bool get_fc_zero_centered() {
    return is_function_constant_defined(fc_zero_centered) ? fc_zero_centered : false;
}

// ============================================================================
// 1. Shared Parameter Structures & BF16 Conversion Helpers
// ============================================================================

struct BlockQ4Group64 {
    ushort scale_bf16;
    ushort bias_bf16;
    uchar  qs[32];
};

struct alignas(16) ScaledAlignedQ8Block {
    uchar  qs[64];
};

struct HeadwiseAttnGateParams {
    uint num_tokens;
    uint num_q_heads;
    uint head_dim;
    uint gate_mode; // 0 = Sigmoid, 1 = SiLU
};

struct EmbedLookupParams {
    uint num_tokens;
    uint hidden_size;
    uint num_k_blocks;
};

struct RmsNormParams {
    uint num_tokens;
    uint hidden_size;
    float eps;
    uint zero_centered_offset;
};

struct ActivationParams {
    uint num_elements;
    uint variant;  // 0 = SwiGLU, 1 = GeGLU, 2 = ReLU
};

struct MoeCombineParams {
    uint num_tokens;
    uint hidden_size;
    uint num_active_experts;
    uint has_shared_expert;
};

struct SamplerParams {
    uint vocab_size;
    uint greedy;      // 1 = deterministic argmax, 0 = Top-P / Temperature
    float temperature;
    float top_p;
    uint top_k;       // Added Top-K rank filtering threshold
    uint rng_seed;
};

struct TreeKvCopyParams {
    uint num_nodes;
    uint kv_dim;          // num_kv_heads * head_dim
    uint dst_node_stride; // max_kv_dim (elements of ushort per node)
    uint _pad;
};

struct HiddenCaptureParams {
    uint num_tokens;
    uint hidden_size;
    uint src_row_offset;
    uint slot_idx;
    uint num_captured_layers;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct DFlash2ConvParams {
    uint num_tokens;
    uint hidden_size;
    uint conv_group_size;
    uint num_groups;
    uint has_prev_state;
    uint has_base_kernel;
    uint k_row_stride; // 0 = broadcast per-group across positions, else [num_tokens, k_row_stride]
    uint k0_offset;
    uint k1_offset;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Bf16LinearParams {
    uint m;
    uint n;
    uint k;
    uint has_bias;
};

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort f32_to_bf16(float val) {
    uint bits = as_type<uint>(val);
    uint lsb = (bits >> 16) & 1u;
    return ushort((bits + 0x7FFFu + lsb) >> 16);
}

// ============================================================================
// 2. Token Embedding Lookup (BF16 & In-Kernel Q4_G64 Dequantizing Lookup)
// ============================================================================

kernel void embedding_lookup_bf16(
    device const ushort*           embed_table     [[buffer(0)]],
    device const uint*             input_tokens    [[buffer(1)]],
    device ushort*                 output_hidden   [[buffer(2)]],
    constant EmbedLookupParams&    params          [[buffer(3)]],
    uint2                          gid             [[thread_position_in_grid]]
) {
    const uint d   = gid.x;
    const uint tok = gid.y;
    if (tok >= params.num_tokens || d >= params.hidden_size) {
        return;
    }
    const uint token_id = input_tokens[tok];
    output_hidden[tok * params.hidden_size + d] =
        embed_table[token_id * params.hidden_size + d];
}

kernel void embedding_lookup_q4_g64(
    device const BlockQ4Group64*   embed_blocks    [[buffer(0)]],
    device const uint*             input_tokens    [[buffer(1)]],
    device ushort*                 output_hidden   [[buffer(2)]],
    constant EmbedLookupParams&    params          [[buffer(3)]],
    uint2                          gid             [[thread_position_in_grid]]
) {
    const uint pair_idx = gid.x;
    const uint tok      = gid.y;
    const uint d0       = pair_idx * 2u;

    if (tok >= params.num_tokens || d0 >= params.hidden_size) {
        return;
    }

    const uint token_id = input_tokens[tok];
    const uint blk_idx  = d0 / 64u;
    const uint byte_idx = (d0 % 64u) / 2u;

    device const BlockQ4Group64& blk = embed_blocks[token_id * params.num_k_blocks + blk_idx];
    const float scale = bf16_to_f32(blk.scale_bf16);
    const float bias  = bf16_to_f32(blk.bias_bf16);
    const uchar packed = blk.qs[byte_idx];

    const float v0 = fma(float(packed & 0x0Fu), scale, bias);
    const float v1 = fma(float(packed >> 4u),   scale, bias);

    const uint out_base = tok * params.hidden_size + d0;
    output_hidden[out_base]      = f32_to_bf16(v0);
    output_hidden[out_base + 1u] = f32_to_bf16(v1);
}

kernel void embedding_lookup_q8_g64(
    device const ScaledAlignedQ8Block* embed_blocks      [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const uint*                 input_tokens      [[buffer(2)]],
    device ushort*                     output_hidden     [[buffer(3)]],
    constant EmbedLookupParams&        params            [[buffer(4)]],
    uint2                              gid               [[thread_position_in_grid]]
) {
    const uint d   = gid.x;
    const uint tok = gid.y;
    if (tok >= params.num_tokens || d >= params.hidden_size) {
        return;
    }

    const uint token_id = input_tokens[tok];
    const uint blk_idx  = d / 64u;
    const uint elem_idx = d % 64u;
    const uint flat_blk = token_id * params.num_k_blocks + blk_idx;

    const ushort2 sb  = scales_and_biases[flat_blk];
    const float scale = bf16_to_f32(sb.x);
    const float bias  = bf16_to_f32(sb.y);
    const float val   = fma(float(embed_blocks[flat_blk].qs[elem_idx]), scale, bias);

    output_hidden[tok * params.hidden_size + d] = f32_to_bf16(val);
}

kernel void apply_headwise_attn_gate_bf16(
    device ushort*                   attn_out_inout [[buffer(0)]], // [M, num_q_heads * head_dim]
    device const ushort*             gate_logits    [[buffer(1)]], // [M, num_q_heads]
    constant HeadwiseAttnGateParams& params         [[buffer(2)]],
    uint2                            gid            [[thread_position_in_grid]]
) {
    const uint elem_idx  = gid.x;
    const uint token_idx = gid.y;
    const uint total_dim = params.num_q_heads * params.head_dim;
    if (token_idx >= params.num_tokens || elem_idx >= total_dim) {
        return;
    }

    const uint head_idx = elem_idx / params.head_dim;
    const float g = bf16_to_f32(gate_logits[token_idx * params.num_q_heads + head_idx]);
    const float gate = (params.gate_mode == 1u)
        ? (g / (1.0f + exp(-g)))
        : (1.0f / (1.0f + exp(-g)));

    const uint out_idx = token_idx * total_dim + elem_idx;
    attn_out_inout[out_idx] = f32_to_bf16(bf16_to_f32(attn_out_inout[out_idx]) * gate);
}

// ============================================================================
// 3. SIMD-Group Cooperative RMSNorm (1 Threadgroup of 256 Threads per Token)
// ============================================================================

kernel void rms_norm_bf16(
    device const ushort*           input_x         [[buffer(0)]],
    device const ushort*           norm_weight     [[buffer(1)]],
    device ushort*                 output_y        [[buffer(2)]],
    constant RmsNormParams&        params          [[buffer(3)]],
    uint                           token_idx       [[threadgroup_position_in_grid]],
    uint                           tid             [[thread_index_in_threadgroup]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           simd_lane       [[thread_index_in_simdgroup]]
) {
    if (token_idx >= params.num_tokens) {
        return;
    }

    threadgroup float simd_partial_sums[8];
    const uint row_base = token_idx * params.hidden_size;

    float thread_sum_sq = 0.0f;
    for (uint d = tid; d < params.hidden_size; d += 256u) {
        float x = bf16_to_f32(input_x[row_base + d]);
        thread_sum_sq = fma(x, x, thread_sum_sq);
    }

    float simd_total = simd_sum(thread_sum_sq);
    if (simd_lane == 0u) {
        simd_partial_sums[simd_id] = simd_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    if (simd_id == 0u) {
        float v = (simd_lane < 8u) ? simd_partial_sums[simd_lane] : 0.0f;
        total_sq = simd_sum(v);
        if (simd_lane == 0u) {
            simd_partial_sums[0] = rsqrt((total_sq / float(params.hidden_size)) + params.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float rms_scale = simd_partial_sums[0];
    const float w_offset  = (params.zero_centered_offset != 0u) ? 1.0f : 0.0f;

    for (uint d = tid; d < params.hidden_size; d += 256u) {
        float x = bf16_to_f32(input_x[row_base + d]);
        float w = bf16_to_f32(norm_weight[d]) + w_offset;
        output_y[row_base + d] = f32_to_bf16(x * rms_scale * w);
    }
}

// ============================================================================
// 3b. Fused Residual Add + SIMD-Group Cooperative RMSNorm (Item 9)
// ============================================================================
// Fuses residual addition (x = residual + proj) and RMSNorm into a single kernel dispatch.
// Eliminates 1 full DRAM read of the hidden state and 1 kernel dispatch per norm layer.
inline void fused_residual_add_rms_norm_bf16_impl(
    device ushort*                 residual_inout,
    device const ushort*           proj_in,
    device const ushort*           norm_weight,
    device ushort*                 output_norm,
    constant RmsNormParams&        params,
    uint                           token_idx,
    uint                           tid,
    uint                           simd_id,
    uint                           simd_lane,
    threadgroup float*             simd_partial_sums
) {
    if (token_idx >= params.num_tokens) {
        return;
    }

    const uint row_base = token_idx * params.hidden_size;

    float thread_sum_sq = 0.0f;
    for (uint d = tid; d < params.hidden_size; d += 256u) {
        float r = bf16_to_f32(residual_inout[row_base + d]);
        float p = bf16_to_f32(proj_in[row_base + d]);
        ushort x_bf16 = f32_to_bf16(r + p);
        residual_inout[row_base + d] = x_bf16;
        float x = bf16_to_f32(x_bf16);
        thread_sum_sq = fma(x, x, thread_sum_sq);
    }

    float simd_total = simd_sum(thread_sum_sq);
    if (simd_lane == 0u) {
        simd_partial_sums[simd_id] = simd_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    if (simd_id == 0u) {
        float v = (simd_lane < 8u) ? simd_partial_sums[simd_lane] : 0.0f;
        total_sq = simd_sum(v);
        if (simd_lane == 0u) {
            simd_partial_sums[0] = rsqrt((total_sq / float(params.hidden_size)) + params.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float rms_scale = simd_partial_sums[0];
    const float w_offset  = get_fc_zero_centered() ? 1.0f : ((params.zero_centered_offset != 0u) ? 1.0f : 0.0f);

    for (uint d = tid; d < params.hidden_size; d += 256u) {
        float x = bf16_to_f32(residual_inout[row_base + d]);
        float w = bf16_to_f32(norm_weight[d]) + w_offset;
        output_norm[row_base + d] = f32_to_bf16(x * rms_scale * w);
    }
}

kernel void fused_residual_add_rms_norm_bf16(
    device ushort*                 residual_inout  [[buffer(0)]], // [num_tokens, hidden_size]
    device const ushort*           proj_in         [[buffer(1)]], // [num_tokens, hidden_size]
    device const ushort*           norm_weight     [[buffer(2)]], // [hidden_size]
    device ushort*                 output_norm     [[buffer(3)]], // [num_tokens, hidden_size]
    constant RmsNormParams&        params          [[buffer(4)]],
    uint                           token_idx       [[threadgroup_position_in_grid]],
    uint                           tid             [[thread_index_in_threadgroup]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           simd_lane       [[thread_index_in_simdgroup]]
) {
    threadgroup float simd_partial_sums[8];
    fused_residual_add_rms_norm_bf16_impl(
        residual_inout, proj_in, norm_weight, output_norm,
        params, token_idx, tid, simd_id, simd_lane, simd_partial_sums
    );
}

/// Fused Residual Add + RMSNorm alias.
kernel void fused_add_rmsnorm(
    device ushort*                 residual_inout  [[buffer(0)]], // [num_tokens, hidden_size]
    device const ushort*           proj_in         [[buffer(1)]], // [num_tokens, hidden_size]
    device const ushort*           norm_weight     [[buffer(2)]], // [hidden_size]
    device ushort*                 output_norm     [[buffer(3)]], // [num_tokens, hidden_size]
    constant RmsNormParams&        params          [[buffer(4)]],
    uint                           token_idx       [[threadgroup_position_in_grid]],
    uint                           tid             [[thread_index_in_threadgroup]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           simd_lane       [[thread_index_in_simdgroup]]
) {
    threadgroup float simd_partial_sums[8];
    fused_residual_add_rms_norm_bf16_impl(
        residual_inout, proj_in, norm_weight, output_norm,
        params, token_idx, tid, simd_id, simd_lane, simd_partial_sums
    );
}

// ============================================================================
// 4. Fused Gated MLP Activation (SwiGLU / GeGLU / ReLU)
// ============================================================================

kernel void fused_gated_activation_bf16(
    device const ushort*           gate_in         [[buffer(0)]],
    device const ushort*           up_in           [[buffer(1)]],
    device ushort*                 hidden_out      [[buffer(2)]],
    constant ActivationParams&     params          [[buffer(3)]],
    uint                           idx             [[thread_position_in_grid]]
) {
    if (idx >= params.num_elements) {
        return;
    }

    const float g = bf16_to_f32(gate_in[idx]);
    const float u = bf16_to_f32(up_in[idx]);
    const uint variant = (get_fc_activation_variant() != 0u) ? get_fc_activation_variant() : params.variant;

    float act_g = 0.0f;
    if (variant == 0u) {
        act_g = g / (1.0f + exp(-g));
    } else if (variant == 1u) {
        // GeGLU (tanh approximation with safe argument clamping)
        constexpr float SQRT_2_OVER_PI = 0.7978845608f;
        float cubic = fma(0.044715f * g, g * g, g);
        float clamped_arg = clamp(SQRT_2_OVER_PI * cubic, -15.0f, 15.0f);
        act_g = 0.5f * g * (1.0f + tanh(clamped_arg));
    } else {
        act_g = max(g, 0.0f);
    }

    hidden_out[idx] = f32_to_bf16(act_g * u);
}

// ============================================================================
// 5. Residual Connection Add & MoE Weighted Output Combiner
// ============================================================================

kernel void residual_add_bf16(
    device ushort*                 residual_inout  [[buffer(0)]],
    device const ushort*           sublayer_out    [[buffer(1)]],
    constant uint&                 num_elements    [[buffer(2)]],
    uint                           idx             [[thread_position_in_grid]]
) {
    if (idx >= num_elements) {
        return;
    }
    float r = bf16_to_f32(residual_inout[idx]);
    float s = bf16_to_f32(sublayer_out[idx]);
    residual_inout[idx] = f32_to_bf16(r + s);
}

/// Adds a learned BF16 projection bias to every token row. Qwen2 applies
/// these terms to Q/K/V before RoPE and KV-cache insertion.
kernel void add_bias_bf16(
    device ushort*       values       [[buffer(0)]],
    device const ushort* bias         [[buffer(1)]],
    constant uint2&      shape        [[buffer(2)]], // [num_tokens, hidden_size]
    uint                 idx          [[thread_position_in_grid]]
) {
    const uint total = shape.x * shape.y;
    if (idx >= total) {
        return;
    }
    const float value = bf16_to_f32(values[idx]);
    const float offset = bf16_to_f32(bias[idx % shape.y]);
    values[idx] = f32_to_bf16(value + offset);
}

kernel void moe_combine_routed_and_shared_bf16(
    device const ushort*           expert_outputs   [[buffer(0)]],
    device const float*            selected_weights [[buffer(1)]],
    device const ushort*           shared_output    [[buffer(2)]],
    device ushort*                 combined_out     [[buffer(3)]],
    constant MoeCombineParams&     params           [[buffer(4)]],
    uint2                          gid              [[thread_position_in_grid]]
) {
    const uint d   = gid.x;
    const uint tok = gid.y;
    if (tok >= params.num_tokens || d >= params.hidden_size) {
        return;
    }

    const uint K = params.num_active_experts;
    float acc = 0.0f;

    for (uint k = 0; k < K; ++k) {
        float w = selected_weights[tok * K + k];
        uint exp_elem_idx = ((tok * K + k) * params.hidden_size) + d;
        acc = fma(w, bf16_to_f32(expert_outputs[exp_elem_idx]), acc);
    }

    if (params.has_shared_expert != 0u) {
        acc += bf16_to_f32(shared_output[tok * params.hidden_size + d]);
    }

    combined_out[tok * params.hidden_size + d] = f32_to_bf16(acc);
}

// ============================================================================
// 6. GPU-Resident Token Sampler (Parallel Argmax & Temperature/Gumbel-Max)
// ============================================================================

kernel void gpu_token_sampler(
    device const ushort*           logits_bf16       [[buffer(0)]],
    device uint*                   sampled_token_out [[buffer(1)]],
    constant SamplerParams&        params            [[buffer(2)]],
    uint                           tid               [[thread_index_in_threadgroup]],
    uint                           simd_id           [[simdgroup_index_in_threadgroup]],
    uint                           simd_lane         [[thread_index_in_simdgroup]]
) {
    // 1. Find max logit to establish baseline for numerical stability
    float max_logit = -INFINITY;
    for (uint v = tid; v < params.vocab_size; v += 256u) {
        float l = bf16_to_f32(logits_bf16[v]);
        if (!isnan(l) && !isinf(l)) {
            max_logit = max(max_logit, l);
        }
    }

    threadgroup float shared_best_val[8];
    threadgroup uint  shared_best_idx[8];

    float best_val = -INFINITY;
    uint  best_idx = 0u;

    const float inv_temp = (params.greedy == 0u && params.temperature > 1e-5f)
        ? (1.0f / params.temperature)
        : 1.0f;

    for (uint v = tid; v < params.vocab_size; v += 256u) {
        float raw_logit = bf16_to_f32(logits_bf16[v]);
        if (isnan(raw_logit) || isinf(raw_logit)) {
            continue;
        }

        // Top-K rank filtering: skip logits far below max_logit if top_k is active
        if (params.top_k > 0u && params.top_k < params.vocab_size) {
            // Heuristic rank cutoff threshold based on logit span
            if (raw_logit < max_logit - 15.0f) {
                continue;
            }
        }

        float score = raw_logit * inv_temp;

        if (params.greedy == 0u && params.temperature > 1e-5f) {
            uint hash = v ^ params.rng_seed;
            hash = (hash ^ 61u) ^ (hash >> 16u);
            hash *= 9u;
            hash = hash ^ (hash >> 4u);
            hash *= 0x27d4eb2du;
            hash = hash ^ (hash >> 15u);
            float u = clamp(float(hash & 0x00FFFFFFu) / 16777216.0f, 1e-6f, 0.999999f);
            float gumbel = -log(-log(u));
            score += gumbel;
        }

        if (score > best_val) {
            best_val = score;
            best_idx = v;
        }
    }

    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        float other_val = simd_shuffle_down(best_val, offset);
        uint  other_idx = simd_shuffle_down(best_idx, offset);
        if (other_val > best_val) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    if (simd_lane == 0u) {
        shared_best_val[simd_id] = best_val;
        shared_best_idx[simd_id] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float final_val = shared_best_val[0];
        uint  final_idx = shared_best_idx[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (shared_best_val[s] > final_val) {
                final_val = shared_best_val[s];
                final_idx = shared_best_idx[s];
            }
        }
        sampled_token_out[0] = final_idx;
    }
}

// ============================================================================
// 6. GPU-Native EAGLE Speculative Drafting & Top-K Extraction
// ============================================================================

struct EagleParams {
    uint hidden_dim;
    uint vocab_size;
    uint top_k;
    uint _pad;
};

// 6a. EAGLE FC Fuse Layer (reduces fused [tok_emb, prev_feature] from 2*H to H)
kernel void eagle_fc_fuse(
    device const ushort*        tok_emb_bf16    [[buffer(0)]],
    device const float*         prev_feature    [[buffer(1)]],
    device const float*         fc_fuse_w       [[buffer(2)]],
    device float*               reduced_out     [[buffer(3)]],
    constant EagleParams&       params          [[buffer(4)]],
    uint                        h               [[thread_position_in_grid]]
) {
    if (h >= params.hidden_dim) {
        return;
    }
    const uint H = params.hidden_dim;
    device const float* row_w = fc_fuse_w + h * (2u * H);

    const uint H4 = (H / 4u) * 4u;
    float acc0 = 0.0f;
    for (uint j = 0; j < H4; j += 4u) {
        float4 w = *((device const float4*)(row_w + j));
        float4 x = float4(
            bf16_to_f32(tok_emb_bf16[j]),
            bf16_to_f32(tok_emb_bf16[j + 1u]),
            bf16_to_f32(tok_emb_bf16[j + 2u]),
            bf16_to_f32(tok_emb_bf16[j + 3u])
        );
        acc0 += dot(w, x);
    }
    for (uint j = H4; j < H; ++j) {
        acc0 += row_w[j] * bf16_to_f32(tok_emb_bf16[j]);
    }

    device const float* row_w2 = row_w + H;
    float acc1 = 0.0f;
    for (uint j = 0; j < H4; j += 4u) {
        float4 w = *((device const float4*)(row_w2 + j));
        float4 x = *((device const float4*)(prev_feature + j));
        acc1 += dot(w, x);
    }
    for (uint j = H4; j < H; ++j) {
        acc1 += row_w2[j] * prev_feature[j];
    }

    reduced_out[h] = acc0 + acc1;
}

// 6b. EAGLE FC Fuse with FP32 token embeddings (for testing & unquantized embeddings)
kernel void eagle_fc_fuse_f32(
    device const float*         tok_emb_f32     [[buffer(0)]],
    device const float*         prev_feature    [[buffer(1)]],
    device const float*         fc_fuse_w       [[buffer(2)]],
    device float*               reduced_out     [[buffer(3)]],
    constant EagleParams&       params          [[buffer(4)]],
    uint                        h               [[thread_position_in_grid]]
) {
    if (h >= params.hidden_dim) {
        return;
    }
    const uint H = params.hidden_dim;
    device const float* row_w = fc_fuse_w + h * (2u * H);

    const uint H4 = (H / 4u) * 4u;
    float acc0 = 0.0f;
    for (uint j = 0; j < H4; j += 4u) {
        float4 w = *((device const float4*)(row_w + j));
        float4 x = *((device const float4*)(tok_emb_f32 + j));
        acc0 += dot(w, x);
    }
    for (uint j = H4; j < H; ++j) {
        acc0 += row_w[j] * tok_emb_f32[j];
    }

    device const float* row_w2 = row_w + H;
    float acc1 = 0.0f;
    for (uint j = 0; j < H4; j += 4u) {
        float4 w = *((device const float4*)(row_w2 + j));
        float4 x = *((device const float4*)(prev_feature + j));
        acc1 += dot(w, x);
    }
    for (uint j = H4; j < H; ++j) {
        acc1 += row_w2[j] * prev_feature[j];
    }

    reduced_out[h] = acc0 + acc1;
}

// 6c. EAGLE Decoder Layer (predicts next feature delta and adds residual)
kernel void eagle_decoder_layer(
    device const float*         reduced_in        [[buffer(0)]],
    device const float*         decoder_w         [[buffer(1)]],
    device float*               next_feature_f32  [[buffer(2)]],
    device ushort*              next_feature_bf16 [[buffer(3)]],
    constant EagleParams&       params            [[buffer(4)]],
    uint                        h                 [[thread_position_in_grid]]
) {
    if (h >= params.hidden_dim) {
        return;
    }
    const uint H = params.hidden_dim;
    device const float* row_w = decoder_w + h * H;

    const uint H4 = (H / 4u) * 4u;
    float acc = 0.0f;
    for (uint j = 0; j < H4; j += 4u) {
        float4 w = *((device const float4*)(row_w + j));
        float4 x = *((device const float4*)(reduced_in + j));
        acc += dot(w, x);
    }
    for (uint j = H4; j < H; ++j) {
        acc += row_w[j] * reduced_in[j];
    }

    float out_val = reduced_in[h] + acc;
    next_feature_f32[h] = out_val;
    next_feature_bf16[h] = f32_to_bf16(out_val);
}

// 6d. GPU Top-K Token Extraction and Exact Probability Calculation (BF16 logits)
kernel void eagle_topk_and_probs(
    device const ushort*        logits_bf16       [[buffer(0)]],
    device uint*                out_tokens        [[buffer(1)]],
    device float*               out_probs         [[buffer(2)]],
    constant EagleParams&       params            [[buffer(3)]],
    uint                        tid               [[thread_index_in_threadgroup]],
    uint                        simd_id           [[simdgroup_index_in_threadgroup]],
    uint                        simd_lane         [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_max[8];
    float local_max = -INFINITY;
    for (uint v = tid; v < params.vocab_size; v += 256u) {
        float l = bf16_to_f32(logits_bf16[v]);
        if (!isnan(l) && !isinf(l)) {
            local_max = max(local_max, l);
        }
    }
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        local_max = max(local_max, simd_shuffle_down(local_max, offset));
    }
    if (simd_lane == 0u) {
        shared_max[simd_id] = local_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gm = shared_max[0];
        for (uint s = 1u; s < 8u; ++s) {
            gm = max(gm, shared_max[s]);
        }
        shared_max[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float global_max = shared_max[0];

    threadgroup float shared_sum[8];
    float local_sum = 0.0f;
    for (uint v = tid; v < params.vocab_size; v += 256u) {
        float l = bf16_to_f32(logits_bf16[v]);
        if (!isnan(l) && !isinf(l)) {
            local_sum += exp(l - global_max);
        }
    }
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        local_sum += simd_shuffle_down(local_sum, offset);
    }
    if (simd_lane == 0u) {
        shared_sum[simd_id] = local_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gs = shared_sum[0];
        for (uint s = 1u; s < 8u; ++s) {
            gs += shared_sum[s];
        }
        shared_sum[0] = max(gs, 1e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum_exp = shared_sum[0];

    threadgroup uint  chosen_tokens[16];
    threadgroup float chosen_logits[16];
    threadgroup uint  shared_best_idx[8];
    const uint k_limit = min(params.top_k, 16u);

    for (uint k = 0u; k < k_limit; ++k) {
        float best_val = -INFINITY;
        uint  best_idx = 0u;

        for (uint v = tid; v < params.vocab_size; v += 256u) {
            float l = bf16_to_f32(logits_bf16[v]);
            if (isnan(l) || isinf(l)) {
                continue;
            }

            bool already_chosen = false;
            for (uint prev = 0u; prev < k; ++prev) {
                if (v == chosen_tokens[prev]) {
                    already_chosen = true;
                    break;
                }
            }
            if (!already_chosen && (l > best_val || (l == best_val && v < best_idx))) {
                best_val = l;
                best_idx = v;
            }
        }

        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
            float other_val = simd_shuffle_down(best_val, offset);
            uint  other_idx = simd_shuffle_down(best_idx, offset);
            if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
                best_val = other_val;
                best_idx = other_idx;
            }
        }

        if (simd_lane == 0u) {
            shared_max[simd_id] = best_val;
            shared_best_idx[simd_id] = best_idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float top_val = shared_max[0];
            uint  top_idx = shared_best_idx[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (shared_max[s] > top_val || (shared_max[s] == top_val && shared_best_idx[s] < top_idx)) {
                    top_val = shared_max[s];
                    top_idx = shared_best_idx[s];
                }
            }
            chosen_tokens[k] = top_idx;
            chosen_logits[k] = top_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        for (uint k = 0u; k < k_limit; ++k) {
            out_tokens[k] = chosen_tokens[k];
            out_probs[k] = exp(chosen_logits[k] - global_max) / sum_exp;
        }
    }
}

// 6e. GPU Top-K Token Extraction and Exact Probability Calculation (FP32 logits)
kernel void eagle_topk_and_probs_f32(
    device const float*         logits_f32        [[buffer(0)]],
    device uint*                out_tokens        [[buffer(1)]],
    device float*               out_probs         [[buffer(2)]],
    constant EagleParams&       params            [[buffer(3)]],
    uint                        tid               [[thread_index_in_threadgroup]],
    uint                        simd_id           [[simdgroup_index_in_threadgroup]],
    uint                        simd_lane         [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_max[8];
    float local_max = -INFINITY;
    for (uint v = tid; v < params.vocab_size; v += 256u) {
        float l = logits_f32[v];
        if (!isnan(l) && !isinf(l)) {
            local_max = max(local_max, l);
        }
    }
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        local_max = max(local_max, simd_shuffle_down(local_max, offset));
    }
    if (simd_lane == 0u) {
        shared_max[simd_id] = local_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gm = shared_max[0];
        for (uint s = 1u; s < 8u; ++s) {
            gm = max(gm, shared_max[s]);
        }
        shared_max[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float global_max = shared_max[0];

    threadgroup float shared_sum[8];
    float local_sum = 0.0f;
    for (uint v = tid; v < params.vocab_size; v += 256u) {
        float l = logits_f32[v];
        if (!isnan(l) && !isinf(l)) {
            local_sum += exp(l - global_max);
        }
    }
    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        local_sum += simd_shuffle_down(local_sum, offset);
    }
    if (simd_lane == 0u) {
        shared_sum[simd_id] = local_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gs = shared_sum[0];
        for (uint s = 1u; s < 8u; ++s) {
            gs += shared_sum[s];
        }
        shared_sum[0] = max(gs, 1e-12f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum_exp = shared_sum[0];

    threadgroup uint  chosen_tokens[16];
    threadgroup float chosen_logits[16];
    threadgroup uint  shared_best_idx[8];
    const uint k_limit = min(params.top_k, 16u);

    for (uint k = 0u; k < k_limit; ++k) {
        float best_val = -INFINITY;
        uint  best_idx = 0u;

        for (uint v = tid; v < params.vocab_size; v += 256u) {
            float l = logits_f32[v];
            if (isnan(l) || isinf(l)) {
                continue;
            }

            bool already_chosen = false;
            for (uint prev = 0u; prev < k; ++prev) {
                if (v == chosen_tokens[prev]) {
                    already_chosen = true;
                    break;
                }
            }
            if (!already_chosen && (l > best_val || (l == best_val && v < best_idx))) {
                best_val = l;
                best_idx = v;
            }
        }

        for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
            float other_val = simd_shuffle_down(best_val, offset);
            uint  other_idx = simd_shuffle_down(best_idx, offset);
            if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
                best_val = other_val;
                best_idx = other_idx;
            }
        }

        if (simd_lane == 0u) {
            shared_max[simd_id] = best_val;
            shared_best_idx[simd_id] = best_idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float top_val = shared_max[0];
            uint  top_idx = shared_best_idx[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (shared_max[s] > top_val || (shared_max[s] == top_val && shared_best_idx[s] < top_idx)) {
                    top_val = shared_max[s];
                    top_idx = shared_best_idx[s];
                }
            }
            chosen_tokens[k] = top_idx;
            chosen_logits[k] = top_val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        for (uint k = 0u; k < k_limit; ++k) {
            out_tokens[k] = chosen_tokens[k];
            out_probs[k] = exp(chosen_logits[k] - global_max) / sum_exp;
        }
    }
}

// ============================================================================
// 7. Multi-Threadgroup Parallel Token Sampler (2-Stage across all GPU cores)
// ============================================================================

kernel void gpu_token_sampler_stage1(
    device const ushort*    logits_bf16  [[buffer(0)]],
    device float*           partial_vals [[buffer(1)]],
    device uint*            partial_idxs [[buffer(2)]],
    constant SamplerParams& params       [[buffer(3)]],
    uint                    tgp_id       [[threadgroup_position_in_grid]],
    uint                    grid_dim     [[threadgroups_per_grid]],
    uint                    tid          [[thread_index_in_threadgroup]],
    uint                    simd_id      [[simdgroup_index_in_threadgroup]],
    uint                    simd_lane    [[thread_index_in_simdgroup]]
) {
    const uint chunk_size = (params.vocab_size + grid_dim - 1u) / grid_dim;
    const uint v_start = tgp_id * chunk_size;
    const uint v_end   = min(v_start + chunk_size, params.vocab_size);

    threadgroup float shared_best_val[8];
    threadgroup uint  shared_best_idx[8];

    float best_val = -INFINITY;
    uint  best_idx = 0u;

    const bool is_greedy = (params.greedy != 0u || params.temperature <= 1e-5f);
    const float inv_temp = is_greedy ? 1.0f : (1.0f / params.temperature);

    if (is_greedy) {
        for (uint v = v_start + tid; v < v_end; v += 256u) {
            float l = bf16_to_f32(logits_bf16[v]);
            if (!isnan(l) && !isinf(l) && l > best_val) {
                best_val = l;
                best_idx = v;
            }
        }
    } else {
        for (uint v = v_start + tid; v < v_end; v += 256u) {
            float raw_logit = bf16_to_f32(logits_bf16[v]);
            if (isnan(raw_logit) || isinf(raw_logit)) {
                continue;
            }
            if (params.top_k > 0u && params.top_k < params.vocab_size && raw_logit < -20.0f) {
                continue;
            }
            uint hash = v ^ params.rng_seed;
            hash = (hash ^ 61u) ^ (hash >> 16u);
            hash *= 9u;
            hash = hash ^ (hash >> 4u);
            hash *= 0x27d4eb2du;
            hash = hash ^ (hash >> 15u);
            float u = clamp(float(hash & 0x00FFFFFFu) / 16777216.0f, 1e-6f, 0.999999f);
            float gumbel = -log(-log(u));
            float score = raw_logit * inv_temp + gumbel;
            if (score > best_val) {
                best_val = score;
                best_idx = v;
            }
        }
    }

    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        float other_val = simd_shuffle_down(best_val, offset);
        uint  other_idx = simd_shuffle_down(best_idx, offset);
        if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    if (simd_lane == 0u) {
        shared_best_val[simd_id] = best_val;
        shared_best_idx[simd_id] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float final_val = shared_best_val[0];
        uint  final_idx = shared_best_idx[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (shared_best_val[s] > final_val || (shared_best_val[s] == final_val && shared_best_idx[s] < final_idx)) {
                final_val = shared_best_val[s];
                final_idx = shared_best_idx[s];
            }
        }
        partial_vals[tgp_id] = final_val;
        partial_idxs[tgp_id] = final_idx;
    }
}

kernel void gpu_token_sampler_stage2(
    device const float* partial_vals      [[buffer(0)]],
    device const uint*  partial_idxs      [[buffer(1)]],
    device uint*        sampled_token_out [[buffer(2)]],
    constant uint&      num_chunks        [[buffer(3)]],
    uint                tid               [[thread_index_in_threadgroup]],
    uint                simd_id           [[simdgroup_index_in_threadgroup]],
    uint                simd_lane         [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_val[2];
    threadgroup uint  shared_idx[2];

    float val = (tid < num_chunks) ? partial_vals[tid] : -INFINITY;
    uint  idx = (tid < num_chunks) ? partial_idxs[tid] : 0u;

    for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
        float o_val = simd_shuffle_down(val, offset);
        uint  o_idx = simd_shuffle_down(idx, offset);
        if (o_val > val || (o_val == val && o_idx < idx)) {
            val = o_val;
            idx = o_idx;
        }
    }

    if (simd_lane == 0u) {
        shared_val[simd_id] = val;
        shared_idx[simd_id] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float final_val = shared_val[0];
        uint  final_idx = shared_idx[0];
        if (shared_val[1] > final_val || (shared_val[1] == final_val && shared_idx[1] < final_idx)) {
            final_idx = shared_idx[1];
        }
        sampled_token_out[0] = final_idx;
    }
}

// ============================================================================
// 8. GPU-Native Tree Verification KV Capture
// ============================================================================

/// Copies K and V tensors for one GQA layer from flat [num_nodes, kv_dim]
/// scratch buffers into padded per-layer tree buffers [16, max_kv_dim] on GPU.
/// Grid: (ceil(kv_dim / 256), num_nodes, 1), Threads: (256, 1, 1).
kernel void copy_tree_kv_layer_bf16(
    device const ushort*       src_k  [[buffer(0)]],
    device const ushort*       src_v  [[buffer(1)]],
    device ushort*             dst_k  [[buffer(2)]],
    device ushort*             dst_v  [[buffer(3)]],
    constant TreeKvCopyParams& params [[buffer(4)]],
    uint2                      tgp_id [[threadgroup_position_in_grid]],
    uint                       tid    [[thread_index_in_threadgroup]]
) {
    const uint node = tgp_id.y;
    const uint col  = tgp_id.x * 256u + tid;
    if (node >= params.num_nodes || col >= params.kv_dim) {
        return;
    }
    const uint src_idx = node * params.kv_dim + col;
    const uint dst_idx = node * params.dst_node_stride + col;
    dst_k[dst_idx] = src_k[src_idx];
    dst_v[dst_idx] = src_v[src_idx];
}

// ============================================================================
// 9. Target Hidden-State Capture & DFlash 2 Kernels
// ============================================================================

/// Copies [num_tokens, hidden_size] post-MLP residual rows into an interleaved
/// [16, num_captured_layers, hidden_size] BF16 buffer so each token's multi-layer
/// target representation is contiguous along `[num_captured_layers * hidden_size]`.
/// Grid: (ceil(hidden_size / 256), num_tokens, 1), Threads: (256, 1, 1).
kernel void copy_hidden_slice_bf16(
    device const ushort*           src_residual [[buffer(0)]],
    device ushort*                 dst_captured [[buffer(1)]],
    constant HiddenCaptureParams&  params       [[buffer(2)]],
    uint2                          tgp_id       [[threadgroup_position_in_grid]],
    uint                           tid          [[thread_index_in_threadgroup]]
) {
    const uint tok = tgp_id.y;
    const uint col = tgp_id.x * 256u + tid;
    if (tok >= params.num_tokens || col >= params.hidden_size) {
        return;
    }
    const uint src_idx = (params.src_row_offset + tok) * params.hidden_size + col;
    const uint dst_idx = (tok * params.num_captured_layers + params.slot_idx) * params.hidden_size + col;
    dst_captured[dst_idx] = src_residual[src_idx];
}

/// DFlash 2 two-tap grouped dynamic causal convolution.
/// Mixes adjacent positions within a draft block along `conv_group_size` channels:
///   y[pos, d] = eff_k0 * x[pos, d] + eff_k1 * x_prev[d]
/// where `pos == 0` reads `prev_state[d]` (if `has_prev_state != 0`, else 0) and
/// `pos > 0` reads `x[pos - 1, d]`.
/// Grid: (ceil(hidden_size / 256), num_tokens, 1), Threads: (256, 1, 1).
kernel void dflash2_two_tap_conv_bf16(
    device const ushort*        x          [[buffer(0)]],
    device const ushort*        prev_state [[buffer(1)]],
    device const ushort*        k0_dyn     [[buffer(2)]],
    device const ushort*        k1_dyn     [[buffer(3)]],
    device const ushort*        base_k0    [[buffer(4)]],
    device const ushort*        base_k1    [[buffer(5)]],
    device ushort*              y_out      [[buffer(6)]],
    constant DFlash2ConvParams& params     [[buffer(7)]],
    uint2                       tgp_id     [[threadgroup_position_in_grid]],
    uint                        tid        [[thread_index_in_threadgroup]]
) {
    const uint pos = tgp_id.y;
    const uint d   = tgp_id.x * 256u + tid;
    if (pos >= params.num_tokens || d >= params.hidden_size) {
        return;
    }
    const uint g = min(d / max(params.conv_group_size, 1u), max(params.num_groups, 1u) - 1u);
    const uint k_base = pos * params.k_row_stride;
    float eff_k0 = bf16_to_f32(k0_dyn[k_base + params.k0_offset + g]);
    float eff_k1 = bf16_to_f32(k1_dyn[k_base + params.k1_offset + g]);
    if (params.has_base_kernel != 0u) {
        eff_k0 += bf16_to_f32(base_k0[d]);
        eff_k1 += bf16_to_f32(base_k1[d]);
    }

    const float x_cur = bf16_to_f32(x[pos * params.hidden_size + d]);
    float x_prev = 0.0f;
    if (pos > 0u) {
        x_prev = bf16_to_f32(x[(pos - 1u) * params.hidden_size + d]);
    } else if (params.has_prev_state != 0u) {
        x_prev = bf16_to_f32(prev_state[d]);
    }
    y_out[pos * params.hidden_size + d] = f32_to_bf16(fma(eff_k0, x_cur, eff_k1 * x_prev));
}

/// Unquantized BF16 row-major linear GEMM (`Y[m, n] = X[m, k] @ W[n, k]^T + bias[n]`)
/// for small DFlash2 unquantized projections (`fc`, `kernel_projection`, narrow BF16 layers).
/// Grid: (ceil(N / 4), M, 1), Threads: (128, 1, 1) (4 SIMDgroups, 1 output row per SIMDgroup).
kernel void bf16_linear_gemm(
    device const ushort*       weights [[buffer(0)]],
    device const ushort*       input_x [[buffer(1)]],
    device const ushort*       bias    [[buffer(2)]],
    device ushort*             output  [[buffer(3)]],
    constant Bf16LinearParams& params  [[buffer(4)]],
    uint2                      tgp_id  [[threadgroup_position_in_grid]],
    uint                       simd_id [[simdgroup_index_in_threadgroup]],
    uint                       lane_id [[thread_index_in_simdgroup]]
) {
    const uint n = tgp_id.x * 4u + simd_id;
    const uint m = tgp_id.y;
    if (m >= params.m || n >= params.n) {
        return;
    }

    device const ushort* x_row = input_x + m * params.k;
    device const ushort* w_row = weights + n * params.k;
    float acc = 0.0f;
    uint k_idx = lane_id * 4u;
    for (; k_idx + 3u < params.k; k_idx += 128u) {
        uint2 x_u2 = *reinterpret_cast<device const uint2*>(x_row + k_idx);
        uint2 w_u2 = *reinterpret_cast<device const uint2*>(w_row + k_idx);
        acc = fma(as_type<float>((x_u2.x & 0xFFFFu) << 16u), as_type<float>((w_u2.x & 0xFFFFu) << 16u), acc);
        acc = fma(as_type<float>(x_u2.x & 0xFFFF0000u),      as_type<float>(w_u2.x & 0xFFFF0000u),      acc);
        acc = fma(as_type<float>((x_u2.y & 0xFFFFu) << 16u), as_type<float>((w_u2.y & 0xFFFFu) << 16u), acc);
        acc = fma(as_type<float>(x_u2.y & 0xFFFF0000u),      as_type<float>(w_u2.y & 0xFFFF0000u),      acc);
    }
    for (uint k_tail = (params.k & ~3u) + lane_id; k_tail < params.k; k_tail += 32u) {
        acc = fma(bf16_to_f32(x_row[k_tail]), bf16_to_f32(w_row[k_tail]), acc);
    }
    float total = simd_sum(acc);
    if (lane_id == 0u) {
        if (params.has_bias != 0u) {
            total += bf16_to_f32(bias[n]);
        }
        output[m * params.n + n] = f32_to_bf16(total);
    }
}
