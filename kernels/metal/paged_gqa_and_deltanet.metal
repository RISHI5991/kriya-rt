// File: kernels/metal/paged_gqa_and_deltanet.metal
//! Native Metal 4 Compute Kernels for Sequence Mixing:
//! 1. Fused QK-RMSNorm + RoPE + Paged KV-Cache Block Write
//! 2. FlashInfer BSR Paged Grouped-Query Attention (Shared-KV loading + CTA Work Tiles)
//! 3. Split-K Online Softmax Log-Sum-Exp (LSE) Reduction for >=32K Long Contexts
//! 4. Register-Resident Gated DeltaNet Recurrent State Update

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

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
// 1. Shared Structures Matching `vyom-kv` (File #4) & `vyom-core` (File #2)
// ============================================================================

/// Matches `CtaWorkTile` in `crates/vyom-kv/src/bsr_paged.rs`.
struct CtaWorkTile {
    uint request_idx;
    uint kv_block_start;
    uint kv_block_count;
    uint is_split_k;
};

/// Runtime parameters for BSR Paged Grouped-Query Attention.
struct BsrGqaParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;              // e.g., 128 or 256
    uint block_size_tokens;     // e.g., 16 tokens per physical KV block
    uint max_split_k_tiles;     // Maximum split-K tiles per request for scratch indexing
    uint max_query_tokens;      // Maximum query tokens in prefill batch (for bounds check)
    float sm_scale;             // 1.0 / sqrt(head_dim)
    float logit_softcap;        // > 0.0 if soft-capping enabled (e.g., Gemma), else 0.0
    uint sliding_window;        // > 0 for sliding-window causal attention, 0 = full causal
    uint layout_dedup;          // 0 = legacy CSR, 1 = deduplicated single-sequence layout
    uint _pad1;
    uint _pad2;
};

/// Parameters for Fused QK-Norm + RoPE + Paged KV Write.
struct RopeKvWriteParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint block_size_tokens;
    uint apply_qk_norm;
    float rms_eps;
    float rope_theta;
    uint max_seq_len;
    uint has_table;
    uint _pad0;
    uint _pad1;
};

/// Parameters for Gated DeltaNet Recurrent State Update.
struct DeltaNetParams {
    uint batch_size;
    uint num_heads;
    uint head_key_dim;          // e.g., 128
    uint head_val_dim;          // e.g., 128
};

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort f32_to_bf16(float val) {
    uint bits = as_type<uint>(val);
    uint lsb = (bits >> 16) & 1u;
    return ushort((bits + 0x7FFFu + lsb) >> 16);
}

inline float safe_tanh(float x) {
    return tanh(clamp(x, -15.0f, 15.0f));
}

// ============================================================================
// 2. Fused QK-RMSNorm + RoPE + Paged KV Block Append
// ============================================================================

/// Applies optional per-head QK RMSNorm, Rotary Position Embedding (RoPE),
/// and scatters the new token's Key and Value directly into its physical BSR page slot.
kernel void fused_qknorm_rope_and_kv_append(
    device ushort*                 q_inout         [[buffer(0)]],  // [B, num_q_heads, head_dim]
    device const ushort*           k_in            [[buffer(1)]],  // [B, num_kv_heads, head_dim]
    device const ushort*           v_in            [[buffer(2)]],  // [B, num_kv_heads, head_dim]
    device const ushort*           q_norm_weight   [[buffer(3)]],  // [head_dim] (optional)
    device const ushort*           k_norm_weight   [[buffer(4)]],  // [head_dim] (optional)
    device ushort*                 kv_cache_k      [[buffer(5)]],  // [num_blocks, block_sz, num_kv_heads, head_dim]
    device ushort*                 kv_cache_v      [[buffer(6)]],  // [num_blocks, block_sz, num_kv_heads, head_dim]
    device const int*              page_indptr     [[buffer(7)]],  // [B + 1]
    device const int*              page_indices    [[buffer(8)]],  // [total_active_blocks]
    device const int*              last_page_len   [[buffer(9)]],  // [B]
    device const uint*             seq_positions   [[buffer(10)]], // [B] token position index
    constant RopeKvWriteParams&    params          [[buffer(11)]],
    device const float2*           cos_sin_table   [[buffer(12)]], // [max_seq_len, rotary_dim / 2] (optional precomputed)
    uint2                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    const uint req_idx = tgp_id.y;
    const uint head_idx = tgp_id.x; // Covers [0 .. num_q_heads + num_kv_heads)
    const uint D = params.head_dim;
    const uint half_rot = params.rotary_dim / 2u;
    const float pos = float(seq_positions[req_idx]);

    const bool is_q_head = (head_idx < params.num_q_heads);
    const uint local_head = is_q_head ? head_idx : (head_idx - params.num_q_heads);
    if (!is_q_head && local_head >= params.num_kv_heads) {
        return;
    }

    // 1. Compute optional per-head RMSNorm scale across SIMD lanes
    float sum_sq = 0.0f;
    const bool do_qk_norm = get_fc_apply_qk_norm() || (params.apply_qk_norm != 0u);
    if (do_qk_norm) {
        for (uint d = lane_id; d < D; d += 32u) {
            float v = is_q_head
                ? bf16_to_f32(q_inout[(req_idx * params.num_q_heads + local_head) * D + d])
                : bf16_to_f32(k_in[(req_idx * params.num_kv_heads + local_head) * D + d]);
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
    }
    const float rms_scale = do_qk_norm
        ? rsqrt((sum_sq / float(D)) + params.rms_eps)
        : 1.0f;

    // Resolve physical KV block and intra-block slot for K/V heads
    uint kv_dst_base = 0u;
    if (!is_q_head) {
        int last_blk_ptr = page_indptr[req_idx + 1] - 1;
        uint phys_blk_id = uint(page_indices[last_blk_ptr]);
        uint slot_in_blk = uint(last_page_len[req_idx] - 1);
        kv_dst_base = ((phys_blk_id * params.block_size_tokens + slot_in_blk) * params.num_kv_heads + local_head) * D;
    }

    // 2. Apply RMSNorm + RoPE on pairs (d, d + half_rot) inside [0, rotary_dim)
    const uint rot_half = (half_rot > 0u && half_rot * 2u <= D) ? half_rot : (D / 2u);
    const uint rot_dim = rot_half * 2u;
    for (uint pair_i = lane_id; pair_i < rot_half; pair_i += 32u) {
        uint d0 = pair_i;
        uint d1 = pair_i + rot_half;

        float x0, x1;
        if (is_q_head) {
            uint q_base = (req_idx * params.num_q_heads + local_head) * D;
            x0 = bf16_to_f32(q_inout[q_base + d0]) * rms_scale;
            x1 = bf16_to_f32(q_inout[q_base + d1]) * rms_scale;
            if (params.apply_qk_norm != 0u) {
                x0 *= bf16_to_f32(q_norm_weight[d0]);
                x1 *= bf16_to_f32(q_norm_weight[d1]);
            }
        } else {
            uint k_base = (req_idx * params.num_kv_heads + local_head) * D;
            x0 = bf16_to_f32(k_in[k_base + d0]) * rms_scale;
            x1 = bf16_to_f32(k_in[k_base + d1]) * rms_scale;
            if (params.apply_qk_norm != 0u) {
                x0 *= bf16_to_f32(k_norm_weight[d0]);
                x1 *= bf16_to_f32(k_norm_weight[d1]);
            }
        }

        float cos_a, sin_a;
        if (params.has_table != 0u && uint(pos) < params.max_seq_len && cos_sin_table != nullptr) {
            float2 cs = cos_sin_table[uint(pos) * rot_half + pair_i];
            cos_a = cs.x;
            sin_a = cs.y;
        } else {
            float freq_exp = float(2u * pair_i) / float(rot_dim);
            float inv_freq = pow(params.rope_theta, -freq_exp);
            float angle = pos * inv_freq;
            cos_a = cos(angle);
            sin_a = sin(angle);
        }

        float rot0 = fma(x0, cos_a, -x1 * sin_a);
        float rot1 = fma(x0, sin_a,  x1 * cos_a);
        x0 = rot0;
        x1 = rot1;

        if (is_q_head) {
            uint q_base = (req_idx * params.num_q_heads + local_head) * D;
            q_inout[q_base + d0] = f32_to_bf16(x0);
            q_inout[q_base + d1] = f32_to_bf16(x1);
        } else {
            uint v_base = (req_idx * params.num_kv_heads + local_head) * D;
            kv_cache_k[kv_dst_base + d0] = f32_to_bf16(x0);
            kv_cache_k[kv_dst_base + d1] = f32_to_bf16(x1);
            kv_cache_v[kv_dst_base + d0] = v_in[v_base + d0];
            kv_cache_v[kv_dst_base + d1] = v_in[v_base + d1];
        }
    }

    // Pass-through for unrotated tail dimensions [rot_dim, D) when partial_rotary_factor < 1.0
    for (uint d = rot_dim + lane_id; d < D; d += 32u) {
        if (is_q_head) {
            uint q_base = (req_idx * params.num_q_heads + local_head) * D;
            float x = bf16_to_f32(q_inout[q_base + d]) * rms_scale;
            if (params.apply_qk_norm != 0u) {
                x *= bf16_to_f32(q_norm_weight[d]);
            }
            q_inout[q_base + d] = f32_to_bf16(x);
        } else {
            uint k_base = (req_idx * params.num_kv_heads + local_head) * D;
            float x = bf16_to_f32(k_in[k_base + d]) * rms_scale;
            if (params.apply_qk_norm != 0u) {
                x *= bf16_to_f32(k_norm_weight[d]);
            }
            kv_cache_k[kv_dst_base + d] = f32_to_bf16(x);
            kv_cache_v[kv_dst_base + d] = v_in[k_base + d];
        }
    }
}

// ============================================================================
// 3. FlashInfer BSR Paged GQA Decode (Shared-KV + Inspector-Executor CTA Tiles)
// ============================================================================

/// Executes one `CtaWorkTile` per (tgp_id.x = tile_idx, tgp_id.y = q_head_idx).
/// Dispatched with 1 SIMDgroup (32 threads) per Query head:
/// MTLSize::new(num_tiles, num_q_heads, 1), MTLSize::new(32, 1, 1).
///
/// Features:
/// 1. Saturated Occupancy: Dispatches over Query heads (e.g. 9 for SmolLM2, 14 for Qwen),
///    saturating all 7-10 GPU cores on Apple Silicon M-series.
/// 2. Zero-Barrier Register Streaming: Streams 128-byte/256-byte cache lines directly into
///    registers. 0 threadgroup SRAM allocations, 0 threadgroup barriers!
/// 3. Single-cycle SIMD reduction: Computes query-key dot products with hardware simd_sum.
kernel void bsr_paged_gqa_decode_stage1(
    device const ushort*           q_in            [[buffer(0)]], // [B, num_q_heads, head_dim]
    device const ushort*           kv_cache_k      [[buffer(1)]], // [num_blocks, block_sz, num_kv_heads, head_dim]
    device const ushort*           kv_cache_v      [[buffer(2)]], // [num_blocks, block_sz, num_kv_heads, head_dim]
    device const int*              page_indptr     [[buffer(3)]], // [B + 1]
    device const int*              page_indices    [[buffer(4)]], // [total_active_blocks]
    device const int*              last_page_len   [[buffer(5)]], // [B]
    device const CtaWorkTile*      cta_tiles       [[buffer(6)]], // [num_cta_tiles]
    device const uint*             tile_split_idx  [[buffer(7)]], // [num_cta_tiles]
    device ushort*                 final_out       [[buffer(8)]], // [B, num_q_heads, head_dim]
    device float*                  partial_out     [[buffer(9)]], // [B, num_q_heads, max_split_k, head_dim]
    device float*                  partial_lse     [[buffer(10)]],// [B, num_q_heads, max_split_k]
    constant BsrGqaParams&         params          [[buffer(11)]],
    uint2                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    const uint tile_idx = tgp_id.x;
    const uint q_head   = tgp_id.y;
    if (q_head >= params.num_q_heads) return;

    const CtaWorkTile tile = cta_tiles[tile_idx];
    const uint req_idx   = tile.request_idx;
    const uint gqa_ratio = (get_fc_gqa_ratio() != 0u) ? get_fc_gqa_ratio() : (params.num_q_heads / params.num_kv_heads);
    const uint kv_head   = q_head / gqa_ratio;
    const uint D         = (get_fc_head_dim() != 0u) ? get_fc_head_dim() : params.head_dim;
    const bool has_softcap = get_fc_has_logit_softcap() || (params.logit_softcap > 0.0f);

    const uint q_base = (req_idx * params.num_q_heads + q_head) * D;

    const int req_page_start = page_indptr[req_idx];
    const int req_page_end   = page_indptr[req_idx + 1];
    const uint total_req_blocks = uint(max(req_page_end - req_page_start, 0));
    const uint blk_end = min(tile.kv_block_start + tile.kv_block_count, total_req_blocks);
    const uint page_tokens = params.block_size_tokens;
    const uint total_kv_len = (total_req_blocks > 0u)
        ? ((total_req_blocks - 1u) * page_tokens + uint(max(last_page_len[req_idx], 1)))
        : 0u;
    const uint q_kv_pos = (total_kv_len > 0u) ? (total_kv_len - 1u) : 0u;
    const uint min_k_pos = (params.sliding_window > 0u && q_kv_pos >= params.sliding_window)
        ? (q_kv_pos + 1u - params.sliding_window)
        : 0u;

    if (D == 64u) {
        // Fast path for head_dim = 64 (SmolLM2-135M, Llama-3-1B)
        // 32 lanes x 2 elements = 64 elements (128 bytes coalesced load)
        const uint d0 = lane_id * 2u;
        const float q0 = bf16_to_f32(q_in[q_base + d0]) * params.sm_scale;
        const float q1 = bf16_to_f32(q_in[q_base + d0 + 1u]) * params.sm_scale;

        float out0 = 0.0f;
        float out1 = 0.0f;
        float m_i = -INFINITY;
        float l_i = 0.0f;

        for (uint log_blk = tile.kv_block_start; log_blk < blk_end; ++log_blk) {
            if ((log_blk + 1u) * page_tokens <= min_k_pos) {
                continue;
            }
            const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
            const uint valid_tokens = (log_blk + 1u == total_req_blocks)
                ? uint(max(last_page_len[req_idx], 1))
                : page_tokens;

            const uint blk_base = ((phys_blk * page_tokens) * params.num_kv_heads + kv_head) * D;
            const uint tok_stride = params.num_kv_heads * D;

            for (uint tok = 0u; tok < valid_tokens; ++tok) {
                if (log_blk * page_tokens + tok < min_k_pos) {
                    continue;
                }
                const uint tok_offset = blk_base + tok * tok_stride;

                // Coalesced 128-byte vector load of K across 32 lanes
                uint k_raw = *reinterpret_cast<device const uint*>(kv_cache_k + tok_offset + d0);
                float k0 = as_type<float>((k_raw & 0xFFFFu) << 16u);
                float k1 = as_type<float>(k_raw & 0xFFFF0000u);

                float dot = fma(q0, k0, q1 * k1);
                float score = simd_sum(dot);
                if (has_softcap) {
                    score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                }

                float m_new = max(m_i, score);
                float alpha = exp(clamp(m_i - m_new, -80.0f, 0.0f));
                float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                l_i = fma(l_i, alpha, beta);

                // Coalesced 128-byte vector load of V across 32 lanes
                uint v_raw = *reinterpret_cast<device const uint*>(kv_cache_v + tok_offset + d0);
                float v0 = as_type<float>((v_raw & 0xFFFFu) << 16u);
                float v1 = as_type<float>(v_raw & 0xFFFF0000u);

                out0 = fma(out0, alpha, beta * v0);
                out1 = fma(out1, alpha, beta * v1);
                m_i = m_new;
            }
        }

        if (tile.is_split_k == 0u) {
            const float inv_l = 1.0f / max(l_i, 1e-12f);
            uint out_pair = (uint(f32_to_bf16(out1 * inv_l)) << 16u) | uint(f32_to_bf16(out0 * inv_l));
            *reinterpret_cast<device uint*>(final_out + q_base + d0) = out_pair;
        } else {
            const uint split_slot = tile_split_idx[tile_idx];
            const uint lse_idx = ((req_idx * params.num_q_heads + q_head) * params.max_split_k_tiles) + split_slot;
            const uint pout_base = lse_idx * D;
            const float inv_l = 1.0f / max(l_i, 1e-12f);
            partial_out[pout_base + d0] = out0 * inv_l;
            partial_out[pout_base + d0 + 1u] = out1 * inv_l;
            if (lane_id == 0u) {
                partial_lse[lse_idx] = m_i + log(max(l_i, 1e-12f));
            }
        }
    } else if (D == 128u) {
        // Fast path for head_dim = 128 (Qwen2.5, Mistral, Llama-3-8B)
        // 32 lanes x 4 elements = 128 elements (256 bytes coalesced load)
        const uint d0 = lane_id * 4u;
        float q_reg[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            q_reg[i] = bf16_to_f32(q_in[q_base + d0 + i]) * params.sm_scale;
        }

        float out_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float m_i = -INFINITY;
        float l_i = 0.0f;

        for (uint log_blk = tile.kv_block_start; log_blk < blk_end; ++log_blk) {
            if ((log_blk + 1u) * page_tokens <= min_k_pos) {
                continue;
            }
            const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
            const uint valid_tokens = (log_blk + 1u == total_req_blocks)
                ? uint(max(last_page_len[req_idx], 1))
                : page_tokens;

            const uint blk_base = ((phys_blk * page_tokens) * params.num_kv_heads + kv_head) * D;
            const uint tok_stride = params.num_kv_heads * D;

            for (uint tok = 0u; tok < valid_tokens; ++tok) {
                if (log_blk * page_tokens + tok < min_k_pos) {
                    continue;
                }
                const uint tok_offset = blk_base + tok * tok_stride;

                uint2 k_raw = *reinterpret_cast<device const uint2*>(kv_cache_k + tok_offset + d0);
                float k0 = as_type<float>((k_raw.x & 0xFFFFu) << 16u);
                float k1 = as_type<float>(k_raw.x & 0xFFFF0000u);
                float k2 = as_type<float>((k_raw.y & 0xFFFFu) << 16u);
                float k3 = as_type<float>(k_raw.y & 0xFFFF0000u);

                float dot = fma(q_reg[0], k0, fma(q_reg[1], k1, fma(q_reg[2], k2, q_reg[3] * k3)));
                float score = simd_sum(dot);
                if (has_softcap) {
                    score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                }

                float m_new = max(m_i, score);
                float alpha = exp(clamp(m_i - m_new, -80.0f, 0.0f));
                float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                l_i = fma(l_i, alpha, beta);

                uint2 v_raw = *reinterpret_cast<device const uint2*>(kv_cache_v + tok_offset + d0);
                float v0 = as_type<float>((v_raw.x & 0xFFFFu) << 16u);
                float v1 = as_type<float>(v_raw.x & 0xFFFF0000u);
                float v2 = as_type<float>((v_raw.y & 0xFFFFu) << 16u);
                float v3 = as_type<float>(v_raw.y & 0xFFFF0000u);

                out_acc[0] = fma(out_acc[0], alpha, beta * v0);
                out_acc[1] = fma(out_acc[1], alpha, beta * v1);
                out_acc[2] = fma(out_acc[2], alpha, beta * v2);
                out_acc[3] = fma(out_acc[3], alpha, beta * v3);
                m_i = m_new;
            }
        }

        if (tile.is_split_k == 0u) {
            const float inv_l = 1.0f / max(l_i, 1e-12f);
            uint p0 = (uint(f32_to_bf16(out_acc[1] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[0] * inv_l));
            uint p1 = (uint(f32_to_bf16(out_acc[3] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[2] * inv_l));
            *reinterpret_cast<device uint2*>(final_out + q_base + d0) = uint2(p0, p1);
        } else {
            const uint split_slot = tile_split_idx[tile_idx];
            const uint lse_idx = ((req_idx * params.num_q_heads + q_head) * params.max_split_k_tiles) + split_slot;
            const uint pout_base = lse_idx * D;
            const float inv_l = 1.0f / max(l_i, 1e-12f);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                partial_out[pout_base + d0 + i] = out_acc[i] * inv_l;
            }
            if (lane_id == 0u) {
                partial_lse[lse_idx] = m_i + log(max(l_i, 1e-12f));
            }
        }
    } else if (D == 256u) {
        // Fast vectorized path for head_dim = 256 (Spark-X2.5 / X2.6):
        // 32 lanes x 8 elements = 256 elements (uint4 = 16-byte coalesced load per lane)
        const uint d0 = lane_id * 8u;
        float q_reg[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            q_reg[i] = bf16_to_f32(q_in[q_base + d0 + i]) * params.sm_scale;
        }

        float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float m_i = -INFINITY;
        float l_i = 0.0f;

        for (uint log_blk = tile.kv_block_start; log_blk < blk_end; ++log_blk) {
            if ((log_blk + 1u) * page_tokens <= min_k_pos) {
                continue;
            }
            const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
            const uint valid_tokens = (log_blk + 1u == total_req_blocks)
                ? uint(max(last_page_len[req_idx], 1))
                : page_tokens;

            const uint blk_base = ((phys_blk * page_tokens) * params.num_kv_heads + kv_head) * D;
            const uint tok_stride = params.num_kv_heads * D;

            for (uint tok = 0u; tok < valid_tokens; ++tok) {
                if (log_blk * page_tokens + tok < min_k_pos) {
                    continue;
                }
                const uint tok_offset = blk_base + tok * tok_stride;

                uint4 k_raw = *reinterpret_cast<device const uint4*>(kv_cache_k + tok_offset + d0);
                float k0 = as_type<float>((k_raw.x & 0xFFFFu) << 16u);
                float k1 = as_type<float>(k_raw.x & 0xFFFF0000u);
                float k2 = as_type<float>((k_raw.y & 0xFFFFu) << 16u);
                float k3 = as_type<float>(k_raw.y & 0xFFFF0000u);
                float k4 = as_type<float>((k_raw.z & 0xFFFFu) << 16u);
                float k5 = as_type<float>(k_raw.z & 0xFFFF0000u);
                float k6 = as_type<float>((k_raw.w & 0xFFFFu) << 16u);
                float k7 = as_type<float>(k_raw.w & 0xFFFF0000u);

                float dot = fma(q_reg[0], k0, fma(q_reg[1], k1, fma(q_reg[2], k2, fma(q_reg[3], k3,
                            fma(q_reg[4], k4, fma(q_reg[5], k5, fma(q_reg[6], k6, q_reg[7] * k7)))))));
                float score = simd_sum(dot);
                if (has_softcap) {
                    score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                }

                float m_new = max(m_i, score);
                float alpha = exp(clamp(m_i - m_new, -80.0f, 0.0f));
                float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                l_i = fma(l_i, alpha, beta);

                uint4 v_raw = *reinterpret_cast<device const uint4*>(kv_cache_v + tok_offset + d0);
                float v0 = as_type<float>((v_raw.x & 0xFFFFu) << 16u);
                float v1 = as_type<float>(v_raw.x & 0xFFFF0000u);
                float v2 = as_type<float>((v_raw.y & 0xFFFFu) << 16u);
                float v3 = as_type<float>(v_raw.y & 0xFFFF0000u);
                float v4 = as_type<float>((v_raw.z & 0xFFFFu) << 16u);
                float v5 = as_type<float>(v_raw.z & 0xFFFF0000u);
                float v6 = as_type<float>((v_raw.w & 0xFFFFu) << 16u);
                float v7 = as_type<float>(v_raw.w & 0xFFFF0000u);

                out_acc[0] = fma(out_acc[0], alpha, beta * v0);
                out_acc[1] = fma(out_acc[1], alpha, beta * v1);
                out_acc[2] = fma(out_acc[2], alpha, beta * v2);
                out_acc[3] = fma(out_acc[3], alpha, beta * v3);
                out_acc[4] = fma(out_acc[4], alpha, beta * v4);
                out_acc[5] = fma(out_acc[5], alpha, beta * v5);
                out_acc[6] = fma(out_acc[6], alpha, beta * v6);
                out_acc[7] = fma(out_acc[7], alpha, beta * v7);
                m_i = m_new;
            }
        }

        if (tile.is_split_k == 0u) {
            const float inv_l = 1.0f / max(l_i, 1e-12f);
            uint p0 = (uint(f32_to_bf16(out_acc[1] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[0] * inv_l));
            uint p1 = (uint(f32_to_bf16(out_acc[3] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[2] * inv_l));
            uint p2 = (uint(f32_to_bf16(out_acc[5] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[4] * inv_l));
            uint p3 = (uint(f32_to_bf16(out_acc[7] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[6] * inv_l));
            *reinterpret_cast<device uint4*>(final_out + q_base + d0) = uint4(p0, p1, p2, p3);
        } else {
            const uint split_slot = tile_split_idx[tile_idx];
            const uint lse_idx = ((req_idx * params.num_q_heads + q_head) * params.max_split_k_tiles) + split_slot;
            const uint pout_base = lse_idx * D;
            const float inv_l = 1.0f / max(l_i, 1e-12f);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                partial_out[pout_base + d0 + i] = out_acc[i] * inv_l;
            }
            if (lane_id == 0u) {
                partial_lse[lse_idx] = m_i + log(max(l_i, 1e-12f));
            }
        }
    } else {
        // Fallback for arbitrary D
        float q_reg[8];
        float out_acc[8] = {0.0f};
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint d = lane_id * 8u + i;
            q_reg[i] = (d < D) ? (bf16_to_f32(q_in[q_base + d]) * params.sm_scale) : 0.0f;
        }
        float m_i = -INFINITY;
        float l_i = 0.0f;

        for (uint log_blk = tile.kv_block_start; log_blk < blk_end; ++log_blk) {
            if ((log_blk + 1u) * page_tokens <= min_k_pos) {
                continue;
            }
            const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
            const uint valid_tokens = (log_blk + 1u == total_req_blocks)
                ? uint(max(last_page_len[req_idx], 1))
                : page_tokens;

            const uint blk_base = ((phys_blk * page_tokens) * params.num_kv_heads + kv_head) * D;
            const uint tok_stride = params.num_kv_heads * D;

            for (uint tok = 0u; tok < valid_tokens; ++tok) {
                if (log_blk * page_tokens + tok < min_k_pos) {
                    continue;
                }
                const uint tok_offset = blk_base + tok * tok_stride;
                float dot = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    uint d = lane_id * 8u + i;
                    if (d < D) {
                        dot = fma(q_reg[i], bf16_to_f32(kv_cache_k[tok_offset + d]), dot);
                    }
                }
                float score = simd_sum(dot);
                if (has_softcap) {
                    score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                }
                float m_new = max(m_i, score);
                float alpha = exp(clamp(m_i - m_new, -80.0f, 0.0f));
                float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                l_i = fma(l_i, alpha, beta);

                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    uint d = lane_id * 8u + i;
                    if (d < D) {
                        out_acc[i] = fma(out_acc[i], alpha, beta * bf16_to_f32(kv_cache_v[tok_offset + d]));
                    }
                }
                m_i = m_new;
            }
        }

        if (tile.is_split_k == 0u) {
            const float inv_l = 1.0f / max(l_i, 1e-12f);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                uint d = lane_id * 8u + i;
                if (d < D) {
                    final_out[q_base + d] = f32_to_bf16(out_acc[i] * inv_l);
                }
            }
        } else {
            const uint split_slot = tile_split_idx[tile_idx];
            const uint lse_idx = ((req_idx * params.num_q_heads + q_head) * params.max_split_k_tiles) + split_slot;
            const uint pout_base = lse_idx * D;
            const float inv_l = 1.0f / max(l_i, 1e-12f);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                uint d = lane_id * 8u + i;
                if (d < D) {
                    partial_out[pout_base + d] = out_acc[i] * inv_l;
                }
            }
            if (lane_id == 0u) {
                partial_lse[lse_idx] = m_i + log(max(l_i, 1e-12f));
            }
        }
    }
}

// ============================================================================
// 3b. FlashInfer BSR Paged GQA Prefill (2D Block-Tiled FlashAttention)
// ============================================================================

/// 2D Block-Tiled Causal FlashAttention Prefill Kernel (Priority 2.1 / Finding B1).
/// Tiles queries into chunks of B_q = 4 tokens per threadgroup to eliminate redundant DRAM
/// KV-page re-fetches. KV blocks (16 tokens) are loaded into threadgroup SRAM once as `half`
/// and reused across all B_q query tokens in the tile.
///
/// Grid: tgp_id.x = query tile index (0..ceil(M/4)-1), tgp_id.y = KV head index.
/// Within threadgroup: simd_id handles GQA ratio, lane_id handles head_dim chunks.
kernel void bsr_paged_gqa_prefill_stage1(
    device const ushort*           q_in            [[buffer(0)]], // [M, num_q_heads, head_dim]
    device const ushort*           kv_cache_k      [[buffer(1)]], // [num_blocks, block_sz, num_kv_heads, head_dim]
    device const ushort*           kv_cache_v      [[buffer(2)]], // [num_blocks, block_sz, num_kv_heads, head_dim]
    device const int*              page_indptr     [[buffer(3)]], // [M + 1] cumulative block indices
    device const int*              page_indices    [[buffer(4)]], // [total_blocks]
    device const int*              last_page_len   [[buffer(5)]], // [M] valid tokens in last page per position
    device const CtaWorkTile*      cta_tiles       [[buffer(6)]], // [num_cta_tiles] split-K work tiles
    device const uint*             tile_split_idx  [[buffer(7)]], // [num_cta_tiles]
    device ushort*                 final_out       [[buffer(8)]], // [M, num_q_heads, head_dim]
    device float*                  partial_out     [[buffer(9)]], // [M, num_q_heads, max_split_k, head_dim]
    device float*                  partial_lse     [[buffer(10)]],// [M, num_q_heads, max_split_k]
    constant BsrGqaParams&         params          [[buffer(11)]],
    uint3                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    const uint q_tile     = tgp_id.x; // Query tile index (4 tokens per tile)
    const uint q_base_pos = q_tile * 4u;
    const uint kv_head    = tgp_id.y; // KV head index
    const uint gqa_ratio  = params.num_q_heads / params.num_kv_heads;
    const uint D          = params.head_dim;
    const uint tid        = simd_id * 32u + lane_id;
    const uint threads_in_tgp = gqa_ratio * 32u;

    threadgroup ushort s_k[16 * 128];
    threadgroup ushort s_v[16 * 128];

    if (simd_id >= gqa_ratio) return;
    if (q_base_pos >= params.max_query_tokens) return;
    const uint q_head = kv_head * gqa_ratio + simd_id;

    uint q_pos[4];
    bool q_valid[4];
    uint q_max_pos = q_base_pos;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        q_pos[i] = q_base_pos + i;
        q_valid[i] = (q_pos[i] < params.max_query_tokens);
        if (q_valid[i]) q_max_pos = q_pos[i];
    }

    const int req_page_start = (params.layout_dedup != 0u) ? 0 : page_indptr[q_max_pos];
    const int req_page_end   = page_indptr[q_max_pos + 1];
    const uint total_req_blocks = uint(max(req_page_end - req_page_start, 0));
    const uint total_kv_len_max = (total_req_blocks > 0u)
        ? ((total_req_blocks - 1u) * params.block_size_tokens + uint(max(last_page_len[q_max_pos], 1)))
        : 0u;
    const uint q_max_kv_pos = (total_kv_len_max > 0u) ? (total_kv_len_max - 1u) : 0u;
    const uint past_len = (q_max_kv_pos >= q_max_pos) ? (q_max_kv_pos - q_max_pos) : 0u;
    uint q_kv_pos[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        q_kv_pos[i] = past_len + q_pos[i];
    }
    const uint W = params.sliding_window;
    const uint min_k_pos_tile = (W > 0u && q_kv_pos[0] >= W) ? (q_kv_pos[0] + 1u - W) : 0u;

    if (D == 64u) {
        // Fast path for head_dim = 64 (SmolLM2-135M, Llama-3-1B)
        const uint d0 = lane_id * 2u;
        float q_reg[4][2];
        float out_acc[4][2];
        float m_i[4];
        float l_i[4];

        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            m_i[i] = -INFINITY;
            l_i[i] = 0.0f;
            out_acc[i][0] = 0.0f;
            out_acc[i][1] = 0.0f;
            if (q_valid[i]) {
                const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * D;
                q_reg[i][0] = bf16_to_f32(q_in[qi_base + d0]) * params.sm_scale;
                q_reg[i][1] = bf16_to_f32(q_in[qi_base + d0 + 1u]) * params.sm_scale;
            } else {
                q_reg[i][0] = 0.0f;
                q_reg[i][1] = 0.0f;
            }
        }

        const uint quads_per_tok = 16u;
        const uint total_quads = 16u * quads_per_tok;

        for (uint log_blk = 0; log_blk < total_req_blocks; ++log_blk) {
            if (log_blk * params.block_size_tokens > q_max_kv_pos) {
                break;
            }
            if ((log_blk + 1u) * params.block_size_tokens <= min_k_pos_tile) {
                continue;
            }

            const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
            const uint blk_base = ((phys_blk * params.block_size_tokens) * params.num_kv_heads + kv_head) * D;
            const uint tok_stride = params.num_kv_heads * D;

            // Cooperative threadgroup load of entire 16-token KV block into threadgroup SRAM
            for (uint quad_idx = tid; quad_idx < total_quads; quad_idx += threads_in_tgp) {
                uint tok = quad_idx / quads_per_tok;
                uint d = (quad_idx % quads_per_tok) * 4u;
                uint dram_offset = blk_base + tok * tok_stride + d;
                uint sram_offset = tok * 64u + d;

                uint2 k_val = *reinterpret_cast<device const uint2*>(kv_cache_k + dram_offset);
                uint2 v_val = *reinterpret_cast<device const uint2*>(kv_cache_v + dram_offset);

                *reinterpret_cast<threadgroup uint2*>(s_k + sram_offset) = k_val;
                *reinterpret_cast<threadgroup uint2*>(s_v + sram_offset) = v_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint tok = 0u; tok < params.block_size_tokens; ++tok) {
                uint token_seq_pos = log_blk * params.block_size_tokens + tok;
                if (token_seq_pos > q_max_kv_pos) {
                    break;
                }

                const uint sram_offset = tok * 64u + d0;
                uint k_raw = *reinterpret_cast<threadgroup const uint*>(s_k + sram_offset);
                float k0 = as_type<float>((k_raw & 0xFFFFu) << 16u);
                float k1 = as_type<float>(k_raw & 0xFFFF0000u);

                float dot[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    dot[i] = (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i]))
                        ? fma(q_reg[i][0], k0, q_reg[i][1] * k1)
                        : 0.0f;
                }

                float score[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    score[i] = simd_sum(dot[i]);
                    if (params.logit_softcap > 0.0f) {
                        score[i] = safe_tanh(score[i] / params.logit_softcap) * params.logit_softcap;
                    }
                }

                uint v_raw = *reinterpret_cast<threadgroup const uint*>(s_v + sram_offset);
                float v0 = as_type<float>((v_raw & 0xFFFFu) << 16u);
                float v1 = as_type<float>(v_raw & 0xFFFF0000u);

                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    if (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i])) {
                        float m_new = max(m_i[i], score[i]);
                        float alpha = exp(clamp(m_i[i] - m_new, -80.0f, 0.0f));
                        float beta  = exp(clamp(score[i] - m_new, -80.0f, 0.0f));
                        l_i[i] = fma(l_i[i], alpha, beta);
                        out_acc[i][0] = fma(out_acc[i][0], alpha, beta * v0);
                        out_acc[i][1] = fma(out_acc[i][1], alpha, beta * v1);
                        m_i[i] = m_new;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            if (q_valid[i]) {
                const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * D;
                const float inv_l = 1.0f / max(l_i[i], 1e-12f);
                uint out_pair = (uint(f32_to_bf16(out_acc[i][1] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][0] * inv_l));
                *reinterpret_cast<device uint*>(final_out + qi_base + d0) = out_pair;
            }
        }
    } else if (D == 128u) {
        // Fast path for head_dim = 128 (Qwen2.5, Mistral, Llama-3-8B)
        const uint d0 = lane_id * 4u;
        float q_reg[4][4];
        float out_acc[4][4];
        float m_i[4];
        float l_i[4];

        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            m_i[i] = -INFINITY;
            l_i[i] = 0.0f;
            #pragma unroll
            for (uint d = 0u; d < 4u; ++d) {
                out_acc[i][d] = 0.0f;
                if (q_valid[i]) {
                    const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * D;
                    q_reg[i][d] = bf16_to_f32(q_in[qi_base + d0 + d]) * params.sm_scale;
                } else {
                    q_reg[i][d] = 0.0f;
                }
            }
        }

        const uint quads_per_tok = 32u;
        const uint total_quads = 16u * quads_per_tok;

        for (uint log_blk = 0; log_blk < total_req_blocks; ++log_blk) {
            if (log_blk * params.block_size_tokens > q_max_kv_pos) {
                break;
            }
            if ((log_blk + 1u) * params.block_size_tokens <= min_k_pos_tile) {
                continue;
            }

            const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
            const uint blk_base = ((phys_blk * params.block_size_tokens) * params.num_kv_heads + kv_head) * D;
            const uint tok_stride = params.num_kv_heads * D;

            // Cooperative threadgroup load of entire 16-token KV block into threadgroup SRAM
            for (uint quad_idx = tid; quad_idx < total_quads; quad_idx += threads_in_tgp) {
                uint tok = quad_idx / quads_per_tok;
                uint d = (quad_idx % quads_per_tok) * 4u;
                uint dram_offset = blk_base + tok * tok_stride + d;
                uint sram_offset = tok * 128u + d;

                uint2 k_val = *reinterpret_cast<device const uint2*>(kv_cache_k + dram_offset);
                uint2 v_val = *reinterpret_cast<device const uint2*>(kv_cache_v + dram_offset);

                *reinterpret_cast<threadgroup uint2*>(s_k + sram_offset) = k_val;
                *reinterpret_cast<threadgroup uint2*>(s_v + sram_offset) = v_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint tok = 0u; tok < params.block_size_tokens; ++tok) {
                uint token_seq_pos = log_blk * params.block_size_tokens + tok;
                if (token_seq_pos > q_max_kv_pos) {
                    break;
                }

                const uint sram_offset = tok * 128u + d0;
                uint2 k_raw = *reinterpret_cast<threadgroup const uint2*>(s_k + sram_offset);
                float k0 = as_type<float>((k_raw.x & 0xFFFFu) << 16u);
                float k1 = as_type<float>(k_raw.x & 0xFFFF0000u);
                float k2 = as_type<float>((k_raw.y & 0xFFFFu) << 16u);
                float k3 = as_type<float>(k_raw.y & 0xFFFF0000u);

                float dot[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    dot[i] = (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i]))
                        ? fma(q_reg[i][0], k0, fma(q_reg[i][1], k1, fma(q_reg[i][2], k2, q_reg[i][3] * k3)))
                        : 0.0f;
                }

                float score[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    score[i] = simd_sum(dot[i]);
                    if (params.logit_softcap > 0.0f) {
                        score[i] = safe_tanh(score[i] / params.logit_softcap) * params.logit_softcap;
                    }
                }

                uint2 v_raw = *reinterpret_cast<threadgroup const uint2*>(s_v + sram_offset);
                float v0 = as_type<float>((v_raw.x & 0xFFFFu) << 16u);
                float v1 = as_type<float>(v_raw.x & 0xFFFF0000u);
                float v2 = as_type<float>((v_raw.y & 0xFFFFu) << 16u);
                float v3 = as_type<float>(v_raw.y & 0xFFFF0000u);

                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    if (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i])) {
                        float m_new = max(m_i[i], score[i]);
                        float alpha = exp(clamp(m_i[i] - m_new, -80.0f, 0.0f));
                        float beta  = exp(clamp(score[i] - m_new, -80.0f, 0.0f));
                        l_i[i] = fma(l_i[i], alpha, beta);
                        out_acc[i][0] = fma(out_acc[i][0], alpha, beta * v0);
                        out_acc[i][1] = fma(out_acc[i][1], alpha, beta * v1);
                        out_acc[i][2] = fma(out_acc[i][2], alpha, beta * v2);
                        out_acc[i][3] = fma(out_acc[i][3], alpha, beta * v3);
                        m_i[i] = m_new;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            if (q_valid[i]) {
                const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * D;
                const float inv_l = 1.0f / max(l_i[i], 1e-12f);
                uint out_pair0 = (uint(f32_to_bf16(out_acc[i][1] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][0] * inv_l));
                uint out_pair1 = (uint(f32_to_bf16(out_acc[i][3] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][2] * inv_l));
                *reinterpret_cast<device uint2*>(final_out + qi_base + d0) = uint2(out_pair0, out_pair1);
            }
        }
    } else {
        // Fallback for general D
        for (uint i = 0u; i < 4u; ++i) {
            const uint q_pos_single = q_base_pos + i;
            if (q_pos_single >= params.max_query_tokens) break;
            const uint q_base = (q_pos_single * params.num_q_heads + q_head) * D;
            const int s_page_start = (params.layout_dedup != 0u) ? 0 : page_indptr[q_pos_single];
            const int s_page_end   = page_indptr[q_pos_single + 1];
            const uint s_req_blocks = uint(max(s_page_end - s_page_start, 0));
            const uint s_kv_len = (s_req_blocks > 0u)
                ? ((s_req_blocks - 1u) * params.block_size_tokens + uint(max(last_page_len[q_pos_single], 1)))
                : 0u;
            const uint s_kv_pos = (s_kv_len > 0u) ? (s_kv_len - 1u) : 0u;
            const uint s_min_k = (W > 0u && s_kv_pos >= W) ? (s_kv_pos + 1u - W) : 0u;

            float q_reg[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint d = lane_id * 8u + j;
                q_reg[j] = (d < D) ? (bf16_to_f32(q_in[q_base + d]) * params.sm_scale) : 0.0f;
            }

            float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float m_i = -INFINITY;
            float l_i = 0.0f;

            for (uint log_blk = 0; log_blk < s_req_blocks; ++log_blk) {
                if ((log_blk + 1u) * params.block_size_tokens <= s_min_k) {
                    continue;
                }
                const uint phys_blk = uint(page_indices[s_page_start + int(log_blk)]);
                const uint valid_tokens = (log_blk + 1u == s_req_blocks)
                    ? uint(max(last_page_len[q_pos_single], 1))
                    : params.block_size_tokens;

                const uint blk_base = ((phys_blk * params.block_size_tokens) * params.num_kv_heads + kv_head) * D;
                const uint tok_stride = params.num_kv_heads * D;

                for (uint tok = 0u; tok < valid_tokens; ++tok) {
                    if (log_blk * params.block_size_tokens + tok < s_min_k) {
                        continue;
                    }
                    const uint kv_offset = blk_base + tok * tok_stride;
                    float partial_dot = 0.0f;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        uint d = lane_id * 8u + j;
                        if (d < D) {
                            partial_dot = fma(q_reg[j], bf16_to_f32(kv_cache_k[kv_offset + d]), partial_dot);
                        }
                    }

                    float score = simd_sum(partial_dot);
                    if (params.logit_softcap > 0.0f) {
                        score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                    }

                    float m_new = max(m_i, score);
                    float alpha = exp(clamp(m_i - m_new, -80.0f, 0.0f));
                    float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                    l_i = fma(l_i, alpha, beta);

                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        uint d = lane_id * 8u + j;
                        if (d < D) {
                            out_acc[j] = fma(out_acc[j], alpha, beta * bf16_to_f32(kv_cache_v[kv_offset + d]));
                        }
                    }
                    m_i = m_new;
                }
            }

            const float inv_l = 1.0f / max(l_i, 1e-12f);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint d = lane_id * 8u + j;
                if (d < D) {
                    final_out[q_base + d] = f32_to_bf16(out_acc[j] * inv_l);
                }
            }
        }
    }
}

/// Adaptive Long-Prefill Causal GQA Attention Kernel (8 Query Tokens per Threadgroup).
/// Halves DRAM KV cache transfers and threadgroup barrier synchronization for M > 64.
kernel void bsr_paged_gqa_prefill_stage1_bq8(
    device const ushort*           q_in            [[buffer(0)]], // [M, num_q_heads, head_dim]
    device const ushort*           kv_cache_k      [[buffer(1)]], // [num_blocks, block_sz, num_kv_heads, head_dim]
    device const ushort*           kv_cache_v      [[buffer(2)]], // [num_blocks, block_sz, num_kv_heads, head_dim]
    device const int*              page_indptr     [[buffer(3)]], // [M + 1] cumulative block indices
    device const int*              page_indices    [[buffer(4)]], // [total_blocks]
    device const int*              last_page_len   [[buffer(5)]], // [M] valid tokens in last page per position
    device const CtaWorkTile*      cta_tiles       [[buffer(6)]], // [num_cta_tiles] split-K work tiles
    device const uint*             tile_split_idx  [[buffer(7)]], // [num_cta_tiles]
    device ushort*                 final_out       [[buffer(8)]], // [M, num_q_heads, head_dim]
    device float*                  partial_out     [[buffer(9)]], // [M, num_q_heads, max_split_k, head_dim]
    device float*                  partial_lse     [[buffer(10)]],// [M, num_q_heads, max_split_k]
    constant BsrGqaParams&         params          [[buffer(11)]],
    uint3                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    const uint q_tile     = tgp_id.x; // Query tile index (8 tokens per tile)
    const uint q_base_pos = q_tile * 8u;
    const uint kv_head    = tgp_id.y; // KV head index
    const uint gqa_ratio  = params.num_q_heads / params.num_kv_heads;
    const uint D          = params.head_dim;
    const uint tid        = simd_id * 32u + lane_id;
    const uint threads_in_tgp = gqa_ratio * 32u;

    threadgroup ushort s_k[16 * 128];
    threadgroup ushort s_v[16 * 128];

    if (simd_id >= gqa_ratio) return;
    if (q_base_pos >= params.max_query_tokens) return;
    const uint q_head = kv_head * gqa_ratio + simd_id;

    uint q_pos[8];
    bool q_valid[8];
    uint q_max_pos = q_base_pos;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        q_pos[i] = q_base_pos + i;
        q_valid[i] = (q_pos[i] < params.max_query_tokens);
        if (q_valid[i]) q_max_pos = q_pos[i];
    }

    const int req_page_start = (params.layout_dedup != 0u) ? 0 : page_indptr[q_max_pos];
    const int req_page_end   = page_indptr[q_max_pos + 1];
    const uint total_req_blocks = uint(max(req_page_end - req_page_start, 0));
    const uint total_kv_len_max = (total_req_blocks > 0u)
        ? ((total_req_blocks - 1u) * params.block_size_tokens + uint(max(last_page_len[q_max_pos], 1)))
        : 0u;
    const uint q_max_kv_pos = (total_kv_len_max > 0u) ? (total_kv_len_max - 1u) : 0u;
    const uint past_len = (q_max_kv_pos >= q_max_pos) ? (q_max_kv_pos - q_max_pos) : 0u;
    uint q_kv_pos[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        q_kv_pos[i] = past_len + q_pos[i];
    }
    const uint W = params.sliding_window;
    const uint min_k_pos_tile = (W > 0u && q_kv_pos[0] >= W) ? (q_kv_pos[0] + 1u - W) : 0u;

    if (D == 64u) {
        // Fast path for head_dim = 64 (SmolLM2-135M, Llama-3-1B)
        const uint d0 = lane_id * 2u;
        float q_reg[8][2];
        float out_acc[8][2];
        float m_i[8];
        float l_i[8];

        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            m_i[i] = -INFINITY;
            l_i[i] = 0.0f;
            out_acc[i][0] = 0.0f;
            out_acc[i][1] = 0.0f;
            if (q_valid[i]) {
                const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * D;
                q_reg[i][0] = bf16_to_f32(q_in[qi_base + d0]) * params.sm_scale;
                q_reg[i][1] = bf16_to_f32(q_in[qi_base + d0 + 1u]) * params.sm_scale;
            } else {
                q_reg[i][0] = 0.0f;
                q_reg[i][1] = 0.0f;
            }
        }

        const uint quads_per_tok = 16u;
        const uint total_quads = 16u * quads_per_tok;

        for (uint log_blk = 0; log_blk < total_req_blocks; ++log_blk) {
            if (log_blk * params.block_size_tokens > q_max_kv_pos) {
                break;
            }
            if ((log_blk + 1u) * params.block_size_tokens <= min_k_pos_tile) {
                continue;
            }

            const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
            const uint blk_base = ((phys_blk * params.block_size_tokens) * params.num_kv_heads + kv_head) * D;
            const uint tok_stride = params.num_kv_heads * D;

            // Cooperative threadgroup load of entire 16-token KV block into threadgroup SRAM
            for (uint quad_idx = tid; quad_idx < total_quads; quad_idx += threads_in_tgp) {
                uint tok = quad_idx / quads_per_tok;
                uint d = (quad_idx % quads_per_tok) * 4u;
                uint dram_offset = blk_base + tok * tok_stride + d;
                uint sram_offset = tok * 64u + d;

                uint2 k_val = *reinterpret_cast<device const uint2*>(kv_cache_k + dram_offset);
                uint2 v_val = *reinterpret_cast<device const uint2*>(kv_cache_v + dram_offset);

                *reinterpret_cast<threadgroup uint2*>(s_k + sram_offset) = k_val;
                *reinterpret_cast<threadgroup uint2*>(s_v + sram_offset) = v_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint tok = 0u; tok < params.block_size_tokens; ++tok) {
                uint token_seq_pos = log_blk * params.block_size_tokens + tok;
                if (token_seq_pos > q_max_kv_pos) {
                    break;
                }

                const uint sram_offset = tok * 64u + d0;
                uint k_raw = *reinterpret_cast<threadgroup const uint*>(s_k + sram_offset);
                float k0 = as_type<float>((k_raw & 0xFFFFu) << 16u);
                float k1 = as_type<float>(k_raw & 0xFFFF0000u);

                float dot[8];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    dot[i] = (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i]))
                        ? fma(q_reg[i][0], k0, q_reg[i][1] * k1)
                        : 0.0f;
                }

                float score[8];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    score[i] = simd_sum(dot[i]);
                    if (params.logit_softcap > 0.0f) {
                        score[i] = safe_tanh(score[i] / params.logit_softcap) * params.logit_softcap;
                    }
                }

                uint v_raw = *reinterpret_cast<threadgroup const uint*>(s_v + sram_offset);
                float v0 = as_type<float>((v_raw & 0xFFFFu) << 16u);
                float v1 = as_type<float>(v_raw & 0xFFFF0000u);

                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    if (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i])) {
                        float m_new = max(m_i[i], score[i]);
                        float alpha = exp(clamp(m_i[i] - m_new, -80.0f, 0.0f));
                        float beta  = exp(clamp(score[i] - m_new, -80.0f, 0.0f));
                        l_i[i] = fma(l_i[i], alpha, beta);
                        out_acc[i][0] = fma(out_acc[i][0], alpha, beta * v0);
                        out_acc[i][1] = fma(out_acc[i][1], alpha, beta * v1);
                        m_i[i] = m_new;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            if (q_valid[i]) {
                const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * D;
                const float inv_l = 1.0f / max(l_i[i], 1e-12f);
                uint out_pair = (uint(f32_to_bf16(out_acc[i][1] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][0] * inv_l));
                *reinterpret_cast<device uint*>(final_out + qi_base + d0) = out_pair;
            }
        }
    } else if (D == 128u) {
        // Fast path for head_dim = 128 (Qwen2.5, Mistral, Llama-3-8B)
        const uint d0 = lane_id * 4u;
        float q_reg[8][4];
        float out_acc[8][4];
        float m_i[8];
        float l_i[8];

        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            m_i[i] = -INFINITY;
            l_i[i] = 0.0f;
            #pragma unroll
            for (uint d = 0u; d < 4u; ++d) {
                out_acc[i][d] = 0.0f;
                if (q_valid[i]) {
                    const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * D;
                    q_reg[i][d] = bf16_to_f32(q_in[qi_base + d0 + d]) * params.sm_scale;
                } else {
                    q_reg[i][d] = 0.0f;
                }
            }
        }

        const uint quads_per_tok = 32u;
        const uint total_quads = 16u * quads_per_tok;

        for (uint log_blk = 0; log_blk < total_req_blocks; ++log_blk) {
            if (log_blk * params.block_size_tokens > q_max_kv_pos) {
                break;
            }
            if ((log_blk + 1u) * params.block_size_tokens <= min_k_pos_tile) {
                continue;
            }

            const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
            const uint blk_base = ((phys_blk * params.block_size_tokens) * params.num_kv_heads + kv_head) * D;
            const uint tok_stride = params.num_kv_heads * D;

            // Cooperative threadgroup load of entire 16-token KV block into threadgroup SRAM
            for (uint quad_idx = tid; quad_idx < total_quads; quad_idx += threads_in_tgp) {
                uint tok = quad_idx / quads_per_tok;
                uint d = (quad_idx % quads_per_tok) * 4u;
                uint dram_offset = blk_base + tok * tok_stride + d;
                uint sram_offset = tok * 128u + d;

                uint2 k_val = *reinterpret_cast<device const uint2*>(kv_cache_k + dram_offset);
                uint2 v_val = *reinterpret_cast<device const uint2*>(kv_cache_v + dram_offset);

                *reinterpret_cast<threadgroup uint2*>(s_k + sram_offset) = k_val;
                *reinterpret_cast<threadgroup uint2*>(s_v + sram_offset) = v_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint tok = 0u; tok < params.block_size_tokens; ++tok) {
                uint token_seq_pos = log_blk * params.block_size_tokens + tok;
                if (token_seq_pos > q_max_kv_pos) {
                    break;
                }

                const uint sram_offset = tok * 128u + d0;
                uint2 k_raw = *reinterpret_cast<threadgroup const uint2*>(s_k + sram_offset);
                float k0 = as_type<float>((k_raw.x & 0xFFFFu) << 16u);
                float k1 = as_type<float>(k_raw.x & 0xFFFF0000u);
                float k2 = as_type<float>((k_raw.y & 0xFFFFu) << 16u);
                float k3 = as_type<float>(k_raw.y & 0xFFFF0000u);

                float dot[8];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    dot[i] = (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i]))
                        ? fma(q_reg[i][0], k0, fma(q_reg[i][1], k1, fma(q_reg[i][2], k2, q_reg[i][3] * k3)))
                        : 0.0f;
                }

                float score[8];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    score[i] = simd_sum(dot[i]);
                    if (params.logit_softcap > 0.0f) {
                        score[i] = safe_tanh(score[i] / params.logit_softcap) * params.logit_softcap;
                    }
                }

                uint2 v_raw = *reinterpret_cast<threadgroup const uint2*>(s_v + sram_offset);
                float v0 = as_type<float>((v_raw.x & 0xFFFFu) << 16u);
                float v1 = as_type<float>(v_raw.x & 0xFFFF0000u);
                float v2 = as_type<float>((v_raw.y & 0xFFFFu) << 16u);
                float v3 = as_type<float>(v_raw.y & 0xFFFF0000u);

                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    if (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i])) {
                        float m_new = max(m_i[i], score[i]);
                        float alpha = exp(clamp(m_i[i] - m_new, -80.0f, 0.0f));
                        float beta  = exp(clamp(score[i] - m_new, -80.0f, 0.0f));
                        l_i[i] = fma(l_i[i], alpha, beta);
                        out_acc[i][0] = fma(out_acc[i][0], alpha, beta * v0);
                        out_acc[i][1] = fma(out_acc[i][1], alpha, beta * v1);
                        out_acc[i][2] = fma(out_acc[i][2], alpha, beta * v2);
                        out_acc[i][3] = fma(out_acc[i][3], alpha, beta * v3);
                        m_i[i] = m_new;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            if (q_valid[i]) {
                const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * D;
                const float inv_l = 1.0f / max(l_i[i], 1e-12f);
                uint out_pair0 = (uint(f32_to_bf16(out_acc[i][1] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][0] * inv_l));
                uint out_pair1 = (uint(f32_to_bf16(out_acc[i][3] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][2] * inv_l));
                *reinterpret_cast<device uint2*>(final_out + qi_base + d0) = uint2(out_pair0, out_pair1);
            }
        }
    } else {
        // Fallback for general D: delegates to standard kernel loop per token
        for (uint i = 0u; i < 8u; ++i) {
            const uint q_pos_single = q_base_pos + i;
            if (q_pos_single >= params.max_query_tokens) break;
            const uint q_base = (q_pos_single * params.num_q_heads + q_head) * D;
            const int s_page_start = (params.layout_dedup != 0u) ? 0 : page_indptr[q_pos_single];
            const int s_page_end   = page_indptr[q_pos_single + 1];
            const uint s_req_blocks = uint(max(s_page_end - s_page_start, 0));
            const uint s_kv_len = (s_req_blocks > 0u)
                ? ((s_req_blocks - 1u) * params.block_size_tokens + uint(max(last_page_len[q_pos_single], 1)))
                : 0u;
            const uint s_kv_pos = (s_kv_len > 0u) ? (s_kv_len - 1u) : 0u;
            const uint s_min_k = (W > 0u && s_kv_pos >= W) ? (s_kv_pos + 1u - W) : 0u;

            float q_reg[8];
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                uint elem_d = lane_id * 8u + d;
                q_reg[d] = (elem_d < D) ? (bf16_to_f32(q_in[q_base + elem_d]) * params.sm_scale) : 0.0f;
            }

            float out_acc_single[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float m_i_single = -INFINITY;
            float l_i_single = 0.0f;

            for (uint log_blk = 0; log_blk < s_req_blocks; ++log_blk) {
                if ((log_blk + 1u) * params.block_size_tokens <= s_min_k) {
                    continue;
                }
                const uint phys_blk = uint(page_indices[s_page_start + int(log_blk)]);
                const uint valid_tokens = (log_blk + 1u == s_req_blocks)
                    ? uint(max(last_page_len[q_pos_single], 1))
                    : params.block_size_tokens;

                const uint blk_base = ((phys_blk * params.block_size_tokens) * params.num_kv_heads + kv_head) * D;
                const uint tok_stride = params.num_kv_heads * D;

                for (uint tok = 0u; tok < valid_tokens; ++tok) {
                    if (log_blk * params.block_size_tokens + tok < s_min_k) {
                        continue;
                    }
                    const uint kv_offset = blk_base + tok * tok_stride;
                    float partial_dot = 0.0f;
                    #pragma unroll
                    for (uint d = 0u; d < 8u; ++d) {
                        uint elem_d = lane_id * 8u + d;
                        if (elem_d < D) {
                            partial_dot = fma(q_reg[d], bf16_to_f32(kv_cache_k[kv_offset + elem_d]), partial_dot);
                        }
                    }

                    float score = simd_sum(partial_dot);
                    if (params.logit_softcap > 0.0f) {
                        score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                    }

                    float m_new = max(m_i_single, score);
                    float alpha = exp(clamp(m_i_single - m_new, -80.0f, 0.0f));
                    float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                    l_i_single = fma(l_i_single, alpha, beta);

                    #pragma unroll
                    for (uint d = 0u; d < 8u; ++d) {
                        uint elem_d = lane_id * 8u + d;
                        if (elem_d < D) {
                            out_acc_single[d] = fma(out_acc_single[d], alpha, beta * bf16_to_f32(kv_cache_v[kv_offset + elem_d]));
                        }
                    }
                    m_i_single = m_new;
                }
            }

            const float inv_l = 1.0f / max(l_i_single, 1e-12f);
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                uint elem_d = lane_id * 8u + d;
                if (elem_d < D) {
                    final_out[q_base + elem_d] = f32_to_bf16(out_acc_single[d] * inv_l);
                }
            }
        }
    }
}

/// Dedicated 2D Block-Tiled Causal/Sliding-Window FlashAttention Prefill Kernel for D = 256 (Spark-X2.5/2.6).
/// Uses 4 query tokens per threadgroup, 16 KB threadgroup SRAM (16x256 K + V), and coalesced 128-bit uint4 reads.
kernel void bsr_paged_gqa_prefill_d256(
    device const ushort*           q_in            [[buffer(0)]],
    device const ushort*           kv_cache_k      [[buffer(1)]],
    device const ushort*           kv_cache_v      [[buffer(2)]],
    device const int*              page_indptr     [[buffer(3)]],
    device const int*              page_indices    [[buffer(4)]],
    device const int*              last_page_len   [[buffer(5)]],
    device const CtaWorkTile*      cta_tiles       [[buffer(6)]],
    device const uint*             tile_split_idx  [[buffer(7)]],
    device ushort*                 final_out       [[buffer(8)]],
    device float*                  partial_out     [[buffer(9)]],
    device float*                  partial_lse     [[buffer(10)]],
    constant BsrGqaParams&         params          [[buffer(11)]],
    uint3                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    (void)cta_tiles;
    (void)tile_split_idx;
    (void)partial_out;
    (void)partial_lse;

    const uint q_tile     = tgp_id.x;
    const uint q_base_pos = q_tile * 4u;
    const uint kv_head    = tgp_id.y;
    const uint gqa_ratio  = params.num_q_heads / params.num_kv_heads;
    const uint D          = 256u;
    const uint tid        = simd_id * 32u + lane_id;
    const uint threads_in_tgp = gqa_ratio * 32u;

    threadgroup ushort s_k[16 * 256];
    threadgroup ushort s_v[16 * 256];

    if (simd_id >= gqa_ratio || q_base_pos >= params.max_query_tokens) {
        return;
    }
    const uint q_head = kv_head * gqa_ratio + simd_id;

    uint q_pos[4];
    bool q_valid[4];
    uint q_max_pos = q_base_pos;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        q_pos[i] = q_base_pos + i;
        q_valid[i] = (q_pos[i] < params.max_query_tokens);
        if (q_valid[i]) q_max_pos = q_pos[i];
    }

    const int req_page_start = (params.layout_dedup != 0u) ? 0 : page_indptr[q_max_pos];
    const int req_page_end   = page_indptr[q_max_pos + 1];
    const uint total_req_blocks = uint(max(req_page_end - req_page_start, 0));
    const uint total_kv_len_max = (total_req_blocks > 0u)
        ? ((total_req_blocks - 1u) * params.block_size_tokens + uint(max(last_page_len[q_max_pos], 1)))
        : 0u;
    const uint q_max_kv_pos = (total_kv_len_max > 0u) ? (total_kv_len_max - 1u) : 0u;
    const uint past_len = (q_max_kv_pos >= q_max_pos) ? (q_max_kv_pos - q_max_pos) : 0u;
    uint q_kv_pos[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        q_kv_pos[i] = past_len + q_pos[i];
    }
    const uint W = params.sliding_window;
    const uint min_k_pos_tile = (W > 0u && q_kv_pos[0] >= W) ? (q_kv_pos[0] + 1u - W) : 0u;

    const uint d0 = lane_id * 8u;
    float q_reg[4][8];
    float out_acc[4][8];
    float m_i[4];
    float l_i[4];

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        m_i[i] = -INFINITY;
        l_i[i] = 0.0f;
        #pragma unroll
        for (uint d = 0u; d < 8u; ++d) {
            out_acc[i][d] = 0.0f;
            q_reg[i][d] = q_valid[i]
                ? (bf16_to_f32(q_in[(q_pos[i] * params.num_q_heads + q_head) * D + d0 + d]) * params.sm_scale)
                : 0.0f;
        }
    }

    const uint quads_per_tok = 64u;
    const uint total_quads   = 16u * quads_per_tok;

    for (uint log_blk = 0u; log_blk < total_req_blocks; ++log_blk) {
        if (log_blk * params.block_size_tokens > q_max_kv_pos) {
            break;
        }
        if ((log_blk + 1u) * params.block_size_tokens <= min_k_pos_tile) {
            continue;
        }

        const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
        const uint blk_base = ((phys_blk * params.block_size_tokens) * params.num_kv_heads + kv_head) * D;
        const uint tok_stride = params.num_kv_heads * D;

        for (uint quad_idx = tid; quad_idx < total_quads; quad_idx += threads_in_tgp) {
            uint tok = quad_idx / quads_per_tok;
            uint d = (quad_idx % quads_per_tok) * 4u;
            uint dram_offset = blk_base + tok * tok_stride + d;
            uint sram_offset = tok * 256u + d;

            *reinterpret_cast<threadgroup uint2*>(s_k + sram_offset) =
                *reinterpret_cast<device const uint2*>(kv_cache_k + dram_offset);
            *reinterpret_cast<threadgroup uint2*>(s_v + sram_offset) =
                *reinterpret_cast<device const uint2*>(kv_cache_v + dram_offset);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tok = 0u; tok < params.block_size_tokens; ++tok) {
            uint token_seq_pos = log_blk * params.block_size_tokens + tok;
            if (token_seq_pos > q_max_kv_pos) {
                break;
            }

            const uint sram_offset = tok * 256u + d0;
            uint4 k_raw = *reinterpret_cast<threadgroup const uint4*>(s_k + sram_offset);
            float k0 = as_type<float>((k_raw.x & 0xFFFFu) << 16u);
            float k1 = as_type<float>(k_raw.x & 0xFFFF0000u);
            float k2 = as_type<float>((k_raw.y & 0xFFFFu) << 16u);
            float k3 = as_type<float>(k_raw.y & 0xFFFF0000u);
            float k4 = as_type<float>((k_raw.z & 0xFFFFu) << 16u);
            float k5 = as_type<float>(k_raw.z & 0xFFFF0000u);
            float k6 = as_type<float>((k_raw.w & 0xFFFFu) << 16u);
            float k7 = as_type<float>(k_raw.w & 0xFFFF0000u);

            float dot[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                dot[i] = (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i]))
                    ? fma(q_reg[i][0], k0, fma(q_reg[i][1], k1, fma(q_reg[i][2], k2, fma(q_reg[i][3], k3,
                          fma(q_reg[i][4], k4, fma(q_reg[i][5], k5, fma(q_reg[i][6], k6, q_reg[i][7] * k7)))))))
                    : 0.0f;
            }

            float score[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                score[i] = simd_sum(dot[i]);
                if (params.logit_softcap > 0.0f) {
                    score[i] = safe_tanh(score[i] / params.logit_softcap) * params.logit_softcap;
                }
            }

            uint4 v_raw = *reinterpret_cast<threadgroup const uint4*>(s_v + sram_offset);
            float v0 = as_type<float>((v_raw.x & 0xFFFFu) << 16u);
            float v1 = as_type<float>(v_raw.x & 0xFFFF0000u);
            float v2 = as_type<float>((v_raw.y & 0xFFFFu) << 16u);
            float v3 = as_type<float>(v_raw.y & 0xFFFF0000u);
            float v4 = as_type<float>((v_raw.z & 0xFFFFu) << 16u);
            float v5 = as_type<float>(v_raw.z & 0xFFFF0000u);
            float v6 = as_type<float>((v_raw.w & 0xFFFFu) << 16u);
            float v7 = as_type<float>(v_raw.w & 0xFFFF0000u);

            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                if (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i])) {
                    float m_new = max(m_i[i], score[i]);
                    float alpha = exp(clamp(m_i[i] - m_new, -80.0f, 0.0f));
                    float beta  = exp(clamp(score[i] - m_new, -80.0f, 0.0f));
                    l_i[i] = fma(l_i[i], alpha, beta);
                    out_acc[i][0] = fma(out_acc[i][0], alpha, beta * v0);
                    out_acc[i][1] = fma(out_acc[i][1], alpha, beta * v1);
                    out_acc[i][2] = fma(out_acc[i][2], alpha, beta * v2);
                    out_acc[i][3] = fma(out_acc[i][3], alpha, beta * v3);
                    out_acc[i][4] = fma(out_acc[i][4], alpha, beta * v4);
                    out_acc[i][5] = fma(out_acc[i][5], alpha, beta * v5);
                    out_acc[i][6] = fma(out_acc[i][6], alpha, beta * v6);
                    out_acc[i][7] = fma(out_acc[i][7], alpha, beta * v7);
                    m_i[i] = m_new;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        if (q_valid[i]) {
            const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * D;
            const float inv_l = 1.0f / max(l_i[i], 1e-12f);
            uint p0 = (uint(f32_to_bf16(out_acc[i][1] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][0] * inv_l));
            uint p1 = (uint(f32_to_bf16(out_acc[i][3] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][2] * inv_l));
            uint p2 = (uint(f32_to_bf16(out_acc[i][5] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][4] * inv_l));
            uint p3 = (uint(f32_to_bf16(out_acc[i][7] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][6] * inv_l));
            *reinterpret_cast<device uint4*>(final_out + qi_base + d0) = uint4(p0, p1, p2, p3);
        }
    }
}


// ============================================================================
// 3c. FlashAttention 2D Block-Tiled Causal Prefill Attention with simdgroup_matrix MMA
// ============================================================================

/// Tiled Tensor Prefill Attention with `simdgroup_matrix` MMA (Item 4).
/// Uses hardware 8x8 matrix multiply-accumulate (AMX/MMA) for both S = Q x K^T
/// and O += P x V across 16 query tokens (B_r = 16) and 16 physical key tokens (B_c = 16).
///
/// Threadgroup size: 32 threads (1 SIMDgroup per query head).
/// SRAM: 22.1 KB total threadgroup memory (strictly <= 32 KB GPU hardware limit).
/// Dispatched when num_tokens >= 16 in forward_prefill_batch.
kernel void bsr_paged_gqa_tiled_mma_prefill(
    device const ushort*           q_in            [[buffer(0)]], // [M, num_q_heads, head_dim]
    device const ushort*           kv_cache_k      [[buffer(1)]], // [num_blocks, block_sz, num_kv_heads, head_dim]
    device const ushort*           kv_cache_v      [[buffer(2)]], // [num_blocks, block_sz, num_kv_heads, head_dim]
    device const int*              page_indptr     [[buffer(3)]], // [M + 1] cumulative block indices
    device const int*              page_indices    [[buffer(4)]], // [total_blocks]
    device const int*              last_page_len   [[buffer(5)]], // [M] valid tokens in last page per position
    device const CtaWorkTile*      cta_tiles       [[buffer(6)]], // [num_cta_tiles] split-K work tiles
    device const uint*             tile_split_idx  [[buffer(7)]], // [num_cta_tiles]
    device ushort*                 final_out       [[buffer(8)]], // [M, num_q_heads, head_dim]
    device float*                  partial_out     [[buffer(9)]], // [M, num_q_heads, max_split_k, head_dim]
    device float*                  partial_lse     [[buffer(10)]],// [M, num_q_heads, max_split_k]
    constant BsrGqaParams&         params          [[buffer(11)]],
    uint3                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    (void)simd_id;
    (void)cta_tiles;
    (void)tile_split_idx;
    (void)partial_out;
    (void)partial_lse;

    const uint q_tile     = tgp_id.x; // Query tile index (16 tokens per tile)
    const uint q_base_pos = q_tile * 16u;
    const uint q_head     = tgp_id.y; // Query head index
    const uint tid        = lane_id;

    if (q_head >= params.num_q_heads || q_base_pos >= params.max_query_tokens) {
        return;
    }

    const uint gqa_ratio = params.num_q_heads / params.num_kv_heads;
    const uint kv_head   = q_head / gqa_ratio;
    const uint D         = params.head_dim;
    const uint d_steps   = D / 8u; // 8 for D=64, 16 for D=128

    // Threadgroup SRAM layout (strictly 22.1 KB <= 32 KB limit)
    threadgroup half  s_q[16][128];        // [16, D] query tile
    threadgroup half  s_k_trans[128][16];  // [D, 16] transposed key tile for contiguous 16-stride MMA loads
    threadgroup half  s_v[16][128];        // [16, D] value tile
    threadgroup float s_s[16][16];         // [16, 16] Q x K^T raw scores
    threadgroup half  s_p[16][16];         // [16, 16] causal online softmax probabilities
    threadgroup float s_o[16][128];        // [16, D] unnormalized attention output accumulator
    threadgroup float temp_o[16][8];       // [16, 8] MMA output buffer
    threadgroup float s_alpha[16];         // [16] per-row rescale factors
    threadgroup float s_l[16];             // [16] shared per-row softmax denominator

    uint q_pos[16];
    bool q_valid[16];
    uint q_max_pos = q_base_pos;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        q_pos[i] = q_base_pos + i;
        q_valid[i] = (q_pos[i] < params.max_query_tokens);
        if (q_valid[i]) {
            q_max_pos = q_pos[i];
        }
    }

    const int req_page_start = (params.layout_dedup != 0u) ? 0 : page_indptr[q_max_pos];
    const int req_page_end   = page_indptr[q_max_pos + 1];
    const uint total_req_blocks = uint(max(req_page_end - req_page_start, 0));
    const uint total_kv_len_max = (total_req_blocks > 0u)
        ? ((total_req_blocks - 1u) * params.block_size_tokens + uint(max(last_page_len[q_max_pos], 1)))
        : 0u;
    const uint q_max_kv_pos = (total_kv_len_max > 0u) ? (total_kv_len_max - 1u) : 0u;
    const uint past_len = (q_max_kv_pos >= q_max_pos) ? (q_max_kv_pos - q_max_pos) : 0u;

    // Clear output accumulator s_o
    for (uint e = 0u; e < 64u; ++e) {
        uint elem = tid * 64u + e;
        if (elem < 16u * D) {
            s_o[elem / D][elem % D] = 0.0f;
        }
    }

    float m_i[16];
    float l_i[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        m_i[i] = -INFINITY;
        l_i[i] = 0.0f;
    }

    // Load Q tile into SRAM once (stays resident for all KV blocks)
    for (uint e = 0u; e < 64u; ++e) {
        uint elem = tid * 64u + e;
        if (elem < 16u * D) {
            uint row = elem / D;
            uint d   = elem % D;
            if (q_valid[row]) {
                uint qi_base = (q_pos[row] * params.num_q_heads + q_head) * D;
                s_q[row][d] = half(bf16_to_f32(q_in[qi_base + d]));
            } else {
                s_q[row][d] = 0.0h;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Iterate over physical KV blocks
    for (uint log_blk = 0u; log_blk < total_req_blocks; ++log_blk) {
        const uint k_base_pos = log_blk * params.block_size_tokens;
        if (k_base_pos > q_max_kv_pos) {
            break; // Causal prune: all remaining blocks are in the future for this query tile
        }

        const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
        const uint blk_base = ((phys_blk * params.block_size_tokens) * params.num_kv_heads + kv_head) * D;
        const uint tok_stride = params.num_kv_heads * D;
        const uint valid_tokens = (log_blk + 1u == total_req_blocks)
            ? uint(max(last_page_len[q_max_pos], 1))
            : params.block_size_tokens;

        // Cooperatively load K into s_k_trans [D, 16] and V into s_v [16, D]
        for (uint e = 0u; e < 64u; ++e) {
            uint elem = tid * 64u + e;
            if (elem < 16u * D) {
                uint tok = elem / D;
                uint d   = elem % D;
                if (tok < valid_tokens) {
                    uint dram_off = blk_base + tok * tok_stride + d;
                    s_k_trans[d][tok] = half(bf16_to_f32(kv_cache_k[dram_off]));
                    s_v[tok][d]       = half(bf16_to_f32(kv_cache_v[dram_off]));
                } else {
                    s_k_trans[d][tok] = 0.0h;
                    s_v[tok][d]       = 0.0h;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hardware MMA for S = Q x K^T (16x16 tile using four 8x8 matrix accumulators)
        simdgroup_matrix<float, 8, 8> s_00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> s_01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> s_10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> s_11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint ds = 0u; ds < d_steps; ++ds) {
            simdgroup_matrix<half, 8, 8> q0, q1;
            simdgroup_matrix<half, 8, 8> kt0, kt1;
            simdgroup_load(q0,  &s_q[0][ds * 8u], 128u);
            simdgroup_load(q1,  &s_q[8u][ds * 8u], 128u);
            simdgroup_load(kt0, &s_k_trans[ds * 8u][0], 16u);
            simdgroup_load(kt1, &s_k_trans[ds * 8u][8u], 16u);

            simdgroup_multiply_accumulate(s_00, q0, kt0, s_00);
            simdgroup_multiply_accumulate(s_01, q0, kt1, s_01);
            simdgroup_multiply_accumulate(s_10, q1, kt0, s_10);
            simdgroup_multiply_accumulate(s_11, q1, kt1, s_11);
        }

        simdgroup_store(s_00, &s_s[0][0], 16u);
        simdgroup_store(s_01, &s_s[0][8u], 16u);
        simdgroup_store(s_10, &s_s[8u][0], 16u);
        simdgroup_store(s_11, &s_s[8u][8u], 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Numerically stable online softmax and causal masking
        if (tid < 16u) {
            const uint r = tid;
            if (q_valid[r]) {
                const uint q_kv_pos_r = past_len + q_pos[r];
                float row_m = -INFINITY;
                float scores[16];
                #pragma unroll
                for (uint c = 0u; c < 16u; ++c) {
                    uint key_seq_pos = k_base_pos + c;
                    if (key_seq_pos <= q_kv_pos_r) {
                        float sc = s_s[r][c] * params.sm_scale;
                        if (params.logit_softcap > 0.0f) {
                            sc = safe_tanh(sc / params.logit_softcap) * params.logit_softcap;
                        }
                        scores[c] = sc;
                        row_m = max(row_m, sc);
                    } else {
                        scores[c] = -INFINITY;
                    }
                }

                if (row_m > -INFINITY) {
                    float m_new = max(m_i[r], row_m);
                    float alpha = (m_i[r] == -INFINITY) ? 0.0f : exp(clamp(m_i[r] - m_new, -80.0f, 0.0f));
                    m_i[r] = m_new;
                    s_alpha[r] = alpha;
                    l_i[r] *= alpha;

                    #pragma unroll
                    for (uint c = 0u; c < 16u; ++c) {
                        uint key_seq_pos = k_base_pos + c;
                        if (key_seq_pos <= q_kv_pos_r) {
                            float p = exp(clamp(scores[c] - m_new, -80.0f, 0.0f));
                            l_i[r] += p;
                            s_p[r][c] = half(p);
                        } else {
                            s_p[r][c] = 0.0h;
                        }
                    }
                } else {
                    s_alpha[r] = 1.0f;
                    #pragma unroll
                    for (uint c = 0u; c < 16u; ++c) {
                        s_p[r][c] = 0.0h;
                    }
                }
            } else {
                s_alpha[r] = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < 16u; ++c) {
                    s_p[r][c] = 0.0h;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Scale previous output accumulator s_o by alpha
        for (uint e = 0u; e < 64u; ++e) {
            uint elem = tid * 64u + e;
            if (elem < 16u * D) {
                uint r = elem / D;
                uint d = elem % D;
                s_o[r][d] *= s_alpha[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hardware MMA for O += P x V
        simdgroup_matrix<half, 8, 8> p00, p01, p10, p11;
        simdgroup_load(p00, &s_p[0][0], 16u);
        simdgroup_load(p01, &s_p[0][8u], 16u);
        simdgroup_load(p10, &s_p[8u][0], 16u);
        simdgroup_load(p11, &s_p[8u][8u], 16u);

        #pragma unroll
        for (uint ds = 0u; ds < d_steps; ++ds) {
            simdgroup_matrix<half, 8, 8> v0, v1;
            simdgroup_load(v0, &s_v[0][ds * 8u], 128u);
            simdgroup_load(v1, &s_v[8u][ds * 8u], 128u);

            simdgroup_matrix<float, 8, 8> o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            simdgroup_multiply_accumulate(o0, p00, v0, o0);
            simdgroup_multiply_accumulate(o0, p01, v1, o0);
            simdgroup_multiply_accumulate(o1, p10, v0, o1);
            simdgroup_multiply_accumulate(o1, p11, v1, o1);

            simdgroup_store(o0, &temp_o[0][0], 8u);
            simdgroup_store(o1, &temp_o[8u][0], 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint e = 0u; e < 4u; ++e) {
                uint elem = tid * 4u + e;
                uint r = elem / 8u;
                uint c = elem % 8u;
                s_o[r][ds * 8u + c] += temp_o[r][c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < 16u) {
        s_l[tid] = l_i[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Normalize final output: O_i = s_o_i / s_l[i]
    for (uint e = 0u; e < 64u; ++e) {
        uint elem = tid * 64u + e;
        if (elem < 16u * D) {
            uint r = elem / D;
            uint d = elem % D;
            if (q_valid[r]) {
                const float inv_l = 1.0f / max(s_l[r], 1e-12f);
                const uint out_off = (q_pos[r] * params.num_q_heads + q_head) * D + d;
                final_out[out_off] = f32_to_bf16(s_o[r][d] * inv_l);
            }
        }
    }
}

/// 4-Warp (128-thread) FlashAttention-2 Tiled MMA Prefill Kernel.
/// 4 SIMDgroups cooperatively load Q/K/V (4x bandwidth hiding), compute the 4 8x8 tiles of
/// S = Q * K^T in parallel, and compute disjoint 8-col slices of O = alpha*O + P*V in parallel.
kernel void bsr_paged_gqa_tiled_mma_prefill_4warp(
    device const ushort*           q_in            [[buffer(0)]],
    device const ushort*           kv_cache_k      [[buffer(1)]],
    device const ushort*           kv_cache_v      [[buffer(2)]],
    device const int*              page_indptr     [[buffer(3)]],
    device const int*              page_indices    [[buffer(4)]],
    device const int*              last_page_len   [[buffer(5)]],
    device const CtaWorkTile*      cta_tiles       [[buffer(6)]],
    device const uint*             tile_split_idx  [[buffer(7)]],
    device ushort*                 final_out       [[buffer(8)]],
    device float*                  partial_out     [[buffer(9)]],
    device float*                  partial_lse     [[buffer(10)]],
    constant BsrGqaParams&         params          [[buffer(11)]],
    uint3                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    (void)cta_tiles;
    (void)tile_split_idx;
    (void)partial_out;
    (void)partial_lse;

    const uint q_tile     = tgp_id.x;
    const uint q_base_pos = q_tile * 16u;
    const uint q_head     = tgp_id.y;
    const uint linear_tid = simd_id * 32u + lane_id;

    if (q_head >= params.num_q_heads || q_base_pos >= params.max_query_tokens) {
        return;
    }

    const uint gqa_ratio = (get_fc_gqa_ratio() != 0u) ? get_fc_gqa_ratio() : (params.num_q_heads / params.num_kv_heads);
    const uint kv_head   = q_head / gqa_ratio;
    const uint D         = (get_fc_head_dim() != 0u) ? get_fc_head_dim() : params.head_dim;
    const uint d_steps   = D / 8u;
    const bool has_softcap = get_fc_has_logit_softcap() || (params.logit_softcap > 0.0f);

    threadgroup half  s_q[16][128];
    threadgroup half  s_k_trans[128][16];
    threadgroup half  s_v[16][128];
    threadgroup float s_s[16][16];
    threadgroup half  s_p[16][16];
    threadgroup float s_o[16][128];
    threadgroup float temp_o[4][16][8];
    threadgroup float s_alpha[16];
    threadgroup float s_l[16];

    uint q_max_pos = q_base_pos;
    for (uint i = 0u; i < 16u; ++i) {
        uint qp = q_base_pos + i;
        if (qp < params.max_query_tokens) {
            q_max_pos = qp;
        }
    }

    const int req_page_start = (params.layout_dedup != 0u) ? 0 : page_indptr[q_max_pos];
    const int req_page_end   = page_indptr[q_max_pos + 1];
    const uint total_req_blocks = uint(max(req_page_end - req_page_start, 0));
    const uint total_kv_len_max = (total_req_blocks > 0u)
        ? ((total_req_blocks - 1u) * params.block_size_tokens + uint(max(last_page_len[q_max_pos], 1)))
        : 0u;
    const uint q_max_kv_pos = (total_kv_len_max > 0u) ? (total_kv_len_max - 1u) : 0u;
    const uint past_len = (q_max_kv_pos >= q_max_pos) ? (q_max_kv_pos - q_max_pos) : 0u;

    // Cooperatively zero s_o and load Q tile (128 threads x 16 elems)
    #pragma unroll
    for (uint e = 0u; e < 16u; ++e) {
        uint elem = linear_tid * 16u + e;
        if (elem < 16u * D) {
            uint row = elem / D;
            uint d   = elem % D;
            s_o[row][d] = 0.0f;
            uint qp = q_base_pos + row;
            s_q[row][d] = (qp < params.max_query_tokens)
                ? half(bf16_to_f32(q_in[(qp * params.num_q_heads + q_head) * D + d]))
                : 0.0h;
        }
    }

    float m_i_local = -INFINITY;
    float l_i_local = 0.0f;
    if (linear_tid < 16u) {
        s_l[linear_tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint s_row_off = (simd_id >> 1u) * 8u;
    const uint s_col_off = (simd_id & 1u) * 8u;

    for (uint log_blk = 0u; log_blk < total_req_blocks; ++log_blk) {
        const uint k_base_pos = log_blk * params.block_size_tokens;
        if (k_base_pos > q_max_kv_pos) {
            break;
        }

        const uint phys_blk   = uint(page_indices[req_page_start + int(log_blk)]);
        const uint blk_base   = ((phys_blk * params.block_size_tokens) * params.num_kv_heads + kv_head) * D;
        const uint tok_stride = params.num_kv_heads * D;
        const uint valid_tokens = (log_blk + 1u == total_req_blocks)
            ? uint(max(last_page_len[q_max_pos], 1))
            : params.block_size_tokens;

        // 4x parallel cooperative K/V load into SRAM
        #pragma unroll
        for (uint e = 0u; e < 16u; ++e) {
            uint elem = linear_tid * 16u + e;
            if (elem < 16u * D) {
                uint tok = elem / D;
                uint d   = elem % D;
                if (tok < valid_tokens) {
                    uint dram_off = blk_base + tok * tok_stride + d;
                    s_k_trans[d][tok] = half(bf16_to_f32(kv_cache_k[dram_off]));
                    s_v[tok][d]       = half(bf16_to_f32(kv_cache_v[dram_off]));
                } else {
                    s_k_trans[d][tok] = 0.0h;
                    s_v[tok][d]       = 0.0h;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4 SIMDgroups compute the 4 8x8 tiles of S = Q x K^T simultaneously
        simdgroup_matrix<float, 8, 8> s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint ds = 0u; ds < d_steps; ++ds) {
            simdgroup_matrix<half, 8, 8> q_mat, kt_mat;
            simdgroup_load(q_mat,  &s_q[s_row_off][ds * 8u], 128u);
            simdgroup_load(kt_mat, &s_k_trans[ds * 8u][s_col_off], 16u);
            simdgroup_multiply_accumulate(s_acc, q_mat, kt_mat, s_acc);
        }
        simdgroup_store(s_acc, &s_s[s_row_off][s_col_off], 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Per-row causal online softmax across first 16 threads
        if (linear_tid < 16u) {
            const uint r = linear_tid;
            const uint qp = q_base_pos + r;
            if (qp < params.max_query_tokens) {
                const uint q_kv_pos_r = past_len + qp;
                float row_m = -INFINITY;
                float scores[16];
                #pragma unroll
                for (uint c = 0u; c < 16u; ++c) {
                    if (k_base_pos + c <= q_kv_pos_r) {
                        float sc = s_s[r][c] * params.sm_scale;
                        if (has_softcap) {
                            sc = safe_tanh(sc / params.logit_softcap) * params.logit_softcap;
                        }
                        scores[c] = sc;
                        row_m = max(row_m, sc);
                    } else {
                        scores[c] = -INFINITY;
                    }
                }
                if (row_m > -INFINITY) {
                    float m_new = max(m_i_local, row_m);
                    float alpha = (m_i_local == -INFINITY) ? 0.0f : exp(clamp(m_i_local - m_new, -80.0f, 0.0f));
                    m_i_local = m_new;
                    s_alpha[r] = alpha;
                    l_i_local *= alpha;
                    #pragma unroll
                    for (uint c = 0u; c < 16u; ++c) {
                        if (k_base_pos + c <= q_kv_pos_r) {
                            float p = exp(clamp(scores[c] - m_new, -80.0f, 0.0f));
                            l_i_local += p;
                            s_p[r][c] = half(p);
                        } else {
                            s_p[r][c] = 0.0h;
                        }
                    }
                    s_l[r] = l_i_local;
                } else {
                    s_alpha[r] = 1.0f;
                    #pragma unroll
                    for (uint c = 0u; c < 16u; ++c) s_p[r][c] = 0.0h;
                }
            } else {
                s_alpha[r] = 0.0f;
                #pragma unroll
                for (uint c = 0u; c < 16u; ++c) s_p[r][c] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale s_o in parallel across 128 threads
        #pragma unroll
        for (uint e = 0u; e < 16u; ++e) {
            uint elem = linear_tid * 16u + e;
            if (elem < 16u * D) {
                uint r = elem / D;
                uint d = elem % D;
                s_o[r][d] *= s_alpha[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4 SIMDgroups compute disjoint 8-column slices of O += P x V simultaneously
        simdgroup_matrix<half, 8, 8> p00, p01, p10, p11;
        simdgroup_load(p00, &s_p[0][0], 16u);
        simdgroup_load(p01, &s_p[0][8u], 16u);
        simdgroup_load(p10, &s_p[8u][0], 16u);
        simdgroup_load(p11, &s_p[8u][8u], 16u);

        for (uint ds = simd_id; ds < d_steps; ds += 4u) {
            simdgroup_matrix<half, 8, 8> v0, v1;
            simdgroup_load(v0, &s_v[0][ds * 8u], 128u);
            simdgroup_load(v1, &s_v[8u][ds * 8u], 128u);

            simdgroup_matrix<float, 8, 8> o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(o0, p00, v0, o0);
            simdgroup_multiply_accumulate(o0, p01, v1, o0);
            simdgroup_multiply_accumulate(o1, p10, v0, o1);
            simdgroup_multiply_accumulate(o1, p11, v1, o1);

            simdgroup_store(o0, &temp_o[simd_id][0][0], 8u);
            simdgroup_store(o1, &temp_o[simd_id][8u][0], 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint e = 0u; e < 4u; ++e) {
                uint elem = lane_id * 4u + e;
                uint r = elem / 8u;
                uint c = elem % 8u;
                s_o[r][ds * 8u + c] += temp_o[simd_id][r][c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint e = 0u; e < 16u; ++e) {
        uint elem = linear_tid * 16u + e;
        if (elem < 16u * D) {
            uint r = elem / D;
            uint d = elem % D;
            uint qp = q_base_pos + r;
            if (qp < params.max_query_tokens) {
                const float inv_l = 1.0f / max(s_l[r], 1e-12f);
                final_out[(qp * params.num_q_heads + q_head) * D + d] = f32_to_bf16(s_o[r][d] * inv_l);
            }
        }
    }
}
// ============================================================================
// 4. Split-K Log-Sum-Exp (LSE) Tree Reduction Kernel (>=32K Context)
// ============================================================================

/// Combines partial attention outputs across split-K CTA tiles for long-context requests.
kernel void bsr_paged_gqa_split_k_reduce(
    device const float*            partial_out     [[buffer(0)]], // [B, num_q_heads, max_split_k, head_dim]
    device const float*            partial_lse     [[buffer(1)]], // [B, num_q_heads, max_split_k]
    device const uint*             num_splits_req  [[buffer(2)]], // [B] number of active split-K tiles
    device ushort*                 final_out       [[buffer(3)]], // [B, num_q_heads, head_dim]
    constant BsrGqaParams&         params          [[buffer(4)]],
    uint2                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    const uint req_idx = tgp_id.y;
    const uint q_head  = tgp_id.x;
    const uint num_splits = num_splits_req[req_idx];
    if (num_splits <= 1u) {
        return; // Already written directly by stage 1
    }

    const uint D = params.head_dim;
    const uint lse_base = (req_idx * params.num_q_heads + q_head) * params.max_split_k_tiles;

    float max_lse = -INFINITY;
    for (uint s = 0; s < num_splits; ++s) {
        max_lse = max(max_lse, partial_lse[lse_base + s]);
    }

    float sum_exp = 0.0f;
    for (uint s = 0; s < num_splits; ++s) {
        sum_exp += exp(partial_lse[lse_base + s] - max_lse);
    }
    const float inv_denom = 1.0f / max(sum_exp, 1e-12f);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0; s < num_splits; ++s) {
        float weight = exp(partial_lse[lse_base + s] - max_lse) * inv_denom;
        uint pout_base = (lse_base + s) * D;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint d = lane_id * 8u + i;
            if (d < D) {
                acc[i] = fma(weight, partial_out[pout_base + d], acc[i]);
            }
        }
    }

    const uint dst_base = (req_idx * params.num_q_heads + q_head) * D;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint d = lane_id * 8u + i;
        if (d < D) {
            final_out[dst_base + d] = f32_to_bf16(acc[i]);
        }
    }
}

// ============================================================================
// 5. Register-Resident Gated DeltaNet Recurrent State Update
// ============================================================================

/// Executes the Gated DeltaNet recurrent rule:
///   S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} * k_t) * k_t^T
///   o_t = S_t * q_t
/// Each SIMD-group (32 lanes) processes 1 value row `dv` across `head_key_dim = 128` (4 keys/lane),
/// keeping the recurrent state row in registers throughout the delta rule update and query readout.
kernel void gated_deltanet_recurrent_step(
    device const ushort*           q_in            [[buffer(0)]], // [B, H, K_dim]
    device const ushort*           k_in            [[buffer(1)]], // [B, H, K_dim]
    device const ushort*           v_in            [[buffer(2)]], // [B, H, V_dim]
    device const float*            alpha_decay     [[buffer(3)]], // [B, H] decay gate in (0, 1)
    device const float*            beta_lr         [[buffer(4)]], // [B, H] learning rate gate
    device float*                  recurrent_state [[buffer(5)]], // [B, H, V_dim, K_dim]
    device ushort*                 out_y           [[buffer(6)]], // [B, H, V_dim]
    constant DeltaNetParams&       params          [[buffer(7)]],
    uint3                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    const uint req_idx = tgp_id.z;
    const uint head_id = tgp_id.y;
    const uint dv      = tgp_id.x * 4u + simd_id; // 4 SIMD-groups per threadgroup -> 4 V rows/tgp

    if (req_idx >= params.batch_size || head_id >= params.num_heads || dv >= params.head_val_dim) {
        return;
    }

    const uint K_dim = params.head_key_dim; // 128 -> 4 columns per SIMD lane
    const uint qk_base = (req_idx * params.num_heads + head_id) * K_dim;
    const uint v_idx   = (req_idx * params.num_heads + head_id) * params.head_val_dim + dv;
    const uint state_row_base = ((req_idx * params.num_heads + head_id) * params.head_val_dim + dv) * K_dim;

    const float alpha = alpha_decay[req_idx * params.num_heads + head_id];
    const float beta  = beta_lr[req_idx * params.num_heads + head_id];
    const float v_val = bf16_to_f32(v_in[v_idx]);

    float s_reg[4];
    float k_reg[4];
    float q_reg[4];

    // 1. Load state row S_{t-1}[dv, :] and vectors k_t, q_t into registers and compute S_{t-1} * k_t
    float sk_partial = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        uint dk = lane_id * 4u + i;
        s_reg[i] = recurrent_state[state_row_base + dk];
        k_reg[i] = bf16_to_f32(k_in[qk_base + dk]);
        q_reg[i] = bf16_to_f32(q_in[qk_base + dk]);
        sk_partial = fma(s_reg[i], k_reg[i], sk_partial);
    }

    // Butterfly reduction across SIMD lanes gives exact inner product (S_{t-1} k_t)[dv]
    const float sk_dot = simd_sum(sk_partial);
    const float delta  = beta * (v_val - sk_dot);

    // 2. Update recurrent state in registers, write back to device memory, and compute o_t[dv] = S_t[dv, :] * q_t
    float o_partial = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        uint dk = lane_id * 4u + i;
        float s_new = fma(alpha, s_reg[i], delta * k_reg[i]);
        recurrent_state[state_row_base + dk] = s_new;
        o_partial = fma(s_new, q_reg[i], o_partial);
    }

    const float o_val = simd_sum(o_partial);
    if (lane_id == 0u) {
        out_y[v_idx] = f32_to_bf16(o_val);
    }
}

/// Parameters for Gated DeltaNet INT8 Recurrent State Snapshot & Restore.
struct DeltaNetSnapshotParams {
    uint num_rows;      // num_heads * head_val_dim for one GDN layer
    uint head_key_dim;  // key dimension per row
    uint _pad0;
    uint _pad1;
};

/// Quantizes one GDN layer's FP32 recurrent state `[num_rows, head_key_dim]` into
/// per-row INT8 + FP16 scale (`4x` memory reduction) for Radix Tree prefix caching.
/// Grid: `(num_rows, 1, 1)`, Threads: `(32, 1, 1)`.
kernel void snapshot_deltanet_state_int8(
    device const float*              live_state      [[buffer(0)]],
    device char*                     snapshot_i8     [[buffer(1)]],
    device half*                     snapshot_scales [[buffer(2)]],
    constant DeltaNetSnapshotParams& params          [[buffer(3)]],
    uint                             tgp_id          [[threadgroup_position_in_grid]],
    uint                             lane_id         [[thread_index_in_simdgroup]]
) {
    const uint row = tgp_id;
    if (row >= params.num_rows) {
        return;
    }

    const uint K = params.head_key_dim;
    const uint base = row * K;

    float max_abs = 0.0f;
    for (uint d = lane_id; d < K; d += 32u) {
        max_abs = max(max_abs, abs(live_state[base + d]));
    }
    max_abs = simd_max(max_abs);

    const half scale_h = half(max_abs / 127.0f);
    if (lane_id == 0u) {
        snapshot_scales[row] = scale_h;
    }

    const float scale_f = float(scale_h);
    const float inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
    for (uint d = lane_id; d < K; d += 32u) {
        float val = live_state[base + d];
        snapshot_i8[base + d] = char(clamp(rint(val * inv_scale), -127.0f, 127.0f));
    }
}

/// Dequantizes a Radix-cached INT8 GDN snapshot back into the live FP32 state buffer.
/// Grid: `(num_rows, 1, 1)`, Threads: `(32, 1, 1)`.
kernel void restore_deltanet_state_int8(
    device const char*               snapshot_i8     [[buffer(0)]],
    device const half*               snapshot_scales [[buffer(1)]],
    device float*                    live_state      [[buffer(2)]],
    constant DeltaNetSnapshotParams& params          [[buffer(3)]],
    uint                             tgp_id          [[threadgroup_position_in_grid]],
    uint                             lane_id         [[thread_index_in_simdgroup]]
) {
    const uint row = tgp_id;
    if (row >= params.num_rows) {
        return;
    }

    const uint K = params.head_key_dim;
    const uint base = row * K;
    const float scale = float(snapshot_scales[row]);

    for (uint d = lane_id; d < K; d += 32u) {
        live_state[base + d] = float(snapshot_i8[base + d]) * scale;
    }
}

// ============================================================================
// 6. Shared-KV Small-M Speculative Tree/Chain Verification & KV Scatter Kernels
// ============================================================================

struct TreeVerifyGqaParams {
    uint num_tree_nodes;     // Candidate tokens (M <= 16)
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;           // 64, 128, or 256
    uint block_size_tokens;  // e.g., 16
    uint prefix_kv_blocks;   // Number of historical KV blocks before the candidates
    uint prefix_last_len;    // Valid tokens in the last historical prefix block
    float sm_scale;
    float logit_softcap;     // > 0.0 if soft-capping enabled, else 0.0
    uint sliding_window;     // > 0 for sliding-window causal attention, 0 = full causal
    uint prefix_total_tokens;// Total historical prefix tokens
    uint num_splits;         // Split-K factor across prefix KV blocks (<= 16; 0/1 = single-pass)
};

struct ScatterAcceptedKvEntry {
    uint tree_node_idx;
    uint phys_blk_id;
    uint slot_in_blk;
    uint _pad;
};

struct ScatterAcceptedKvParams {
    uint num_accepted;
    uint num_kv_heads;
    uint head_dim;
    uint block_size_tokens;
    uint src_node_stride;    // Elements between consecutive nodes in tree_k/tree_v
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

template <uint E>
inline void load_bf16_vec(device const ushort* ptr, thread float* dst);

template <>
inline void load_bf16_vec<2u>(device const ushort* ptr, thread float* dst) {
    uint raw = *reinterpret_cast<device const uint*>(ptr);
    dst[0] = as_type<float>((raw & 0xFFFFu) << 16u);
    dst[1] = as_type<float>(raw & 0xFFFF0000u);
}

template <>
inline void load_bf16_vec<4u>(device const ushort* ptr, thread float* dst) {
    uint2 raw = *reinterpret_cast<device const uint2*>(ptr);
    dst[0] = as_type<float>((raw.x & 0xFFFFu) << 16u);
    dst[1] = as_type<float>(raw.x & 0xFFFF0000u);
    dst[2] = as_type<float>((raw.y & 0xFFFFu) << 16u);
    dst[3] = as_type<float>(raw.y & 0xFFFF0000u);
}

template <>
inline void load_bf16_vec<8u>(device const ushort* ptr, thread float* dst) {
    uint4 raw = *reinterpret_cast<device const uint4*>(ptr);
    dst[0] = as_type<float>((raw.x & 0xFFFFu) << 16u);
    dst[1] = as_type<float>(raw.x & 0xFFFF0000u);
    dst[2] = as_type<float>((raw.y & 0xFFFFu) << 16u);
    dst[3] = as_type<float>(raw.y & 0xFFFF0000u);
    dst[4] = as_type<float>((raw.z & 0xFFFFu) << 16u);
    dst[5] = as_type<float>(raw.z & 0xFFFF0000u);
    dst[6] = as_type<float>((raw.w & 0xFFFFu) << 16u);
    dst[7] = as_type<float>(raw.w & 0xFFFF0000u);
}

template <uint E>
inline void load_bf16_sram(threadgroup const ushort* ptr, thread float* dst);

template <>
inline void load_bf16_sram<2u>(threadgroup const ushort* ptr, thread float* dst) {
    uint raw = *reinterpret_cast<threadgroup const uint*>(ptr);
    dst[0] = as_type<float>((raw & 0xFFFFu) << 16u);
    dst[1] = as_type<float>(raw & 0xFFFF0000u);
}

template <>
inline void load_bf16_sram<4u>(threadgroup const ushort* ptr, thread float* dst) {
    uint2 raw = *reinterpret_cast<threadgroup const uint2*>(ptr);
    dst[0] = as_type<float>((raw.x & 0xFFFFu) << 16u);
    dst[1] = as_type<float>(raw.x & 0xFFFF0000u);
    dst[2] = as_type<float>((raw.y & 0xFFFFu) << 16u);
    dst[3] = as_type<float>(raw.y & 0xFFFF0000u);
}

template <>
inline void load_bf16_sram<8u>(threadgroup const ushort* ptr, thread float* dst) {
    uint4 raw = *reinterpret_cast<threadgroup const uint4*>(ptr);
    dst[0] = as_type<float>((raw.x & 0xFFFFu) << 16u);
    dst[1] = as_type<float>(raw.x & 0xFFFF0000u);
    dst[2] = as_type<float>((raw.y & 0xFFFFu) << 16u);
    dst[3] = as_type<float>(raw.y & 0xFFFF0000u);
    dst[4] = as_type<float>((raw.z & 0xFFFFu) << 16u);
    dst[5] = as_type<float>(raw.z & 0xFFFF0000u);
    dst[6] = as_type<float>((raw.w & 0xFFFFu) << 16u);
    dst[7] = as_type<float>(raw.w & 0xFFFF0000u);
}

template <uint E>
inline void load_i8_sram(threadgroup const uint4* sram_u4, uint tok, uint lane_id, thread float* dst);

template <>
inline void load_i8_sram<2u>(threadgroup const uint4* sram_u4, uint tok, uint lane_id, thread float* dst) {
    ushort raw = reinterpret_cast<threadgroup const ushort*>(sram_u4)[tok * 32u + lane_id];
    char2 c2 = as_type<char2>(raw);
    dst[0] = float(c2.x);
    dst[1] = float(c2.y);
}

template <>
inline void load_i8_sram<4u>(threadgroup const uint4* sram_u4, uint tok, uint lane_id, thread float* dst) {
    uint raw = reinterpret_cast<threadgroup const uint*>(sram_u4)[tok * 32u + lane_id];
    char4 c4 = as_type<char4>(raw);
    dst[0] = float(c4.x);
    dst[1] = float(c4.y);
    dst[2] = float(c4.z);
    dst[3] = float(c4.w);
}

template <>
inline void load_i8_sram<8u>(threadgroup const uint4* sram_u4, uint tok, uint lane_id, thread float* dst) {
    uint2 raw = reinterpret_cast<threadgroup const uint2*>(sram_u4)[tok * 32u + lane_id];
    char4 lo = as_type<char4>(raw.x);
    char4 hi = as_type<char4>(raw.y);
    dst[0] = float(lo.x);
    dst[1] = float(lo.y);
    dst[2] = float(lo.z);
    dst[3] = float(lo.w);
    dst[4] = float(hi.x);
    dst[5] = float(hi.y);
    dst[6] = float(hi.z);
    dst[7] = float(hi.w);
}

template <uint E>
inline void store_bf16_vec(device ushort* ptr, thread const float* src, float inv_l);

template <>
inline void store_bf16_vec<2u>(device ushort* ptr, thread const float* src, float inv_l) {
    uint p0 = (uint(f32_to_bf16(src[1] * inv_l)) << 16u) | uint(f32_to_bf16(src[0] * inv_l));
    *reinterpret_cast<device uint*>(ptr) = p0;
}

template <>
inline void store_bf16_vec<4u>(device ushort* ptr, thread const float* src, float inv_l) {
    uint p0 = (uint(f32_to_bf16(src[1] * inv_l)) << 16u) | uint(f32_to_bf16(src[0] * inv_l));
    uint p1 = (uint(f32_to_bf16(src[3] * inv_l)) << 16u) | uint(f32_to_bf16(src[2] * inv_l));
    *reinterpret_cast<device uint2*>(ptr) = uint2(p0, p1);
}

template <>
inline void store_bf16_vec<8u>(device ushort* ptr, thread const float* src, float inv_l) {
    uint p0 = (uint(f32_to_bf16(src[1] * inv_l)) << 16u) | uint(f32_to_bf16(src[0] * inv_l));
    uint p1 = (uint(f32_to_bf16(src[3] * inv_l)) << 16u) | uint(f32_to_bf16(src[2] * inv_l));
    uint p2 = (uint(f32_to_bf16(src[5] * inv_l)) << 16u) | uint(f32_to_bf16(src[4] * inv_l));
    uint p3 = (uint(f32_to_bf16(src[7] * inv_l)) << 16u) | uint(f32_to_bf16(src[6] * inv_l));
    *reinterpret_cast<device uint4*>(ptr) = uint4(p0, p1, p2, p3);
}

template <uint B_Q, uint E>
inline void verify_small_m_attend_tree_bf16(
    device const ushort*           tree_k,
    device const ushort*           tree_v,
    device const uchar*            tree_mask,
    device const uint*             tree_positions,
    constant TreeVerifyGqaParams&  params,
    uint                           kv_head,
    uint                           d0,
    thread const uint*             q_pos,
    thread const uint*             q_abs_pos,
    thread const bool*             q_valid,
    thread const float             q_reg[B_Q][E],
    thread float                   out_acc[B_Q][E],
    thread float*                  m_i,
    thread float*                  l_i
) {
    const uint D = params.head_dim;
    const uint W = params.sliding_window;
    for (uint node_j = 0u; node_j < params.num_tree_nodes; ++node_j) {
        const uint k_abs_pos = tree_positions[node_j];
        bool any_visible = false;
        bool vis[B_Q];
        #pragma unroll
        for (uint i = 0u; i < B_Q; ++i) {
            vis[i] = q_valid[i]
                && (tree_mask[q_pos[i] * params.num_tree_nodes + node_j] != 0u)
                && (W == 0u || (k_abs_pos + W) > q_abs_pos[i]);
            any_visible = any_visible || vis[i];
        }
        if (!any_visible) {
            continue;
        }

        const uint tree_kv_off = (node_j * params.num_kv_heads + kv_head) * D + d0;
        float k_vec[E];
        load_bf16_vec<E>(tree_k + tree_kv_off, k_vec);

        float dot[B_Q];
        #pragma unroll
        for (uint i = 0u; i < B_Q; ++i) {
            float d_acc = 0.0f;
            if (vis[i]) {
                #pragma unroll
                for (uint e = 0u; e < E; ++e) {
                    d_acc = fma(q_reg[i][e], k_vec[e], d_acc);
                }
            }
            dot[i] = d_acc;
        }

        float score[B_Q];
        #pragma unroll
        for (uint i = 0u; i < B_Q; ++i) {
            score[i] = simd_sum(dot[i]);
            if (params.logit_softcap > 0.0f) {
                score[i] = safe_tanh(score[i] / params.logit_softcap) * params.logit_softcap;
            }
        }

        float v_vec[E];
        load_bf16_vec<E>(tree_v + tree_kv_off, v_vec);

        #pragma unroll
        for (uint i = 0u; i < B_Q; ++i) {
            if (vis[i]) {
                float m_new = max(m_i[i], score[i]);
                float alpha = (m_i[i] == -INFINITY) ? 0.0f : exp(clamp(m_i[i] - m_new, -80.0f, 0.0f));
                float beta  = exp(clamp(score[i] - m_new, -80.0f, 0.0f));
                l_i[i] = fma(l_i[i], alpha, beta);
                #pragma unroll
                for (uint e = 0u; e < E; ++e) {
                    out_acc[i][e] = fma(out_acc[i][e], alpha, beta * v_vec[e]);
                }
                m_i[i] = m_new;
            }
        }
    }
}

template <uint B_Q, uint E>
inline void verify_small_m_bf16_impl(
    device const ushort*           tree_q,
    device const ushort*           tree_k,
    device const ushort*           tree_v,
    device const ushort*           kv_cache_k,
    device const ushort*           kv_cache_v,
    device const int*              page_indices,
    device const uchar*            tree_mask,
    device const uint*             tree_positions,
    device ushort*                 tree_out,
    constant TreeVerifyGqaParams&  params,
    threadgroup ushort*            s_k,
    threadgroup ushort*            s_v,
    uint                           q_base_pos,
    uint                           kv_head,
    uint                           gqa_ratio,
    uint                           simd_id,
    uint                           lane_id
) {
    const uint D = params.head_dim;
    const uint d0 = lane_id * E;
    const bool warp_active = (simd_id < gqa_ratio);
    const uint q_head = kv_head * gqa_ratio + (warp_active ? simd_id : 0u);
    const uint tid = simd_id * 32u + lane_id;
    const uint threads_in_tgp = max(gqa_ratio, 1u) * 32u;

    uint q_pos[B_Q];
    uint q_abs_pos[B_Q];
    bool q_valid[B_Q];
    uint min_abs_pos = 0xFFFFFFFFu;
    #pragma unroll
    for (uint i = 0u; i < B_Q; ++i) {
        q_pos[i] = q_base_pos + i;
        q_valid[i] = (q_pos[i] < params.num_tree_nodes);
        q_abs_pos[i] = q_valid[i] ? tree_positions[q_pos[i]] : 0u;
        if (q_valid[i]) {
            min_abs_pos = min(min_abs_pos, q_abs_pos[i]);
        }
    }
    const uint W = params.sliding_window;
    const uint min_k_pos_tile = (W > 0u && min_abs_pos >= W) ? (min_abs_pos + 1u - W) : 0u;

    float q_reg[B_Q][E];
    float out_acc[B_Q][E];
    float m_i[B_Q];
    float l_i[B_Q];

    #pragma unroll
    for (uint i = 0u; i < B_Q; ++i) {
        m_i[i] = -INFINITY;
        l_i[i] = 0.0f;
        if (warp_active && q_valid[i]) {
            const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * D + d0;
            load_bf16_vec<E>(tree_q + qi_base, q_reg[i]);
            #pragma unroll
            for (uint e = 0u; e < E; ++e) {
                q_reg[i][e] *= params.sm_scale;
                out_acc[i][e] = 0.0f;
            }
        } else {
            #pragma unroll
            for (uint e = 0u; e < E; ++e) {
                q_reg[i][e] = 0.0f;
                out_acc[i][e] = 0.0f;
            }
        }
    }

    // Part A: Cooperative shared-KV load over historical prefix pages
    const uint page_tokens = max(params.block_size_tokens, 1u);
    const uint effective_prefix_tokens = (params.prefix_total_tokens > 0u)
        ? params.prefix_total_tokens
        : ((params.prefix_kv_blocks > 0u)
            ? ((params.prefix_kv_blocks - 1u) * page_tokens + params.prefix_last_len)
            : 0u);
    const uint quads_per_tok = D / 4u;
    const uint tok_stride = params.num_kv_heads * D;

    for (uint log_blk = 0u; log_blk < params.prefix_kv_blocks; ++log_blk) {
        const uint blk_start_pos = log_blk * page_tokens;
        if (blk_start_pos >= effective_prefix_tokens) {
            break;
        }
        const uint blk_valid_tokens = min(effective_prefix_tokens - blk_start_pos, page_tokens);
        if (blk_valid_tokens == 0u || (blk_start_pos + blk_valid_tokens) <= min_k_pos_tile) {
            continue;
        }

        const uint phys_blk = uint(page_indices[log_blk]);
        const uint blk_base = ((phys_blk * page_tokens) * params.num_kv_heads + kv_head) * D;

        for (uint sub_tok = 0u; sub_tok < blk_valid_tokens; sub_tok += 16u) {
            const uint tile_toks = min(blk_valid_tokens - sub_tok, 16u);
            if ((blk_start_pos + sub_tok + tile_toks) <= min_k_pos_tile) {
                continue;
            }

            const uint total_quads = tile_toks * quads_per_tok;
            for (uint quad_idx = tid; quad_idx < total_quads; quad_idx += threads_in_tgp) {
                uint tok = quad_idx / quads_per_tok;
                uint d = (quad_idx % quads_per_tok) * 4u;
                uint dram_offset = blk_base + (sub_tok + tok) * tok_stride + d;
                uint sram_offset = tok * D + d;
                *reinterpret_cast<threadgroup uint2*>(s_k + sram_offset) =
                    *reinterpret_cast<device const uint2*>(kv_cache_k + dram_offset);
                *reinterpret_cast<threadgroup uint2*>(s_v + sram_offset) =
                    *reinterpret_cast<device const uint2*>(kv_cache_v + dram_offset);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (warp_active) {
                for (uint tok = 0u; tok < tile_toks; ++tok) {
                    const uint token_seq_pos = blk_start_pos + sub_tok + tok;
                    if (token_seq_pos < min_k_pos_tile) {
                        continue;
                    }
                    const uint sram_offset = tok * D + d0;
                    float k_vec[E];
                    load_bf16_sram<E>(s_k + sram_offset, k_vec);

                    float dot[B_Q];
                    #pragma unroll
                    for (uint i = 0u; i < B_Q; ++i) {
                        float d_acc = 0.0f;
                        if (q_valid[i] && token_seq_pos <= q_abs_pos[i] && (W == 0u || (token_seq_pos + W) > q_abs_pos[i])) {
                            #pragma unroll
                            for (uint e = 0u; e < E; ++e) {
                                d_acc = fma(q_reg[i][e], k_vec[e], d_acc);
                            }
                        }
                        dot[i] = d_acc;
                    }

                    float score[B_Q];
                    #pragma unroll
                    for (uint i = 0u; i < B_Q; ++i) {
                        score[i] = simd_sum(dot[i]);
                        if (params.logit_softcap > 0.0f) {
                            score[i] = safe_tanh(score[i] / params.logit_softcap) * params.logit_softcap;
                        }
                    }

                    float v_vec[E];
                    load_bf16_sram<E>(s_v + sram_offset, v_vec);

                    #pragma unroll
                    for (uint i = 0u; i < B_Q; ++i) {
                        if (q_valid[i] && token_seq_pos <= q_abs_pos[i] && (W == 0u || (token_seq_pos + W) > q_abs_pos[i])) {
                            float m_new = max(m_i[i], score[i]);
                            float alpha = (m_i[i] == -INFINITY) ? 0.0f : exp(clamp(m_i[i] - m_new, -80.0f, 0.0f));
                            float beta  = exp(clamp(score[i] - m_new, -80.0f, 0.0f));
                            l_i[i] = fma(l_i[i], alpha, beta);
                            #pragma unroll
                            for (uint e = 0u; e < E; ++e) {
                                out_acc[i][e] = fma(out_acc[i][e], alpha, beta * v_vec[e]);
                            }
                            m_i[i] = m_new;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (warp_active) {
        // Part B: In-flight candidate tree/chain gated by tree_mask & sliding_window
        verify_small_m_attend_tree_bf16<B_Q, E>(
            tree_k, tree_v, tree_mask, tree_positions, params,
            kv_head, d0, q_pos, q_abs_pos, q_valid, q_reg, out_acc, m_i, l_i
        );

        #pragma unroll
        for (uint i = 0u; i < B_Q; ++i) {
            if (q_valid[i]) {
                const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * D + d0;
                const float inv_l = 1.0f / max(l_i[i], 1e-12f);
                store_bf16_vec<E>(tree_out + qi_base, out_acc[i], inv_l);
            }
        }
    }
}

template <uint B_Q, uint E>
inline void verify_small_m_int8_impl(
    device const ushort*           tree_q,
    device const ushort*           tree_k,
    device const ushort*           tree_v,
    device const char*             kv_cache_k_i8,
    device const char*             kv_cache_v_i8,
    device const half*             kv_k_scales,
    device const half*             kv_v_scales,
    device const int*              page_indices,
    device const uchar*            tree_mask,
    device const uint*             tree_positions,
    device ushort*                 tree_out,
    constant TreeVerifyGqaParams&  params,
    threadgroup uint4*             s_k_u4,
    threadgroup uint4*             s_v_u4,
    threadgroup half*              s_ks,
    threadgroup half*              s_vs,
    uint                           q_base_pos,
    uint                           kv_head,
    uint                           gqa_ratio,
    uint                           simd_id,
    uint                           lane_id
) {
    const uint D = params.head_dim;
    const uint d0 = lane_id * E;
    const bool warp_active = (simd_id < gqa_ratio);
    const uint q_head = kv_head * gqa_ratio + (warp_active ? simd_id : 0u);
    const uint tid = simd_id * 32u + lane_id;
    const uint threads_in_tgp = max(gqa_ratio, 1u) * 32u;

    uint q_pos[B_Q];
    uint q_abs_pos[B_Q];
    bool q_valid[B_Q];
    uint min_abs_pos = 0xFFFFFFFFu;
    #pragma unroll
    for (uint i = 0u; i < B_Q; ++i) {
        q_pos[i] = q_base_pos + i;
        q_valid[i] = (q_pos[i] < params.num_tree_nodes);
        q_abs_pos[i] = q_valid[i] ? tree_positions[q_pos[i]] : 0u;
        if (q_valid[i]) {
            min_abs_pos = min(min_abs_pos, q_abs_pos[i]);
        }
    }
    const uint W = params.sliding_window;
    const uint min_k_pos_tile = (W > 0u && min_abs_pos >= W) ? (min_abs_pos + 1u - W) : 0u;

    float q_reg[B_Q][E];
    float out_acc[B_Q][E];
    float m_i[B_Q];
    float l_i[B_Q];

    #pragma unroll
    for (uint i = 0u; i < B_Q; ++i) {
        m_i[i] = -INFINITY;
        l_i[i] = 0.0f;
        if (warp_active && q_valid[i]) {
            const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * D + d0;
            load_bf16_vec<E>(tree_q + qi_base, q_reg[i]);
            #pragma unroll
            for (uint e = 0u; e < E; ++e) {
                q_reg[i][e] *= params.sm_scale;
                out_acc[i][e] = 0.0f;
            }
        } else {
            #pragma unroll
            for (uint e = 0u; e < E; ++e) {
                q_reg[i][e] = 0.0f;
                out_acc[i][e] = 0.0f;
            }
        }
    }

    // Part A: Cooperative shared-KV load over historical INT8 prefix pages (<= 8.1 KB SRAM)
    const uint page_tokens = max(params.block_size_tokens, 1u);
    const uint effective_prefix_tokens = (params.prefix_total_tokens > 0u)
        ? params.prefix_total_tokens
        : ((params.prefix_kv_blocks > 0u)
            ? ((params.prefix_kv_blocks - 1u) * page_tokens + params.prefix_last_len)
            : 0u);
    const uint u4_per_tok = D / 16u;
    const uint tok_slot_stride = params.num_kv_heads;

    for (uint log_blk = 0u; log_blk < params.prefix_kv_blocks; ++log_blk) {
        const uint blk_start_pos = log_blk * page_tokens;
        if (blk_start_pos >= effective_prefix_tokens) {
            break;
        }
        const uint blk_valid_tokens = min(effective_prefix_tokens - blk_start_pos, page_tokens);
        if (blk_valid_tokens == 0u || (blk_start_pos + blk_valid_tokens) <= min_k_pos_tile) {
            continue;
        }

        const uint phys_blk = uint(page_indices[log_blk]);
        const uint blk_base_slot = (phys_blk * page_tokens) * params.num_kv_heads + kv_head;

        for (uint sub_tok = 0u; sub_tok < blk_valid_tokens; sub_tok += 16u) {
            const uint tile_toks = min(blk_valid_tokens - sub_tok, 16u);
            if ((blk_start_pos + sub_tok + tile_toks) <= min_k_pos_tile) {
                continue;
            }

            const uint total_u4 = tile_toks * u4_per_tok;
            for (uint idx = tid; idx < total_u4; idx += threads_in_tgp) {
                uint tok = idx / u4_per_tok;
                uint u4_col = idx % u4_per_tok;
                uint slot_idx = blk_base_slot + (sub_tok + tok) * tok_slot_stride;
                s_k_u4[tok * u4_per_tok + u4_col] =
                    reinterpret_cast<device const uint4*>(kv_cache_k_i8 + slot_idx * D)[u4_col];
                s_v_u4[tok * u4_per_tok + u4_col] =
                    reinterpret_cast<device const uint4*>(kv_cache_v_i8 + slot_idx * D)[u4_col];
            }
            if (tid < tile_toks) {
                uint slot_idx = blk_base_slot + (sub_tok + tid) * tok_slot_stride;
                s_ks[tid] = kv_k_scales[slot_idx];
                s_vs[tid] = kv_v_scales[slot_idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (warp_active) {
                for (uint tok = 0u; tok < tile_toks; ++tok) {
                    const uint token_seq_pos = blk_start_pos + sub_tok + tok;
                    if (token_seq_pos < min_k_pos_tile) {
                        continue;
                    }
                    float k_vec[E];
                    load_i8_sram<E>(s_k_u4, tok, lane_id, k_vec);
                    float ks = float(s_ks[tok]);

                    float dot[B_Q];
                    #pragma unroll
                    for (uint i = 0u; i < B_Q; ++i) {
                        float d_acc = 0.0f;
                        if (q_valid[i] && token_seq_pos <= q_abs_pos[i] && (W == 0u || (token_seq_pos + W) > q_abs_pos[i])) {
                            #pragma unroll
                            for (uint e = 0u; e < E; ++e) {
                                d_acc = fma(q_reg[i][e], k_vec[e], d_acc);
                            }
                        }
                        dot[i] = d_acc;
                    }

                    float score[B_Q];
                    #pragma unroll
                    for (uint i = 0u; i < B_Q; ++i) {
                        score[i] = simd_sum(dot[i]) * ks;
                        if (params.logit_softcap > 0.0f) {
                            score[i] = safe_tanh(score[i] / params.logit_softcap) * params.logit_softcap;
                        }
                    }

                    float v_vec[E];
                    load_i8_sram<E>(s_v_u4, tok, lane_id, v_vec);
                    float vs = float(s_vs[tok]);

                    #pragma unroll
                    for (uint i = 0u; i < B_Q; ++i) {
                        if (q_valid[i] && token_seq_pos <= q_abs_pos[i] && (W == 0u || (token_seq_pos + W) > q_abs_pos[i])) {
                            float m_new = max(m_i[i], score[i]);
                            float alpha = (m_i[i] == -INFINITY) ? 0.0f : exp(clamp(m_i[i] - m_new, -80.0f, 0.0f));
                            float beta  = exp(clamp(score[i] - m_new, -80.0f, 0.0f));
                            float beta_v = beta * vs;
                            l_i[i] = fma(l_i[i], alpha, beta);
                            #pragma unroll
                            for (uint e = 0u; e < E; ++e) {
                                out_acc[i][e] = fma(out_acc[i][e], alpha, beta_v * v_vec[e]);
                            }
                            m_i[i] = m_new;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (warp_active) {
        // Part B: In-flight BF16 candidate tree/chain gated by tree_mask & sliding_window
        verify_small_m_attend_tree_bf16<B_Q, E>(
            tree_k, tree_v, tree_mask, tree_positions, params,
            kv_head, d0, q_pos, q_abs_pos, q_valid, q_reg, out_acc, m_i, l_i
        );

        #pragma unroll
        for (uint i = 0u; i < B_Q; ++i) {
            if (q_valid[i]) {
                const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * D + d0;
                const float inv_l = 1.0f / max(l_i[i], 1e-12f);
                store_bf16_vec<E>(tree_out + qi_base, out_acc[i], inv_l);
            }
        }
    }
}

/// Shared-KV Small-M Verification Attention (BF16 KV Cache).
/// Supports D = 64, 128 (b_q = 8) and D = 256 (b_q = 4), sliding_window, logit_softcap,
/// and M <= 16 candidate tokens with <= 16 KB threadgroup SRAM.
kernel void bsr_paged_gqa_verify_small_m(
    device const ushort*           tree_q          [[buffer(0)]], // [num_tree_nodes, num_q_heads, head_dim]
    device const ushort*           tree_k          [[buffer(1)]], // [num_tree_nodes, num_kv_heads, head_dim]
    device const ushort*           tree_v          [[buffer(2)]], // [num_tree_nodes, num_kv_heads, head_dim]
    device const ushort*           kv_cache_k      [[buffer(3)]], // [num_blocks, block_sz, num_kv_heads, head_dim]
    device const ushort*           kv_cache_v      [[buffer(4)]], // [num_blocks, block_sz, num_kv_heads, head_dim]
    device const int*              page_indices    [[buffer(5)]], // [prefix_kv_blocks]
    device const uchar*            tree_mask       [[buffer(6)]], // [num_tree_nodes * num_tree_nodes]
    device const uint*             tree_positions  [[buffer(7)]], // [num_tree_nodes]
    device ushort*                 tree_out        [[buffer(8)]], // [num_tree_nodes, num_q_heads, head_dim]
    constant TreeVerifyGqaParams&  params          [[buffer(9)]],
    uint2                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    const uint kv_head   = tgp_id.y;
    if (kv_head >= params.num_kv_heads) return;

    const uint gqa_ratio = max(params.num_q_heads / max(params.num_kv_heads, 1u), 1u);
    const uint D         = params.head_dim;
    const uint b_q       = (D == 64u || D == 128u) ? 8u : 4u;
    const uint q_base_pos = tgp_id.x * b_q;
    if (q_base_pos >= params.num_tree_nodes) return;

    threadgroup ushort s_k[16 * 256]; // 8,192 B
    threadgroup ushort s_v[16 * 256]; // 8,192 B -> 16,384 B total (<= 16 KB)

    if (D == 64u) {
        verify_small_m_bf16_impl<8u, 2u>(
            tree_q, tree_k, tree_v, kv_cache_k, kv_cache_v,
            page_indices, tree_mask, tree_positions, tree_out, params,
            s_k, s_v, q_base_pos, kv_head, gqa_ratio, simd_id, lane_id
        );
    } else if (D == 128u) {
        verify_small_m_bf16_impl<8u, 4u>(
            tree_q, tree_k, tree_v, kv_cache_k, kv_cache_v,
            page_indices, tree_mask, tree_positions, tree_out, params,
            s_k, s_v, q_base_pos, kv_head, gqa_ratio, simd_id, lane_id
        );
    } else if (D == 256u) {
        verify_small_m_bf16_impl<4u, 8u>(
            tree_q, tree_k, tree_v, kv_cache_k, kv_cache_v,
            page_indices, tree_mask, tree_positions, tree_out, params,
            s_k, s_v, q_base_pos, kv_head, gqa_ratio, simd_id, lane_id
        );
    } else {
        if (simd_id >= gqa_ratio) return;
        const uint q_head = kv_head * gqa_ratio + simd_id;
        const uint W = params.sliding_window;
        const uint page_tokens = max(params.block_size_tokens, 1u);
        const uint effective_prefix_tokens = (params.prefix_total_tokens > 0u)
            ? params.prefix_total_tokens
            : ((params.prefix_kv_blocks > 0u)
                ? ((params.prefix_kv_blocks - 1u) * page_tokens + params.prefix_last_len)
                : 0u);
        const uint elems_per_lane = min((D + 31u) / 32u, 16u);

        for (uint i = 0u; i < b_q; ++i) {
            const uint q_pos_single = q_base_pos + i;
            if (q_pos_single >= params.num_tree_nodes) break;
            const uint q_abs = tree_positions[q_pos_single];
            const uint min_k = (W > 0u && q_abs >= W) ? (q_abs + 1u - W) : 0u;
            const uint q_base = (q_pos_single * params.num_q_heads + q_head) * D;

            float q_reg[16];
            float out_acc_single[16];
            for (uint e = 0u; e < elems_per_lane; ++e) {
                uint d = lane_id + e * 32u;
                q_reg[e] = (d < D) ? (bf16_to_f32(tree_q[q_base + d]) * params.sm_scale) : 0.0f;
                out_acc_single[e] = 0.0f;
            }
            float m_i_single = -INFINITY;
            float l_i_single = 0.0f;

            for (uint log_blk = 0u; log_blk < params.prefix_kv_blocks; ++log_blk) {
                const uint blk_start = log_blk * page_tokens;
                if (blk_start >= effective_prefix_tokens) break;
                const uint valid_toks = min(effective_prefix_tokens - blk_start, page_tokens);
                if (blk_start + valid_toks <= min_k) continue;
                const uint phys_blk = uint(page_indices[log_blk]);

                for (uint tok = 0u; tok < valid_toks; ++tok) {
                    const uint token_seq_pos = blk_start + tok;
                    if (token_seq_pos < min_k || token_seq_pos > q_abs) continue;
                    const uint kv_off = ((phys_blk * page_tokens + tok) * params.num_kv_heads + kv_head) * D;
                    float dot = 0.0f;
                    for (uint e = 0u; e < elems_per_lane; ++e) {
                        uint d = lane_id + e * 32u;
                        if (d < D) dot = fma(q_reg[e], bf16_to_f32(kv_cache_k[kv_off + d]), dot);
                    }
                    float score = simd_sum(dot);
                    if (params.logit_softcap > 0.0f) {
                        score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                    }
                    float m_new = max(m_i_single, score);
                    float alpha = (m_i_single == -INFINITY) ? 0.0f : exp(clamp(m_i_single - m_new, -80.0f, 0.0f));
                    float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                    l_i_single = fma(l_i_single, alpha, beta);
                    for (uint e = 0u; e < elems_per_lane; ++e) {
                        uint d = lane_id + e * 32u;
                        if (d < D) out_acc_single[e] = fma(out_acc_single[e], alpha, beta * bf16_to_f32(kv_cache_v[kv_off + d]));
                    }
                    m_i_single = m_new;
                }
            }

            for (uint node_j = 0u; node_j < params.num_tree_nodes; ++node_j) {
                if (tree_mask[q_pos_single * params.num_tree_nodes + node_j] == 0u) continue;
                const uint k_abs = tree_positions[node_j];
                if (W > 0u && (k_abs + W) <= q_abs) continue;
                const uint tree_kv_off = (node_j * params.num_kv_heads + kv_head) * D;
                float dot = 0.0f;
                for (uint e = 0u; e < elems_per_lane; ++e) {
                    uint d = lane_id + e * 32u;
                    if (d < D) dot = fma(q_reg[e], bf16_to_f32(tree_k[tree_kv_off + d]), dot);
                }
                float score = simd_sum(dot);
                if (params.logit_softcap > 0.0f) {
                    score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                }
                float m_new = max(m_i_single, score);
                float alpha = (m_i_single == -INFINITY) ? 0.0f : exp(clamp(m_i_single - m_new, -80.0f, 0.0f));
                float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                l_i_single = fma(l_i_single, alpha, beta);
                for (uint e = 0u; e < elems_per_lane; ++e) {
                    uint d = lane_id + e * 32u;
                    if (d < D) out_acc_single[e] = fma(out_acc_single[e], alpha, beta * bf16_to_f32(tree_v[tree_kv_off + d]));
                }
                m_i_single = m_new;
            }

            const float inv_l = 1.0f / max(l_i_single, 1e-12f);
            for (uint e = 0u; e < elems_per_lane; ++e) {
                uint d = lane_id + e * 32u;
                if (d < D) tree_out[q_base + d] = f32_to_bf16(out_acc_single[e] * inv_l);
            }
        }
    }
}

/// Shared-KV Small-M Verification Attention (INT8 Historical KV + BF16 In-Flight Tree KV).
/// Uses <= 8.1 KB threadgroup SRAM (8,256 B) and supports D = 64, 128, 256, sliding_window, logit_softcap.
kernel void bsr_paged_gqa_verify_small_m_int8(
    device const ushort*           tree_q          [[buffer(0)]], // [num_tree_nodes, num_q_heads, head_dim]
    device const ushort*           tree_k          [[buffer(1)]], // [num_tree_nodes, num_kv_heads, head_dim] (BF16)
    device const ushort*           tree_v          [[buffer(2)]], // [num_tree_nodes, num_kv_heads, head_dim] (BF16)
    device const char*             kv_cache_k_i8   [[buffer(3)]], // [num_blocks, block_sz, num_kv_heads, head_dim]
    device const char*             kv_cache_v_i8   [[buffer(4)]], // [num_blocks, block_sz, num_kv_heads, head_dim]
    device const half*             kv_k_scales     [[buffer(5)]], // [num_blocks, block_sz, num_kv_heads]
    device const half*             kv_v_scales     [[buffer(6)]], // [num_blocks, block_sz, num_kv_heads]
    device const int*              page_indices    [[buffer(7)]], // [prefix_kv_blocks]
    device const uchar*            tree_mask       [[buffer(8)]], // [num_tree_nodes * num_tree_nodes]
    device const uint*             tree_positions  [[buffer(9)]], // [num_tree_nodes]
    device ushort*                 tree_out        [[buffer(10)]],// [num_tree_nodes, num_q_heads, head_dim]
    constant TreeVerifyGqaParams&  params          [[buffer(11)]],
    uint2                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    const uint kv_head   = tgp_id.y;
    if (kv_head >= params.num_kv_heads) return;

    const uint gqa_ratio = max(params.num_q_heads / max(params.num_kv_heads, 1u), 1u);
    const uint D         = params.head_dim;
    const uint b_q       = (D == 64u || D == 128u) ? 8u : 4u;
    const uint q_base_pos = tgp_id.x * b_q;
    if (q_base_pos >= params.num_tree_nodes) return;

    threadgroup uint4 s_k_u4[16 * 16]; // 4,096 B
    threadgroup uint4 s_v_u4[16 * 16]; // 4,096 B
    threadgroup half  s_ks[16];        //    32 B
    threadgroup half  s_vs[16];        //    32 B -> 8,256 B total (<= 8.1 KB)

    if (D == 64u) {
        verify_small_m_int8_impl<8u, 2u>(
            tree_q, tree_k, tree_v, kv_cache_k_i8, kv_cache_v_i8, kv_k_scales, kv_v_scales,
            page_indices, tree_mask, tree_positions, tree_out, params,
            s_k_u4, s_v_u4, s_ks, s_vs, q_base_pos, kv_head, gqa_ratio, simd_id, lane_id
        );
    } else if (D == 128u) {
        verify_small_m_int8_impl<8u, 4u>(
            tree_q, tree_k, tree_v, kv_cache_k_i8, kv_cache_v_i8, kv_k_scales, kv_v_scales,
            page_indices, tree_mask, tree_positions, tree_out, params,
            s_k_u4, s_v_u4, s_ks, s_vs, q_base_pos, kv_head, gqa_ratio, simd_id, lane_id
        );
    } else if (D == 256u) {
        verify_small_m_int8_impl<4u, 8u>(
            tree_q, tree_k, tree_v, kv_cache_k_i8, kv_cache_v_i8, kv_k_scales, kv_v_scales,
            page_indices, tree_mask, tree_positions, tree_out, params,
            s_k_u4, s_v_u4, s_ks, s_vs, q_base_pos, kv_head, gqa_ratio, simd_id, lane_id
        );
    } else {
        if (simd_id >= gqa_ratio) return;
        const uint q_head = kv_head * gqa_ratio + simd_id;
        const uint W = params.sliding_window;
        const uint page_tokens = max(params.block_size_tokens, 1u);
        const uint effective_prefix_tokens = (params.prefix_total_tokens > 0u)
            ? params.prefix_total_tokens
            : ((params.prefix_kv_blocks > 0u)
                ? ((params.prefix_kv_blocks - 1u) * page_tokens + params.prefix_last_len)
                : 0u);
        const uint elems_per_lane = min((D + 31u) / 32u, 16u);

        for (uint i = 0u; i < b_q; ++i) {
            const uint q_pos_single = q_base_pos + i;
            if (q_pos_single >= params.num_tree_nodes) break;
            const uint q_abs = tree_positions[q_pos_single];
            const uint min_k = (W > 0u && q_abs >= W) ? (q_abs + 1u - W) : 0u;
            const uint q_base = (q_pos_single * params.num_q_heads + q_head) * D;

            float q_reg[16];
            float out_acc_single[16];
            for (uint e = 0u; e < elems_per_lane; ++e) {
                uint d = lane_id + e * 32u;
                q_reg[e] = (d < D) ? (bf16_to_f32(tree_q[q_base + d]) * params.sm_scale) : 0.0f;
                out_acc_single[e] = 0.0f;
            }
            float m_i_single = -INFINITY;
            float l_i_single = 0.0f;

            for (uint log_blk = 0u; log_blk < params.prefix_kv_blocks; ++log_blk) {
                const uint blk_start = log_blk * page_tokens;
                if (blk_start >= effective_prefix_tokens) break;
                const uint valid_toks = min(effective_prefix_tokens - blk_start, page_tokens);
                if (blk_start + valid_toks <= min_k) continue;
                const uint phys_blk = uint(page_indices[log_blk]);

                for (uint tok = 0u; tok < valid_toks; ++tok) {
                    const uint token_seq_pos = blk_start + tok;
                    if (token_seq_pos < min_k || token_seq_pos > q_abs) continue;
                    const uint head_slot_idx = (phys_blk * page_tokens + tok) * params.num_kv_heads + kv_head;
                    const float ks = float(kv_k_scales[head_slot_idx]);
                    const float vs = float(kv_v_scales[head_slot_idx]);
                    const uint base = head_slot_idx * D;

                    float dot = 0.0f;
                    for (uint e = 0u; e < elems_per_lane; ++e) {
                        uint d = lane_id + e * 32u;
                        if (d < D) dot = fma(q_reg[e], float(kv_cache_k_i8[base + d]), dot);
                    }
                    float score = simd_sum(dot) * ks;
                    if (params.logit_softcap > 0.0f) {
                        score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                    }
                    float m_new = max(m_i_single, score);
                    float alpha = (m_i_single == -INFINITY) ? 0.0f : exp(clamp(m_i_single - m_new, -80.0f, 0.0f));
                    float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                    float beta_v = beta * vs;
                    l_i_single = fma(l_i_single, alpha, beta);
                    for (uint e = 0u; e < elems_per_lane; ++e) {
                        uint d = lane_id + e * 32u;
                        if (d < D) out_acc_single[e] = fma(out_acc_single[e], alpha, beta_v * float(kv_cache_v_i8[base + d]));
                    }
                    m_i_single = m_new;
                }
            }

            for (uint node_j = 0u; node_j < params.num_tree_nodes; ++node_j) {
                if (tree_mask[q_pos_single * params.num_tree_nodes + node_j] == 0u) continue;
                const uint k_abs = tree_positions[node_j];
                if (W > 0u && (k_abs + W) <= q_abs) continue;
                const uint tree_kv_off = (node_j * params.num_kv_heads + kv_head) * D;
                float dot = 0.0f;
                for (uint e = 0u; e < elems_per_lane; ++e) {
                    uint d = lane_id + e * 32u;
                    if (d < D) dot = fma(q_reg[e], bf16_to_f32(tree_k[tree_kv_off + d]), dot);
                }
                float score = simd_sum(dot);
                if (params.logit_softcap > 0.0f) {
                    score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                }
                float m_new = max(m_i_single, score);
                float alpha = (m_i_single == -INFINITY) ? 0.0f : exp(clamp(m_i_single - m_new, -80.0f, 0.0f));
                float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                l_i_single = fma(l_i_single, alpha, beta);
                for (uint e = 0u; e < elems_per_lane; ++e) {
                    uint d = lane_id + e * 32u;
                    if (d < D) out_acc_single[e] = fma(out_acc_single[e], alpha, beta * bf16_to_f32(tree_v[tree_kv_off + d]));
                }
                m_i_single = m_new;
            }

            const float inv_l = 1.0f / max(l_i_single, 1e-12f);
            for (uint e = 0u; e < elems_per_lane; ++e) {
                uint d = lane_id + e * 32u;
                if (d < D) tree_out[q_base + d] = f32_to_bf16(out_acc_single[e] * inv_l);
            }
        }
    }
}

// ============================================================================
// 6b. Low-Register Split-K Shared-KV Verification Attention (Task 0 Fix)
// ============================================================================

template <uint E>
inline void verify_small_m_part_b_and_finalize_bq2(
    device const ushort*           tree_k,
    device const ushort*           tree_v,
    device const uchar*            tree_mask,
    device const uint*             tree_positions,
    device ushort*                 tree_out,
    device float*                  partial_out,
    device float*                  partial_lse,
    constant TreeVerifyGqaParams&  params,
    uint                           num_splits,
    uint                           split_idx,
    uint                           kv_head,
    uint                           q_head,
    uint                           d0,
    uint                           lane_id,
    uint                           q_pos0,
    uint                           q_pos1,
    uint                           q_abs0,
    uint                           q_abs1,
    bool                           valid1,
    thread const float*            q0,
    thread const float*            q1,
    thread float*                  out0,
    thread float*                  out1,
    thread float&                  m0,
    thread float&                  l0,
    thread float&                  m1,
    thread float&                  l1
) {
    const uint D = params.head_dim;
    const uint W = params.sliding_window;

    if (num_splits == 1u) {
        for (uint node_j = 0u; node_j < params.num_tree_nodes; ++node_j) {
            const uint k_abs = tree_positions[node_j];
            const bool vis0 = (tree_mask[q_pos0 * params.num_tree_nodes + node_j] != 0u) && (W == 0u || (k_abs + W) > q_abs0);
            const bool vis1 = valid1 && (tree_mask[q_pos1 * params.num_tree_nodes + node_j] != 0u) && (W == 0u || (k_abs + W) > q_abs1);
            if (!vis0 && !vis1) continue;

            const uint tree_kv_off = (node_j * params.num_kv_heads + kv_head) * D + d0;
            float k_vec[E];
            load_bf16_vec<E>(tree_k + tree_kv_off, k_vec);
            float dot0 = 0.0f, dot1 = 0.0f;
            #pragma unroll
            for (uint e = 0u; e < E; ++e) {
                dot0 = fma(q0[e], k_vec[e], dot0);
                dot1 = fma(q1[e], k_vec[e], dot1);
            }
            float s0 = simd_sum(dot0);
            float s1 = simd_sum(dot1);
            if (params.logit_softcap > 0.0f) {
                s0 = safe_tanh(s0 / params.logit_softcap) * params.logit_softcap;
                s1 = safe_tanh(s1 / params.logit_softcap) * params.logit_softcap;
            }
            float v_vec[E];
            load_bf16_vec<E>(tree_v + tree_kv_off, v_vec);
            if (vis0) {
                float mn = max(m0, s0);
                float al = (m0 == -INFINITY) ? 0.0f : exp(clamp(m0 - mn, -80.0f, 0.0f));
                float bt = exp(clamp(s0 - mn, -80.0f, 0.0f));
                l0 = fma(l0, al, bt);
                #pragma unroll
                for (uint e = 0u; e < E; ++e) out0[e] = fma(out0[e], al, bt * v_vec[e]);
                m0 = mn;
            }
            if (vis1) {
                float mn = max(m1, s1);
                float al = (m1 == -INFINITY) ? 0.0f : exp(clamp(m1 - mn, -80.0f, 0.0f));
                float bt = exp(clamp(s1 - mn, -80.0f, 0.0f));
                l1 = fma(l1, al, bt);
                #pragma unroll
                for (uint e = 0u; e < E; ++e) out1[e] = fma(out1[e], al, bt * v_vec[e]);
                m1 = mn;
            }
        }
        store_bf16_vec<E>(tree_out + (q_pos0 * params.num_q_heads + q_head) * D + d0, out0, 1.0f / max(l0, 1e-12f));
        if (valid1) {
            store_bf16_vec<E>(tree_out + (q_pos1 * params.num_q_heads + q_head) * D + d0, out1, 1.0f / max(l1, 1e-12f));
        }
    } else {
        const uint lse_idx0 = ((q_pos0 * params.num_q_heads + q_head) * 16u) + split_idx;
        const uint pout_base0 = lse_idx0 * D + d0;
        const bool has0 = (m0 != -INFINITY && l0 > 0.0f);
        const float inv0 = has0 ? (1.0f / l0) : 0.0f;
        #pragma unroll
        for (uint e = 0u; e < E; ++e) {
            partial_out[pout_base0 + e] = has0 ? (out0[e] * inv0) : 0.0f;
        }
        if (lane_id == 0u) {
            partial_lse[lse_idx0] = has0 ? (m0 + log(l0)) : -INFINITY;
        }
        if (valid1) {
            const uint lse_idx1 = ((q_pos1 * params.num_q_heads + q_head) * 16u) + split_idx;
            const uint pout_base1 = lse_idx1 * D + d0;
            const bool has1 = (m1 != -INFINITY && l1 > 0.0f);
            const float inv1 = has1 ? (1.0f / l1) : 0.0f;
            #pragma unroll
            for (uint e = 0u; e < E; ++e) {
                partial_out[pout_base1 + e] = has1 ? (out1[e] * inv1) : 0.0f;
            }
            if (lane_id == 0u) {
                partial_lse[lse_idx1] = has1 ? (m1 + log(l1)) : -INFINITY;
            }
        }
    }
}

template <uint E, uint SUB_TOKS>
inline void verify_small_m_stage1_bf16_bq2_impl(
    device const ushort*           tree_q,
    device const ushort*           tree_k,
    device const ushort*           tree_v,
    device const ushort*           kv_cache_k,
    device const ushort*           kv_cache_v,
    device const int*              page_indices,
    device const uchar*            tree_mask,
    device const uint*             tree_positions,
    device ushort*                 tree_out,
    device float*                  partial_out,
    device float*                  partial_lse,
    constant TreeVerifyGqaParams&  params,
    threadgroup ushort*            s_k,
    threadgroup ushort*            s_v,
    uint3                          tgp_id,
    uint                           simd_id,
    uint                           lane_id
) {
    const uint kv_head = tgp_id.y;
    if (kv_head >= params.num_kv_heads) return;

    const uint gqa_ratio = max(params.num_q_heads / max(params.num_kv_heads, 1u), 1u);
    const uint D = params.head_dim;
    const uint q_pos0 = tgp_id.x * 2u;
    if (q_pos0 >= params.num_tree_nodes) return;
    const uint q_pos1 = q_pos0 + 1u;
    const bool valid1 = (q_pos1 < params.num_tree_nodes);

    const uint q_abs0 = tree_positions[q_pos0];
    const uint q_abs1 = valid1 ? tree_positions[q_pos1] : 0u;
    const uint min_abs_pos = valid1 ? min(q_abs0, q_abs1) : q_abs0;
    const uint W = params.sliding_window;
    const uint min_k_pos_tile = (W > 0u && min_abs_pos >= W) ? (min_abs_pos + 1u - W) : 0u;

    const uint d0 = lane_id * E;
    const bool warp_active = (simd_id < gqa_ratio);
    const uint q_head = kv_head * gqa_ratio + (warp_active ? simd_id : 0u);
    const uint tid = simd_id * 32u + lane_id;
    const uint threads_in_tgp = max(gqa_ratio, 1u) * 32u;

    float q0[E], q1[E], out0[E], out1[E];
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    if (warp_active) {
        load_bf16_vec<E>(tree_q + (q_pos0 * params.num_q_heads + q_head) * D + d0, q0);
        if (valid1) {
            load_bf16_vec<E>(tree_q + (q_pos1 * params.num_q_heads + q_head) * D + d0, q1);
        } else {
            #pragma unroll
            for (uint e = 0u; e < E; ++e) q1[e] = 0.0f;
        }
        #pragma unroll
        for (uint e = 0u; e < E; ++e) {
            q0[e] *= params.sm_scale;
            q1[e] *= params.sm_scale;
            out0[e] = 0.0f;
            out1[e] = 0.0f;
        }
    } else {
        #pragma unroll
        for (uint e = 0u; e < E; ++e) {
            q0[e] = 0.0f;
            q1[e] = 0.0f;
            out0[e] = 0.0f;
            out1[e] = 0.0f;
        }
    }

    const uint page_tokens = max(params.block_size_tokens, 1u);
    const uint effective_prefix_tokens = (params.prefix_total_tokens > 0u)
        ? params.prefix_total_tokens
        : ((params.prefix_kv_blocks > 0u)
            ? ((params.prefix_kv_blocks - 1u) * page_tokens + params.prefix_last_len)
            : 0u);
    const uint num_splits = clamp(params.num_splits, 1u, 16u);
    const uint split_idx = tgp_id.z;
    const uint blks_per_split = (params.prefix_kv_blocks + num_splits - 1u) / num_splits;
    const uint blk_start = min(split_idx * blks_per_split, params.prefix_kv_blocks);
    const uint blk_end   = min(blk_start + blks_per_split, params.prefix_kv_blocks);

    const uint quads_per_tok = D / 4u;
    const uint tok_stride = params.num_kv_heads * D;

    for (uint log_blk = blk_start; log_blk < blk_end; ++log_blk) {
        const uint blk_start_pos = log_blk * page_tokens;
        if (blk_start_pos >= effective_prefix_tokens) break;
        const uint blk_valid_tokens = min(effective_prefix_tokens - blk_start_pos, page_tokens);
        if (blk_valid_tokens == 0u || (blk_start_pos + blk_valid_tokens) <= min_k_pos_tile) continue;

        const uint phys_blk = uint(page_indices[log_blk]);
        const uint blk_base = ((phys_blk * page_tokens) * params.num_kv_heads + kv_head) * D;

        for (uint sub_tok = 0u; sub_tok < blk_valid_tokens; sub_tok += SUB_TOKS) {
            const uint tile_toks = min(blk_valid_tokens - sub_tok, SUB_TOKS);
            if ((blk_start_pos + sub_tok + tile_toks) <= min_k_pos_tile) continue;

            const uint total_quads = tile_toks * quads_per_tok;
            for (uint quad_idx = tid; quad_idx < total_quads; quad_idx += threads_in_tgp) {
                uint tok = quad_idx / quads_per_tok;
                uint d = (quad_idx % quads_per_tok) * 4u;
                uint dram_offset = blk_base + (sub_tok + tok) * tok_stride + d;
                uint sram_offset = tok * D + d;
                *reinterpret_cast<threadgroup uint2*>(s_k + sram_offset) =
                    *reinterpret_cast<device const uint2*>(kv_cache_k + dram_offset);
                *reinterpret_cast<threadgroup uint2*>(s_v + sram_offset) =
                    *reinterpret_cast<device const uint2*>(kv_cache_v + dram_offset);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (warp_active) {
                for (uint tok = 0u; tok < tile_toks; ++tok) {
                    const uint token_seq_pos = blk_start_pos + sub_tok + tok;
                    if (token_seq_pos < min_k_pos_tile) continue;
                    const uint sram_offset = tok * D + d0;

                    float k_vec[E];
                    load_bf16_sram<E>(s_k + sram_offset, k_vec);

                    const bool vis0 = token_seq_pos <= q_abs0 && (W == 0u || (token_seq_pos + W) > q_abs0);
                    const bool vis1 = valid1 && token_seq_pos <= q_abs1 && (W == 0u || (token_seq_pos + W) > q_abs1);

                    float dot0 = 0.0f, dot1 = 0.0f;
                    #pragma unroll
                    for (uint e = 0u; e < E; ++e) {
                        dot0 = fma(q0[e], k_vec[e], dot0);
                        dot1 = fma(q1[e], k_vec[e], dot1);
                    }
                    float s0 = simd_sum(dot0);
                    float s1 = simd_sum(dot1);
                    if (params.logit_softcap > 0.0f) {
                        s0 = safe_tanh(s0 / params.logit_softcap) * params.logit_softcap;
                        s1 = safe_tanh(s1 / params.logit_softcap) * params.logit_softcap;
                    }

                    float v_vec[E];
                    load_bf16_sram<E>(s_v + sram_offset, v_vec);

                    if (vis0) {
                        float mn = max(m0, s0);
                        float al = (m0 == -INFINITY) ? 0.0f : exp(clamp(m0 - mn, -80.0f, 0.0f));
                        float bt = exp(clamp(s0 - mn, -80.0f, 0.0f));
                        l0 = fma(l0, al, bt);
                        #pragma unroll
                        for (uint e = 0u; e < E; ++e) out0[e] = fma(out0[e], al, bt * v_vec[e]);
                        m0 = mn;
                    }
                    if (vis1) {
                        float mn = max(m1, s1);
                        float al = (m1 == -INFINITY) ? 0.0f : exp(clamp(m1 - mn, -80.0f, 0.0f));
                        float bt = exp(clamp(s1 - mn, -80.0f, 0.0f));
                        l1 = fma(l1, al, bt);
                        #pragma unroll
                        for (uint e = 0u; e < E; ++e) out1[e] = fma(out1[e], al, bt * v_vec[e]);
                        m1 = mn;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!warp_active) return;

    verify_small_m_part_b_and_finalize_bq2<E>(
        tree_k, tree_v, tree_mask, tree_positions, tree_out, partial_out, partial_lse, params,
        num_splits, split_idx, kv_head, q_head, d0, lane_id, q_pos0, q_pos1, q_abs0, q_abs1, valid1,
        q0, q1, out0, out1, m0, l0, m1, l1
    );
}

template <uint E>
inline void verify_small_m_stage1_int8_bq2_impl(
    device const ushort*           tree_q,
    device const ushort*           tree_k,
    device const ushort*           tree_v,
    device const char*             kv_cache_k_i8,
    device const char*             kv_cache_v_i8,
    device const half*             kv_k_scales,
    device const half*             kv_v_scales,
    device const int*              page_indices,
    device const uchar*            tree_mask,
    device const uint*             tree_positions,
    device ushort*                 tree_out,
    device float*                  partial_out,
    device float*                  partial_lse,
    constant TreeVerifyGqaParams&  params,
    threadgroup uint4*             s_k_u4,
    threadgroup uint4*             s_v_u4,
    threadgroup half*              s_ks,
    threadgroup half*              s_vs,
    uint3                          tgp_id,
    uint                           simd_id,
    uint                           lane_id
) {
    const uint kv_head = tgp_id.y;
    if (kv_head >= params.num_kv_heads) return;

    const uint gqa_ratio = max(params.num_q_heads / max(params.num_kv_heads, 1u), 1u);
    const uint D = params.head_dim;
    const uint q_pos0 = tgp_id.x * 2u;
    if (q_pos0 >= params.num_tree_nodes) return;
    const uint q_pos1 = q_pos0 + 1u;
    const bool valid1 = (q_pos1 < params.num_tree_nodes);

    const uint q_abs0 = tree_positions[q_pos0];
    const uint q_abs1 = valid1 ? tree_positions[q_pos1] : 0u;
    const uint min_abs_pos = valid1 ? min(q_abs0, q_abs1) : q_abs0;
    const uint W = params.sliding_window;
    const uint min_k_pos_tile = (W > 0u && min_abs_pos >= W) ? (min_abs_pos + 1u - W) : 0u;

    const uint d0 = lane_id * E;
    const bool warp_active = (simd_id < gqa_ratio);
    const uint q_head = kv_head * gqa_ratio + (warp_active ? simd_id : 0u);
    const uint tid = simd_id * 32u + lane_id;
    const uint threads_in_tgp = max(gqa_ratio, 1u) * 32u;

    float q0[E], q1[E], out0[E], out1[E];
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    if (warp_active) {
        load_bf16_vec<E>(tree_q + (q_pos0 * params.num_q_heads + q_head) * D + d0, q0);
        if (valid1) {
            load_bf16_vec<E>(tree_q + (q_pos1 * params.num_q_heads + q_head) * D + d0, q1);
        } else {
            #pragma unroll
            for (uint e = 0u; e < E; ++e) q1[e] = 0.0f;
        }
        #pragma unroll
        for (uint e = 0u; e < E; ++e) {
            q0[e] *= params.sm_scale;
            q1[e] *= params.sm_scale;
            out0[e] = 0.0f;
            out1[e] = 0.0f;
        }
    } else {
        #pragma unroll
        for (uint e = 0u; e < E; ++e) {
            q0[e] = 0.0f;
            q1[e] = 0.0f;
            out0[e] = 0.0f;
            out1[e] = 0.0f;
        }
    }

    const uint page_tokens = max(params.block_size_tokens, 1u);
    const uint effective_prefix_tokens = (params.prefix_total_tokens > 0u)
        ? params.prefix_total_tokens
        : ((params.prefix_kv_blocks > 0u)
            ? ((params.prefix_kv_blocks - 1u) * page_tokens + params.prefix_last_len)
            : 0u);
    const uint num_splits = clamp(params.num_splits, 1u, 16u);
    const uint split_idx = tgp_id.z;
    const uint blks_per_split = (params.prefix_kv_blocks + num_splits - 1u) / num_splits;
    const uint blk_start = min(split_idx * blks_per_split, params.prefix_kv_blocks);
    const uint blk_end   = min(blk_start + blks_per_split, params.prefix_kv_blocks);

    const uint u4_per_tok = D / 16u;
    const uint tok_slot_stride = params.num_kv_heads;

    for (uint log_blk = blk_start; log_blk < blk_end; ++log_blk) {
        const uint blk_start_pos = log_blk * page_tokens;
        if (blk_start_pos >= effective_prefix_tokens) break;
        const uint blk_valid_tokens = min(effective_prefix_tokens - blk_start_pos, page_tokens);
        if (blk_valid_tokens == 0u || (blk_start_pos + blk_valid_tokens) <= min_k_pos_tile) continue;

        const uint phys_blk = uint(page_indices[log_blk]);
        const uint blk_base_slot = (phys_blk * page_tokens) * params.num_kv_heads + kv_head;

        for (uint sub_tok = 0u; sub_tok < blk_valid_tokens; sub_tok += 16u) {
            const uint tile_toks = min(blk_valid_tokens - sub_tok, 16u);
            if ((blk_start_pos + sub_tok + tile_toks) <= min_k_pos_tile) continue;

            const uint total_u4 = tile_toks * u4_per_tok;
            for (uint idx = tid; idx < total_u4; idx += threads_in_tgp) {
                uint tok = idx / u4_per_tok;
                uint u4_col = idx % u4_per_tok;
                uint slot_idx = blk_base_slot + (sub_tok + tok) * tok_slot_stride;
                s_k_u4[tok * u4_per_tok + u4_col] =
                    reinterpret_cast<device const uint4*>(kv_cache_k_i8 + slot_idx * D)[u4_col];
                s_v_u4[tok * u4_per_tok + u4_col] =
                    reinterpret_cast<device const uint4*>(kv_cache_v_i8 + slot_idx * D)[u4_col];
            }
            if (tid < tile_toks) {
                uint slot_idx = blk_base_slot + (sub_tok + tid) * tok_slot_stride;
                s_ks[tid] = kv_k_scales[slot_idx];
                s_vs[tid] = kv_v_scales[slot_idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (warp_active) {
                for (uint tok = 0u; tok < tile_toks; ++tok) {
                    const uint token_seq_pos = blk_start_pos + sub_tok + tok;
                    if (token_seq_pos < min_k_pos_tile) continue;

                    float k_vec[E];
                    load_i8_sram<E>(s_k_u4, tok, lane_id, k_vec);
                    float ks = float(s_ks[tok]);

                    const bool vis0 = token_seq_pos <= q_abs0 && (W == 0u || (token_seq_pos + W) > q_abs0);
                    const bool vis1 = valid1 && token_seq_pos <= q_abs1 && (W == 0u || (token_seq_pos + W) > q_abs1);

                    float dot0 = 0.0f, dot1 = 0.0f;
                    #pragma unroll
                    for (uint e = 0u; e < E; ++e) {
                        dot0 = fma(q0[e], k_vec[e], dot0);
                        dot1 = fma(q1[e], k_vec[e], dot1);
                    }
                    float s0 = simd_sum(dot0) * ks;
                    float s1 = simd_sum(dot1) * ks;
                    if (params.logit_softcap > 0.0f) {
                        s0 = safe_tanh(s0 / params.logit_softcap) * params.logit_softcap;
                        s1 = safe_tanh(s1 / params.logit_softcap) * params.logit_softcap;
                    }

                    float v_vec[E];
                    load_i8_sram<E>(s_v_u4, tok, lane_id, v_vec);
                    float vs = float(s_vs[tok]);

                    if (vis0) {
                        float mn = max(m0, s0);
                        float al = (m0 == -INFINITY) ? 0.0f : exp(clamp(m0 - mn, -80.0f, 0.0f));
                        float bt = exp(clamp(s0 - mn, -80.0f, 0.0f));
                        l0 = fma(l0, al, bt);
                        float bv = bt * vs;
                        #pragma unroll
                        for (uint e = 0u; e < E; ++e) out0[e] = fma(out0[e], al, bv * v_vec[e]);
                        m0 = mn;
                    }
                    if (vis1) {
                        float mn = max(m1, s1);
                        float al = (m1 == -INFINITY) ? 0.0f : exp(clamp(m1 - mn, -80.0f, 0.0f));
                        float bt = exp(clamp(s1 - mn, -80.0f, 0.0f));
                        l1 = fma(l1, al, bt);
                        float bv = bt * vs;
                        #pragma unroll
                        for (uint e = 0u; e < E; ++e) out1[e] = fma(out1[e], al, bv * v_vec[e]);
                        m1 = mn;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!warp_active) return;

    verify_small_m_part_b_and_finalize_bq2<E>(
        tree_k, tree_v, tree_mask, tree_positions, tree_out, partial_out, partial_lse, params,
        num_splits, split_idx, kv_head, q_head, d0, lane_id, q_pos0, q_pos1, q_abs0, q_abs1, valid1,
        q0, q1, out0, out1, m0, l0, m1, l1
    );
}

kernel void bsr_paged_gqa_verify_small_m_stage1_d64(
    device const ushort*           tree_q          [[buffer(0)]],
    device const ushort*           tree_k          [[buffer(1)]],
    device const ushort*           tree_v          [[buffer(2)]],
    device const ushort*           kv_cache_k      [[buffer(3)]],
    device const ushort*           kv_cache_v      [[buffer(4)]],
    device const int*              page_indices    [[buffer(5)]],
    device const uchar*            tree_mask       [[buffer(6)]],
    device const uint*             tree_positions  [[buffer(7)]],
    device ushort*                 tree_out        [[buffer(8)]],
    device float*                  partial_out     [[buffer(9)]],
    device float*                  partial_lse     [[buffer(10)]],
    constant TreeVerifyGqaParams&  params          [[buffer(11)]],
    uint3                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    threadgroup ushort s_k[16 * 64]; // 2,048 B
    threadgroup ushort s_v[16 * 64]; // 2,048 B -> 4 KB SRAM
    verify_small_m_stage1_bf16_bq2_impl<2u, 16u>(
        tree_q, tree_k, tree_v, kv_cache_k, kv_cache_v,
        page_indices, tree_mask, tree_positions, tree_out, partial_out, partial_lse, params,
        s_k, s_v, tgp_id, simd_id, lane_id
    );
}

kernel void bsr_paged_gqa_verify_small_m_stage1_d128(
    device const ushort*           tree_q          [[buffer(0)]],
    device const ushort*           tree_k          [[buffer(1)]],
    device const ushort*           tree_v          [[buffer(2)]],
    device const ushort*           kv_cache_k      [[buffer(3)]],
    device const ushort*           kv_cache_v      [[buffer(4)]],
    device const int*              page_indices    [[buffer(5)]],
    device const uchar*            tree_mask       [[buffer(6)]],
    device const uint*             tree_positions  [[buffer(7)]],
    device ushort*                 tree_out        [[buffer(8)]],
    device float*                  partial_out     [[buffer(9)]],
    device float*                  partial_lse     [[buffer(10)]],
    constant TreeVerifyGqaParams&  params          [[buffer(11)]],
    uint3                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    threadgroup ushort s_k[16 * 128]; // 4,096 B
    threadgroup ushort s_v[16 * 128]; // 4,096 B -> 8 KB SRAM
    verify_small_m_stage1_bf16_bq2_impl<4u, 16u>(
        tree_q, tree_k, tree_v, kv_cache_k, kv_cache_v,
        page_indices, tree_mask, tree_positions, tree_out, partial_out, partial_lse, params,
        s_k, s_v, tgp_id, simd_id, lane_id
    );
}

kernel void bsr_paged_gqa_verify_small_m_stage1_d256(
    device const ushort*           tree_q          [[buffer(0)]],
    device const ushort*           tree_k          [[buffer(1)]],
    device const ushort*           tree_v          [[buffer(2)]],
    device const ushort*           kv_cache_k      [[buffer(3)]],
    device const ushort*           kv_cache_v      [[buffer(4)]],
    device const int*              page_indices    [[buffer(5)]],
    device const uchar*            tree_mask       [[buffer(6)]],
    device const uint*             tree_positions  [[buffer(7)]],
    device ushort*                 tree_out        [[buffer(8)]],
    device float*                  partial_out     [[buffer(9)]],
    device float*                  partial_lse     [[buffer(10)]],
    constant TreeVerifyGqaParams&  params          [[buffer(11)]],
    uint3                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    threadgroup ushort s_k[8 * 256]; // 4,096 B
    threadgroup ushort s_v[8 * 256]; // 4,096 B -> 8 KB SRAM
    verify_small_m_stage1_bf16_bq2_impl<8u, 8u>(
        tree_q, tree_k, tree_v, kv_cache_k, kv_cache_v,
        page_indices, tree_mask, tree_positions, tree_out, partial_out, partial_lse, params,
        s_k, s_v, tgp_id, simd_id, lane_id
    );
}

kernel void bsr_paged_gqa_verify_small_m_stage1_int8_d64(
    device const ushort*           tree_q          [[buffer(0)]],
    device const ushort*           tree_k          [[buffer(1)]],
    device const ushort*           tree_v          [[buffer(2)]],
    device const char*             kv_cache_k_i8   [[buffer(3)]],
    device const char*             kv_cache_v_i8   [[buffer(4)]],
    device const half*             kv_k_scales     [[buffer(5)]],
    device const half*             kv_v_scales     [[buffer(6)]],
    device const int*              page_indices    [[buffer(7)]],
    device const uchar*            tree_mask       [[buffer(8)]],
    device const uint*             tree_positions  [[buffer(9)]],
    device ushort*                 tree_out        [[buffer(10)]],
    device float*                  partial_out     [[buffer(11)]],
    device float*                  partial_lse     [[buffer(12)]],
    constant TreeVerifyGqaParams&  params          [[buffer(13)]],
    uint3                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    threadgroup uint4 s_k_u4[16 * 4]; // 1,024 B
    threadgroup uint4 s_v_u4[16 * 4]; // 1,024 B
    threadgroup half  s_ks[16];
    threadgroup half  s_vs[16];
    verify_small_m_stage1_int8_bq2_impl<2u>(
        tree_q, tree_k, tree_v, kv_cache_k_i8, kv_cache_v_i8, kv_k_scales, kv_v_scales,
        page_indices, tree_mask, tree_positions, tree_out, partial_out, partial_lse, params,
        s_k_u4, s_v_u4, s_ks, s_vs, tgp_id, simd_id, lane_id
    );
}

kernel void bsr_paged_gqa_verify_small_m_stage1_int8_d128(
    device const ushort*           tree_q          [[buffer(0)]],
    device const ushort*           tree_k          [[buffer(1)]],
    device const ushort*           tree_v          [[buffer(2)]],
    device const char*             kv_cache_k_i8   [[buffer(3)]],
    device const char*             kv_cache_v_i8   [[buffer(4)]],
    device const half*             kv_k_scales     [[buffer(5)]],
    device const half*             kv_v_scales     [[buffer(6)]],
    device const int*              page_indices    [[buffer(7)]],
    device const uchar*            tree_mask       [[buffer(8)]],
    device const uint*             tree_positions  [[buffer(9)]],
    device ushort*                 tree_out        [[buffer(10)]],
    device float*                  partial_out     [[buffer(11)]],
    device float*                  partial_lse     [[buffer(12)]],
    constant TreeVerifyGqaParams&  params          [[buffer(13)]],
    uint3                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    threadgroup uint4 s_k_u4[16 * 8]; // 2,048 B
    threadgroup uint4 s_v_u4[16 * 8]; // 2,048 B
    threadgroup half  s_ks[16];
    threadgroup half  s_vs[16];
    verify_small_m_stage1_int8_bq2_impl<4u>(
        tree_q, tree_k, tree_v, kv_cache_k_i8, kv_cache_v_i8, kv_k_scales, kv_v_scales,
        page_indices, tree_mask, tree_positions, tree_out, partial_out, partial_lse, params,
        s_k_u4, s_v_u4, s_ks, s_vs, tgp_id, simd_id, lane_id
    );
}

kernel void bsr_paged_gqa_verify_small_m_stage1_int8_d256(
    device const ushort*           tree_q          [[buffer(0)]],
    device const ushort*           tree_k          [[buffer(1)]],
    device const ushort*           tree_v          [[buffer(2)]],
    device const char*             kv_cache_k_i8   [[buffer(3)]],
    device const char*             kv_cache_v_i8   [[buffer(4)]],
    device const half*             kv_k_scales     [[buffer(5)]],
    device const half*             kv_v_scales     [[buffer(6)]],
    device const int*              page_indices    [[buffer(7)]],
    device const uchar*            tree_mask       [[buffer(8)]],
    device const uint*             tree_positions  [[buffer(9)]],
    device ushort*                 tree_out        [[buffer(10)]],
    device float*                  partial_out     [[buffer(11)]],
    device float*                  partial_lse     [[buffer(12)]],
    constant TreeVerifyGqaParams&  params          [[buffer(13)]],
    uint3                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           simd_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    threadgroup uint4 s_k_u4[16 * 16]; // 4,096 B
    threadgroup uint4 s_v_u4[16 * 16]; // 4,096 B
    threadgroup half  s_ks[16];
    threadgroup half  s_vs[16];
    verify_small_m_stage1_int8_bq2_impl<8u>(
        tree_q, tree_k, tree_v, kv_cache_k_i8, kv_cache_v_i8, kv_k_scales, kv_v_scales,
        page_indices, tree_mask, tree_positions, tree_out, partial_out, partial_lse, params,
        s_k_u4, s_v_u4, s_ks, s_vs, tgp_id, simd_id, lane_id
    );
}

template <uint E>
inline void verify_small_m_reduce_impl(
    device const ushort*           tree_q,
    device const ushort*           tree_k,
    device const ushort*           tree_v,
    device const uchar*            tree_mask,
    device const uint*             tree_positions,
    device const float*            partial_out,
    device const float*            partial_lse,
    device ushort*                 tree_out,
    constant TreeVerifyGqaParams&  params,
    uint                           q_head,
    uint                           q_node,
    uint                           kv_head,
    uint                           lane_id
) {
    const uint D = params.head_dim;
    const uint d0 = lane_id * E;
    const uint q_abs = tree_positions[q_node];
    const uint W = params.sliding_window;
    const uint num_splits = clamp(params.num_splits, 1u, 16u);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float out_acc[E];
    #pragma unroll
    for (uint e = 0u; e < E; ++e) out_acc[e] = 0.0f;

    // Guarded zero-NaN online-softmax reduction over Split-K prefix partitions.
    for (uint s = 0u; s < num_splits; ++s) {
        const uint lse_idx = ((q_node * params.num_q_heads + q_head) * 16u) + s;
        const float split_lse = partial_lse[lse_idx];
        if (!isfinite(split_lse)) {
            continue;
        }
        const float m_new = max(m_i, split_lse);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp(clamp(m_i - m_new, -80.0f, 0.0f));
        const float beta  = exp(clamp(split_lse - m_new, -80.0f, 0.0f));
        l_i = fma(l_i, alpha, beta);
        const uint pout_base = lse_idx * D + d0;
        #pragma unroll
        for (uint e = 0u; e < E; ++e) {
            out_acc[e] = fma(out_acc[e], alpha, beta * partial_out[pout_base + e]);
        }
        m_i = m_new;
    }

    float q_reg[E];
    const uint q_base = (q_node * params.num_q_heads + q_head) * D + d0;
    load_bf16_vec<E>(tree_q + q_base, q_reg);
    #pragma unroll
    for (uint e = 0u; e < E; ++e) q_reg[e] *= params.sm_scale;

    // Part B: Continue with in-flight candidate tree/chain attention into the same accumulators.
    for (uint node_j = 0u; node_j < params.num_tree_nodes; ++node_j) {
        if (tree_mask[q_node * params.num_tree_nodes + node_j] == 0u) continue;
        const uint k_abs = tree_positions[node_j];
        if (W > 0u && (k_abs + W) <= q_abs) continue;

        const uint tree_kv_off = (node_j * params.num_kv_heads + kv_head) * D + d0;
        float k_vec[E];
        load_bf16_vec<E>(tree_k + tree_kv_off, k_vec);
        float dot = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < E; ++e) dot = fma(q_reg[e], k_vec[e], dot);
        float score = simd_sum(dot);
        if (params.logit_softcap > 0.0f) {
            score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
        }
        float v_vec[E];
        load_bf16_vec<E>(tree_v + tree_kv_off, v_vec);

        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(clamp(m_i - m_new, -80.0f, 0.0f));
        float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
        l_i = fma(l_i, alpha, beta);
        #pragma unroll
        for (uint e = 0u; e < E; ++e) out_acc[e] = fma(out_acc[e], alpha, beta * v_vec[e]);
        m_i = m_new;
    }

    store_bf16_vec<E>(tree_out + q_base, out_acc, 1.0f / max(l_i, 1e-12f));
}

/// Stage-2 reduction + candidate tree attention for Split-K verification attention.
/// Grid: (num_q_heads, num_tree_nodes, 1), Threads: (32, 1, 1).
kernel void bsr_paged_gqa_verify_small_m_reduce(
    device const ushort*           tree_q          [[buffer(0)]],
    device const ushort*           tree_k          [[buffer(1)]],
    device const ushort*           tree_v          [[buffer(2)]],
    device const uchar*            tree_mask       [[buffer(3)]],
    device const uint*             tree_positions  [[buffer(4)]],
    device const float*            partial_out     [[buffer(5)]],
    device const float*            partial_lse     [[buffer(6)]],
    device ushort*                 tree_out        [[buffer(7)]],
    constant TreeVerifyGqaParams&  params          [[buffer(8)]],
    uint2                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    const uint q_head = tgp_id.x;
    const uint q_node = tgp_id.y;
    if (q_head >= params.num_q_heads || q_node >= params.num_tree_nodes) return;

    const uint gqa_ratio = max(params.num_q_heads / max(params.num_kv_heads, 1u), 1u);
    const uint kv_head = q_head / gqa_ratio;
    const uint D = params.head_dim;

    if (D == 64u) {
        verify_small_m_reduce_impl<2u>(
            tree_q, tree_k, tree_v, tree_mask, tree_positions,
            partial_out, partial_lse, tree_out, params, q_head, q_node, kv_head, lane_id
        );
    } else if (D == 128u) {
        verify_small_m_reduce_impl<4u>(
            tree_q, tree_k, tree_v, tree_mask, tree_positions,
            partial_out, partial_lse, tree_out, params, q_head, q_node, kv_head, lane_id
        );
    } else if (D == 256u) {
        verify_small_m_reduce_impl<8u>(
            tree_q, tree_k, tree_v, tree_mask, tree_positions,
            partial_out, partial_lse, tree_out, params, q_head, q_node, kv_head, lane_id
        );
    }
}

/// GPU-native scatter of accepted speculative K/V vectors into BF16 paged KV cache.
/// Grid: (num_kv_heads, num_accepted, 1), Threads: (32, 1, 1).
kernel void scatter_accepted_kv_bf16(
    device const ushort*                  tree_k      [[buffer(0)]],
    device const ushort*                  tree_v      [[buffer(1)]],
    device ushort*                        kv_cache_k  [[buffer(2)]],
    device ushort*                        kv_cache_v  [[buffer(3)]],
    device const ScatterAcceptedKvEntry*  entries     [[buffer(4)]],
    constant ScatterAcceptedKvParams&     params      [[buffer(5)]],
    uint2                                 tgp_id      [[threadgroup_position_in_grid]],
    uint                                  lane_id     [[thread_index_in_simdgroup]]
) {
    const uint kv_head = tgp_id.x;
    const uint acc_idx = tgp_id.y;
    if (kv_head >= params.num_kv_heads || acc_idx >= params.num_accepted) return;

    const ScatterAcceptedKvEntry entry = entries[acc_idx];
    const uint D = params.head_dim;
    const uint src_off = entry.tree_node_idx * params.src_node_stride + kv_head * D;
    const uint head_slot_idx = (entry.phys_blk_id * params.block_size_tokens + entry.slot_in_blk)
        * params.num_kv_heads + kv_head;
    const uint dst_off = head_slot_idx * D;

    for (uint d = lane_id; d < D; d += 32u) {
        kv_cache_k[dst_off + d] = tree_k[src_off + d];
        kv_cache_v[dst_off + d] = tree_v[src_off + d];
    }
}

/// GPU-native scatter + per-head symmetric INT8 quantization of accepted speculative K/V vectors.
/// Grid: (num_kv_heads, num_accepted, 1), Threads: (32, 1, 1).
kernel void scatter_accepted_kv_int8(
    device const ushort*                  tree_k        [[buffer(0)]],
    device const ushort*                  tree_v        [[buffer(1)]],
    device char*                          kv_cache_k_i8 [[buffer(2)]],
    device char*                          kv_cache_v_i8 [[buffer(3)]],
    device half*                          kv_k_scales   [[buffer(4)]],
    device half*                          kv_v_scales   [[buffer(5)]],
    device const ScatterAcceptedKvEntry*  entries       [[buffer(6)]],
    constant ScatterAcceptedKvParams&     params        [[buffer(7)]],
    uint2                                 tgp_id        [[threadgroup_position_in_grid]],
    uint                                  lane_id       [[thread_index_in_simdgroup]]
) {
    const uint kv_head = tgp_id.x;
    const uint acc_idx = tgp_id.y;
    if (kv_head >= params.num_kv_heads || acc_idx >= params.num_accepted) return;

    const ScatterAcceptedKvEntry entry = entries[acc_idx];
    const uint D = params.head_dim;
    const uint src_off = entry.tree_node_idx * params.src_node_stride + kv_head * D;
    const uint head_slot_idx = (entry.phys_blk_id * params.block_size_tokens + entry.slot_in_blk)
        * params.num_kv_heads + kv_head;
    const uint dst_off = head_slot_idx * D;

    float max_abs_k = 1e-6f;
    float max_abs_v = 1e-6f;
    for (uint d = lane_id; d < D; d += 32u) {
        max_abs_k = max(max_abs_k, abs(bf16_to_f32(tree_k[src_off + d])));
        max_abs_v = max(max_abs_v, abs(bf16_to_f32(tree_v[src_off + d])));
    }

    const half k_scale_h = half(simd_max(max_abs_k) / 127.0f);
    const half v_scale_h = half(simd_max(max_abs_v) / 127.0f);
    if (lane_id == 0u) {
        kv_k_scales[head_slot_idx] = k_scale_h;
        kv_v_scales[head_slot_idx] = v_scale_h;
    }

    const float inv_k = 1.0f / max(float(k_scale_h), 1e-8f);
    const float inv_v = 1.0f / max(float(v_scale_h), 1e-8f);
    for (uint d = lane_id; d < D; d += 32u) {
        float kf = bf16_to_f32(tree_k[src_off + d]);
        float vf = bf16_to_f32(tree_v[src_off + d]);
        kv_cache_k_i8[dst_off + d] = char(clamp(rint(kf * inv_k), -127.0f, 127.0f));
        kv_cache_v_i8[dst_off + d] = char(clamp(rint(vf * inv_v), -127.0f, 127.0f));
    }
}

// ============================================================================
// 7. In-Place RoPE Application for Q/K Buffers (Tree Verification Support)
// ============================================================================

/// Applies RoPE in-place to Q and K buffers for tree node verification.
/// Each threadgroup processes one (token, head) pair, applying RoPE to
/// pairs (d0, d1) across the head dimension.
kernel void apply_rope_inplace(
    device ushort* q_inout              [[buffer(0)]], // [num_tokens, num_q_heads, head_dim] (in/out)
    device ushort* k_inout              [[buffer(1)]], // [num_tokens, num_kv_heads, head_dim] (in/out)
    device const uint* seq_positions    [[buffer(2)]], // [num_tokens]
    device const ushort* q_norm_weight  [[buffer(3)]], // [head_dim] (optional)
    device const ushort* k_norm_weight  [[buffer(4)]], // [head_dim] (optional)
    constant RopeKvWriteParams& params  [[buffer(11)]],
    device const float2* cos_sin_table  [[buffer(12)]],
    uint2 tgp_id                        [[threadgroup_position_in_grid]], // (head_idx, token_idx)
    uint lane_id                        [[thread_index_in_simdgroup]]
) {
    const uint token_idx = tgp_id.y;
    const uint head_idx  = tgp_id.x;
    const uint D = params.head_dim;
    const uint half_rot = params.rotary_dim / 2u;
    const float pos = float(seq_positions[token_idx]);

    const bool is_q_head = (head_idx < params.num_q_heads);
    const uint local_head = is_q_head ? head_idx : (head_idx - params.num_q_heads);
    if (!is_q_head && local_head >= params.num_kv_heads) {
        return;
    }

    // Optional per-head RMSNorm scale
    float sum_sq = 0.0f;
    if (params.apply_qk_norm != 0u) {
        for (uint d = lane_id; d < D; d += 32u) {
            float v = is_q_head
                ? bf16_to_f32(q_inout[(token_idx * params.num_q_heads + local_head) * D + d])
                : bf16_to_f32(k_inout[(token_idx * params.num_kv_heads + local_head) * D + d]);
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
    }
    const float rms_scale = (params.apply_qk_norm != 0u)
        ? rsqrt((sum_sq / float(D)) + params.rms_eps)
        : 1.0f;

    const uint rot_half = (half_rot > 0u && half_rot * 2u <= D) ? half_rot : (D / 2u);
    const uint rot_dim = rot_half * 2u;
    for (uint pair_i = lane_id; pair_i < rot_half; pair_i += 32u) {
        uint d0 = pair_i;
        uint d1 = pair_i + rot_half;

        float x0, x1;
        if (is_q_head) {
            uint q_base = (token_idx * params.num_q_heads + local_head) * D;
            x0 = bf16_to_f32(q_inout[q_base + d0]) * rms_scale;
            x1 = bf16_to_f32(q_inout[q_base + d1]) * rms_scale;
            if (params.apply_qk_norm != 0u) {
                x0 *= bf16_to_f32(q_norm_weight[d0]);
                x1 *= bf16_to_f32(q_norm_weight[d1]);
            }
        } else {
            uint k_base = (token_idx * params.num_kv_heads + local_head) * D;
            x0 = bf16_to_f32(k_inout[k_base + d0]) * rms_scale;
            x1 = bf16_to_f32(k_inout[k_base + d1]) * rms_scale;
            if (params.apply_qk_norm != 0u) {
                x0 *= bf16_to_f32(k_norm_weight[d0]);
                x1 *= bf16_to_f32(k_norm_weight[d1]);
            }
        }

        float cos_a, sin_a;
        if (params.has_table != 0u && uint(pos) < params.max_seq_len && cos_sin_table != nullptr) {
            float2 cs = cos_sin_table[uint(pos) * rot_half + pair_i];
            cos_a = cs.x;
            sin_a = cs.y;
        } else {
            float freq_exp = float(2u * pair_i) / float(rot_dim);
            float inv_freq = pow(params.rope_theta, -freq_exp);
            float angle = pos * inv_freq;
            cos_a = cos(angle);
            sin_a = sin(angle);
        }

        float rot0 = fma(x0, cos_a, -x1 * sin_a);
        float rot1 = fma(x0, sin_a,  x1 * cos_a);
        x0 = rot0;
        x1 = rot1;

        if (is_q_head) {
            uint q_base = (token_idx * params.num_q_heads + local_head) * D;
            q_inout[q_base + d0] = f32_to_bf16(x0);
            q_inout[q_base + d1] = f32_to_bf16(x1);
        } else {
            uint k_base = (token_idx * params.num_kv_heads + local_head) * D;
            k_inout[k_base + d0] = f32_to_bf16(x0);
            k_inout[k_base + d1] = f32_to_bf16(x1);
        }
    }

    for (uint d = rot_dim + lane_id; d < D; d += 32u) {
        if (is_q_head) {
            uint q_base = (token_idx * params.num_q_heads + local_head) * D;
            float x = bf16_to_f32(q_inout[q_base + d]) * rms_scale;
            if (params.apply_qk_norm != 0u) {
                x *= bf16_to_f32(q_norm_weight[d]);
            }
            q_inout[q_base + d] = f32_to_bf16(x);
        } else {
            uint k_base = (token_idx * params.num_kv_heads + local_head) * D;
            float x = bf16_to_f32(k_inout[k_base + d]) * rms_scale;
            if (params.apply_qk_norm != 0u) {
                x *= bf16_to_f32(k_norm_weight[d]);
            }
            k_inout[k_base + d] = f32_to_bf16(x);
        }
    }
}

// ============================================================================
// 7. INT8 Quantized KV-Cache Append & BSR Paged GQA Decode (2x KV Compression)
// ============================================================================

kernel void fused_qknorm_rope_and_kv_append_int8(
    device ushort*                 q_inout         [[buffer(0)]],
    device ushort*                 k_inout         [[buffer(1)]],
    device const ushort*           v_in            [[buffer(2)]],
    device const ushort*           q_norm_w        [[buffer(3)]],
    device const ushort*           k_norm_w        [[buffer(4)]],
    device char*                   kv_cache_k_i8   [[buffer(5)]],
    device char*                   kv_cache_v_i8   [[buffer(6)]],
    device half*                   kv_k_scales     [[buffer(7)]],
    device half*                   kv_v_scales     [[buffer(8)]],
    device const int*              page_indptr     [[buffer(9)]],
    device const int*              page_indices    [[buffer(10)]],
    device const int*              last_page_len   [[buffer(11)]],
    device const uint*             seq_positions   [[buffer(12)]],
    constant RopeKvWriteParams&    params          [[buffer(13)]],
    device const float2*           cos_sin_table   [[buffer(14)]],
    uint2                          tgp_id          [[threadgroup_position_in_grid]],
    uint                           lane_id         [[thread_index_in_simdgroup]]
) {
    const uint head_idx  = tgp_id.x;
    const uint token_idx = tgp_id.y;
    const uint D = params.head_dim;
    const bool is_q_head = (head_idx < params.num_q_heads);
    const uint local_head = is_q_head ? head_idx : (head_idx - params.num_q_heads);
    if (!is_q_head && local_head >= params.num_kv_heads) return;

    const float pos = float(seq_positions[token_idx]);
    const uint half_rot = (params.rotary_dim > 0u) ? (params.rotary_dim / 2u) : (D / 2u);

    device ushort* target_ptr = is_q_head
        ? (q_inout + (token_idx * params.num_q_heads + local_head) * D)
        : (k_inout + (token_idx * params.num_kv_heads + local_head) * D);

    float sum_sq = 0.0f;
    const bool do_qk_norm = get_fc_apply_qk_norm() || (params.apply_qk_norm != 0u);
    if (do_qk_norm) {
        for (uint d = lane_id; d < D; d += 32u) {
            float v = bf16_to_f32(target_ptr[d]);
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
    }
    const float rms_scale = do_qk_norm ? rsqrt((sum_sq / float(D)) + params.rms_eps) : 1.0f;

    float max_abs_k = 1e-6f;
    float max_abs_v = 1e-6f;
    device const ushort* v_src = v_in + (token_idx * params.num_kv_heads + local_head) * D;

    const uint rot_half = (half_rot > 0u && half_rot * 2u <= D) ? half_rot : (D / 2u);
    const uint rot_dim = rot_half * 2u;
    for (uint pair_i = lane_id; pair_i < rot_half; pair_i += 32u) {
        uint d0 = pair_i;
        uint d1 = pair_i + rot_half;
        float x0 = bf16_to_f32(target_ptr[d0]) * rms_scale;
        float x1 = bf16_to_f32(target_ptr[d1]) * rms_scale;
        if (params.apply_qk_norm != 0u) {
            device const ushort* nw = is_q_head ? q_norm_w : k_norm_w;
            x0 *= bf16_to_f32(nw[d0]);
            x1 *= bf16_to_f32(nw[d1]);
        }

        float cos_a, sin_a;
        if (params.has_table != 0u && uint(pos) < params.max_seq_len && cos_sin_table != nullptr) {
            float2 cs = cos_sin_table[uint(pos) * rot_half + pair_i];
            cos_a = cs.x;
            sin_a = cs.y;
        } else {
            float freq_exp = float(2u * pair_i) / float(rot_dim);
            float angle = pos * pow(params.rope_theta, -freq_exp);
            cos_a = cos(angle);
            sin_a = sin(angle);
        }
        float r0 = fma(x0, cos_a, -x1 * sin_a);
        float r1 = fma(x0, sin_a,  x1 * cos_a);
        x0 = r0;
        x1 = r1;

        target_ptr[d0] = f32_to_bf16(x0);
        target_ptr[d1] = f32_to_bf16(x1);
        if (!is_q_head) {
            max_abs_k = max(max_abs_k, max(abs(x0), abs(x1)));
            float v0 = bf16_to_f32(v_src[d0]);
            float v1 = bf16_to_f32(v_src[d1]);
            max_abs_v = max(max_abs_v, max(abs(v0), abs(v1)));
        }
    }

    for (uint d = rot_dim + lane_id; d < D; d += 32u) {
        float x = bf16_to_f32(target_ptr[d]) * rms_scale;
        if (params.apply_qk_norm != 0u) {
            device const ushort* nw = is_q_head ? q_norm_w : k_norm_w;
            x *= bf16_to_f32(nw[d]);
        }
        target_ptr[d] = f32_to_bf16(x);
        if (!is_q_head) {
            max_abs_k = max(max_abs_k, abs(x));
            max_abs_v = max(max_abs_v, abs(bf16_to_f32(v_src[d])));
        }
    }

    if (!is_q_head) {
        float k_scale = simd_max(max_abs_k) / 127.0f;
        float v_scale = simd_max(max_abs_v) / 127.0f;
        int blk_end = page_indptr[token_idx + 1];
        if (blk_end > 0) {
            uint phys_blk = uint(page_indices[blk_end - 1]);
            uint slot = uint(max(last_page_len[token_idx] - 1, 0));
            uint head_slot_idx = (phys_blk * params.block_size_tokens + slot) * params.num_kv_heads + local_head;
            if (lane_id == 0u) {
                kv_k_scales[head_slot_idx] = half(k_scale);
                kv_v_scales[head_slot_idx] = half(v_scale);
            }
            uint base = head_slot_idx * D;
            float inv_k = 1.0f / max(k_scale, 1e-8f);
            float inv_v = 1.0f / max(v_scale, 1e-8f);
            for (uint d = lane_id; d < D; d += 32u) {
                float kf = bf16_to_f32(target_ptr[d]);
                float vf = bf16_to_f32(v_src[d]);
                kv_cache_k_i8[base + d] = char(clamp(rint(kf * inv_k), -127.0f, 127.0f));
                kv_cache_v_i8[base + d] = char(clamp(rint(vf * inv_v), -127.0f, 127.0f));
            }
        }
    }
}

kernel void bsr_paged_gqa_decode_stage1_int8(
    device const ushort*      q_in           [[buffer(0)]],
    device const char*        kv_cache_k_i8  [[buffer(1)]],
    device const char*        kv_cache_v_i8  [[buffer(2)]],
    device const half*        kv_k_scales    [[buffer(3)]],
    device const half*        kv_v_scales    [[buffer(4)]],
    device const int*         page_indptr    [[buffer(5)]],
    device const int*         page_indices   [[buffer(6)]],
    device const int*         last_page_len  [[buffer(7)]],
    device const CtaWorkTile* cta_tiles      [[buffer(8)]],
    device const uint*        tile_split_idx [[buffer(9)]],
    device ushort*            final_out      [[buffer(10)]],
    device float*             partial_out    [[buffer(11)]],
    device float*             partial_lse    [[buffer(12)]],
    constant BsrGqaParams&    params         [[buffer(13)]],
    uint2                     tgp_id         [[threadgroup_position_in_grid]],
    uint                      simd_id        [[simdgroup_index_in_threadgroup]],
    uint                      lane_id        [[thread_index_in_simdgroup]]
) {
    const uint tile_idx = tgp_id.x;
    const uint kv_head  = tgp_id.y;
    if (kv_head >= params.num_kv_heads) return;

    const uint gqa_ratio = (get_fc_gqa_ratio() != 0u) ? get_fc_gqa_ratio() : (params.num_q_heads / params.num_kv_heads);
    const uint D         = (get_fc_head_dim() != 0u) ? get_fc_head_dim() : params.head_dim;
    const bool warp_active = (simd_id < gqa_ratio);
    const uint q_head    = kv_head * gqa_ratio + (warp_active ? simd_id : 0u);

    const CtaWorkTile tile = cta_tiles[tile_idx];
    const uint req_idx   = tile.request_idx;
    const uint q_base    = (req_idx * params.num_q_heads + q_head) * D;

    const int req_page_start = page_indptr[req_idx];
    const int req_page_end   = page_indptr[req_idx + 1];
    const uint total_req_blocks = uint(max(req_page_end - req_page_start, 0));
    const uint blk_end = min(tile.kv_block_start + tile.kv_block_count, total_req_blocks);
    const uint page_tokens = params.block_size_tokens;
    const uint total_kv_len = (total_req_blocks > 0u)
        ? ((total_req_blocks - 1u) * page_tokens + uint(max(last_page_len[req_idx], 1)))
        : 0u;
    const uint q_kv_pos = (total_kv_len > 0u) ? (total_kv_len - 1u) : 0u;
    const uint min_k_pos = (params.sliding_window > 0u && q_kv_pos >= params.sliding_window)
        ? (q_kv_pos + 1u - params.sliding_window)
        : 0u;

    threadgroup uint4 s_k_u4[16 * 16]; // 4,096 B (covers up to 16 * 256 int8)
    threadgroup uint4 s_v_u4[16 * 16]; // 4,096 B
    threadgroup half  s_ks[16];
    threadgroup half  s_vs[16];

    const uint tid = simd_id * 32u + lane_id;
    const uint threads_in_tgp = max(gqa_ratio, 1u) * 32u;

    if ((D == 64u || D == 128u || D == 256u) && page_tokens <= 16u) {
        const uint u4_per_tok = D / 16u;

        if (D == 64u) {
            const uint d0 = lane_id * 2u;
            const float q0 = warp_active ? (bf16_to_f32(q_in[q_base + d0]) * params.sm_scale) : 0.0f;
            const float q1 = warp_active ? (bf16_to_f32(q_in[q_base + d0 + 1u]) * params.sm_scale) : 0.0f;
            float out0 = 0.0f;
            float out1 = 0.0f;
            float m_i = -INFINITY;
            float l_i = 0.0f;

            for (uint log_blk = tile.kv_block_start; log_blk < blk_end; ++log_blk) {
                if ((log_blk + 1u) * page_tokens <= min_k_pos) {
                    continue;
                }
                const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
                const uint valid_tokens = min(
                    (log_blk + 1u == total_req_blocks) ? uint(max(last_page_len[req_idx], 1)) : page_tokens,
                    16u
                );
                const uint total_u4 = valid_tokens * u4_per_tok;
                const uint blk_base_slot = (phys_blk * page_tokens) * params.num_kv_heads + kv_head;
                const uint tok_slot_stride = params.num_kv_heads;

                for (uint idx = tid; idx < total_u4; idx += threads_in_tgp) {
                    uint tok = idx / u4_per_tok;
                    uint u4_col = idx % u4_per_tok;
                    uint slot_idx = blk_base_slot + tok * tok_slot_stride;
                    s_k_u4[tok * u4_per_tok + u4_col] =
                        reinterpret_cast<device const uint4*>(kv_cache_k_i8 + slot_idx * 64u)[u4_col];
                    s_v_u4[tok * u4_per_tok + u4_col] =
                        reinterpret_cast<device const uint4*>(kv_cache_v_i8 + slot_idx * 64u)[u4_col];
                }
                if (tid < valid_tokens) {
                    uint slot_idx = blk_base_slot + tid * tok_slot_stride;
                    s_ks[tid] = kv_k_scales[slot_idx];
                    s_vs[tid] = kv_v_scales[slot_idx];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (warp_active) {
                    for (uint tok = 0u; tok < valid_tokens; ++tok) {
                        if (log_blk * page_tokens + tok < min_k_pos) {
                            continue;
                        }
                        ushort k_u16 = reinterpret_cast<const threadgroup ushort*>(s_k_u4)[tok * 32u + lane_id];
                        char2 k2 = as_type<char2>(k_u16);
                        float dot = fma(q0, float(k2.x), q1 * float(k2.y));
                        float score = simd_sum(dot) * float(s_ks[tok]);
                        if (params.logit_softcap > 0.0f) {
                            score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                        }
                        float m_new = max(m_i, score);
                        float alpha = exp(clamp(m_i - m_new, -80.0f, 0.0f));
                        float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                        l_i = fma(l_i, alpha, beta);

                        ushort v_u16 = reinterpret_cast<const threadgroup ushort*>(s_v_u4)[tok * 32u + lane_id];
                        char2 v2 = as_type<char2>(v_u16);
                        float beta_v = beta * float(s_vs[tok]);
                        out0 = fma(out0, alpha, beta_v * float(v2.x));
                        out1 = fma(out1, alpha, beta_v * float(v2.y));
                        m_i = m_new;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (warp_active) {
                const float inv_l = 1.0f / max(l_i, 1e-12f);
                if (tile.is_split_k == 0u) {
                    uint out_pair = (uint(f32_to_bf16(out1 * inv_l)) << 16u) | uint(f32_to_bf16(out0 * inv_l));
                    *reinterpret_cast<device uint*>(final_out + q_base + d0) = out_pair;
                } else {
                    const uint split_slot = tile_split_idx[tile_idx];
                    const uint lse_idx = ((req_idx * params.num_q_heads + q_head) * params.max_split_k_tiles) + split_slot;
                    const uint pout_base = lse_idx * D;
                    partial_out[pout_base + d0] = out0 * inv_l;
                    partial_out[pout_base + d0 + 1u] = out1 * inv_l;
                    if (lane_id == 0u) {
                        partial_lse[lse_idx] = m_i + log(max(l_i, 1e-12f));
                    }
                }
            }
        } else if (D == 128u) {
            const uint d0 = lane_id * 4u;
            float q_reg[4];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                q_reg[i] = warp_active ? (bf16_to_f32(q_in[q_base + d0 + i]) * params.sm_scale) : 0.0f;
            }
            float out_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m_i = -INFINITY;
            float l_i = 0.0f;

            for (uint log_blk = tile.kv_block_start; log_blk < blk_end; ++log_blk) {
                if ((log_blk + 1u) * page_tokens <= min_k_pos) {
                    continue;
                }
                const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
                const uint valid_tokens = min(
                    (log_blk + 1u == total_req_blocks) ? uint(max(last_page_len[req_idx], 1)) : page_tokens,
                    16u
                );
                const uint total_u4 = valid_tokens * u4_per_tok;
                const uint blk_base_slot = (phys_blk * page_tokens) * params.num_kv_heads + kv_head;
                const uint tok_slot_stride = params.num_kv_heads;

                for (uint idx = tid; idx < total_u4; idx += threads_in_tgp) {
                    uint tok = idx / u4_per_tok;
                    uint u4_col = idx % u4_per_tok;
                    uint slot_idx = blk_base_slot + tok * tok_slot_stride;
                    s_k_u4[tok * u4_per_tok + u4_col] =
                        reinterpret_cast<device const uint4*>(kv_cache_k_i8 + slot_idx * 128u)[u4_col];
                    s_v_u4[tok * u4_per_tok + u4_col] =
                        reinterpret_cast<device const uint4*>(kv_cache_v_i8 + slot_idx * 128u)[u4_col];
                }
                if (tid < valid_tokens) {
                    uint slot_idx = blk_base_slot + tid * tok_slot_stride;
                    s_ks[tid] = kv_k_scales[slot_idx];
                    s_vs[tid] = kv_v_scales[slot_idx];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (warp_active) {
                    for (uint tok = 0u; tok < valid_tokens; ++tok) {
                        if (log_blk * page_tokens + tok < min_k_pos) {
                            continue;
                        }
                        uint k_u32 = reinterpret_cast<const threadgroup uint*>(s_k_u4)[tok * 32u + lane_id];
                        char4 k4 = as_type<char4>(k_u32);
                        float dot = fma(q_reg[0], float(k4.x),
                                    fma(q_reg[1], float(k4.y),
                                    fma(q_reg[2], float(k4.z), q_reg[3] * float(k4.w))));
                        float score = simd_sum(dot) * float(s_ks[tok]);
                        if (params.logit_softcap > 0.0f) {
                            score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                        }
                        float m_new = max(m_i, score);
                        float alpha = exp(clamp(m_i - m_new, -80.0f, 0.0f));
                        float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                        l_i = fma(l_i, alpha, beta);

                        uint v_u32 = reinterpret_cast<const threadgroup uint*>(s_v_u4)[tok * 32u + lane_id];
                        char4 v4 = as_type<char4>(v_u32);
                        float beta_v = beta * float(s_vs[tok]);
                        out_acc[0] = fma(out_acc[0], alpha, beta_v * float(v4.x));
                        out_acc[1] = fma(out_acc[1], alpha, beta_v * float(v4.y));
                        out_acc[2] = fma(out_acc[2], alpha, beta_v * float(v4.z));
                        out_acc[3] = fma(out_acc[3], alpha, beta_v * float(v4.w));
                        m_i = m_new;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (warp_active) {
                const float inv_l = 1.0f / max(l_i, 1e-12f);
                if (tile.is_split_k == 0u) {
                    uint p0 = (uint(f32_to_bf16(out_acc[1] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[0] * inv_l));
                    uint p1 = (uint(f32_to_bf16(out_acc[3] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[2] * inv_l));
                    *reinterpret_cast<device uint2*>(final_out + q_base + d0) = uint2(p0, p1);
                } else {
                    const uint split_slot = tile_split_idx[tile_idx];
                    const uint lse_idx = ((req_idx * params.num_q_heads + q_head) * params.max_split_k_tiles) + split_slot;
                    const uint pout_base = lse_idx * D;
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        partial_out[pout_base + d0 + i] = out_acc[i] * inv_l;
                    }
                    if (lane_id == 0u) {
                        partial_lse[lse_idx] = m_i + log(max(l_i, 1e-12f));
                    }
                }
            }
        } else {
            // D == 256u
            const uint d0 = lane_id * 8u;
            float q_reg[8];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                q_reg[i] = warp_active ? (bf16_to_f32(q_in[q_base + d0 + i]) * params.sm_scale) : 0.0f;
            }
            float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float m_i = -INFINITY;
            float l_i = 0.0f;

            for (uint log_blk = tile.kv_block_start; log_blk < blk_end; ++log_blk) {
                if ((log_blk + 1u) * page_tokens <= min_k_pos) {
                    continue;
                }
                const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
                const uint valid_tokens = min(
                    (log_blk + 1u == total_req_blocks) ? uint(max(last_page_len[req_idx], 1)) : page_tokens,
                    16u
                );
                const uint total_u4 = valid_tokens * u4_per_tok;
                const uint blk_base_slot = (phys_blk * page_tokens) * params.num_kv_heads + kv_head;
                const uint tok_slot_stride = params.num_kv_heads;

                for (uint idx = tid; idx < total_u4; idx += threads_in_tgp) {
                    uint tok = idx / u4_per_tok;
                    uint u4_col = idx % u4_per_tok;
                    uint slot_idx = blk_base_slot + tok * tok_slot_stride;
                    s_k_u4[tok * u4_per_tok + u4_col] =
                        reinterpret_cast<device const uint4*>(kv_cache_k_i8 + slot_idx * 256u)[u4_col];
                    s_v_u4[tok * u4_per_tok + u4_col] =
                        reinterpret_cast<device const uint4*>(kv_cache_v_i8 + slot_idx * 256u)[u4_col];
                }
                if (tid < valid_tokens) {
                    uint slot_idx = blk_base_slot + tid * tok_slot_stride;
                    s_ks[tid] = kv_k_scales[slot_idx];
                    s_vs[tid] = kv_v_scales[slot_idx];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (warp_active) {
                    for (uint tok = 0u; tok < valid_tokens; ++tok) {
                        if (log_blk * page_tokens + tok < min_k_pos) {
                            continue;
                        }
                        uint2 k_u2 = reinterpret_cast<const threadgroup uint2*>(s_k_u4)[tok * 32u + lane_id];
                        char4 k_lo = as_type<char4>(k_u2.x);
                        char4 k_hi = as_type<char4>(k_u2.y);
                        float dot = fma(q_reg[0], float(k_lo.x),
                                    fma(q_reg[1], float(k_lo.y),
                                    fma(q_reg[2], float(k_lo.z),
                                    fma(q_reg[3], float(k_lo.w),
                                    fma(q_reg[4], float(k_hi.x),
                                    fma(q_reg[5], float(k_hi.y),
                                    fma(q_reg[6], float(k_hi.z), q_reg[7] * float(k_hi.w))))))));
                        float score = simd_sum(dot) * float(s_ks[tok]);
                        if (params.logit_softcap > 0.0f) {
                            score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                        }
                        float m_new = max(m_i, score);
                        float alpha = exp(clamp(m_i - m_new, -80.0f, 0.0f));
                        float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                        l_i = fma(l_i, alpha, beta);

                        uint2 v_u2 = reinterpret_cast<const threadgroup uint2*>(s_v_u4)[tok * 32u + lane_id];
                        char4 v_lo = as_type<char4>(v_u2.x);
                        char4 v_hi = as_type<char4>(v_u2.y);
                        float beta_v = beta * float(s_vs[tok]);
                        out_acc[0] = fma(out_acc[0], alpha, beta_v * float(v_lo.x));
                        out_acc[1] = fma(out_acc[1], alpha, beta_v * float(v_lo.y));
                        out_acc[2] = fma(out_acc[2], alpha, beta_v * float(v_lo.z));
                        out_acc[3] = fma(out_acc[3], alpha, beta_v * float(v_lo.w));
                        out_acc[4] = fma(out_acc[4], alpha, beta_v * float(v_hi.x));
                        out_acc[5] = fma(out_acc[5], alpha, beta_v * float(v_hi.y));
                        out_acc[6] = fma(out_acc[6], alpha, beta_v * float(v_hi.z));
                        out_acc[7] = fma(out_acc[7], alpha, beta_v * float(v_hi.w));
                        m_i = m_new;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (warp_active) {
                const float inv_l = 1.0f / max(l_i, 1e-12f);
                if (tile.is_split_k == 0u) {
                    uint p0 = (uint(f32_to_bf16(out_acc[1] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[0] * inv_l));
                    uint p1 = (uint(f32_to_bf16(out_acc[3] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[2] * inv_l));
                    uint p2 = (uint(f32_to_bf16(out_acc[5] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[4] * inv_l));
                    uint p3 = (uint(f32_to_bf16(out_acc[7] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[6] * inv_l));
                    *reinterpret_cast<device uint4*>(final_out + q_base + d0) = uint4(p0, p1, p2, p3);
                } else {
                    const uint split_slot = tile_split_idx[tile_idx];
                    const uint lse_idx = ((req_idx * params.num_q_heads + q_head) * params.max_split_k_tiles) + split_slot;
                    const uint pout_base = lse_idx * D;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        partial_out[pout_base + d0 + i] = out_acc[i] * inv_l;
                    }
                    if (lane_id == 0u) {
                        partial_lse[lse_idx] = m_i + log(max(l_i, 1e-12f));
                    }
                }
            }
        }
    } else {
        // Fallback for arbitrary head_dim not in {64, 128, 256}
        if (!warp_active) return;
        const uint elems_per_lane = min((D + 31u) / 32u, 8u);
        float q_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint e = 0u; e < elems_per_lane; ++e) {
            uint d = lane_id + e * 32u;
            if (d < D) q_reg[e] = bf16_to_f32(q_in[q_base + d]) * params.sm_scale;
        }

        float m_i = -INFINITY;
        float l_i = 0.0f;

        for (uint log_blk = tile.kv_block_start; log_blk < blk_end; ++log_blk) {
            if ((log_blk + 1u) * page_tokens <= min_k_pos) {
                continue;
            }
            const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
            const uint valid_tokens = (log_blk + 1u == total_req_blocks)
                ? uint(max(last_page_len[req_idx], 1))
                : page_tokens;

            for (uint tok = 0u; tok < valid_tokens; ++tok) {
                if (log_blk * page_tokens + tok < min_k_pos) {
                    continue;
                }
                uint head_slot_idx = (phys_blk * page_tokens + tok) * params.num_kv_heads + kv_head;
                float k_scale = float(kv_k_scales[head_slot_idx]);
                float v_scale = float(kv_v_scales[head_slot_idx]);
                uint base = head_slot_idx * D;

                float dot = 0.0f;
                for (uint e = 0u; e < elems_per_lane; ++e) {
                    uint d = lane_id + e * 32u;
                    if (d < D) {
                        dot = fma(q_reg[e], float(kv_cache_k_i8[base + d]), dot);
                    }
                }
                float score = simd_sum(dot) * k_scale;
                if (params.logit_softcap > 0.0f) {
                    score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                }
                float m_new = max(m_i, score);
                float alpha = exp(clamp(m_i - m_new, -80.0f, 0.0f));
                float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                l_i = fma(l_i, alpha, beta);
                float beta_v = beta * v_scale;
                for (uint e = 0u; e < elems_per_lane; ++e) {
                    uint d = lane_id + e * 32u;
                    if (d < D) {
                        out_acc[e] = fma(out_acc[e], alpha, beta_v * float(kv_cache_v_i8[base + d]));
                    }
                }
                m_i = m_new;
            }
        }

        const float inv_l = 1.0f / max(l_i, 1e-12f);
        if (tile.is_split_k == 0u) {
            for (uint e = 0u; e < elems_per_lane; ++e) {
                uint d = lane_id + e * 32u;
                if (d < D) final_out[q_base + d] = f32_to_bf16(out_acc[e] * inv_l);
            }
        } else {
            const uint split_slot = tile_split_idx[tile_idx];
            const uint lse_idx = ((req_idx * params.num_q_heads + q_head) * params.max_split_k_tiles) + split_slot;
            const uint pout_base = lse_idx * D;
            for (uint e = 0u; e < elems_per_lane; ++e) {
                uint d = lane_id + e * 32u;
                if (d < D) partial_out[pout_base + d] = out_acc[e] * inv_l;
            }
            if (lane_id == 0u) {
                partial_lse[lse_idx] = m_i + log(max(l_i, 1e-12f));
            }
        }
    }
}

kernel void bsr_paged_gqa_prefill_stage1_int8(
    device const ushort*      q_in           [[buffer(0)]],
    device const char*        kv_cache_k_i8  [[buffer(1)]],
    device const char*        kv_cache_v_i8  [[buffer(2)]],
    device const half*        kv_k_scales    [[buffer(3)]],
    device const half*        kv_v_scales    [[buffer(4)]],
    device const int*         page_indptr    [[buffer(5)]],
    device const int*         page_indices   [[buffer(6)]],
    device const int*         last_page_len  [[buffer(7)]],
    device ushort*            final_out      [[buffer(8)]],
    constant BsrGqaParams&    params         [[buffer(9)]],
    uint3                     tgp_id         [[threadgroup_position_in_grid]],
    uint                      simd_id        [[simdgroup_index_in_threadgroup]],
    uint                      lane_id        [[thread_index_in_simdgroup]]
) {
    const uint kv_head    = tgp_id.y;
    if (kv_head >= params.num_kv_heads) return;

    const uint gqa_ratio  = (get_fc_gqa_ratio() != 0u) ? get_fc_gqa_ratio() : (params.num_q_heads / params.num_kv_heads);
    const uint D          = (get_fc_head_dim() != 0u) ? get_fc_head_dim() : params.head_dim;
    const uint b_q        = (D == 64u || D == 128u) ? 8u : 4u;
    const uint q_base_pos = tgp_id.x * b_q;
    if (q_base_pos >= params.max_query_tokens) return;

    const bool warp_active = (simd_id < gqa_ratio);
    const uint q_head = kv_head * gqa_ratio + (warp_active ? simd_id : 0u);
    const uint tid = simd_id * 32u + lane_id;
    const uint threads_in_tgp = max(gqa_ratio, 1u) * 32u;
    const uint page_tokens = params.block_size_tokens;

    threadgroup uint4 s_k_u4[16 * 16]; // 4,096 B
    threadgroup uint4 s_v_u4[16 * 16]; // 4,096 B
    threadgroup half  s_ks[16];
    threadgroup half  s_vs[16];

    uint q_pos[8];
    bool q_valid[8];
    uint q_max_pos = q_base_pos;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        q_pos[i] = q_base_pos + i;
        q_valid[i] = (i < b_q) && (q_pos[i] < params.max_query_tokens);
        if (q_valid[i]) q_max_pos = q_pos[i];
    }

    const int req_page_start = (params.layout_dedup != 0u) ? 0 : page_indptr[q_max_pos];
    const int req_page_end   = page_indptr[q_max_pos + 1];
    const uint total_req_blocks = uint(max(req_page_end - req_page_start, 0));
    const uint total_kv_len_max = (total_req_blocks > 0u)
        ? ((total_req_blocks - 1u) * page_tokens + uint(max(last_page_len[q_max_pos], 1)))
        : 0u;
    const uint q_max_kv_pos = (total_kv_len_max > 0u) ? (total_kv_len_max - 1u) : 0u;
    const uint past_len = (q_max_kv_pos >= q_max_pos) ? (q_max_kv_pos - q_max_pos) : 0u;
    uint q_kv_pos[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        q_kv_pos[i] = past_len + q_pos[i];
    }
    const uint W = params.sliding_window;
    const uint min_k_pos_tile = (W > 0u && q_kv_pos[0] >= W) ? (q_kv_pos[0] + 1u - W) : 0u;

    if ((D == 64u || D == 128u || D == 256u) && page_tokens <= 16u) {
        const uint u4_per_tok = D / 16u;

        if (D == 64u) {
            const uint d0 = lane_id * 2u;
            float q_reg[8][2];
            float out_acc[8][2];
            float m_i[8];
            float l_i[8];

            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                m_i[i] = -INFINITY;
                l_i[i] = 0.0f;
                out_acc[i][0] = 0.0f;
                out_acc[i][1] = 0.0f;
                if (warp_active && q_valid[i]) {
                    const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * 64u;
                    q_reg[i][0] = bf16_to_f32(q_in[qi_base + d0]) * params.sm_scale;
                    q_reg[i][1] = bf16_to_f32(q_in[qi_base + d0 + 1u]) * params.sm_scale;
                } else {
                    q_reg[i][0] = 0.0f;
                    q_reg[i][1] = 0.0f;
                }
            }

            for (uint log_blk = 0u; log_blk < total_req_blocks; ++log_blk) {
                if (log_blk * page_tokens > q_max_kv_pos) {
                    break;
                }
                if ((log_blk + 1u) * page_tokens <= min_k_pos_tile) {
                    continue;
                }
                const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
                const uint valid_tokens = min(
                    (log_blk + 1u == total_req_blocks) ? uint(max(last_page_len[q_max_pos], 1)) : page_tokens,
                    16u
                );
                const uint total_u4 = valid_tokens * u4_per_tok;
                const uint blk_base_slot = (phys_blk * page_tokens) * params.num_kv_heads + kv_head;
                const uint tok_slot_stride = params.num_kv_heads;

                for (uint idx = tid; idx < total_u4; idx += threads_in_tgp) {
                    uint tok = idx / u4_per_tok;
                    uint u4_col = idx % u4_per_tok;
                    uint slot_idx = blk_base_slot + tok * tok_slot_stride;
                    s_k_u4[tok * u4_per_tok + u4_col] =
                        reinterpret_cast<device const uint4*>(kv_cache_k_i8 + slot_idx * 64u)[u4_col];
                    s_v_u4[tok * u4_per_tok + u4_col] =
                        reinterpret_cast<device const uint4*>(kv_cache_v_i8 + slot_idx * 64u)[u4_col];
                }
                if (tid < valid_tokens) {
                    uint slot_idx = blk_base_slot + tid * tok_slot_stride;
                    s_ks[tid] = kv_k_scales[slot_idx];
                    s_vs[tid] = kv_v_scales[slot_idx];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (warp_active) {
                    for (uint tok = 0u; tok < valid_tokens; ++tok) {
                        uint token_seq_pos = log_blk * page_tokens + tok;
                        if (token_seq_pos > q_max_kv_pos) {
                            break;
                        }
                        if (token_seq_pos < min_k_pos_tile) {
                            continue;
                        }
                        ushort k_u16 = reinterpret_cast<const threadgroup ushort*>(s_k_u4)[tok * 32u + lane_id];
                        char2 k2 = as_type<char2>(k_u16);
                        float k0 = float(k2.x);
                        float k1 = float(k2.y);
                        float ks = float(s_ks[tok]);

                        float dot[8];
                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {
                            dot[i] = (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i]))
                                ? fma(q_reg[i][0], k0, q_reg[i][1] * k1)
                                : 0.0f;
                        }

                        float score[8];
                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {
                            score[i] = simd_sum(dot[i]) * ks;
                            if (params.logit_softcap > 0.0f) {
                                score[i] = safe_tanh(score[i] / params.logit_softcap) * params.logit_softcap;
                            }
                        }

                        ushort v_u16 = reinterpret_cast<const threadgroup ushort*>(s_v_u4)[tok * 32u + lane_id];
                        char2 v2 = as_type<char2>(v_u16);
                        float v0 = float(v2.x);
                        float v1 = float(v2.y);
                        float vs = float(s_vs[tok]);

                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {
                            if (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i])) {
                                float m_new = max(m_i[i], score[i]);
                                float alpha = exp(clamp(m_i[i] - m_new, -80.0f, 0.0f));
                                float beta  = exp(clamp(score[i] - m_new, -80.0f, 0.0f));
                                float beta_v = beta * vs;
                                l_i[i] = fma(l_i[i], alpha, beta);
                                out_acc[i][0] = fma(out_acc[i][0], alpha, beta_v * v0);
                                out_acc[i][1] = fma(out_acc[i][1], alpha, beta_v * v1);
                                m_i[i] = m_new;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (warp_active) {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    if (q_valid[i]) {
                        const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * 64u;
                        const float inv_l = 1.0f / max(l_i[i], 1e-12f);
                        uint out_pair = (uint(f32_to_bf16(out_acc[i][1] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][0] * inv_l));
                        *reinterpret_cast<device uint*>(final_out + qi_base + d0) = out_pair;
                    }
                }
            }
        } else if (D == 128u) {
            const uint d0 = lane_id * 4u;
            float q_reg[8][4];
            float out_acc[8][4];
            float m_i[8];
            float l_i[8];

            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                m_i[i] = -INFINITY;
                l_i[i] = 0.0f;
                #pragma unroll
                for (uint d = 0u; d < 4u; ++d) {
                    out_acc[i][d] = 0.0f;
                    if (warp_active && q_valid[i]) {
                        const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * 128u;
                        q_reg[i][d] = bf16_to_f32(q_in[qi_base + d0 + d]) * params.sm_scale;
                    } else {
                        q_reg[i][d] = 0.0f;
                    }
                }
            }

            for (uint log_blk = 0u; log_blk < total_req_blocks; ++log_blk) {
                if (log_blk * page_tokens > q_max_kv_pos) {
                    break;
                }
                if ((log_blk + 1u) * page_tokens <= min_k_pos_tile) {
                    continue;
                }
                const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
                const uint valid_tokens = min(
                    (log_blk + 1u == total_req_blocks) ? uint(max(last_page_len[q_max_pos], 1)) : page_tokens,
                    16u
                );
                const uint total_u4 = valid_tokens * u4_per_tok;
                const uint blk_base_slot = (phys_blk * page_tokens) * params.num_kv_heads + kv_head;
                const uint tok_slot_stride = params.num_kv_heads;

                for (uint idx = tid; idx < total_u4; idx += threads_in_tgp) {
                    uint tok = idx / u4_per_tok;
                    uint u4_col = idx % u4_per_tok;
                    uint slot_idx = blk_base_slot + tok * tok_slot_stride;
                    s_k_u4[tok * u4_per_tok + u4_col] =
                        reinterpret_cast<device const uint4*>(kv_cache_k_i8 + slot_idx * 128u)[u4_col];
                    s_v_u4[tok * u4_per_tok + u4_col] =
                        reinterpret_cast<device const uint4*>(kv_cache_v_i8 + slot_idx * 128u)[u4_col];
                }
                if (tid < valid_tokens) {
                    uint slot_idx = blk_base_slot + tid * tok_slot_stride;
                    s_ks[tid] = kv_k_scales[slot_idx];
                    s_vs[tid] = kv_v_scales[slot_idx];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (warp_active) {
                    for (uint tok = 0u; tok < valid_tokens; ++tok) {
                        uint token_seq_pos = log_blk * page_tokens + tok;
                        if (token_seq_pos > q_max_kv_pos) {
                            break;
                        }
                        if (token_seq_pos < min_k_pos_tile) {
                            continue;
                        }
                        uint k_u32 = reinterpret_cast<const threadgroup uint*>(s_k_u4)[tok * 32u + lane_id];
                        char4 k4 = as_type<char4>(k_u32);
                        float k0 = float(k4.x);
                        float k1 = float(k4.y);
                        float k2 = float(k4.z);
                        float k3 = float(k4.w);
                        float ks = float(s_ks[tok]);

                        float dot[8];
                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {
                            dot[i] = (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i]))
                                ? fma(q_reg[i][0], k0, fma(q_reg[i][1], k1, fma(q_reg[i][2], k2, q_reg[i][3] * k3)))
                                : 0.0f;
                        }

                        float score[8];
                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {
                            score[i] = simd_sum(dot[i]) * ks;
                            if (params.logit_softcap > 0.0f) {
                                score[i] = safe_tanh(score[i] / params.logit_softcap) * params.logit_softcap;
                            }
                        }

                        uint v_u32 = reinterpret_cast<const threadgroup uint*>(s_v_u4)[tok * 32u + lane_id];
                        char4 v4 = as_type<char4>(v_u32);
                        float v0 = float(v4.x);
                        float v1 = float(v4.y);
                        float v2 = float(v4.z);
                        float v3 = float(v4.w);
                        float vs = float(s_vs[tok]);

                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {
                            if (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i])) {
                                float m_new = max(m_i[i], score[i]);
                                float alpha = exp(clamp(m_i[i] - m_new, -80.0f, 0.0f));
                                float beta  = exp(clamp(score[i] - m_new, -80.0f, 0.0f));
                                float beta_v = beta * vs;
                                l_i[i] = fma(l_i[i], alpha, beta);
                                out_acc[i][0] = fma(out_acc[i][0], alpha, beta_v * v0);
                                out_acc[i][1] = fma(out_acc[i][1], alpha, beta_v * v1);
                                out_acc[i][2] = fma(out_acc[i][2], alpha, beta_v * v2);
                                out_acc[i][3] = fma(out_acc[i][3], alpha, beta_v * v3);
                                m_i[i] = m_new;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (warp_active) {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    if (q_valid[i]) {
                        const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * 128u;
                        const float inv_l = 1.0f / max(l_i[i], 1e-12f);
                        uint out_pair0 = (uint(f32_to_bf16(out_acc[i][1] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][0] * inv_l));
                        uint out_pair1 = (uint(f32_to_bf16(out_acc[i][3] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][2] * inv_l));
                        *reinterpret_cast<device uint2*>(final_out + qi_base + d0) = uint2(out_pair0, out_pair1);
                    }
                }
            }
        } else {
            // D == 256u (b_q == 4u)
            const uint d0 = lane_id * 8u;
            float q_reg[4][8];
            float out_acc[4][8];
            float m_i[4];
            float l_i[4];

            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                m_i[i] = -INFINITY;
                l_i[i] = 0.0f;
                #pragma unroll
                for (uint d = 0u; d < 8u; ++d) {
                    out_acc[i][d] = 0.0f;
                    q_reg[i][d] = (warp_active && q_valid[i])
                        ? (bf16_to_f32(q_in[(q_pos[i] * params.num_q_heads + q_head) * 256u + d0 + d]) * params.sm_scale)
                        : 0.0f;
                }
            }

            for (uint log_blk = 0u; log_blk < total_req_blocks; ++log_blk) {
                if (log_blk * page_tokens > q_max_kv_pos) {
                    break;
                }
                if ((log_blk + 1u) * page_tokens <= min_k_pos_tile) {
                    continue;
                }
                const uint phys_blk = uint(page_indices[req_page_start + int(log_blk)]);
                const uint valid_tokens = min(
                    (log_blk + 1u == total_req_blocks) ? uint(max(last_page_len[q_max_pos], 1)) : page_tokens,
                    16u
                );
                const uint total_u4 = valid_tokens * u4_per_tok;
                const uint blk_base_slot = (phys_blk * page_tokens) * params.num_kv_heads + kv_head;
                const uint tok_slot_stride = params.num_kv_heads;

                for (uint idx = tid; idx < total_u4; idx += threads_in_tgp) {
                    uint tok = idx / u4_per_tok;
                    uint u4_col = idx % u4_per_tok;
                    uint slot_idx = blk_base_slot + tok * tok_slot_stride;
                    s_k_u4[tok * u4_per_tok + u4_col] =
                        reinterpret_cast<device const uint4*>(kv_cache_k_i8 + slot_idx * 256u)[u4_col];
                    s_v_u4[tok * u4_per_tok + u4_col] =
                        reinterpret_cast<device const uint4*>(kv_cache_v_i8 + slot_idx * 256u)[u4_col];
                }
                if (tid < valid_tokens) {
                    uint slot_idx = blk_base_slot + tid * tok_slot_stride;
                    s_ks[tid] = kv_k_scales[slot_idx];
                    s_vs[tid] = kv_v_scales[slot_idx];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (warp_active) {
                    for (uint tok = 0u; tok < valid_tokens; ++tok) {
                        uint token_seq_pos = log_blk * page_tokens + tok;
                        if (token_seq_pos > q_max_kv_pos) {
                            break;
                        }
                        if (token_seq_pos < min_k_pos_tile) {
                            continue;
                        }
                        uint2 k_u2 = reinterpret_cast<const threadgroup uint2*>(s_k_u4)[tok * 32u + lane_id];
                        char4 k_lo = as_type<char4>(k_u2.x);
                        char4 k_hi = as_type<char4>(k_u2.y);
                        float k0 = float(k_lo.x), k1 = float(k_lo.y), k2 = float(k_lo.z), k3 = float(k_lo.w);
                        float k4 = float(k_hi.x), k5 = float(k_hi.y), k6 = float(k_hi.z), k7 = float(k_hi.w);
                        float ks = float(s_ks[tok]);

                        float dot[4];
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            dot[i] = (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i]))
                                ? fma(q_reg[i][0], k0, fma(q_reg[i][1], k1, fma(q_reg[i][2], k2, fma(q_reg[i][3], k3,
                                      fma(q_reg[i][4], k4, fma(q_reg[i][5], k5, fma(q_reg[i][6], k6, q_reg[i][7] * k7)))))))
                                : 0.0f;
                        }

                        float score[4];
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            score[i] = simd_sum(dot[i]) * ks;
                            if (params.logit_softcap > 0.0f) {
                                score[i] = safe_tanh(score[i] / params.logit_softcap) * params.logit_softcap;
                            }
                        }

                        uint2 v_u2 = reinterpret_cast<const threadgroup uint2*>(s_v_u4)[tok * 32u + lane_id];
                        char4 v_lo = as_type<char4>(v_u2.x);
                        char4 v_hi = as_type<char4>(v_u2.y);
                        float v0 = float(v_lo.x), v1 = float(v_lo.y), v2 = float(v_lo.z), v3 = float(v_lo.w);
                        float v4 = float(v_hi.x), v5 = float(v_hi.y), v6 = float(v_hi.z), v7 = float(v_hi.w);
                        float vs = float(s_vs[tok]);

                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            if (q_valid[i] && token_seq_pos <= q_kv_pos[i] && (W == 0u || (token_seq_pos + W) > q_kv_pos[i])) {
                                float m_new = max(m_i[i], score[i]);
                                float alpha = exp(clamp(m_i[i] - m_new, -80.0f, 0.0f));
                                float beta  = exp(clamp(score[i] - m_new, -80.0f, 0.0f));
                                float beta_v = beta * vs;
                                l_i[i] = fma(l_i[i], alpha, beta);
                                out_acc[i][0] = fma(out_acc[i][0], alpha, beta_v * v0);
                                out_acc[i][1] = fma(out_acc[i][1], alpha, beta_v * v1);
                                out_acc[i][2] = fma(out_acc[i][2], alpha, beta_v * v2);
                                out_acc[i][3] = fma(out_acc[i][3], alpha, beta_v * v3);
                                out_acc[i][4] = fma(out_acc[i][4], alpha, beta_v * v4);
                                out_acc[i][5] = fma(out_acc[i][5], alpha, beta_v * v5);
                                out_acc[i][6] = fma(out_acc[i][6], alpha, beta_v * v6);
                                out_acc[i][7] = fma(out_acc[i][7], alpha, beta_v * v7);
                                m_i[i] = m_new;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (warp_active) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    if (q_valid[i]) {
                        const uint qi_base = (q_pos[i] * params.num_q_heads + q_head) * 256u;
                        const float inv_l = 1.0f / max(l_i[i], 1e-12f);
                        uint p0 = (uint(f32_to_bf16(out_acc[i][1] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][0] * inv_l));
                        uint p1 = (uint(f32_to_bf16(out_acc[i][3] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][2] * inv_l));
                        uint p2 = (uint(f32_to_bf16(out_acc[i][5] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][4] * inv_l));
                        uint p3 = (uint(f32_to_bf16(out_acc[i][7] * inv_l)) << 16u) | uint(f32_to_bf16(out_acc[i][6] * inv_l));
                        *reinterpret_cast<device uint4*>(final_out + qi_base + d0) = uint4(p0, p1, p2, p3);
                    }
                }
            }
        }
    } else {
        // Fallback for general D not in {64, 128, 256}
        if (!warp_active) return;
        const uint elems_per_lane = min((D + 31u) / 32u, 8u);
        for (uint i = 0u; i < 4u; ++i) {
            if (!q_valid[i]) break;
            const uint q_pos_single = q_pos[i];
            const uint q_base = (q_pos_single * params.num_q_heads + q_head) * D;
            const int s_page_start = (params.layout_dedup != 0u) ? 0 : page_indptr[q_pos_single];
            const int s_page_end   = page_indptr[q_pos_single + 1];
            const uint s_req_blocks = uint(max(s_page_end - s_page_start, 0));
            const uint s_kv_len = (s_req_blocks > 0u)
                ? ((s_req_blocks - 1u) * page_tokens + uint(max(last_page_len[q_pos_single], 1)))
                : 0u;
            const uint s_kv_pos = (s_kv_len > 0u) ? (s_kv_len - 1u) : 0u;
            const uint s_min_k = (W > 0u && s_kv_pos >= W) ? (s_kv_pos + 1u - W) : 0u;

            float q_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float out_acc_single[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint e = 0u; e < elems_per_lane; ++e) {
                uint d = lane_id + e * 32u;
                if (d < D) q_reg[e] = bf16_to_f32(q_in[q_base + d]) * params.sm_scale;
            }

            float m_i_single = -INFINITY;
            float l_i_single = 0.0f;

            for (uint log_blk = 0u; log_blk < s_req_blocks; ++log_blk) {
                if ((log_blk + 1u) * page_tokens <= s_min_k) {
                    continue;
                }
                const uint phys_blk = uint(page_indices[s_page_start + int(log_blk)]);
                const uint valid_tokens = (log_blk + 1u == s_req_blocks)
                    ? uint(max(last_page_len[q_pos_single], 1))
                    : page_tokens;

                for (uint tok = 0u; tok < valid_tokens; ++tok) {
                    if (log_blk * page_tokens + tok < s_min_k) {
                        continue;
                    }
                    uint head_slot_idx = (phys_blk * page_tokens + tok) * params.num_kv_heads + kv_head;
                    float k_scale = float(kv_k_scales[head_slot_idx]);
                    float v_scale = float(kv_v_scales[head_slot_idx]);
                    uint base = head_slot_idx * D;

                    float dot = 0.0f;
                    for (uint e = 0u; e < elems_per_lane; ++e) {
                        uint d = lane_id + e * 32u;
                        if (d < D) {
                            dot = fma(q_reg[e], float(kv_cache_k_i8[base + d]), dot);
                        }
                    }
                    float score = simd_sum(dot) * k_scale;
                    if (params.logit_softcap > 0.0f) {
                        score = safe_tanh(score / params.logit_softcap) * params.logit_softcap;
                    }
                    float m_new = max(m_i_single, score);
                    float alpha = exp(clamp(m_i_single - m_new, -80.0f, 0.0f));
                    float beta  = exp(clamp(score - m_new, -80.0f, 0.0f));
                    l_i_single = fma(l_i_single, alpha, beta);
                    float beta_v = beta * v_scale;
                    for (uint e = 0u; e < elems_per_lane; ++e) {
                        uint d = lane_id + e * 32u;
                        if (d < D) {
                            out_acc_single[e] = fma(out_acc_single[e], alpha, beta_v * float(kv_cache_v_i8[base + d]));
                        }
                    }
                    m_i_single = m_new;
                }
            }

            const float inv_l = 1.0f / max(l_i_single, 1e-12f);
            for (uint e = 0u; e < elems_per_lane; ++e) {
                uint d = lane_id + e * 32u;
                if (d < D) final_out[q_base + d] = f32_to_bf16(out_acc_single[e] * inv_l);
            }
        }
    }
}
