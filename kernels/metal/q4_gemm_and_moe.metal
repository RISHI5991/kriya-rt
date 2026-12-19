// File: kernels/metal/q4_gemm_and_moe.metal
//! Native Metal 4 Compute Kernels for Vyom:
//! 1. In-kernel Q4_G64 dequantization for M=1 Decode GEMV (memory-bandwidth-bound)
//! 2. Threadgroup-tiled Q4_G64 Prefill GEMM (compute-bound)
//! 3. 100% GPU-Resident MoE Routing (Top-K -> Histogram -> Prefix Scan -> Scatter)
//! 4. PowerInfer-style Sparse-Neuron-Aware GEMV for hot GPU neuron subsets

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_atomic>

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
// 1. Data Structures & In-Register Dequantization Helpers
// ============================================================================

/// 16-byte aligned 32-byte Q4 block containing 64 4-bit nibbles packed into two native 128-bit uint4 vectors.
/// Guarantees 100% coalesced 16-byte memory bus transactions on Apple Silicon unified memory controllers.
struct alignas(16) ScaledAlignedQ4Block {
    uint4 packed_nibbles[2]; // 32 bytes, 16-byte aligned
};

/// 16-byte aligned 64-byte Q8 block containing 64 unsigned 8-bit weights packed into four 128-bit uint4 vectors.
struct alignas(16) ScaledAlignedQ8Block {
    uint4 packed_bytes[4]; // 64 bytes, 16-byte aligned
};

/// Matches `BlockQ4Group64` in `crates/vyom-core/src/tensor.rs` (36 bytes packed).
struct BlockQ4Group64 {
    ushort scale_bf16;
    ushort bias_bf16;
    uchar  qs[32];
};

/// Matches `BlockQ2Group128` in `crates/vyom-core/src/tensor.rs` (36 bytes packed).
struct BlockQ2Group128 {
    ushort scale_bf16;
    ushort bias_bf16;
    uchar  qs[32];
};

/// Matches `BlockQ3Group64` in `crates/vyom-core/src/tensor.rs` (28 bytes packed).
struct BlockQ3Group64 {
    ushort scale_bf16;
    ushort bias_bf16;
    uchar  qs[24];
};

/// Constant kernel dispatch arguments for Linear / MLP projections.
struct GemmParams {
    uint M;              // Number of tokens in batch/chunk (M=1 for decode, M>1 for prefill)
    uint N;              // Output dimension (rows in column-major / row-major weight matrix)
    uint K;              // Input hidden dimension (must be a multiple of 64)
    uint num_k_blocks;   // K / 64
};

/// Constant kernel dispatch arguments for fused QKV linear projections.
struct QkvGemmParams {
    uint M;              // Number of tokens in batch/chunk (M=1 for decode, M>1 for prefill)
    uint K;              // Input hidden dimension (must be a multiple of 64)
    uint num_k_blocks;   // K / 64
    uint q_dim;          // Q projection dimension (num_q_heads * head_dim)
    uint k_dim;          // K projection dimension (num_kv_heads * head_dim)
    uint v_dim;          // V projection dimension (num_kv_heads * head_dim)
    uint has_bias;       // 1 if QKV bias added in-kernel, 0 otherwise
    uint _pad;           // Explicit 32-byte struct alignment
};

/// Constant kernel dispatch arguments for fused Gate+Up MLP linear projections.
struct GateUpGemmParams {
    uint M;                 // Number of tokens in batch/chunk (M=1 for decode, M>1 for prefill)
    uint K;                 // Input hidden dimension (must be a multiple of 64)
    uint num_k_blocks;      // K / 64
    uint intermediate_size; // Intermediate MLP projection dimension
};

/// Constant kernel dispatch arguments for fused Gate+Up+SwiGLU MLP projection.
struct GateUpSwigluGemmParams {
    uint M;                  // Number of tokens in batch/chunk
    uint K;                  // Input hidden dimension (multiple of 64)
    uint num_k_blocks;       // K / 64
    uint intermediate_size;  // Intermediate MLP projection dimension
    uint activation_variant; // 0 = SwiGLU, 1 = GeGLU, 2 = ReLU
    uint _pad[3];            // Explicit 32-byte struct alignment
};

/// Constant kernel dispatch arguments for GPU-resident MoE routing.
struct MoeRouteParams {
    uint num_tokens;         // Number of tokens being routed
    uint num_total_experts;  // Total experts in layer (e.g., 256)
    uint num_active_experts; // Active top-k routed experts per token (e.g., 8)
    uint normalize_weights;  // 1 if top-k probabilities are renormalized
};

/// Converts raw bfloat16 bits (ushort) to 32-bit IEEE 754 float in registers.
inline float bf16_to_f32(ushort bits) {
    uint u32_bits = uint(bits) << 16;
    return as_type<float>(u32_bits);
}

/// Converts 32-bit IEEE 754 float to raw bfloat16 bits (round-to-nearest-even).
inline ushort f32_to_bf16(float val) {
    uint bits = as_type<uint>(val);
    uint lsb = (bits >> 16) & 1u;
    uint rounding_bias = 0x7FFFu + lsb;
    return ushort((bits + rounding_bias) >> 16);
}

/// Evaluates gated activation (0=SwiGLU, 1=GeGLU with overflow-safe tanh clamp, 2=ReLU).
inline float eval_gated_activation(float g, uint act_var) {
    if (act_var == 0u) {
        return g / (1.0f + exp(-g));
    } else if (act_var == 1u) {
        constexpr float SQRT_2_OVER_PI = 0.7978845608f;
        float cubic = fma(0.044715f * g, g * g, g);
        return 0.5f * g * (1.0f + tanh(clamp(SQRT_2_OVER_PI * cubic, -15.0f, 15.0f)));
    }
    return max(g, 0.0f);
}

// ============================================================================
// 2. Decode Path: Memory-Bandwidth-Bound M=1 GEMV Kernel (coalesced vector loads)
// ============================================================================

/// In-register distributive 64-element block dot product for 16-byte aligned weights:
/// sum(w_i * x_i) = scale * sum(q_i * x_i) + bias * sum(x_i)
/// Guarantees 100% coalesced 16-byte vector loads from native uint4 packed_nibbles.
inline float q4_aligned_block_dot_distributive(
    const ScaledAlignedQ4Block blk,
    const ushort2 sb,
    device const ushort* x_ptr
) {
    const float scale = bf16_to_f32(sb.x);
    const float bias  = bf16_to_f32(sb.y);

    const uint4 vec_lo = blk.packed_nibbles[0];
    const uint4 vec_hi = blk.packed_nibbles[1];

    float sum_qx0 = 0.0f;
    float sum_qx1 = 0.0f;
    float sum_x0  = 0.0f;
    float sum_x1  = 0.0f;

    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word = vec_lo[w_i];
        uint x_base = w_i * 8u;
        uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint byte_val = (word >> (b * 8u)) & 0xFFu;
            float q0 = float(byte_val & 0x0Fu);
            float q1 = float(byte_val >> 4u);
            uint x_pair = (b == 0u) ? x_vec.x : ((b == 1u) ? x_vec.y : ((b == 2u) ? x_vec.z : x_vec.w));
            float x0 = as_type<float>((x_pair & 0xFFFFu) << 16u);
            float x1 = as_type<float>(x_pair & 0xFFFF0000u);
            sum_qx0 = fma(q0, x0, sum_qx0);
            sum_qx1 = fma(q1, x1, sum_qx1);
            sum_x0 += x0;
            sum_x1 += x1;
        }
    }

    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word = vec_hi[w_i];
        uint x_base = 32u + w_i * 8u;
        uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint byte_val = (word >> (b * 8u)) & 0xFFu;
            float q0 = float(byte_val & 0x0Fu);
            float q1 = float(byte_val >> 4u);
            uint x_pair = (b == 0u) ? x_vec.x : ((b == 1u) ? x_vec.y : ((b == 2u) ? x_vec.z : x_vec.w));
            float x0 = as_type<float>((x_pair & 0xFFFFu) << 16u);
            float x1 = as_type<float>(x_pair & 0xFFFF0000u);
            sum_qx0 = fma(q0, x0, sum_qx0);
            sum_qx1 = fma(q1, x1, sum_qx1);
            sum_x0 += x0;
            sum_x1 += x1;
        }
    }

    return fma(sum_qx0 + sum_qx1, scale, (sum_x0 + sum_x1) * bias);
}

/// In-register distributive 64-element block dot product computed across TWO rows simultaneously.
inline void q4_aligned_2row_block_dot_distributive(
    const ScaledAlignedQ4Block blk0,
    const ushort2 sb0,
    const ScaledAlignedQ4Block blk1,
    const ushort2 sb1,
    device const ushort* x_ptr,
    thread float& acc0,
    thread float& acc1
) {
    const float scale0 = bf16_to_f32(sb0.x);
    const float bias0  = bf16_to_f32(sb0.y);
    const float scale1 = bf16_to_f32(sb1.x);
    const float bias1  = bf16_to_f32(sb1.y);

    const uint4 vec_lo0 = blk0.packed_nibbles[0];
    const uint4 vec_hi0 = blk0.packed_nibbles[1];
    const uint4 vec_lo1 = blk1.packed_nibbles[0];
    const uint4 vec_hi1 = blk1.packed_nibbles[1];

    float sum_qx0_r0 = 0.0f;
    float sum_qx1_r0 = 0.0f;
    float sum_qx0_r1 = 0.0f;
    float sum_qx1_r1 = 0.0f;
    float sum_x0     = 0.0f;
    float sum_x1     = 0.0f;

    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word0 = vec_lo0[w_i];
        uint word1 = vec_lo1[w_i];
        uint x_base = w_i * 8u;
        uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint b_shift = b * 8u;
            uint byte_val0 = (word0 >> b_shift) & 0xFFu;
            uint byte_val1 = (word1 >> b_shift) & 0xFFu;
            float q0_0 = float(byte_val0 & 0x0Fu);
            float q1_0 = float(byte_val0 >> 4u);
            float q0_1 = float(byte_val1 & 0x0Fu);
            float q1_1 = float(byte_val1 >> 4u);
            uint x_pair = (b == 0u) ? x_vec.x : ((b == 1u) ? x_vec.y : ((b == 2u) ? x_vec.z : x_vec.w));
            float x0 = as_type<float>((x_pair & 0xFFFFu) << 16u);
            float x1 = as_type<float>(x_pair & 0xFFFF0000u);
            sum_qx0_r0 = fma(q0_0, x0, sum_qx0_r0);
            sum_qx1_r0 = fma(q1_0, x1, sum_qx1_r0);
            sum_qx0_r1 = fma(q0_1, x0, sum_qx0_r1);
            sum_qx1_r1 = fma(q1_1, x1, sum_qx1_r1);
            sum_x0 += x0;
            sum_x1 += x1;
        }
    }

    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word0 = vec_hi0[w_i];
        uint word1 = vec_hi1[w_i];
        uint x_base = 32u + w_i * 8u;
        uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint b_shift = b * 8u;
            uint byte_val0 = (word0 >> b_shift) & 0xFFu;
            uint byte_val1 = (word1 >> b_shift) & 0xFFu;
            float q0_0 = float(byte_val0 & 0x0Fu);
            float q1_0 = float(byte_val0 >> 4u);
            float q0_1 = float(byte_val1 & 0x0Fu);
            float q1_1 = float(byte_val1 >> 4u);
            uint x_pair = (b == 0u) ? x_vec.x : ((b == 1u) ? x_vec.y : ((b == 2u) ? x_vec.z : x_vec.w));
            float x0 = as_type<float>((x_pair & 0xFFFFu) << 16u);
            float x1 = as_type<float>(x_pair & 0xFFFF0000u);
            sum_qx0_r0 = fma(q0_0, x0, sum_qx0_r0);
            sum_qx1_r0 = fma(q1_0, x1, sum_qx1_r0);
            sum_qx0_r1 = fma(q0_1, x0, sum_qx0_r1);
            sum_qx1_r1 = fma(q1_1, x1, sum_qx1_r1);
            sum_x0 += x0;
            sum_x1 += x1;
        }
    }

    acc0 += fma(sum_qx0_r0 + sum_qx1_r0, scale0, (sum_x0 + sum_x1) * bias0);
    acc1 += fma(sum_qx0_r1 + sum_qx1_r1, scale1, (sum_x0 + sum_x1) * bias1);
}

/// In-register distributive 64-element block dot product computed across FOUR rows simultaneously.
inline void q4_aligned_4row_block_dot_distributive(
    const ScaledAlignedQ4Block blk0, const ushort2 sb0,
    const ScaledAlignedQ4Block blk1, const ushort2 sb1,
    const ScaledAlignedQ4Block blk2, const ushort2 sb2,
    const ScaledAlignedQ4Block blk3, const ushort2 sb3,
    device const ushort* x_ptr,
    thread float& acc0,
    thread float& acc1,
    thread float& acc2,
    thread float& acc3
) {
    const float scale0 = bf16_to_f32(sb0.x);
    const float bias0  = bf16_to_f32(sb0.y);
    const float scale1 = bf16_to_f32(sb1.x);
    const float bias1  = bf16_to_f32(sb1.y);
    const float scale2 = bf16_to_f32(sb2.x);
    const float bias2  = bf16_to_f32(sb2.y);
    const float scale3 = bf16_to_f32(sb3.x);
    const float bias3  = bf16_to_f32(sb3.y);

    const uint4 vec_lo0 = blk0.packed_nibbles[0];
    const uint4 vec_hi0 = blk0.packed_nibbles[1];
    const uint4 vec_lo1 = blk1.packed_nibbles[0];
    const uint4 vec_hi1 = blk1.packed_nibbles[1];
    const uint4 vec_lo2 = blk2.packed_nibbles[0];
    const uint4 vec_hi2 = blk2.packed_nibbles[1];
    const uint4 vec_lo3 = blk3.packed_nibbles[0];
    const uint4 vec_hi3 = blk3.packed_nibbles[1];

    float sum_qx0_r0 = 0.0f, sum_qx1_r0 = 0.0f;
    float sum_qx0_r1 = 0.0f, sum_qx1_r1 = 0.0f;
    float sum_qx0_r2 = 0.0f, sum_qx1_r2 = 0.0f;
    float sum_qx0_r3 = 0.0f, sum_qx1_r3 = 0.0f;
    float sum_x0     = 0.0f;
    float sum_x1     = 0.0f;

    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word0 = vec_lo0[w_i];
        uint word1 = vec_lo1[w_i];
        uint word2 = vec_lo2[w_i];
        uint word3 = vec_lo3[w_i];
        uint x_base = w_i * 8u;
        uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint b_shift = b * 8u;
            uint byte_val0 = (word0 >> b_shift) & 0xFFu;
            uint byte_val1 = (word1 >> b_shift) & 0xFFu;
            uint byte_val2 = (word2 >> b_shift) & 0xFFu;
            uint byte_val3 = (word3 >> b_shift) & 0xFFu;
            float q0_0 = float(byte_val0 & 0x0Fu);
            float q1_0 = float(byte_val0 >> 4u);
            float q0_1 = float(byte_val1 & 0x0Fu);
            float q1_1 = float(byte_val1 >> 4u);
            float q0_2 = float(byte_val2 & 0x0Fu);
            float q1_2 = float(byte_val2 >> 4u);
            float q0_3 = float(byte_val3 & 0x0Fu);
            float q1_3 = float(byte_val3 >> 4u);
            uint x_pair = (b == 0u) ? x_vec.x : ((b == 1u) ? x_vec.y : ((b == 2u) ? x_vec.z : x_vec.w));
            float x0 = as_type<float>((x_pair & 0xFFFFu) << 16u);
            float x1 = as_type<float>(x_pair & 0xFFFF0000u);
            sum_qx0_r0 = fma(q0_0, x0, sum_qx0_r0);
            sum_qx1_r0 = fma(q1_0, x1, sum_qx1_r0);
            sum_qx0_r1 = fma(q0_1, x0, sum_qx0_r1);
            sum_qx1_r1 = fma(q1_1, x1, sum_qx1_r1);
            sum_qx0_r2 = fma(q0_2, x0, sum_qx0_r2);
            sum_qx1_r2 = fma(q1_2, x1, sum_qx1_r2);
            sum_qx0_r3 = fma(q0_3, x0, sum_qx0_r3);
            sum_qx1_r3 = fma(q1_3, x1, sum_qx1_r3);
            sum_x0 += x0;
            sum_x1 += x1;
        }
    }

    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word0 = vec_hi0[w_i];
        uint word1 = vec_hi1[w_i];
        uint word2 = vec_hi2[w_i];
        uint word3 = vec_hi3[w_i];
        uint x_base = 32u + w_i * 8u;
        uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint b_shift = b * 8u;
            uint byte_val0 = (word0 >> b_shift) & 0xFFu;
            uint byte_val1 = (word1 >> b_shift) & 0xFFu;
            uint byte_val2 = (word2 >> b_shift) & 0xFFu;
            uint byte_val3 = (word3 >> b_shift) & 0xFFu;
            float q0_0 = float(byte_val0 & 0x0Fu);
            float q1_0 = float(byte_val0 >> 4u);
            float q0_1 = float(byte_val1 & 0x0Fu);
            float q1_1 = float(byte_val1 >> 4u);
            float q0_2 = float(byte_val2 & 0x0Fu);
            float q1_2 = float(byte_val2 >> 4u);
            float q0_3 = float(byte_val3 & 0x0Fu);
            float q1_3 = float(byte_val3 >> 4u);
            uint x_pair = (b == 0u) ? x_vec.x : ((b == 1u) ? x_vec.y : ((b == 2u) ? x_vec.z : x_vec.w));
            float x0 = as_type<float>((x_pair & 0xFFFFu) << 16u);
            float x1 = as_type<float>(x_pair & 0xFFFF0000u);
            sum_qx0_r0 = fma(q0_0, x0, sum_qx0_r0);
            sum_qx1_r0 = fma(q1_0, x1, sum_qx1_r0);
            sum_qx0_r1 = fma(q0_1, x0, sum_qx0_r1);
            sum_qx1_r1 = fma(q1_1, x1, sum_qx1_r1);
            sum_qx0_r2 = fma(q0_2, x0, sum_qx0_r2);
            sum_qx1_r2 = fma(q1_2, x1, sum_qx1_r2);
            sum_qx0_r3 = fma(q0_3, x0, sum_qx0_r3);
            sum_qx1_r3 = fma(q1_3, x1, sum_qx1_r3);
            sum_x0 += x0;
            sum_x1 += x1;
        }
    }

    acc0 += fma(sum_qx0_r0 + sum_qx1_r0, scale0, (sum_x0 + sum_x1) * bias0);
    acc1 += fma(sum_qx0_r1 + sum_qx1_r1, scale1, (sum_x0 + sum_x1) * bias1);
    acc2 += fma(sum_qx0_r2 + sum_qx1_r2, scale2, (sum_x0 + sum_x1) * bias2);
    acc3 += fma(sum_qx0_r3 + sum_qx1_r3, scale3, (sum_x0 + sum_x1) * bias3);
}

/// In-register distributive 64-element block dot product:
/// sum(w_i * x_i) = scale * sum(q_i * x_i) + bias * sum(x_i)
/// Computes with 3x fewer floating-point operations and zero data dependency stalls.
inline float q4_g64_block_dot_distributive(
    device const BlockQ4Group64& blk,
    device const ushort* x_ptr
) {
    const float scale = bf16_to_f32(blk.scale_bf16);
    const float bias  = bf16_to_f32(blk.bias_bf16);

    device const packed_uint4* qs_vec = reinterpret_cast<device const packed_uint4*>(blk.qs);
    const uint4 vec_lo = uint4(qs_vec[0]);
    const uint4 vec_hi = uint4(qs_vec[1]);

    float sum_qx0 = 0.0f;
    float sum_qx1 = 0.0f;
    float sum_x0  = 0.0f;
    float sum_x1  = 0.0f;

    // Unroll first 16 bytes (32 elements) from `vec_lo` with 128-bit vectorized activation fetches
    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word = vec_lo[w_i];
        uint x_base = w_i * 8u;
        uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint byte_val = (word >> (b * 8u)) & 0xFFu;
            float q0 = float(byte_val & 0x0Fu);
            float q1 = float(byte_val >> 4u);
            uint x_pair = (b == 0u) ? x_vec.x : ((b == 1u) ? x_vec.y : ((b == 2u) ? x_vec.z : x_vec.w));
            float x0 = as_type<float>((x_pair & 0xFFFFu) << 16u);
            float x1 = as_type<float>(x_pair & 0xFFFF0000u);
            sum_qx0 = fma(q0, x0, sum_qx0);
            sum_qx1 = fma(q1, x1, sum_qx1);
            sum_x0 += x0;
            sum_x1 += x1;
        }
    }

    // Unroll second 16 bytes (32 elements) from `vec_hi` with 128-bit vectorized activation fetches
    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word = vec_hi[w_i];
        uint x_base = 32u + w_i * 8u;
        uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint byte_val = (word >> (b * 8u)) & 0xFFu;
            float q0 = float(byte_val & 0x0Fu);
            float q1 = float(byte_val >> 4u);
            uint x_pair = (b == 0u) ? x_vec.x : ((b == 1u) ? x_vec.y : ((b == 2u) ? x_vec.z : x_vec.w));
            float x0 = as_type<float>((x_pair & 0xFFFFu) << 16u);
            float x1 = as_type<float>(x_pair & 0xFFFF0000u);
            sum_qx0 = fma(q0, x0, sum_qx0);
            sum_qx1 = fma(q1, x1, sum_qx1);
            sum_x0 += x0;
            sum_x1 += x1;
        }
    }

    return fma(sum_qx0 + sum_qx1, scale, (sum_x0 + sum_x1) * bias);
}

/// In-register distributive 128-element block dot product for 2-bit quantization (`BlockQ2Group128`).
/// Computes sum(w_i * x_i) using the distributive identity: scale * sum(q_i * x_i) + bias * sum(x_i).
inline float q2_g128_block_dot_distributive(
    device const BlockQ2Group128& blk,
    device const ushort* x_ptr
) {
    const float scale = bf16_to_f32(blk.scale_bf16);
    const float bias  = bf16_to_f32(blk.bias_bf16);

    device const packed_uint4* qs_vec = reinterpret_cast<device const packed_uint4*>(blk.qs);
    const uint4 vec_lo = uint4(qs_vec[0]); // bytes 0..15 (64 elements)
    const uint4 vec_hi = uint4(qs_vec[1]); // bytes 16..31 (64 elements)

    float sum_qx = 0.0f;
    float sum_x  = 0.0f;

    // First 64 elements (bytes 0..15)
    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word = vec_lo[w_i];
        uint x_base = w_i * 16u;
        uint4 x_vec0 = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        uint4 x_vec1 = *reinterpret_cast<device const uint4*>(x_ptr + x_base + 8u);

        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint byte_val = (word >> (b * 8u)) & 0xFFu;
            float q0 = float(byte_val & 3u);
            float q1 = float((byte_val >> 2u) & 3u);
            float q2 = float((byte_val >> 4u) & 3u);
            float q3 = float((byte_val >> 6u) & 3u);

            uint pair0 = (b == 0u) ? x_vec0.x : ((b == 1u) ? x_vec0.z : ((b == 2u) ? x_vec1.x : x_vec1.z));
            uint pair1 = (b == 0u) ? x_vec0.y : ((b == 1u) ? x_vec0.w : ((b == 2u) ? x_vec1.y : x_vec1.w));

            float x0 = as_type<float>((pair0 & 0xFFFFu) << 16u);
            float x1 = as_type<float>(pair0 & 0xFFFF0000u);
            float x2 = as_type<float>((pair1 & 0xFFFFu) << 16u);
            float x3 = as_type<float>(pair1 & 0xFFFF0000u);

            sum_qx = fma(q0, x0, fma(q1, x1, fma(q2, x2, fma(q3, x3, sum_qx))));
            sum_x += (x0 + x1 + x2 + x3);
        }
    }

    // Second 64 elements (bytes 16..31)
    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word = vec_hi[w_i];
        uint x_base = 64u + w_i * 16u;
        uint4 x_vec0 = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        uint4 x_vec1 = *reinterpret_cast<device const uint4*>(x_ptr + x_base + 8u);

        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint byte_val = (word >> (b * 8u)) & 0xFFu;
            float q0 = float(byte_val & 3u);
            float q1 = float((byte_val >> 2u) & 3u);
            float q2 = float((byte_val >> 4u) & 3u);
            float q3 = float((byte_val >> 6u) & 3u);

            uint pair0 = (b == 0u) ? x_vec0.x : ((b == 1u) ? x_vec0.z : ((b == 2u) ? x_vec1.x : x_vec1.z));
            uint pair1 = (b == 0u) ? x_vec0.y : ((b == 1u) ? x_vec0.w : ((b == 2u) ? x_vec1.y : x_vec1.w));

            float x0 = as_type<float>((pair0 & 0xFFFFu) << 16u);
            float x1 = as_type<float>(pair0 & 0xFFFF0000u);
            float x2 = as_type<float>((pair1 & 0xFFFFu) << 16u);
            float x3 = as_type<float>(pair1 & 0xFFFF0000u);

            sum_qx = fma(q0, x0, fma(q1, x1, fma(q2, x2, fma(q3, x3, sum_qx))));
            sum_x += (x0 + x1 + x2 + x3);
        }
    }

    return fma(sum_qx, scale, sum_x * bias);
}

/// In-register distributive 64-element block dot product for 3-bit quantization (`BlockQ3Group64`).
/// Computes sum(w_i * x_i) using the distributive identity: scale * sum(q_i * x_i) + bias * sum(x_i).
inline float q3_g64_block_dot_distributive(
    device const BlockQ3Group64& blk,
    device const ushort* x_ptr
) {
    const float scale = bf16_to_f32(blk.scale_bf16);
    const float bias  = bf16_to_f32(blk.bias_bf16);

    float sum_qx = 0.0f;
    float sum_x  = 0.0f;

    // 64 elements = 8 groups of 8 elements = 8 triplets of 3 bytes
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        uint b_idx = g * 3u;
        uint b0 = uint(blk.qs[b_idx]);
        uint b1 = uint(blk.qs[b_idx + 1u]);
        uint b2 = uint(blk.qs[b_idx + 2u]);

        float q0 = float(b0 & 0x07u);
        float q1 = float((b0 >> 3u) & 0x07u);
        float q2 = float(((b0 >> 6u) & 0x03u) | ((b1 & 0x01u) << 2u));
        float q3 = float((b1 >> 1u) & 0x07u);
        float q4 = float((b1 >> 4u) & 0x07u);
        float q5 = float(((b1 >> 7u) & 0x01u) | ((b2 & 0x03u) << 1u));
        float q6 = float((b2 >> 2u) & 0x07u);
        float q7 = float((b2 >> 5u) & 0x07u);

        uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr + g * 8u);
        float x0 = as_type<float>((x_vec.x & 0xFFFFu) << 16u);
        float x1 = as_type<float>(x_vec.x & 0xFFFF0000u);
        float x2 = as_type<float>((x_vec.y & 0xFFFFu) << 16u);
        float x3 = as_type<float>(x_vec.y & 0xFFFF0000u);
        float x4 = as_type<float>((x_vec.z & 0xFFFFu) << 16u);
        float x5 = as_type<float>(x_vec.z & 0xFFFF0000u);
        float x6 = as_type<float>((x_vec.w & 0xFFFFu) << 16u);
        float x7 = as_type<float>(x_vec.w & 0xFFFF0000u);

        sum_qx = fma(q0, x0, fma(q1, x1, fma(q2, x2, fma(q3, x3, fma(q4, x4, fma(q5, x5, fma(q6, x6, fma(q7, x7, sum_qx))))))));
        sum_x += ((x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7));
    }

    return fma(sum_qx, scale, sum_x * bias);
}

/// In-register distributive 64-element block dot product computed across TWO rows simultaneously.
/// Shares activation vector load and conversion from DRAM across both rows, cutting activation
/// DRAM memory bandwidth and instruction overhead by 50%.
inline void q4_g64_2row_block_dot_distributive(
    device const BlockQ4Group64& blk0,
    device const BlockQ4Group64& blk1,
    device const ushort* x_ptr,
    thread float& acc0,
    thread float& acc1
) {
    const float scale0 = bf16_to_f32(blk0.scale_bf16);
    const float bias0  = bf16_to_f32(blk0.bias_bf16);
    const float scale1 = bf16_to_f32(blk1.scale_bf16);
    const float bias1  = bf16_to_f32(blk1.bias_bf16);

    device const packed_uint4* qs_vec0 = reinterpret_cast<device const packed_uint4*>(blk0.qs);
    device const packed_uint4* qs_vec1 = reinterpret_cast<device const packed_uint4*>(blk1.qs);

    const uint4 vec_lo0 = uint4(qs_vec0[0]);
    const uint4 vec_hi0 = uint4(qs_vec0[1]);
    const uint4 vec_lo1 = uint4(qs_vec1[0]);
    const uint4 vec_hi1 = uint4(qs_vec1[1]);

    float sum_qx0_r0 = 0.0f;
    float sum_qx1_r0 = 0.0f;
    float sum_qx0_r1 = 0.0f;
    float sum_qx1_r1 = 0.0f;
    float sum_x0     = 0.0f;
    float sum_x1     = 0.0f;

    // Unroll first 16 bytes (32 elements) from vec_lo with 128-bit vectorized activation fetches
    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word0 = vec_lo0[w_i];
        uint word1 = vec_lo1[w_i];
        uint x_base = w_i * 8u;
        uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint b_shift = b * 8u;
            uint byte_val0 = (word0 >> b_shift) & 0xFFu;
            uint byte_val1 = (word1 >> b_shift) & 0xFFu;
            float q0_0 = float(byte_val0 & 0x0Fu);
            float q1_0 = float(byte_val0 >> 4u);
            float q0_1 = float(byte_val1 & 0x0Fu);
            float q1_1 = float(byte_val1 >> 4u);
            uint x_pair = (b == 0u) ? x_vec.x : ((b == 1u) ? x_vec.y : ((b == 2u) ? x_vec.z : x_vec.w));
            float x0 = as_type<float>((x_pair & 0xFFFFu) << 16u);
            float x1 = as_type<float>(x_pair & 0xFFFF0000u);
            sum_qx0_r0 = fma(q0_0, x0, sum_qx0_r0);
            sum_qx1_r0 = fma(q1_0, x1, sum_qx1_r0);
            sum_qx0_r1 = fma(q0_1, x0, sum_qx0_r1);
            sum_qx1_r1 = fma(q1_1, x1, sum_qx1_r1);
            sum_x0 += x0;
            sum_x1 += x1;
        }
    }

    // Unroll second 16 bytes (32 elements) from vec_hi with 128-bit vectorized activation fetches
    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word0 = vec_hi0[w_i];
        uint word1 = vec_hi1[w_i];
        uint x_base = 32u + w_i * 8u;
        uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint b_shift = b * 8u;
            uint byte_val0 = (word0 >> b_shift) & 0xFFu;
            uint byte_val1 = (word1 >> b_shift) & 0xFFu;
            float q0_0 = float(byte_val0 & 0x0Fu);
            float q1_0 = float(byte_val0 >> 4u);
            float q0_1 = float(byte_val1 & 0x0Fu);
            float q1_1 = float(byte_val1 >> 4u);
            uint x_pair = (b == 0u) ? x_vec.x : ((b == 1u) ? x_vec.y : ((b == 2u) ? x_vec.z : x_vec.w));
            float x0 = as_type<float>((x_pair & 0xFFFFu) << 16u);
            float x1 = as_type<float>(x_pair & 0xFFFF0000u);
            sum_qx0_r0 = fma(q0_0, x0, sum_qx0_r0);
            sum_qx1_r0 = fma(q1_0, x1, sum_qx1_r0);
            sum_qx0_r1 = fma(q0_1, x0, sum_qx0_r1);
            sum_qx1_r1 = fma(q1_1, x1, sum_qx1_r1);
            sum_x0 += x0;
            sum_x1 += x1;
        }
    }

    acc0 += fma(sum_qx0_r0 + sum_qx1_r0, scale0, (sum_x0 + sum_x1) * bias0);
    acc1 += fma(sum_qx0_r1 + sum_qx1_r1, scale1, (sum_x0 + sum_x1) * bias1);
}

/// In-register distributive 64-element block dot product computed across FOUR rows simultaneously.
/// Shares activation vector load and conversion from DRAM across all four rows, cutting activation
/// DRAM memory bandwidth and instruction overhead by 75% (4x reduction).
inline void q4_g64_4row_block_dot_distributive(
    device const BlockQ4Group64& blk0,
    device const BlockQ4Group64& blk1,
    device const BlockQ4Group64& blk2,
    device const BlockQ4Group64& blk3,
    device const ushort* x_ptr,
    thread float& acc0,
    thread float& acc1,
    thread float& acc2,
    thread float& acc3
) {
    const float scale0 = bf16_to_f32(blk0.scale_bf16);
    const float bias0  = bf16_to_f32(blk0.bias_bf16);
    const float scale1 = bf16_to_f32(blk1.scale_bf16);
    const float bias1  = bf16_to_f32(blk1.bias_bf16);
    const float scale2 = bf16_to_f32(blk2.scale_bf16);
    const float bias2  = bf16_to_f32(blk2.bias_bf16);
    const float scale3 = bf16_to_f32(blk3.scale_bf16);
    const float bias3  = bf16_to_f32(blk3.bias_bf16);

    device const packed_uint4* qs_vec0 = reinterpret_cast<device const packed_uint4*>(blk0.qs);
    device const packed_uint4* qs_vec1 = reinterpret_cast<device const packed_uint4*>(blk1.qs);
    device const packed_uint4* qs_vec2 = reinterpret_cast<device const packed_uint4*>(blk2.qs);
    device const packed_uint4* qs_vec3 = reinterpret_cast<device const packed_uint4*>(blk3.qs);

    const uint4 vec_lo0 = uint4(qs_vec0[0]);
    const uint4 vec_hi0 = uint4(qs_vec0[1]);
    const uint4 vec_lo1 = uint4(qs_vec1[0]);
    const uint4 vec_hi1 = uint4(qs_vec1[1]);
    const uint4 vec_lo2 = uint4(qs_vec2[0]);
    const uint4 vec_hi2 = uint4(qs_vec2[1]);
    const uint4 vec_lo3 = uint4(qs_vec3[0]);
    const uint4 vec_hi3 = uint4(qs_vec3[1]);

    float sum_qx0_r0 = 0.0f, sum_qx1_r0 = 0.0f;
    float sum_qx0_r1 = 0.0f, sum_qx1_r1 = 0.0f;
    float sum_qx0_r2 = 0.0f, sum_qx1_r2 = 0.0f;
    float sum_qx0_r3 = 0.0f, sum_qx1_r3 = 0.0f;
    float sum_x0     = 0.0f;
    float sum_x1     = 0.0f;

    // Unroll first 16 bytes (32 elements) from vec_lo with 128-bit vectorized activation fetches
    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word0 = vec_lo0[w_i];
        uint word1 = vec_lo1[w_i];
        uint word2 = vec_lo2[w_i];
        uint word3 = vec_lo3[w_i];
        uint x_base = w_i * 8u;
        uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint b_shift = b * 8u;
            uint byte_val0 = (word0 >> b_shift) & 0xFFu;
            uint byte_val1 = (word1 >> b_shift) & 0xFFu;
            uint byte_val2 = (word2 >> b_shift) & 0xFFu;
            uint byte_val3 = (word3 >> b_shift) & 0xFFu;
            float q0_0 = float(byte_val0 & 0x0Fu);
            float q1_0 = float(byte_val0 >> 4u);
            float q0_1 = float(byte_val1 & 0x0Fu);
            float q1_1 = float(byte_val1 >> 4u);
            float q0_2 = float(byte_val2 & 0x0Fu);
            float q1_2 = float(byte_val2 >> 4u);
            float q0_3 = float(byte_val3 & 0x0Fu);
            float q1_3 = float(byte_val3 >> 4u);
            uint x_pair = (b == 0u) ? x_vec.x : ((b == 1u) ? x_vec.y : ((b == 2u) ? x_vec.z : x_vec.w));
            float x0 = as_type<float>((x_pair & 0xFFFFu) << 16u);
            float x1 = as_type<float>(x_pair & 0xFFFF0000u);
            sum_qx0_r0 = fma(q0_0, x0, sum_qx0_r0);
            sum_qx1_r0 = fma(q1_0, x1, sum_qx1_r0);
            sum_qx0_r1 = fma(q0_1, x0, sum_qx0_r1);
            sum_qx1_r1 = fma(q1_1, x1, sum_qx1_r1);
            sum_qx0_r2 = fma(q0_2, x0, sum_qx0_r2);
            sum_qx1_r2 = fma(q1_2, x1, sum_qx1_r2);
            sum_qx0_r3 = fma(q0_3, x0, sum_qx0_r3);
            sum_qx1_r3 = fma(q1_3, x1, sum_qx1_r3);
            sum_x0 += x0;
            sum_x1 += x1;
        }
    }

    // Unroll second 16 bytes (32 elements) from vec_hi with 128-bit vectorized activation fetches
    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        uint word0 = vec_hi0[w_i];
        uint word1 = vec_hi1[w_i];
        uint word2 = vec_hi2[w_i];
        uint word3 = vec_hi3[w_i];
        uint x_base = 32u + w_i * 8u;
        uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr + x_base);
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            uint b_shift = b * 8u;
            uint byte_val0 = (word0 >> b_shift) & 0xFFu;
            uint byte_val1 = (word1 >> b_shift) & 0xFFu;
            uint byte_val2 = (word2 >> b_shift) & 0xFFu;
            uint byte_val3 = (word3 >> b_shift) & 0xFFu;
            float q0_0 = float(byte_val0 & 0x0Fu);
            float q1_0 = float(byte_val0 >> 4u);
            float q0_1 = float(byte_val1 & 0x0Fu);
            float q1_1 = float(byte_val1 >> 4u);
            float q0_2 = float(byte_val2 & 0x0Fu);
            float q1_2 = float(byte_val2 >> 4u);
            float q0_3 = float(byte_val3 & 0x0Fu);
            float q1_3 = float(byte_val3 >> 4u);
            uint x_pair = (b == 0u) ? x_vec.x : ((b == 1u) ? x_vec.y : ((b == 2u) ? x_vec.z : x_vec.w));
            float x0 = as_type<float>((x_pair & 0xFFFFu) << 16u);
            float x1 = as_type<float>(x_pair & 0xFFFF0000u);
            sum_qx0_r0 = fma(q0_0, x0, sum_qx0_r0);
            sum_qx1_r0 = fma(q1_0, x1, sum_qx1_r0);
            sum_qx0_r1 = fma(q0_1, x0, sum_qx0_r1);
            sum_qx1_r1 = fma(q1_1, x1, sum_qx1_r1);
            sum_qx0_r2 = fma(q0_2, x0, sum_qx0_r2);
            sum_qx1_r2 = fma(q1_2, x1, sum_qx1_r2);
            sum_qx0_r3 = fma(q0_3, x0, sum_qx0_r3);
            sum_qx1_r3 = fma(q1_3, x1, sum_qx1_r3);
            sum_x0 += x0;
            sum_x1 += x1;
        }
    }

    acc0 += fma(sum_qx0_r0 + sum_qx1_r0, scale0, (sum_x0 + sum_x1) * bias0);
    acc1 += fma(sum_qx0_r1 + sum_qx1_r1, scale1, (sum_x0 + sum_x1) * bias1);
    acc2 += fma(sum_qx0_r2 + sum_qx1_r2, scale2, (sum_x0 + sum_x1) * bias2);
    acc3 += fma(sum_qx0_r3 + sum_qx1_r3, scale3, (sum_x0 + sum_x1) * bias3);
}

/// 16-Byte Aligned Vector-Coalesced M=1 Decode GEMV Kernel (32 lanes per row, persistent threadgroups).
/// Buffer 0: weights (32B ScaledAlignedQ4Block, align(16))
/// Buffer 1: scales_and_biases (4B ushort2 / half2)
kernel void q4_aligned_decode_gemv(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 3u) / 4u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 4u + simd_id;
        if (row_idx >= params.N) {
            continue;
        }

        device const ScaledAlignedQ4Block* row_blocks = weights + (row_idx * num_blocks);
        device const ushort2* row_sb = scales_and_biases + (row_idx * num_blocks);

        float acc = 0.0f;
        for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
            acc += q4_aligned_block_dot_distributive(row_blocks[blk_idx], row_sb[blk_idx], input_x + (blk_idx * 64u));
        }

        float row_result = simd_sum(acc);
        if (simd_lane == 0u) {
            output_y[row_idx] = f32_to_bf16(row_result);
        }
    }
}

/// 16-Byte Aligned 4-Row Decode GEMV Kernel with Shared Activation Loads.
kernel void q4_aligned_decode_gemv_4row(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 15u) / 16u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint base_row = tile_x * 16u + simd_id * 4u;
        const uint row0 = base_row;
        const uint row1 = base_row + 1u;
        const uint row2 = base_row + 2u;
        const uint row3 = base_row + 3u;

        if (row0 >= params.N) {
            continue;
        }

        device const ScaledAlignedQ4Block* r0_w = weights + (row0 * num_blocks);
        device const ushort2* r0_sb = scales_and_biases + (row0 * num_blocks);

        const bool has_r1 = (row1 < params.N);
        const bool has_r2 = (row2 < params.N);
        const bool has_r3 = (row3 < params.N);

        device const ScaledAlignedQ4Block* r1_w = has_r1 ? weights + (row1 * num_blocks) : r0_w;
        device const ushort2* r1_sb = has_r1 ? scales_and_biases + (row1 * num_blocks) : r0_sb;
        device const ScaledAlignedQ4Block* r2_w = has_r2 ? weights + (row2 * num_blocks) : r0_w;
        device const ushort2* r2_sb = has_r2 ? scales_and_biases + (row2 * num_blocks) : r0_sb;
        device const ScaledAlignedQ4Block* r3_w = has_r3 ? weights + (row3 * num_blocks) : r0_w;
        device const ushort2* r3_sb = has_r3 ? scales_and_biases + (row3 * num_blocks) : r0_sb;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (has_r3) {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                q4_aligned_4row_block_dot_distributive(
                    r0_w[blk_idx], r0_sb[blk_idx],
                    r1_w[blk_idx], r1_sb[blk_idx],
                    r2_w[blk_idx], r2_sb[blk_idx],
                    r3_w[blk_idx], r3_sb[blk_idx],
                    input_x + (blk_idx * 64u),
                    acc0, acc1, acc2, acc3
                );
            }
        } else {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                acc0 += q4_aligned_block_dot_distributive(r0_w[blk_idx], r0_sb[blk_idx], input_x + (blk_idx * 64u));
                if (has_r1) acc1 += q4_aligned_block_dot_distributive(r1_w[blk_idx], r1_sb[blk_idx], input_x + (blk_idx * 64u));
                if (has_r2) acc2 += q4_aligned_block_dot_distributive(r2_w[blk_idx], r2_sb[blk_idx], input_x + (blk_idx * 64u));
            }
        }

        float res0 = simd_sum(acc0);
        float res1 = has_r1 ? simd_sum(acc1) : 0.0f;
        float res2 = has_r2 ? simd_sum(acc2) : 0.0f;
        float res3 = has_r3 ? simd_sum(acc3) : 0.0f;

        if (simd_lane == 0u) {
            output_y[row0] = f32_to_bf16(res0);
            if (has_r1) output_y[row1] = f32_to_bf16(res1);
            if (has_r2) output_y[row2] = f32_to_bf16(res2);
            if (has_r3) output_y[row3] = f32_to_bf16(res3);
        }
    }
}

/// 128-Bit Vector-Coalesced M=1 Decode GEMV Kernel (32 lanes per row, persistent threadgroups).
kernel void q4_g64_decode_gemv(
    device const BlockQ4Group64* weights   [[buffer(0)]],
    device const ushort*         input_x   [[buffer(1)]], // bf16 [1, K]
    device ushort*               output_y  [[buffer(2)]], // bf16 [1, N]
    constant GemmParams&         params    [[buffer(3)]],
    uint3                        tgp_pos   [[threadgroup_position_in_grid]],
    uint3                        grid_dim  [[threadgroups_per_grid]],
    uint                         simd_id   [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 3u) / 4u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 4u + simd_id;
        if (row_idx >= params.N) {
            continue;
        }

        device const BlockQ4Group64* row_blocks = weights + (row_idx * num_blocks);

        float acc = 0.0f;
        for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
            acc += q4_g64_block_dot_distributive(row_blocks[blk_idx], input_x + (blk_idx * 64u));
        }

        float row_result = simd_sum(acc);
        if (simd_lane == 0u) {
            output_y[row_idx] = f32_to_bf16(row_result);
        }
    }
}

/// 2-bit Group-128 Decode GEMV Kernel (persistent threadgroups, 4 rows per threadgroup).
/// Grid: N.div_ceil(4) threadgroups, 128 threads (4 simdgroups * 32 lanes).
kernel void q2_g128_decode_gemv_4row(
    device const BlockQ2Group128* weights   [[buffer(0)]],
    device const ushort*          input_x   [[buffer(1)]], // bf16 [1, K]
    device ushort*                output_y  [[buffer(2)]], // bf16 [1, N]
    constant GemmParams&          params    [[buffer(3)]],
    uint3                         tgp_pos   [[threadgroup_position_in_grid]],
    uint3                         grid_dim  [[threadgroups_per_grid]],
    uint                          simd_id   [[simdgroup_index_in_threadgroup]],
    uint                          simd_lane [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 3u) / 4u;
    const uint num_blocks = params.K / 128u;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 4u + simd_id;
        if (row_idx >= params.N) {
            continue;
        }

        device const BlockQ2Group128* row_blocks = weights + (row_idx * num_blocks);

        float acc = 0.0f;
        for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
            acc += q2_g128_block_dot_distributive(row_blocks[blk_idx], input_x + (blk_idx * 128u));
        }

        float row_result = simd_sum(acc);
        if (simd_lane == 0u) {
            output_y[row_idx] = f32_to_bf16(row_result);
        }
    }
}

/// 3-bit Group-64 Decode GEMV Kernel (persistent threadgroups, 4 rows per threadgroup).
/// Grid: N.div_ceil(4) threadgroups, 128 threads (4 simdgroups * 32 lanes).
kernel void q3_g64_decode_gemv_4row(
    device const BlockQ3Group64* weights   [[buffer(0)]],
    device const ushort*         input_x   [[buffer(1)]], // bf16 [1, K]
    device ushort*               output_y  [[buffer(2)]], // bf16 [1, N]
    constant GemmParams&         params    [[buffer(3)]],
    uint3                        tgp_pos   [[threadgroup_position_in_grid]],
    uint3                        grid_dim  [[threadgroups_per_grid]],
    uint                         simd_id   [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 3u) / 4u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 4u + simd_id;
        if (row_idx >= params.N) {
            continue;
        }

        device const BlockQ3Group64* row_blocks = weights + (row_idx * num_blocks);

        float acc = 0.0f;
        for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
            acc += q3_g64_block_dot_distributive(row_blocks[blk_idx], input_x + (blk_idx * 64u));
        }

        float row_result = simd_sum(acc);
        if (simd_lane == 0u) {
            output_y[row_idx] = f32_to_bf16(row_result);
        }
    }
}

/// Multi-Row Decode GEMV Kernel for small/medium dimensions (num_k_blocks <= 16, persistent threadgroups).
/// Each 32-lane SIMD group computes 2 rows simultaneously (16 threads per row).
/// Grid: N.div_ceil(8) threadgroups, each threadgroup has 128 threads (4 simdgroups * 2 rows = 8 rows).
kernel void q4_g64_decode_gemv_sub16(
    device const BlockQ4Group64* weights   [[buffer(0)]],
    device const ushort*         input_x   [[buffer(1)]], // bf16 [1, K]
    device ushort*               output_y  [[buffer(2)]], // bf16 [1, N]
    constant GemmParams&         params    [[buffer(3)]],
    uint3                        tgp_pos   [[threadgroup_position_in_grid]],
    uint3                        grid_dim  [[threadgroups_per_grid]],
    uint                         simd_id   [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 7u) / 8u;
    const uint num_blocks = params.num_k_blocks;
    const uint sub_group = simd_lane / 16u; // 0 or 1
    const uint sub_lane  = simd_lane % 16u; // 0..15

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 8u + simd_id * 2u + sub_group;
        if (row_idx >= params.N) {
            continue;
        }

        device const BlockQ4Group64* row_blocks = weights + (row_idx * num_blocks);

        float acc = 0.0f;
        for (uint blk_idx = sub_lane; blk_idx < num_blocks; blk_idx += 16u) {
            acc += q4_g64_block_dot_distributive(row_blocks[blk_idx], input_x + (blk_idx * 64u));
        }

        // 16-lane reduction within half-simdgroup
        acc += simd_shuffle_down(acc, 8u);
        acc += simd_shuffle_down(acc, 4u);
        acc += simd_shuffle_down(acc, 2u);
        acc += simd_shuffle_down(acc, 1u);

        if (sub_lane == 0u) {
            output_y[row_idx] = f32_to_bf16(acc);
        }
    }
}

/// Fused Decode GEMV + Residual Accumulate Kernel (M = 1, persistent threadgroups).
/// Projects input_x and adds directly into residual_inout in registers, eliminating
/// the separate residual_add kernel and avoiding extra unified memory roundtrips.
kernel void q4_g64_decode_gemv_accumulate(
    device const BlockQ4Group64* weights        [[buffer(0)]],
    device const ushort*         input_x        [[buffer(1)]], // bf16 [1, K]
    device ushort*               residual_inout [[buffer(2)]], // bf16 [1, N]
    constant GemmParams&         params         [[buffer(3)]],
    uint3                        tgp_pos        [[threadgroup_position_in_grid]],
    uint3                        grid_dim       [[threadgroups_per_grid]],
    uint                         simd_id        [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane      [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 3u) / 4u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 4u + simd_id;
        if (row_idx >= params.N) {
            continue;
        }

        device const BlockQ4Group64* row_blocks = weights + (row_idx * num_blocks);

        float acc = 0.0f;
        for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
            acc += q4_g64_block_dot_distributive(row_blocks[blk_idx], input_x + (blk_idx * 64u));
        }

        float row_result = simd_sum(acc);
        if (simd_lane == 0u) {
            float r = bf16_to_f32(residual_inout[row_idx]);
            residual_inout[row_idx] = f32_to_bf16(row_result + r);
        }
    }
}

/// 16-Lane Sub-Warp Fused Decode GEMV + Residual Accumulate Kernel (M = 1, K <= 1024, persistent threadgroups).
/// Each SIMDgroup of 32 lanes computes TWO rows concurrently (16 lanes per row),
/// doubling occupancy and hardware throughput for hidden sizes <= 1024.
kernel void q4_g64_decode_gemv_accumulate_sub16(
    device const BlockQ4Group64* weights        [[buffer(0)]],
    device const ushort*         input_x        [[buffer(1)]], // bf16 [1, K]
    device ushort*               residual_inout [[buffer(2)]], // bf16 [1, N]
    constant GemmParams&         params         [[buffer(3)]],
    uint3                        tgp_pos        [[threadgroup_position_in_grid]],
    uint3                        grid_dim       [[threadgroups_per_grid]],
    uint                         simd_id        [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane      [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 7u) / 8u;
    const uint num_blocks = params.num_k_blocks;
    const uint sub_id   = simd_lane >> 4u;
    const uint sub_lane = simd_lane & 0x0Fu;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row_idx  = tile_x * 8u + simd_id * 2u + sub_id;
        if (row_idx >= params.N) {
            continue;
        }

        device const BlockQ4Group64* row_blocks = weights + (row_idx * num_blocks);

        float acc = 0.0f;
        for (uint blk_idx = sub_lane; blk_idx < num_blocks; blk_idx += 16u) {
            acc += q4_g64_block_dot_distributive(row_blocks[blk_idx], input_x + (blk_idx * 64u));
        }

        // 16-lane reduction within half-simdgroup
        acc += simd_shuffle_down(acc, 8u);
        acc += simd_shuffle_down(acc, 4u);
        acc += simd_shuffle_down(acc, 2u);
        acc += simd_shuffle_down(acc, 1u);

        if (sub_lane == 0u) {
            float r = bf16_to_f32(residual_inout[row_idx]);
            residual_inout[row_idx] = f32_to_bf16(acc + r);
        }
    }
}

/// 2-Row Distributive M=1 Decode GEMV Kernel (64-element blocks, persistent threadgroups).
/// Each SIMDgroup computes TWO output rows simultaneously using shared activation loads.
/// Dispatched with 128 threads/threadgroup (4 SIMDgroups = 8 rows/threadgroup).
kernel void q4_g64_decode_gemv_2row(
    device const BlockQ4Group64* weights   [[buffer(0)]],
    device const ushort*         input_x   [[buffer(1)]], // bf16 [1, K]
    device ushort*               output_y  [[buffer(2)]], // bf16 [1, N]
    constant GemmParams&         params    [[buffer(3)]],
    uint3                        tgp_pos   [[threadgroup_position_in_grid]],
    uint3                        grid_dim  [[threadgroups_per_grid]],
    uint                         simd_id   [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 7u) / 8u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row0 = tile_x * 8u + simd_id * 2u;
        const uint row1 = row0 + 1u;
        if (row0 >= params.N) {
            continue;
        }

        device const BlockQ4Group64* row0_blocks = weights + (row0 * num_blocks);
        const bool has_row1 = (row1 < params.N);
        device const BlockQ4Group64* row1_blocks = has_row1 ? weights + (row1 * num_blocks) : row0_blocks;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (has_row1) {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                q4_g64_2row_block_dot_distributive(
                    row0_blocks[blk_idx],
                    row1_blocks[blk_idx],
                    input_x + (blk_idx * 64u),
                    acc0,
                    acc1
                );
            }
        } else {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                acc0 += q4_g64_block_dot_distributive(row0_blocks[blk_idx], input_x + (blk_idx * 64u));
            }
        }

        float res0 = simd_sum(acc0);
        float res1 = has_row1 ? simd_sum(acc1) : 0.0f;

        if (simd_lane == 0u) {
            output_y[row0] = f32_to_bf16(res0);
            if (has_row1) {
                output_y[row1] = f32_to_bf16(res1);
            }
        }
    }
}

/// 2-Row Fused Decode GEMV + Residual Accumulate Kernel (M = 1, persistent threadgroups).
/// Each SIMDgroup computes TWO output rows simultaneously using shared activation loads
/// and adds directly into residual_inout in registers.
kernel void q4_g64_decode_gemv_accumulate_2row(
    device const BlockQ4Group64* weights        [[buffer(0)]],
    device const ushort*         input_x        [[buffer(1)]], // bf16 [1, K]
    device ushort*               residual_inout [[buffer(2)]], // bf16 [1, N]
    constant GemmParams&         params         [[buffer(3)]],
    uint3                        tgp_pos        [[threadgroup_position_in_grid]],
    uint3                        grid_dim       [[threadgroups_per_grid]],
    uint                         simd_id        [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane      [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 7u) / 8u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row0 = tile_x * 8u + simd_id * 2u;
        const uint row1 = row0 + 1u;
        if (row0 >= params.N) {
            continue;
        }

        device const BlockQ4Group64* row0_blocks = weights + (row0 * num_blocks);
        const bool has_row1 = (row1 < params.N);
        device const BlockQ4Group64* row1_blocks = has_row1 ? weights + (row1 * num_blocks) : row0_blocks;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (has_row1) {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                q4_g64_2row_block_dot_distributive(
                    row0_blocks[blk_idx],
                    row1_blocks[blk_idx],
                    input_x + (blk_idx * 64u),
                    acc0,
                    acc1
                );
            }
        } else {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                acc0 += q4_g64_block_dot_distributive(row0_blocks[blk_idx], input_x + (blk_idx * 64u));
            }
        }

        float res0 = simd_sum(acc0);
        float res1 = has_row1 ? simd_sum(acc1) : 0.0f;

        if (simd_lane == 0u) {
            float r0 = bf16_to_f32(residual_inout[row0]);
            residual_inout[row0] = f32_to_bf16(res0 + r0);
            if (has_row1) {
                float r1 = bf16_to_f32(residual_inout[row1]);
                residual_inout[row1] = f32_to_bf16(res1 + r1);
            }
        }
    }
}

/// 4-Row Distributive M=1 Decode GEMV Kernel (64-element blocks, persistent threadgroups).
/// Each SIMDgroup computes FOUR output rows simultaneously using shared activation loads.
/// Dispatched with 128 threads/threadgroup (4 SIMDgroups = 16 rows/threadgroup).
kernel void q4_g64_decode_gemv_4row(
    device const BlockQ4Group64* weights   [[buffer(0)]],
    device const ushort*         input_x   [[buffer(1)]], // bf16 [1, K]
    device ushort*               output_y  [[buffer(2)]], // bf16 [1, N]
    constant GemmParams&         params    [[buffer(3)]],
    uint3                        tgp_pos   [[threadgroup_position_in_grid]],
    uint3                        grid_dim  [[threadgroups_per_grid]],
    uint                         simd_id   [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 15u) / 16u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row0 = tile_x * 16u + simd_id * 4u;
        const uint row1 = row0 + 1u;
        const uint row2 = row0 + 2u;
        const uint row3 = row0 + 3u;
        if (row0 >= params.N) {
            continue;
        }

        device const BlockQ4Group64* row0_blocks = weights + (row0 * num_blocks);
        const bool has_row1 = (row1 < params.N);
        const bool has_row2 = (row2 < params.N);
        const bool has_row3 = (row3 < params.N);
        device const BlockQ4Group64* row1_blocks = has_row1 ? weights + (row1 * num_blocks) : row0_blocks;
        device const BlockQ4Group64* row2_blocks = has_row2 ? weights + (row2 * num_blocks) : row0_blocks;
        device const BlockQ4Group64* row3_blocks = has_row3 ? weights + (row3 * num_blocks) : row0_blocks;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (has_row3) {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                q4_g64_4row_block_dot_distributive(
                    row0_blocks[blk_idx],
                    row1_blocks[blk_idx],
                    row2_blocks[blk_idx],
                    row3_blocks[blk_idx],
                    input_x + (blk_idx * 64u),
                    acc0, acc1, acc2, acc3
                );
            }
        } else {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                device const ushort* x_p = input_x + (blk_idx * 64u);
                acc0 += q4_g64_block_dot_distributive(row0_blocks[blk_idx], x_p);
                if (has_row1) acc1 += q4_g64_block_dot_distributive(row1_blocks[blk_idx], x_p);
                if (has_row2) acc2 += q4_g64_block_dot_distributive(row2_blocks[blk_idx], x_p);
            }
        }

        float res0 = simd_sum(acc0);
        float res1 = has_row1 ? simd_sum(acc1) : 0.0f;
        float res2 = has_row2 ? simd_sum(acc2) : 0.0f;
        float res3 = has_row3 ? simd_sum(acc3) : 0.0f;

        if (simd_lane == 0u) {
            output_y[row0] = f32_to_bf16(res0);
            if (has_row1) output_y[row1] = f32_to_bf16(res1);
            if (has_row2) output_y[row2] = f32_to_bf16(res2);
            if (has_row3) output_y[row3] = f32_to_bf16(res3);
        }
    }
}

/// 4-Row Fused Decode GEMV + Residual Accumulate Kernel (M = 1, persistent threadgroups).
/// Each SIMDgroup computes FOUR output rows simultaneously using shared activation loads
/// and adds directly into residual_inout in registers.
kernel void q4_g64_decode_gemv_accumulate_4row(
    device const BlockQ4Group64* weights        [[buffer(0)]],
    device const ushort*         input_x        [[buffer(1)]], // bf16 [1, K]
    device ushort*               residual_inout [[buffer(2)]], // bf16 [1, N]
    constant GemmParams&         params         [[buffer(3)]],
    uint3                        tgp_pos        [[threadgroup_position_in_grid]],
    uint3                        grid_dim       [[threadgroups_per_grid]],
    uint                         simd_id        [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane      [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 15u) / 16u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row0 = tile_x * 16u + simd_id * 4u;
        const uint row1 = row0 + 1u;
        const uint row2 = row0 + 2u;
        const uint row3 = row0 + 3u;
        if (row0 >= params.N) {
            continue;
        }

        device const BlockQ4Group64* row0_blocks = weights + (row0 * num_blocks);
        const bool has_row1 = (row1 < params.N);
        const bool has_row2 = (row2 < params.N);
        const bool has_row3 = (row3 < params.N);
        device const BlockQ4Group64* row1_blocks = has_row1 ? weights + (row1 * num_blocks) : row0_blocks;
        device const BlockQ4Group64* row2_blocks = has_row2 ? weights + (row2 * num_blocks) : row0_blocks;
        device const BlockQ4Group64* row3_blocks = has_row3 ? weights + (row3 * num_blocks) : row0_blocks;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (has_row3) {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                q4_g64_4row_block_dot_distributive(
                    row0_blocks[blk_idx],
                    row1_blocks[blk_idx],
                    row2_blocks[blk_idx],
                    row3_blocks[blk_idx],
                    input_x + (blk_idx * 64u),
                    acc0, acc1, acc2, acc3
                );
            }
        } else {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                device const ushort* x_p = input_x + (blk_idx * 64u);
                acc0 += q4_g64_block_dot_distributive(row0_blocks[blk_idx], x_p);
                if (has_row1) acc1 += q4_g64_block_dot_distributive(row1_blocks[blk_idx], x_p);
                if (has_row2) acc2 += q4_g64_block_dot_distributive(row2_blocks[blk_idx], x_p);
            }
        }

        float res0 = simd_sum(acc0);
        float res1 = has_row1 ? simd_sum(acc1) : 0.0f;
        float res2 = has_row2 ? simd_sum(acc2) : 0.0f;
        float res3 = has_row3 ? simd_sum(acc3) : 0.0f;

        if (simd_lane == 0u) {
            float r0 = bf16_to_f32(residual_inout[row0]);
            residual_inout[row0] = f32_to_bf16(res0 + r0);
            if (has_row1) {
                float r1 = bf16_to_f32(residual_inout[row1]);
                residual_inout[row1] = f32_to_bf16(res1 + r1);
            }
            if (has_row2) {
                float r2 = bf16_to_f32(residual_inout[row2]);
                residual_inout[row2] = f32_to_bf16(res2 + r2);
            }
            if (has_row3) {
                float r3 = bf16_to_f32(residual_inout[row3]);
                residual_inout[row3] = f32_to_bf16(res3 + r3);
            }
        }
    }
}

/// Helper struct capturing QKV row metadata for multi-row decode GEMV.
struct QkvRowMeta {
    device const BlockQ4Group64* row_blocks;
    device ushort* out_ptr;
    uint out_idx;
    device const ushort* bias_ptr;
};

inline QkvRowMeta get_qkv_row_meta(
    uint row_idx,
    constant QkvGemmParams& params,
    device const BlockQ4Group64* q_weights,
    device const BlockQ4Group64* k_weights,
    device const BlockQ4Group64* v_weights,
    device ushort* q_out,
    device ushort* k_out,
    device ushort* v_out,
    device const ushort* q_bias,
    device const ushort* k_bias,
    device const ushort* v_bias
) {
    QkvRowMeta meta;
    if (row_idx < params.q_dim) {
        meta.row_blocks = q_weights + (row_idx * params.num_k_blocks);
        meta.out_ptr = q_out;
        meta.out_idx = row_idx;
        meta.bias_ptr = (params.has_bias != 0u) ? (q_bias + row_idx) : nullptr;
    } else if (row_idx < params.q_dim + params.k_dim) {
        uint k_idx = row_idx - params.q_dim;
        meta.row_blocks = k_weights + (k_idx * params.num_k_blocks);
        meta.out_ptr = k_out;
        meta.out_idx = k_idx;
        meta.bias_ptr = (params.has_bias != 0u) ? (k_bias + k_idx) : nullptr;
    } else {
        uint v_idx = row_idx - (params.q_dim + params.k_dim);
        meta.row_blocks = v_weights + (v_idx * params.num_k_blocks);
        meta.out_ptr = v_out;
        meta.out_idx = v_idx;
        meta.bias_ptr = (params.has_bias != 0u) ? (v_bias + v_idx) : nullptr;
    }
    return meta;
}

/// 16-Byte Aligned Consolidated QKV Decode GEMV Kernel (M = 1, persistent threadgroups).
/// Eliminates 3-buffer branch logic by using direct row indexing into unified QKV buffer:
/// row `r` indexes `weights + r * num_k_blocks` directly.
/// Buffer 0: weights (32B ScaledAlignedQ4Block, align(16))
/// Buffer 1: scales_and_biases (4B ushort2 / half2)
/// Buffer 2: input_x (bf16 [1, K])
/// Buffer 3: q_out (bf16 [1, q_dim])
/// Buffer 4: k_out (bf16 [1, k_dim])
/// Buffer 5: v_out (bf16 [1, v_dim])
/// Buffer 6: qkv_bias (bf16 [q_dim + k_dim + v_dim], optional)
/// Buffer 7: params (QkvGemmParams)
kernel void q4_aligned_decode_qkv_gemv_2row(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     q_out             [[buffer(3)]],
    device ushort*                     k_out             [[buffer(4)]],
    device ushort*                     v_out             [[buffer(5)]],
    device const ushort*               qkv_bias          [[buffer(6)]],
    constant QkvGemmParams&            params            [[buffer(7)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint total_rows = params.q_dim + params.k_dim + params.v_dim;
    const uint total_tiles = (total_rows + 7u) / 8u;
    const uint num_blocks = params.num_k_blocks;
    const bool has_bias = get_fc_has_qkv_bias() || (params.has_bias != 0u);

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row0 = tile_x * 8u + simd_id * 2u;
        const uint row1 = row0 + 1u;
        if (row0 >= total_rows) {
            continue;
        }

        device const ScaledAlignedQ4Block* row0_w = weights + (row0 * num_blocks);
        device const ushort2* row0_sb = scales_and_biases + (row0 * num_blocks);

        const bool has_row1 = (row1 < total_rows);
        device const ScaledAlignedQ4Block* row1_w = has_row1 ? weights + (row1 * num_blocks) : row0_w;
        device const ushort2* row1_sb = has_row1 ? scales_and_biases + (row1 * num_blocks) : row0_sb;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (has_row1) {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                q4_aligned_2row_block_dot_distributive(
                    row0_w[blk_idx], row0_sb[blk_idx],
                    row1_w[blk_idx], row1_sb[blk_idx],
                    input_x + (blk_idx * 64u),
                    acc0, acc1
                );
            }
        } else {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                acc0 += q4_aligned_block_dot_distributive(row0_w[blk_idx], row0_sb[blk_idx], input_x + (blk_idx * 64u));
            }
        }

        float res0 = simd_sum(acc0);
        float res1 = has_row1 ? simd_sum(acc1) : 0.0f;

        if (simd_lane == 0u) {
            if (has_bias && qkv_bias != nullptr) {
                res0 += bf16_to_f32(qkv_bias[row0]);
            }
            if (row0 < params.q_dim) {
                q_out[row0] = f32_to_bf16(res0);
            } else if (row0 < params.q_dim + params.k_dim) {
                k_out[row0 - params.q_dim] = f32_to_bf16(res0);
            } else {
                v_out[row0 - (params.q_dim + params.k_dim)] = f32_to_bf16(res0);
            }

            if (has_row1) {
                if (has_bias && qkv_bias != nullptr) {
                    res1 += bf16_to_f32(qkv_bias[row1]);
                }
                if (row1 < params.q_dim) {
                    q_out[row1] = f32_to_bf16(res1);
                } else if (row1 < params.q_dim + params.k_dim) {
                    k_out[row1 - params.q_dim] = f32_to_bf16(res1);
                } else {
                    v_out[row1 - (params.q_dim + params.k_dim)] = f32_to_bf16(res1);
                }
            }
        }
    }
}

/// 2-Row Distributive Fused QKV Decode GEMV Kernel (M = 1, persistent threadgroups).
/// Each SIMDgroup computes TWO output rows simultaneously using shared activation vector loads,
/// cutting activation DRAM memory traffic and instruction overhead by 50%.
kernel void q4_g64_decode_qkv_gemv_2row(
    device const BlockQ4Group64* q_weights [[buffer(0)]],
    device const BlockQ4Group64* k_weights [[buffer(1)]],
    device const BlockQ4Group64* v_weights [[buffer(2)]],
    device const ushort*         input_x   [[buffer(3)]], // bf16 [1, K]
    device ushort*               q_out     [[buffer(4)]], // bf16 [1, q_dim]
    device ushort*               k_out     [[buffer(5)]], // bf16 [1, k_dim]
    device ushort*               v_out     [[buffer(6)]], // bf16 [1, v_dim]
    device const ushort*         q_bias    [[buffer(7)]], // bf16 [q_dim]
    device const ushort*         k_bias    [[buffer(8)]], // bf16 [k_dim]
    device const ushort*         v_bias    [[buffer(9)]], // bf16 [v_dim]
    constant QkvGemmParams&      params    [[buffer(10)]],
    uint3                        tgp_pos   [[threadgroup_position_in_grid]],
    uint3                        grid_dim  [[threadgroups_per_grid]],
    uint                         simd_id   [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane [[thread_index_in_simdgroup]]
) {
    const uint total_rows = params.q_dim + params.k_dim + params.v_dim;
    const uint total_tiles = (total_rows + 7u) / 8u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row0 = tile_x * 8u + simd_id * 2u;
        const uint row1 = row0 + 1u;
        if (row0 >= total_rows) {
            continue;
        }

        QkvRowMeta meta0 = get_qkv_row_meta(
            row0, params, q_weights, k_weights, v_weights,
            q_out, k_out, v_out, q_bias, k_bias, v_bias
        );
        const bool has_row1 = (row1 < total_rows);
        QkvRowMeta meta1 = has_row1 ? get_qkv_row_meta(
            row1, params, q_weights, k_weights, v_weights,
            q_out, k_out, v_out, q_bias, k_bias, v_bias
        ) : meta0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (has_row1) {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                q4_g64_2row_block_dot_distributive(
                    meta0.row_blocks[blk_idx],
                    meta1.row_blocks[blk_idx],
                    input_x + (blk_idx * 64u),
                    acc0,
                    acc1
                );
            }
        } else {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                acc0 += q4_g64_block_dot_distributive(meta0.row_blocks[blk_idx], input_x + (blk_idx * 64u));
            }
        }

        float res0 = simd_sum(acc0);
        float res1 = has_row1 ? simd_sum(acc1) : 0.0f;

        if (simd_lane == 0u) {
            if (meta0.bias_ptr != nullptr) {
                res0 += bf16_to_f32(*meta0.bias_ptr);
            }
            meta0.out_ptr[meta0.out_idx] = f32_to_bf16(res0);

            if (has_row1) {
                if (meta1.bias_ptr != nullptr) {
                    res1 += bf16_to_f32(*meta1.bias_ptr);
                }
                meta1.out_ptr[meta1.out_idx] = f32_to_bf16(res1);
            }
        }
    }
}

/// Fused QKV Decode GEMV Kernel (M=1, 32 lanes per row, persistent threadgroups).
/// Projects input_x into Q, K, and V buffers in a SINGLE compute dispatch,
/// directly incorporating optional learned QKV bias in registers before unified memory store.
kernel void q4_g64_decode_qkv_gemv(
    device const BlockQ4Group64* q_weights [[buffer(0)]],
    device const BlockQ4Group64* k_weights [[buffer(1)]],
    device const BlockQ4Group64* v_weights [[buffer(2)]],
    device const ushort*         input_x   [[buffer(3)]], // bf16 [1, K]
    device ushort*               q_out     [[buffer(4)]], // bf16 [1, q_dim]
    device ushort*               k_out     [[buffer(5)]], // bf16 [1, k_dim]
    device ushort*               v_out     [[buffer(6)]], // bf16 [1, v_dim]
    device const ushort*         q_bias    [[buffer(7)]], // bf16 [q_dim]
    device const ushort*         k_bias    [[buffer(8)]], // bf16 [k_dim]
    device const ushort*         v_bias    [[buffer(9)]], // bf16 [v_dim]
    constant QkvGemmParams&      params    [[buffer(10)]],
    uint3                        tgp_pos   [[threadgroup_position_in_grid]],
    uint3                        grid_dim  [[threadgroups_per_grid]],
    uint                         simd_id   [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane [[thread_index_in_simdgroup]]
) {
    const uint total_rows = params.q_dim + params.k_dim + params.v_dim;
    const uint total_tiles = (total_rows + 3u) / 4u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 4u + simd_id;
        if (row_idx >= total_rows) {
            continue;
        }

        device const BlockQ4Group64* row_blocks;
        device ushort* out_ptr;
        uint out_idx;
        device const ushort* bias_ptr = nullptr;

        if (row_idx < params.q_dim) {
            row_blocks = q_weights + (row_idx * params.num_k_blocks);
            out_ptr = q_out;
            out_idx = row_idx;
            if (params.has_bias != 0u) {
                bias_ptr = q_bias + row_idx;
            }
        } else if (row_idx < params.q_dim + params.k_dim) {
            uint k_idx = row_idx - params.q_dim;
            row_blocks = k_weights + (k_idx * params.num_k_blocks);
            out_ptr = k_out;
            out_idx = k_idx;
            if (params.has_bias != 0u) {
                bias_ptr = k_bias + k_idx;
            }
        } else {
            uint v_idx = row_idx - (params.q_dim + params.k_dim);
            row_blocks = v_weights + (v_idx * params.num_k_blocks);
            out_ptr = v_out;
            out_idx = v_idx;
            if (params.has_bias != 0u) {
                bias_ptr = v_bias + v_idx;
            }
        }

        float acc = 0.0f;
        for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
            acc += q4_g64_block_dot_distributive(row_blocks[blk_idx], input_x + (blk_idx * 64u));
        }

        float row_result = simd_sum(acc);
        if (simd_lane == 0u) {
            if (bias_ptr != nullptr) {
                row_result += bf16_to_f32(*bias_ptr);
            }
            out_ptr[out_idx] = f32_to_bf16(row_result);
        }
    }
}

/// Multi-Row Fused QKV Decode GEMV Kernel (num_k_blocks <= 16, persistent threadgroups).
/// Each SIMD group computes 2 rows simultaneously (16 threads per row).
/// Grid: total_rows.div_ceil(8) threadgroups of 128 threads.
kernel void q4_g64_decode_qkv_gemv_sub16(
    device const BlockQ4Group64* q_weights [[buffer(0)]],
    device const BlockQ4Group64* k_weights [[buffer(1)]],
    device const BlockQ4Group64* v_weights [[buffer(2)]],
    device const ushort*         input_x   [[buffer(3)]], // bf16 [1, K]
    device ushort*               q_out     [[buffer(4)]], // bf16 [1, q_dim]
    device ushort*               k_out     [[buffer(5)]], // bf16 [1, k_dim]
    device ushort*               v_out     [[buffer(6)]], // bf16 [1, v_dim]
    device const ushort*         q_bias    [[buffer(7)]], // bf16 [q_dim]
    device const ushort*         k_bias    [[buffer(8)]], // bf16 [k_dim]
    device const ushort*         v_bias    [[buffer(9)]], // bf16 [v_dim]
    constant QkvGemmParams&      params    [[buffer(10)]],
    uint3                        tgp_pos   [[threadgroup_position_in_grid]],
    uint3                        grid_dim  [[threadgroups_per_grid]],
    uint                         simd_id   [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane [[thread_index_in_simdgroup]]
) {
    const uint total_rows = params.q_dim + params.k_dim + params.v_dim;
    const uint total_tiles = (total_rows + 7u) / 8u;
    const uint sub_group = simd_lane / 16u;
    const uint sub_lane  = simd_lane % 16u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 8u + simd_id * 2u + sub_group;
        if (row_idx >= total_rows) {
            continue;
        }

        device const BlockQ4Group64* row_blocks;
        device ushort* out_ptr;
        uint out_idx;
        device const ushort* bias_ptr = nullptr;

        if (row_idx < params.q_dim) {
            row_blocks = q_weights + (row_idx * params.num_k_blocks);
            out_ptr = q_out;
            out_idx = row_idx;
            if (params.has_bias != 0u) {
                bias_ptr = q_bias + row_idx;
            }
        } else if (row_idx < params.q_dim + params.k_dim) {
            uint k_idx = row_idx - params.q_dim;
            row_blocks = k_weights + (k_idx * params.num_k_blocks);
            out_ptr = k_out;
            out_idx = k_idx;
            if (params.has_bias != 0u) {
                bias_ptr = k_bias + k_idx;
            }
        } else {
            uint v_idx = row_idx - (params.q_dim + params.k_dim);
            row_blocks = v_weights + (v_idx * params.num_k_blocks);
            out_ptr = v_out;
            out_idx = v_idx;
            if (params.has_bias != 0u) {
                bias_ptr = v_bias + v_idx;
            }
        }

        float acc = 0.0f;
        for (uint blk_idx = sub_lane; blk_idx < num_blocks; blk_idx += 16u) {
            acc += q4_g64_block_dot_distributive(row_blocks[blk_idx], input_x + (blk_idx * 64u));
        }

        acc += simd_shuffle_down(acc, 8u);
        acc += simd_shuffle_down(acc, 4u);
        acc += simd_shuffle_down(acc, 2u);
        acc += simd_shuffle_down(acc, 1u);

        if (sub_lane == 0u) {
            if (bias_ptr != nullptr) {
                acc += bf16_to_f32(*bias_ptr);
            }
            out_ptr[out_idx] = f32_to_bf16(acc);
        }
    }
}

/// Fused Gate+Up Decode GEMV Kernel (M = 1, 32 lanes per row, persistent threadgroups).
kernel void q4_g64_decode_gate_up_gemv(
    device const BlockQ4Group64* gate_weights [[buffer(0)]],
    device const BlockQ4Group64* up_weights   [[buffer(1)]],
    device const ushort*         input_x      [[buffer(2)]], // bf16 [1, K]
    device ushort*               gate_out     [[buffer(3)]], // bf16 [1, intermediate_size]
    device ushort*               up_out       [[buffer(4)]], // bf16 [1, intermediate_size]
    constant GateUpGemmParams&   params       [[buffer(5)]],
    uint3                        tgp_pos      [[threadgroup_position_in_grid]],
    uint3                        grid_dim     [[threadgroups_per_grid]],
    uint                         simd_id      [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane    [[thread_index_in_simdgroup]]
) {
    const uint total_rows = params.intermediate_size * 2u;
    const uint total_tiles = (total_rows + 3u) / 4u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 4u + simd_id;
        if (row_idx >= total_rows) {
            continue;
        }

        device const BlockQ4Group64* row_blocks;
        device ushort* out_ptr;
        uint out_idx;

        if (row_idx < params.intermediate_size) {
            row_blocks = gate_weights + (row_idx * params.num_k_blocks);
            out_ptr = gate_out;
            out_idx = row_idx;
        } else {
            uint u_idx = row_idx - params.intermediate_size;
            row_blocks = up_weights + (u_idx * params.num_k_blocks);
            out_ptr = up_out;
            out_idx = u_idx;
        }

        float acc = 0.0f;
        for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
            acc += q4_g64_block_dot_distributive(row_blocks[blk_idx], input_x + (blk_idx * 64u));
        }

        float row_result = simd_sum(acc);
        if (simd_lane == 0u) {
            out_ptr[out_idx] = f32_to_bf16(row_result);
        }
    }
}

/// Fused Gate+Up+SwiGLU Decode GEMV Kernel (M = 1, 32 lanes per row, persistent threadgroups).
/// Evaluates gate and up projections concurrently in registers and applies the chosen
/// activation (SwiGLU / GeGLU / ReLU) directly before storing to unified memory.
/// Eliminates intermediate DRAM writes and reads for gate and up buffers.
kernel void q4_g64_decode_gate_up_swiglu_gemv(
    device const BlockQ4Group64* gate_weights [[buffer(0)]],
    device const BlockQ4Group64* up_weights   [[buffer(1)]],
    device const ushort*         input_x      [[buffer(2)]], // bf16 [1, K]
    device ushort*               mlp_out      [[buffer(3)]], // bf16 [1, intermediate_size]
    constant GateUpSwigluGemmParams& params   [[buffer(4)]],
    uint3                        tgp_pos      [[threadgroup_position_in_grid]],
    uint3                        grid_dim     [[threadgroups_per_grid]],
    uint                         simd_id      [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane    [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.intermediate_size + 3u) / 4u;
    const uint num_blocks = params.num_k_blocks;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 4u + simd_id;
        if (row_idx >= params.intermediate_size) {
            continue;
        }

        device const BlockQ4Group64* gate_row = gate_weights + (row_idx * num_blocks);
        device const BlockQ4Group64* up_row   = up_weights + (row_idx * num_blocks);

        float acc_gate = 0.0f;
        float acc_up   = 0.0f;
        for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
            q4_g64_2row_block_dot_distributive(
                gate_row[blk_idx],
                up_row[blk_idx],
                input_x + (blk_idx * 64u),
                acc_gate,
                acc_up
            );
        }

        float g = simd_sum(acc_gate);
        float u = simd_sum(acc_up);
        if (simd_lane == 0u) {
            float act_g = eval_gated_activation(g, params.activation_variant);
            mlp_out[row_idx] = f32_to_bf16(act_g * u);
        }
    }
}

/// 16-Byte Aligned 2-Channel Fused Gate+Up+SwiGLU Decode GEMV Kernel (M = 1, persistent threadgroups).
kernel void q4_aligned_decode_gate_up_swiglu_gemv_2chan(
    device const ScaledAlignedQ4Block* gate_weights      [[buffer(0)]],
    device const ushort2*              gate_scales_bias  [[buffer(1)]],
    device const ScaledAlignedQ4Block* up_weights        [[buffer(2)]],
    device const ushort2*              up_scales_bias    [[buffer(3)]],
    device const ushort*               input_x           [[buffer(4)]],
    device ushort*                     mlp_out           [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params            [[buffer(6)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.intermediate_size + 7u) / 8u;
    const uint num_blocks = params.num_k_blocks;
    const uint act_var = (get_fc_activation_variant() != 0u) ? get_fc_activation_variant() : params.activation_variant;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint chan0 = tile_x * 8u + simd_id * 2u;
        const uint chan1 = chan0 + 1u;
        if (chan0 >= params.intermediate_size) {
            continue;
        }

        device const ScaledAlignedQ4Block* gate_row0 = gate_weights + (chan0 * num_blocks);
        device const ushort2*              gate_sb0  = gate_scales_bias + (chan0 * num_blocks);
        device const ScaledAlignedQ4Block* up_row0   = up_weights   + (chan0 * num_blocks);
        device const ushort2*              up_sb0    = up_scales_bias + (chan0 * num_blocks);

        const bool has_chan1 = (chan1 < params.intermediate_size);
        device const ScaledAlignedQ4Block* gate_row1 = has_chan1 ? gate_weights + (chan1 * num_blocks) : gate_row0;
        device const ushort2*              gate_sb1  = has_chan1 ? gate_scales_bias + (chan1 * num_blocks) : gate_sb0;
        device const ScaledAlignedQ4Block* up_row1   = has_chan1 ? up_weights   + (chan1 * num_blocks) : up_row0;
        device const ushort2*              up_sb1    = has_chan1 ? up_scales_bias + (chan1 * num_blocks) : up_sb0;

        float acc_gate0 = 0.0f, acc_up0 = 0.0f;
        float acc_gate1 = 0.0f, acc_up1 = 0.0f;

        if (has_chan1) {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                q4_aligned_4row_block_dot_distributive(
                    gate_row0[blk_idx], gate_sb0[blk_idx],
                    up_row0[blk_idx],   up_sb0[blk_idx],
                    gate_row1[blk_idx], gate_sb1[blk_idx],
                    up_row1[blk_idx],   up_sb1[blk_idx],
                    input_x + (blk_idx * 64u),
                    acc_gate0, acc_up0, acc_gate1, acc_up1
                );
            }
        } else {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                q4_aligned_2row_block_dot_distributive(
                    gate_row0[blk_idx], gate_sb0[blk_idx],
                    up_row0[blk_idx],   up_sb0[blk_idx],
                    input_x + (blk_idx * 64u),
                    acc_gate0, acc_up0
                );
            }
        }

        float g0 = simd_sum(acc_gate0);
        float u0 = simd_sum(acc_up0);
        float g1 = has_chan1 ? simd_sum(acc_gate1) : 0.0f;
        float u1 = has_chan1 ? simd_sum(acc_up1) : 0.0f;

        if (simd_lane == 0u) {
            mlp_out[chan0] = f32_to_bf16(eval_gated_activation(g0, act_var) * u0);
            if (has_chan1) {
                mlp_out[chan1] = f32_to_bf16(eval_gated_activation(g1, act_var) * u1);
            }
        }
    }
}

/// 2-Channel Fused Gate+Up+SwiGLU Decode GEMV Kernel (M = 1, 4 rows per SIMDgroup, persistent threadgroups).
/// Concurrently computes Gate and Up projections for TWO intermediate channels in registers
/// using 4-row distributive dot product, cutting activation DRAM bandwidth by 75%.
/// Eliminates intermediate DRAM writes and reads for both gate and up channels.
kernel void q4_g64_decode_gate_up_swiglu_gemv_2chan(
    device const BlockQ4Group64* gate_weights [[buffer(0)]],
    device const BlockQ4Group64* up_weights   [[buffer(1)]],
    device const ushort*         input_x      [[buffer(2)]], // bf16 [1, K]
    device ushort*               mlp_out      [[buffer(3)]], // bf16 [1, intermediate_size]
    constant GateUpSwigluGemmParams& params   [[buffer(4)]],
    uint3                        tgp_pos      [[threadgroup_position_in_grid]],
    uint3                        grid_dim     [[threadgroups_per_grid]],
    uint                         simd_id      [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane    [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.intermediate_size + 7u) / 8u;
    const uint num_blocks = params.num_k_blocks;
    const uint act_var = (get_fc_activation_variant() != 0u) ? get_fc_activation_variant() : params.activation_variant;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint chan0 = tile_x * 8u + simd_id * 2u;
        const uint chan1 = chan0 + 1u;
        if (chan0 >= params.intermediate_size) {
            continue;
        }

        device const BlockQ4Group64* gate_row0 = gate_weights + (chan0 * num_blocks);
        device const BlockQ4Group64* up_row0   = up_weights   + (chan0 * num_blocks);
        const bool has_chan1 = (chan1 < params.intermediate_size);
        device const BlockQ4Group64* gate_row1 = has_chan1 ? gate_weights + (chan1 * num_blocks) : gate_row0;
        device const BlockQ4Group64* up_row1   = has_chan1 ? up_weights   + (chan1 * num_blocks) : up_row0;

        float acc_gate0 = 0.0f, acc_up0 = 0.0f;
        float acc_gate1 = 0.0f, acc_up1 = 0.0f;

        if (has_chan1) {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                q4_g64_4row_block_dot_distributive(
                    gate_row0[blk_idx],
                    up_row0[blk_idx],
                    gate_row1[blk_idx],
                    up_row1[blk_idx],
                    input_x + (blk_idx * 64u),
                    acc_gate0, acc_up0, acc_gate1, acc_up1
                );
            }
        } else {
            for (uint blk_idx = simd_lane; blk_idx < num_blocks; blk_idx += 32u) {
                q4_g64_2row_block_dot_distributive(
                    gate_row0[blk_idx],
                    up_row0[blk_idx],
                    input_x + (blk_idx * 64u),
                    acc_gate0, acc_up0
                );
            }
        }

        float g0 = simd_sum(acc_gate0);
        float u0 = simd_sum(acc_up0);
        float g1 = has_chan1 ? simd_sum(acc_gate1) : 0.0f;
        float u1 = has_chan1 ? simd_sum(acc_up1) : 0.0f;

        if (simd_lane == 0u) {
            // Channel 0 activation
            mlp_out[chan0] = f32_to_bf16(eval_gated_activation(g0, act_var) * u0);

            // Channel 1 activation
            if (has_chan1) {
                mlp_out[chan1] = f32_to_bf16(eval_gated_activation(g1, act_var) * u1);
            }
        }
    }
}

/// 16-Lane Sub-Warp Fused Gate+Up+SwiGLU Decode GEMV Kernel (M = 1, num_k_blocks <= 16, persistent threadgroups).
/// Each SIMDgroup of 32 lanes computes TWO intermediate channels concurrently (16 lanes per channel).
kernel void q4_g64_decode_gate_up_swiglu_gemv_sub16(
    device const BlockQ4Group64* gate_weights [[buffer(0)]],
    device const BlockQ4Group64* up_weights   [[buffer(1)]],
    device const ushort*         input_x      [[buffer(2)]], // bf16 [1, K]
    device ushort*               mlp_out      [[buffer(3)]], // bf16 [1, intermediate_size]
    constant GateUpSwigluGemmParams& params   [[buffer(4)]],
    uint3                        tgp_pos      [[threadgroup_position_in_grid]],
    uint3                        grid_dim     [[threadgroups_per_grid]],
    uint                         simd_id      [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane    [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.intermediate_size + 7u) / 8u;
    const uint num_blocks = params.num_k_blocks;
    const uint sub_group = simd_lane / 16u; // 0 or 1
    const uint sub_lane  = simd_lane % 16u; // 0..15

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row_idx   = tile_x * 8u + simd_id * 2u + sub_group;
        if (row_idx >= params.intermediate_size) {
            continue;
        }

        device const BlockQ4Group64* gate_row = gate_weights + (row_idx * num_blocks);
        device const BlockQ4Group64* up_row   = up_weights + (row_idx * num_blocks);

        float acc_gate = 0.0f;
        float acc_up   = 0.0f;
        for (uint blk_idx = sub_lane; blk_idx < num_blocks; blk_idx += 16u) {
            q4_g64_2row_block_dot_distributive(
                gate_row[blk_idx],
                up_row[blk_idx],
                input_x + (blk_idx * 64u),
                acc_gate,
                acc_up
            );
        }

        acc_gate += simd_shuffle_down(acc_gate, 8u);
        acc_gate += simd_shuffle_down(acc_gate, 4u);
        acc_gate += simd_shuffle_down(acc_gate, 2u);
        acc_gate += simd_shuffle_down(acc_gate, 1u);

        acc_up += simd_shuffle_down(acc_up, 8u);
        acc_up += simd_shuffle_down(acc_up, 4u);
        acc_up += simd_shuffle_down(acc_up, 2u);
        acc_up += simd_shuffle_down(acc_up, 1u);

        if (sub_lane == 0u) {
            mlp_out[row_idx] = f32_to_bf16(eval_gated_activation(acc_gate, params.activation_variant) * acc_up);
        }
    }
}


// ============================================================================
// 3. Prefill Path: 2D Block-Tiled GEMM (Threadgroup SRAM + FMA)
// ============================================================================

/// Dequantizes 4-bit weight tiles directly inside threadgroup SRAM and computes
/// Y[M, N] = X[M, K] * W^T[N, K] for bounded prefill chunks (e.g., M <= 2048).
///
/// Uses 2D block tiling: each threadgroup (16x16 threads) computes a 16x16 output tile
/// by cooperatively loading activation and weight tiles into SRAM, then accumulating
/// via scalar FMA. Each thread loads 8 elements of X and W tiles (2048/256 = 8).
///
/// Grid: tgp_id.x = N tile index, tgp_id.y = M tile index
kernel void q4_g64_prefill_gemm(
    device const BlockQ4Group64* weights   [[buffer(0)]],
    device const ushort*         input_x   [[buffer(1)]], // bf16 [M, K]
    device ushort*               output_y  [[buffer(2)]], // bf16 [M, N]
    constant GemmParams&         params    [[buffer(3)]],
    uint2                        tgp_id    [[threadgroup_position_in_grid]],
    uint2                        tid       [[thread_position_in_threadgroup]]
) {
    // Tile dimensions: 16 tokens (M) x 16 output channels (N) x 64 inner dim (K=1 block)
    constexpr uint TGP_M  = 16u;
    constexpr uint TGP_N  = 16u;
    constexpr uint TILE_K = 64u;

    threadgroup float x_sram[TGP_M][TILE_K];   // [16, 64] activation tile
    threadgroup float w_sram[TILE_K][TGP_N];   // [64, 16] dequantized weight tile

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint global_m = global_m_base + tid.y;
    const uint global_n = global_n_base + tid.x;

    // Linear thread index within threadgroup (0..255)
    const uint linear_tid = tid.y * TGP_N + tid.x;

    float acc = 0.0f;

    for (uint blk_idx = 0; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base = blk_idx * TILE_K;

        // Cooperatively load X tile [16, 64] into SRAM (bf16 -> f32)
        // 1024 floats / 256 threads = 4 elements/thread via row-major mapping
        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            uint elem_idx = linear_tid * 4 + step;
            if (elem_idx < TGP_M * TILE_K) {
                uint tm = elem_idx / TILE_K;
                uint tk = elem_idx % TILE_K;
                uint gm = global_m_base + tm;
                uint gk = k_base + tk;
                x_sram[tm][tk] = (gm < params.M && gk < params.K)
                    ? bf16_to_f32(input_x[gm * params.K + gk])
                    : 0.0f;
            }
        }

        // Cooperatively dequantize W tile [64, 16] from Q4_G64 into SRAM
        // 1024 float values / 256 threads = 4 values/thread via row-major mapping
        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            uint elem_idx = linear_tid * 4 + step;
            if (elem_idx < TILE_K * TGP_N) {
                uint k = elem_idx / TGP_N;
                uint n = elem_idx % TGP_N;
                uint gn = global_n_base + n;
                if (gn < params.N) {
                    device const BlockQ4Group64& blk = weights[gn * params.num_k_blocks + blk_idx];
                    float scale = bf16_to_f32(blk.scale_bf16);
                    float bias  = bf16_to_f32(blk.bias_bf16);
                    uchar packed = blk.qs[k / 2];
                    float w = (k % 2 == 0)
                        ? fma(float(packed & 0x0Fu), scale, bias)
                        : fma(float(packed >> 4u),   scale, bias);
                    w_sram[k][n] = w;
                } else {
                    w_sram[k][n] = 0.0f;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute inner product across the dequantized tile
        #pragma unroll
        for (uint k = 0; k < TILE_K; ++k) {
            acc = fma(x_sram[tid.y][k], w_sram[k][tid.x], acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (global_m < params.M && global_n < params.N) {
        output_y[global_m * params.N + global_n] = f32_to_bf16(acc);
    }
}

/// Fused QKV Prefill GEMM Kernel (M >= 1).
/// Projects batch/chunk of M tokens into Q, K, and V buffers in a SINGLE compute dispatch,
/// directly incorporating optional learned QKV bias in registers before unified memory store.
/// 2D Block-tiled with SRAM staging: 16 tokens (M) x 16 channels (N) x 64 inner (K).
kernel void q4_g64_prefill_qkv_gemm(
    device const BlockQ4Group64* q_weights [[buffer(0)]],
    device const BlockQ4Group64* k_weights [[buffer(1)]],
    device const BlockQ4Group64* v_weights [[buffer(2)]],
    device const ushort*         input_x   [[buffer(3)]], // bf16 [M, K]
    device ushort*               q_out     [[buffer(4)]], // bf16 [M, q_dim]
    device ushort*               k_out     [[buffer(5)]], // bf16 [M, k_dim]
    device ushort*               v_out     [[buffer(6)]], // bf16 [M, v_dim]
    device const ushort*         q_bias    [[buffer(7)]], // bf16 [q_dim]
    device const ushort*         k_bias    [[buffer(8)]], // bf16 [k_dim]
    device const ushort*         v_bias    [[buffer(9)]], // bf16 [v_dim]
    constant QkvGemmParams&      params    [[buffer(10)]],
    uint2                        tgp_id    [[threadgroup_position_in_grid]],
    uint2                        tid       [[thread_position_in_threadgroup]]
) {
    constexpr uint TGP_M  = 16u;
    constexpr uint TGP_N  = 16u;
    constexpr uint TILE_K = 64u;

    threadgroup float x_sram[TGP_M][TILE_K];   // [16, 64] activation tile
    threadgroup float w_sram[TILE_K][TGP_N];   // [64, 16] dequantized weight tile

    const uint total_n = params.q_dim + params.k_dim + params.v_dim;
    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint global_m = global_m_base + tid.y;
    const uint global_n = global_n_base + tid.x;

    const uint linear_tid = tid.y * TGP_N + tid.x;

    float acc = 0.0f;

    for (uint blk_idx = 0; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base = blk_idx * TILE_K;

        // Cooperatively load X tile [16, 64] into SRAM (bf16 -> f32)
        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            uint elem_idx = linear_tid * 4 + step;
            if (elem_idx < TGP_M * TILE_K) {
                uint tm = elem_idx / TILE_K;
                uint tk = elem_idx % TILE_K;
                uint gm = global_m_base + tm;
                uint gk = k_base + tk;
                x_sram[tm][tk] = (gm < params.M && gk < params.K)
                    ? bf16_to_f32(input_x[gm * params.K + gk])
                    : 0.0f;
            }
        }

        // Cooperatively dequantize W tile [64, 16] from Q/K/V weights into SRAM
        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            uint elem_idx = linear_tid * 4 + step;
            if (elem_idx < TILE_K * TGP_N) {
                uint k = elem_idx / TGP_N;
                uint n = elem_idx % TGP_N;
                uint gn = global_n_base + n;
                if (gn < params.q_dim) {
                    device const BlockQ4Group64& blk = q_weights[gn * params.num_k_blocks + blk_idx];
                    float scale = bf16_to_f32(blk.scale_bf16);
                    float bias  = bf16_to_f32(blk.bias_bf16);
                    uchar packed = blk.qs[k / 2];
                    float w = (k % 2 == 0)
                        ? fma(float(packed & 0x0Fu), scale, bias)
                        : fma(float(packed >> 4u),   scale, bias);
                    w_sram[k][n] = w;
                } else if (gn < params.q_dim + params.k_dim) {
                    uint k_n = gn - params.q_dim;
                    device const BlockQ4Group64& blk = k_weights[k_n * params.num_k_blocks + blk_idx];
                    float scale = bf16_to_f32(blk.scale_bf16);
                    float bias  = bf16_to_f32(blk.bias_bf16);
                    uchar packed = blk.qs[k / 2];
                    float w = (k % 2 == 0)
                        ? fma(float(packed & 0x0Fu), scale, bias)
                        : fma(float(packed >> 4u),   scale, bias);
                    w_sram[k][n] = w;
                } else if (gn < total_n) {
                    uint v_n = gn - (params.q_dim + params.k_dim);
                    device const BlockQ4Group64& blk = v_weights[v_n * params.num_k_blocks + blk_idx];
                    float scale = bf16_to_f32(blk.scale_bf16);
                    float bias  = bf16_to_f32(blk.bias_bf16);
                    uchar packed = blk.qs[k / 2];
                    float w = (k % 2 == 0)
                        ? fma(float(packed & 0x0Fu), scale, bias)
                        : fma(float(packed >> 4u),   scale, bias);
                    w_sram[k][n] = w;
                } else {
                    w_sram[k][n] = 0.0f;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k = 0; k < TILE_K; ++k) {
            acc = fma(x_sram[tid.y][k], w_sram[k][tid.x], acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (global_m < params.M) {
        if (global_n < params.q_dim) {
            float val = acc;
            if (params.has_bias != 0u) {
                val += bf16_to_f32(q_bias[global_n]);
            }
            q_out[global_m * params.q_dim + global_n] = f32_to_bf16(val);
        } else if (global_n < params.q_dim + params.k_dim) {
            uint k_n = global_n - params.q_dim;
            float val = acc;
            if (params.has_bias != 0u) {
                val += bf16_to_f32(k_bias[k_n]);
            }
            k_out[global_m * params.k_dim + k_n] = f32_to_bf16(val);
        } else if (global_n < total_n) {
            uint v_n = global_n - (params.q_dim + params.k_dim);
            float val = acc;
            if (params.has_bias != 0u) {
                val += bf16_to_f32(v_bias[v_n]);
            }
            v_out[global_m * params.v_dim + v_n] = f32_to_bf16(val);
        }
    }
}

/// Fused Gate+Up Prefill GEMM Kernel (M >= 1).
/// Projects batch/chunk of M tokens into Gate and Up buffers in a SINGLE compute dispatch.
kernel void q4_g64_prefill_gate_up_gemm(
    device const BlockQ4Group64* gate_weights [[buffer(0)]],
    device const BlockQ4Group64* up_weights   [[buffer(1)]],
    device const ushort*         input_x      [[buffer(2)]], // bf16 [M, K]
    device ushort*               gate_out     [[buffer(3)]], // bf16 [M, intermediate_size]
    device ushort*               up_out       [[buffer(4)]], // bf16 [M, intermediate_size]
    constant GateUpGemmParams&   params       [[buffer(5)]],
    uint2                        tgp_id       [[threadgroup_position_in_grid]],
    uint2                        tid          [[thread_position_in_threadgroup]]
) {
    constexpr uint TGP_M  = 16u;
    constexpr uint TGP_N  = 16u;
    constexpr uint TILE_K = 64u;

    threadgroup float x_sram[TGP_M][TILE_K];
    threadgroup float w_sram[TILE_K][TGP_N];

    const uint total_n = params.intermediate_size * 2u;
    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint global_m = global_m_base + tid.y;
    const uint global_n = global_n_base + tid.x;

    const uint linear_tid = tid.y * TGP_N + tid.x;

    float acc = 0.0f;

    for (uint blk_idx = 0; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base = blk_idx * TILE_K;

        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            uint elem_idx = linear_tid * 4 + step;
            if (elem_idx < TGP_M * TILE_K) {
                uint tm = elem_idx / TILE_K;
                uint tk = elem_idx % TILE_K;
                uint gm = global_m_base + tm;
                uint gk = k_base + tk;
                x_sram[tm][tk] = (gm < params.M && gk < params.K)
                    ? bf16_to_f32(input_x[gm * params.K + gk])
                    : 0.0f;
            }
        }

        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            uint elem_idx = linear_tid * 4 + step;
            if (elem_idx < TILE_K * TGP_N) {
                uint k = elem_idx / TGP_N;
                uint n = elem_idx % TGP_N;
                uint gn = global_n_base + n;
                if (gn < params.intermediate_size) {
                    device const BlockQ4Group64& blk = gate_weights[gn * params.num_k_blocks + blk_idx];
                    float scale = bf16_to_f32(blk.scale_bf16);
                    float bias  = bf16_to_f32(blk.bias_bf16);
                    uchar packed = blk.qs[k / 2];
                    float w = (k % 2 == 0)
                        ? fma(float(packed & 0x0Fu), scale, bias)
                        : fma(float(packed >> 4u),   scale, bias);
                    w_sram[k][n] = w;
                } else if (gn < total_n) {
                    uint u_n = gn - params.intermediate_size;
                    device const BlockQ4Group64& blk = up_weights[u_n * params.num_k_blocks + blk_idx];
                    float scale = bf16_to_f32(blk.scale_bf16);
                    float bias  = bf16_to_f32(blk.bias_bf16);
                    uchar packed = blk.qs[k / 2];
                    float w = (k % 2 == 0)
                        ? fma(float(packed & 0x0Fu), scale, bias)
                        : fma(float(packed >> 4u),   scale, bias);
                    w_sram[k][n] = w;
                } else {
                    w_sram[k][n] = 0.0f;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k = 0; k < TILE_K; ++k) {
            acc = fma(x_sram[tid.y][k], w_sram[k][tid.x], acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (global_m < params.M) {
        if (global_n < params.intermediate_size) {
            gate_out[global_m * params.intermediate_size + global_n] = f32_to_bf16(acc);
        } else if (global_n < total_n) {
            uint u_n = global_n - params.intermediate_size;
            up_out[global_m * params.intermediate_size + u_n] = f32_to_bf16(acc);
        }
    }
}

// ============================================================================
// 4. 100% GPU-Resident MoE Routing (Zero CPU Synchronization)
// ============================================================================

/// Stage 1 of GPU-resident MoE routing:
/// Computes Softmax + Top-K expert selection per token and atomically increments
/// `expert_counts` in GPU memory so the CPU never inspects routing decisions.
kernel void moe_router_topk_and_histogram(
    device const float*       router_logits      [[buffer(0)]], // [num_tokens, num_total_experts]
    device uint*              selected_experts   [[buffer(1)]], // [num_tokens, num_active_experts]
    device float*             selected_weights   [[buffer(2)]], // [num_tokens, num_active_experts]
    device atomic_uint*       expert_counts      [[buffer(3)]], // [num_total_experts]
    device uint*              token_expert_slot  [[buffer(4)]], // [num_tokens, num_active_experts] intra-expert offset
    constant MoeRouteParams&  params             [[buffer(5)]],
    uint                      token_idx          [[thread_position_in_grid]]
) {
    if (token_idx >= params.num_tokens) {
        return;
    }

    device const float* logits = router_logits + (token_idx * params.num_total_experts);
    const uint E = params.num_total_experts;
    const uint K = min(params.num_active_experts, 16u);

    // Numerically stable softmax denominator over all experts
    float max_logit = -INFINITY;
    for (uint e = 0; e < E; ++e) {
        max_logit = max(max_logit, logits[e]);
    }

    float sum_exp = 0.0f;
    for (uint e = 0; e < E; ++e) {
        sum_exp += exp(logits[e] - max_logit);
    }

    uint  top_idx[16];
    float top_val[16];
    for (uint k = 0; k < K; ++k) {
        top_idx[k] = 0u;
        top_val[k] = -INFINITY;
    }

    // Single-pass register insertion sort for Top-K experts
    for (uint e = 0; e < E; ++e) {
        float prob = exp(logits[e] - max_logit) / sum_exp;
        if (prob > top_val[K - 1u]) {
            top_val[K - 1u] = prob;
            top_idx[K - 1u] = e;
            for (int j = int(K) - 2; j >= 0; --j) {
                if (top_val[j + 1] > top_val[j]) {
                    float tmp_v = top_val[j];
                    top_val[j] = top_val[j + 1];
                    top_val[j + 1] = tmp_v;

                    uint tmp_i = top_idx[j];
                    top_idx[j] = top_idx[j + 1];
                    top_idx[j + 1] = tmp_i;
                } else {
                    break;
                }
            }
        }
    }

    float weight_norm = 0.0f;
    if (params.normalize_weights != 0u) {
        for (uint k = 0; k < K; ++k) {
            weight_norm += top_val[k];
        }
        weight_norm = max(weight_norm, 1e-8f);
    } else {
        weight_norm = 1.0f;
    }

    // Write out Top-K indices/weights and atomically reserve slot inside each expert's bucket
    const uint out_base = token_idx * K;
    for (uint k = 0; k < K; ++k) {
        uint exp_id = top_idx[k];
        selected_experts[out_base + k] = exp_id;
        selected_weights[out_base + k] = top_val[k] / weight_norm;

        uint slot = atomic_fetch_add_explicit(&expert_counts[exp_id], 1u, memory_order_relaxed);
        token_expert_slot[out_base + k] = slot;
    }
}

/// Stage 2 of GPU-resident MoE routing (Tier 6 Item 15 Parallel Prefix Scan):
/// Computes parallel exclusive prefix scan over `expert_counts` using hardware
/// `simd_prefix_exclusive_sum` and `simd_sum` across 32-lane SIMDgroups in threadgroup SRAM,
/// reducing 256 serial scalar iterations to just 8 SIMD cycles (32x speedup).
kernel void moe_router_prefix_scan_and_scatter(
    device const uint*        expert_counts        [[buffer(0)]], // [num_total_experts]
    device uint*              expert_offsets       [[buffer(1)]], // [num_total_experts + 1]
    device const uint*        selected_experts     [[buffer(2)]], // [num_tokens * num_active_experts]
    device const uint*        token_expert_slot    [[buffer(3)]], // [num_tokens * num_active_experts]
    device uint*              scatter_token_map    [[buffer(4)]], // [num_tokens * num_active_experts]
    constant MoeRouteParams&  params               [[buffer(5)]],
    uint                      tid                  [[thread_position_in_grid]],
    uint                      tgp_id               [[threadgroup_position_in_grid]],
    uint                      simd_id              [[simdgroup_index_in_threadgroup]],
    uint                      simd_lane            [[thread_index_in_simdgroup]]
) {
    threadgroup uint tg_offsets[257];

    if (simd_id == 0u) {
        uint running_base = 0u;
        for (uint chunk = 0; chunk < params.num_total_experts; chunk += 32u) {
            uint e = chunk + simd_lane;
            uint val = (e < params.num_total_experts) ? expert_counts[e] : 0u;
            uint off = simd_prefix_exclusive_sum(val) + running_base;
            if (e < params.num_total_experts) {
                tg_offsets[e] = off;
                if (tgp_id == 0u) {
                    expert_offsets[e] = off;
                }
            }
            uint chunk_sum = simd_sum(val);
            running_base += chunk_sum;
        }
        if (simd_lane == 0u) {
            tg_offsets[params.num_total_experts] = running_base;
            if (tgp_id == 0u) {
                expert_offsets[params.num_total_experts] = running_base;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_assignments = params.num_tokens * params.num_active_experts;
    if (tid < total_assignments) {
        uint exp_id = selected_experts[tid];
        uint intra_slot = token_expert_slot[tid];
        uint dst_idx = tg_offsets[exp_id] + intra_slot;
        scatter_token_map[dst_idx] = tid;
    }
}


// ============================================================================
// 6. GPU-Resident Routed Expert Gather-Scatter GEMV (Closes Gap 4)
// ============================================================================

struct RoutedExpertGemvParams {
    uint num_tokens;
    uint num_active_experts; // K (e.g., 8)
    uint out_dim;            // N (intermediate_size or hidden_size)
    uint in_dim;             // K_dim (hidden_size or intermediate_size)
    uint num_k_blocks;       // in_dim / 64
    uint expert_stride_blks; // Blocks per expert matrix: out_dim * num_k_blocks
};

/// Executes gather-scatter GEMV across dynamically routed top-K experts per token
/// using `selected_experts[tok, k]` directly on the GPU with zero CPU readback.
kernel void q4_g64_routed_moe_gemv(
    device const BlockQ4Group64* expert_weights    [[buffer(0)]], // [num_experts, out_dim, num_k_blocks]
    device const ushort*         input_x           [[buffer(1)]], // [num_tokens, K_slots_or_1, in_dim]
    device const uint*           selected_experts  [[buffer(2)]], // [num_tokens, num_active_experts]
    device ushort*               expert_outputs    [[buffer(3)]], // [num_tokens, num_active_experts, out_dim]
    constant RoutedExpertGemvParams& params        [[buffer(4)]],
    constant uint&               input_is_per_slot [[buffer(5)]], // 0 if input is [tok, in_dim], 1 if [tok, k, in_dim]
    uint3                        tgp_pos           [[threadgroup_position_in_grid]],
    uint                         simd_id           [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint row_idx  = tgp_pos.x * 4u + simd_id; // Output row in [0..out_dim)
    const uint slot_idx = tgp_pos.y;                // Active expert slot in [0..K)
    const uint tok_idx  = tgp_pos.z;                // Token index in [0..num_tokens)

    if (row_idx >= params.out_dim || slot_idx >= params.num_active_experts || tok_idx >= params.num_tokens) {
        return;
    }

    const uint assign_idx = tok_idx * params.num_active_experts + slot_idx;
    const uint expert_id  = selected_experts[assign_idx];

    // Offset into the selected expert's weight matrix.
    // expert_id is in [0, num_total_experts). The expert_weights buffer must be
    // allocated with space for all experts (see MetalExecutor::allocate_for_descriptor).
    device const BlockQ4Group64* row_blocks =
        expert_weights + (expert_id * params.expert_stride_blks) + (row_idx * params.num_k_blocks);

    const uint x_offset = (input_is_per_slot != 0u)
        ? (assign_idx * params.in_dim)
        : (tok_idx * params.in_dim);
    device const ushort* x_ptr_base = input_x + x_offset;

    float acc = 0.0f;
    for (uint blk_idx = simd_lane; blk_idx < params.num_k_blocks; blk_idx += 32u) {
        BlockQ4Group64 blk = row_blocks[blk_idx];
        const float scale = bf16_to_f32(blk.scale_bf16);
        const float bias  = bf16_to_f32(blk.bias_bf16);
        device const ushort* x_ptr = x_ptr_base + (blk_idx * 64u);

        float block_sum = 0.0f;
        #pragma unroll
        for (uint byte_i = 0; byte_i < 32u; ++byte_i) {
            uchar packed = blk.qs[byte_i];
            float w0 = fma(float(packed & 0x0Fu), scale, bias);
            float w1 = fma(float(packed >> 4u),   scale, bias);
            block_sum = fma(w0, bf16_to_f32(x_ptr[byte_i * 2u]),     block_sum);
            block_sum = fma(w1, bf16_to_f32(x_ptr[byte_i * 2u + 1u]), block_sum);
        }
        acc += block_sum;
    }

    float row_result = simd_sum(acc);
    if (simd_lane == 0u) {
        expert_outputs[assign_idx * params.out_dim + row_idx] = f32_to_bf16(row_result);
    }
}

// ============================================================================
// 7. Adaptive Multi-Tile Dispatch: TGP_M = 64 Long Context Prefill Kernels (M >= 64, TGP_N = 32)
// ============================================================================
// 1. 64x32 output tile per threadgroup (2x2 outer product tile per SIMDgroup with 4x operand reuse)
// 2. 20.5 KB threadgroup SRAM: strictly <= 32 KB GPU hardware limit on all Apple Silicon
// 3. 256 threads (8 SIMDgroups) with 128-bit vectorized activation loading (uint4 pairs)
// 4. Halves dispatched threadgroups and DRAM activation re-reads vs TGP_N = 16

kernel void q4_g64_batched_simdgroup_gemm_m64(
    device const BlockQ4Group64* weights   [[buffer(0)]],
    device const ushort*         input_x   [[buffer(1)]], // bf16 [M, K]
    device ushort*               output_y  [[buffer(2)]], // bf16 [M, N]
    constant GemmParams&         params    [[buffer(3)]],
    uint2                        tgp_id    [[threadgroup_position_in_grid]],
    uint                         simd_id   [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M  = 64u;
    constexpr uint TGP_N  = 32u;
    constexpr uint TILE_K = 64u;
    constexpr uint STRIDE_K = 68u; // Bank padding: 68 * 2 = 136 bytes eliminates 32-way L1 bank conflict

    threadgroup half  x_tile[TGP_M][STRIDE_K];  // [64, 68] = 8.5 KB
    threadgroup half  w_tile[TILE_K][TGP_N];    // [64, 32] = 4.0 KB
    threadgroup float out_tile[TGP_M][TGP_N];   // [64, 32] = 8.0 KB

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid = simd_id * 32u + simd_lane;

    // 8 SIMDgroups map to a 4x2 grid of 16x16 output tiles:
    // simd_id / 2: 0, 1, 2, 3 -> m_sub: 0, 16, 32, 48
    // simd_id % 2: 0, 1       -> n_sub: 0, 16
    const uint m_sub = (simd_id / 2u) * 16u;
    const uint n_sub = (simd_id % 2u) * 16u;

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk_idx = 0; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base = blk_idx * TILE_K;

        // Cooperatively load X tile [64, 64] using all 256 threads (16 elements per thread)
        const uint tm_base = linear_tid >> 2u;        // 0..63
        const uint tk_base = (linear_tid & 3u) * 16u; // 0, 16, 32, 48
        const uint gm = global_m_base + tm_base;
        const uint gk_base = k_base + tk_base;

        if (gm < params.M && gk_base + 15u < params.K) {
            uint4 x_raw0 = *reinterpret_cast<device const uint4*>(input_x + gm * params.K + gk_base);
            uint4 x_raw1 = *reinterpret_cast<device const uint4*>(input_x + gm * params.K + gk_base + 8u);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint pair0 = (w == 0u) ? x_raw0.x : ((w == 1u) ? x_raw0.y : ((w == 2u) ? x_raw0.z : x_raw0.w));
                uint pair1 = (w == 0u) ? x_raw1.x : ((w == 1u) ? x_raw1.y : ((w == 2u) ? x_raw1.z : x_raw1.w));
                float f0 = as_type<float>((pair0 & 0xFFFFu) << 16u);
                float f1 = as_type<float>(pair0 & 0xFFFF0000u);
                float f2 = as_type<float>((pair1 & 0xFFFFu) << 16u);
                float f3 = as_type<float>(pair1 & 0xFFFF0000u);
                x_tile[tm_base][tk_base + w * 2u]          = half(f0);
                x_tile[tm_base][tk_base + w * 2u + 1u]     = half(f1);
                x_tile[tm_base][tk_base + 8u + w * 2u]     = half(f2);
                x_tile[tm_base][tk_base + 8u + w * 2u + 1u] = half(f3);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint gk = gk_base + i;
                x_tile[tm_base][tk_base + i] = (gm < params.M && gk < params.K)
                    ? half(bf16_to_f32(input_x[gm * params.K + gk]))
                    : 0.0h;
            }
        }

        // Cooperatively load and dequantize W tile [64, 32] using all 256 threads (8 elements per thread)
        const uint col_n = linear_tid >> 3u;      // 0..31
        const uint sub_k = linear_tid & 7u;       // 0..7
        const uint gn    = global_n_base + col_n;

        if (gn < params.N) {
            device const BlockQ4Group64& blk = weights[gn * params.num_k_blocks + blk_idx];
            uint sb_raw = *reinterpret_cast<device const uint*>(&blk);
            float scale = as_type<float>((sb_raw & 0xFFFFu) << 16u);
            float bias  = as_type<float>(sb_raw & 0xFFFF0000u);

            uint byte_start = sub_k * 4u;
            uint q_words = *reinterpret_cast<device const uint*>(blk.qs + byte_start);

            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                uchar packed = uchar((q_words >> (b * 8u)) & 0xFFu);
                float w0 = fma(float(packed & 0x0Fu), scale, bias);
                float w1 = fma(float(packed >> 4u),   scale, bias);
                uint k0 = (byte_start + b) * 2u;
                w_tile[k0][col_n]      = half(w0);
                w_tile[k0 + 1u][col_n] = half(w1);
            }
        } else {
            uint k_start = sub_k * 8u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                w_tile[k_start + i][col_n] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hardware matrix multiply-accumulate across 16x16 output tile per SIMDgroup:
        // Reuses each activation matrix twice and each weight matrix twice.
        #pragma unroll
        for (uint k_step = 0; k_step < 8; ++k_step) {
            simdgroup_matrix<half, 8, 8> b_mat0;
            simdgroup_matrix<half, 8, 8> b_mat1;
            simdgroup_load(b_mat0, &w_tile[k_step * 8u][n_sub], TGP_N);
            simdgroup_load(b_mat1, &w_tile[k_step * 8u][n_sub + 8u], TGP_N);

            simdgroup_matrix<half, 8, 8> a_mat0;
            simdgroup_matrix<half, 8, 8> a_mat1;
            simdgroup_load(a_mat0, &x_tile[m_sub][k_step * 8u], STRIDE_K);
            simdgroup_load(a_mat1, &x_tile[m_sub + 8u][k_step * 8u], STRIDE_K);

            simdgroup_multiply_accumulate(acc00, a_mat0, b_mat0, acc00);
            simdgroup_multiply_accumulate(acc01, a_mat0, b_mat1, acc01);
            simdgroup_multiply_accumulate(acc10, a_mat1, b_mat0, acc10);
            simdgroup_multiply_accumulate(acc11, a_mat1, b_mat1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &out_tile[m_sub][n_sub], TGP_N);
    simdgroup_store(acc01, &out_tile[m_sub][n_sub + 8u], TGP_N);
    simdgroup_store(acc10, &out_tile[m_sub + 8u][n_sub], TGP_N);
    simdgroup_store(acc11, &out_tile[m_sub + 8u][n_sub + 8u], TGP_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint step = 0; step < 8; ++step) {
        uint elem = linear_tid * 8u + step;
        if (elem < TGP_M * TGP_N) {
            uint tm = elem / TGP_N;
            uint tn = elem % TGP_N;
            uint gm = global_m_base + tm;
            uint gn = global_n_base + tn;
            if (gm < params.M && gn < params.N) {
                output_y[gm * params.N + gn] = f32_to_bf16(out_tile[tm][tn]);
            }
        }
    }
}

kernel void q4_g64_batched_simdgroup_qkv_gemm_m64(
    device const BlockQ4Group64* q_weights [[buffer(0)]],
    device const BlockQ4Group64* k_weights [[buffer(1)]],
    device const BlockQ4Group64* v_weights [[buffer(2)]],
    device const ushort*         input_x   [[buffer(3)]], // bf16 [M, K]
    device ushort*               q_out     [[buffer(4)]], // bf16 [M, q_dim]
    device ushort*               k_out     [[buffer(5)]], // bf16 [M, k_dim]
    device ushort*               v_out     [[buffer(6)]], // bf16 [M, v_dim]
    device const ushort*         q_bias    [[buffer(7)]], // bf16 [q_dim]
    device const ushort*         k_bias    [[buffer(8)]], // bf16 [k_dim]
    device const ushort*         v_bias    [[buffer(9)]], // bf16 [v_dim]
    constant QkvGemmParams&      params    [[buffer(10)]],
    uint2                        tgp_id    [[threadgroup_position_in_grid]],
    uint                         simd_id   [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M  = 64u;
    constexpr uint TGP_N  = 32u;
    constexpr uint TILE_K = 64u;
    constexpr uint STRIDE_K = 68u; // Bank padding: 68 * 2 = 136 bytes eliminates 32-way L1 bank conflict

    threadgroup half  x_tile[TGP_M][STRIDE_K];
    threadgroup half  w_tile[TILE_K][TGP_N];
    threadgroup float out_tile[TGP_M][TGP_N];

    const uint total_n = params.q_dim + params.k_dim + params.v_dim;
    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid = simd_id * 32u + simd_lane;

    const uint m_sub = (simd_id / 2u) * 16u;
    const uint n_sub = (simd_id % 2u) * 16u;

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk_idx = 0; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base = blk_idx * TILE_K;

        const uint tm_base = linear_tid >> 2u;
        const uint tk_base = (linear_tid & 3u) * 16u;
        const uint gm = global_m_base + tm_base;
        const uint gk_base = k_base + tk_base;

        if (gm < params.M && gk_base + 15u < params.K) {
            uint4 x_raw0 = *reinterpret_cast<device const uint4*>(input_x + gm * params.K + gk_base);
            uint4 x_raw1 = *reinterpret_cast<device const uint4*>(input_x + gm * params.K + gk_base + 8u);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint pair0 = (w == 0u) ? x_raw0.x : ((w == 1u) ? x_raw0.y : ((w == 2u) ? x_raw0.z : x_raw0.w));
                uint pair1 = (w == 0u) ? x_raw1.x : ((w == 1u) ? x_raw1.y : ((w == 2u) ? x_raw1.z : x_raw1.w));
                float f0 = as_type<float>((pair0 & 0xFFFFu) << 16u);
                float f1 = as_type<float>(pair0 & 0xFFFF0000u);
                float f2 = as_type<float>((pair1 & 0xFFFFu) << 16u);
                float f3 = as_type<float>(pair1 & 0xFFFF0000u);
                x_tile[tm_base][tk_base + w * 2u]          = half(f0);
                x_tile[tm_base][tk_base + w * 2u + 1u]     = half(f1);
                x_tile[tm_base][tk_base + 8u + w * 2u]     = half(f2);
                x_tile[tm_base][tk_base + 8u + w * 2u + 1u] = half(f3);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint gk = gk_base + i;
                x_tile[tm_base][tk_base + i] = (gm < params.M && gk < params.K)
                    ? half(bf16_to_f32(input_x[gm * params.K + gk]))
                    : 0.0h;
            }
        }

        const uint col_n = linear_tid >> 3u;
        const uint sub_k = linear_tid & 7u;
        const uint gn    = global_n_base + col_n;

        if (gn < total_n) {
            device const BlockQ4Group64* target_weights;
            uint local_col;

            if (gn < params.q_dim) {
                target_weights = q_weights;
                local_col = gn;
            } else if (gn < params.q_dim + params.k_dim) {
                target_weights = k_weights;
                local_col = gn - params.q_dim;
            } else {
                target_weights = v_weights;
                local_col = gn - params.q_dim - params.k_dim;
            }

            device const BlockQ4Group64& blk = target_weights[local_col * params.num_k_blocks + blk_idx];
            uint sb_raw = *reinterpret_cast<device const uint*>(&blk);
            float scale = as_type<float>((sb_raw & 0xFFFFu) << 16u);
            float bias  = as_type<float>(sb_raw & 0xFFFF0000u);

            uint byte_start = sub_k * 4u;
            uint q_words = *reinterpret_cast<device const uint*>(blk.qs + byte_start);

            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                uchar packed = uchar((q_words >> (b * 8u)) & 0xFFu);
                float w0 = fma(float(packed & 0x0Fu), scale, bias);
                float w1 = fma(float(packed >> 4u),   scale, bias);
                uint k0 = (byte_start + b) * 2u;
                w_tile[k0][col_n]      = half(w0);
                w_tile[k0 + 1u][col_n] = half(w1);
            }
        } else {
            uint k_start = sub_k * 8u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                w_tile[k_start + i][col_n] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k_step = 0; k_step < 8; ++k_step) {
            simdgroup_matrix<half, 8, 8> b_mat0;
            simdgroup_matrix<half, 8, 8> b_mat1;
            simdgroup_load(b_mat0, &w_tile[k_step * 8u][n_sub], TGP_N);
            simdgroup_load(b_mat1, &w_tile[k_step * 8u][n_sub + 8u], TGP_N);

            simdgroup_matrix<half, 8, 8> a_mat0;
            simdgroup_matrix<half, 8, 8> a_mat1;
            simdgroup_load(a_mat0, &x_tile[m_sub][k_step * 8u], STRIDE_K);
            simdgroup_load(a_mat1, &x_tile[m_sub + 8u][k_step * 8u], STRIDE_K);

            simdgroup_multiply_accumulate(acc00, a_mat0, b_mat0, acc00);
            simdgroup_multiply_accumulate(acc01, a_mat0, b_mat1, acc01);
            simdgroup_multiply_accumulate(acc10, a_mat1, b_mat0, acc10);
            simdgroup_multiply_accumulate(acc11, a_mat1, b_mat1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &out_tile[m_sub][n_sub], TGP_N);
    simdgroup_store(acc01, &out_tile[m_sub][n_sub + 8u], TGP_N);
    simdgroup_store(acc10, &out_tile[m_sub + 8u][n_sub], TGP_N);
    simdgroup_store(acc11, &out_tile[m_sub + 8u][n_sub + 8u], TGP_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint step = 0; step < 8; ++step) {
        uint elem = linear_tid * 8u + step;
        if (elem < TGP_M * TGP_N) {
            uint tm = elem / TGP_N;
            uint tn = elem % TGP_N;
            uint gm = global_m_base + tm;
            uint gn = global_n_base + tn;
            if (gm < params.M) {
                if (gn < params.q_dim) {
                    float bias = (params.has_bias != 0u && q_bias != nullptr) ? bf16_to_f32(q_bias[gn]) : 0.0f;
                    q_out[gm * params.q_dim + gn] = f32_to_bf16(out_tile[tm][tn] + bias);
                } else if (gn < params.q_dim + params.k_dim) {
                    uint k_idx = gn - params.q_dim;
                    float bias = (params.has_bias != 0u && k_bias != nullptr) ? bf16_to_f32(k_bias[k_idx]) : 0.0f;
                    k_out[gm * params.k_dim + k_idx] = f32_to_bf16(out_tile[tm][tn] + bias);
                } else if (gn < total_n) {
                    uint v_idx = gn - params.q_dim - params.k_dim;
                    float bias = (params.has_bias != 0u && v_bias != nullptr) ? bf16_to_f32(v_bias[v_idx]) : 0.0f;
                    v_out[gm * params.v_dim + v_idx] = f32_to_bf16(out_tile[tm][tn] + bias);
                }
            }
        }
    }
}

kernel void q4_g64_batched_simdgroup_gate_up_swiglu_gemm_m64(
    device const BlockQ4Group64*     gate_weights [[buffer(0)]],
    device const BlockQ4Group64*     up_weights   [[buffer(1)]],
    device const ushort*             input_x      [[buffer(2)]], // bf16 [M, K]
    device ushort*                   mlp_out      [[buffer(3)]], // bf16 [M, intermediate_size]
    constant GateUpSwigluGemmParams& params       [[buffer(4)]],
    uint2                            tgp_id       [[threadgroup_position_in_grid]],
    uint                             simd_id      [[simdgroup_index_in_threadgroup]],
    uint                             simd_lane    [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M  = 64u;
    constexpr uint TGP_N  = 32u;
    constexpr uint TILE_K = 64u;
    constexpr uint STRIDE_K = 68u; // Bank padding: 68 * 2 = 136 bytes eliminates 32-way L1 bank conflict

    // Memory-efficient SRAM layout keeping total threadgroup memory at 24.5 KB (strictly <= 32 KB):
    // After the K-block loop finishes, the gate and up weight tiles are no longer needed,
    // so up_out_tile safely aliases the weight tile memory.
    union WeightsOrUpOut {
        struct {
            half gate[TILE_K][TGP_N]; // [64, 32] = 4.0 KB
            half up[TILE_K][TGP_N];   // [64, 32] = 4.0 KB
        } w;
        float up_out[TGP_M][TGP_N];   // [64, 32] = 8.0 KB
    };

    threadgroup half             x_tile[TGP_M][STRIDE_K];  // [64, 68] = 8.5 KB
    threadgroup float            gate_out_tile[TGP_M][TGP_N]; // [64, 32] = 8.0 KB
    threadgroup WeightsOrUpOut   w_or_up;                     // 8.0 KB

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid = simd_id * 32u + simd_lane;

    const uint m_sub = (simd_id / 2u) * 16u;
    const uint n_sub = (simd_id % 2u) * 16u;

    simdgroup_matrix<float, 8, 8> acc_gate00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_gate01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_gate10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_gate11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_matrix<float, 8, 8> acc_up00   = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_up01   = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_up10   = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_up11   = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk_idx = 0; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base = blk_idx * TILE_K;

        const uint tm_base = linear_tid >> 2u;
        const uint tk_base = (linear_tid & 3u) * 16u;
        const uint gm = global_m_base + tm_base;
        const uint gk_base = k_base + tk_base;

        if (gm < params.M && gk_base + 15u < params.K) {
            uint4 x_raw0 = *reinterpret_cast<device const uint4*>(input_x + gm * params.K + gk_base);
            uint4 x_raw1 = *reinterpret_cast<device const uint4*>(input_x + gm * params.K + gk_base + 8u);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint pair0 = (w == 0u) ? x_raw0.x : ((w == 1u) ? x_raw0.y : ((w == 2u) ? x_raw0.z : x_raw0.w));
                uint pair1 = (w == 0u) ? x_raw1.x : ((w == 1u) ? x_raw1.y : ((w == 2u) ? x_raw1.z : x_raw1.w));
                float f0 = as_type<float>((pair0 & 0xFFFFu) << 16u);
                float f1 = as_type<float>(pair0 & 0xFFFF0000u);
                float f2 = as_type<float>((pair1 & 0xFFFFu) << 16u);
                float f3 = as_type<float>(pair1 & 0xFFFF0000u);
                x_tile[tm_base][tk_base + w * 2u]          = half(f0);
                x_tile[tm_base][tk_base + w * 2u + 1u]     = half(f1);
                x_tile[tm_base][tk_base + 8u + w * 2u]     = half(f2);
                x_tile[tm_base][tk_base + 8u + w * 2u + 1u] = half(f3);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint gk = gk_base + i;
                x_tile[tm_base][tk_base + i] = (gm < params.M && gk < params.K)
                    ? half(bf16_to_f32(input_x[gm * params.K + gk]))
                    : 0.0h;
            }
        }

        const uint col_n = linear_tid >> 3u;
        const uint sub_k = linear_tid & 7u;
        const uint gn    = global_n_base + col_n;

        if (gn < params.intermediate_size) {
            device const BlockQ4Group64& gate_blk = gate_weights[gn * params.num_k_blocks + blk_idx];
            device const BlockQ4Group64& up_blk   = up_weights[gn * params.num_k_blocks + blk_idx];

            uint g_sb = *reinterpret_cast<device const uint*>(&gate_blk);
            uint u_sb = *reinterpret_cast<device const uint*>(&up_blk);
            float g_scale = as_type<float>((g_sb & 0xFFFFu) << 16u);
            float g_bias  = as_type<float>(g_sb & 0xFFFF0000u);
            float u_scale = as_type<float>((u_sb & 0xFFFFu) << 16u);
            float u_bias  = as_type<float>(u_sb & 0xFFFF0000u);

            uint byte_start = sub_k * 4u;
            uint g_q = *reinterpret_cast<device const uint*>(gate_blk.qs + byte_start);
            uint u_q = *reinterpret_cast<device const uint*>(up_blk.qs + byte_start);

            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                uchar g_packed = uchar((g_q >> (b * 8u)) & 0xFFu);
                uchar u_packed = uchar((u_q >> (b * 8u)) & 0xFFu);

                float gw0 = fma(float(g_packed & 0x0Fu), g_scale, g_bias);
                float gw1 = fma(float(g_packed >> 4u),   g_scale, g_bias);
                float uw0 = fma(float(u_packed & 0x0Fu), u_scale, u_bias);
                float uw1 = fma(float(u_packed >> 4u),   u_scale, u_bias);

                uint k0 = (byte_start + b) * 2u;
                w_or_up.w.gate[k0][col_n]      = half(gw0);
                w_or_up.w.gate[k0 + 1u][col_n] = half(gw1);
                w_or_up.w.up[k0][col_n]        = half(uw0);
                w_or_up.w.up[k0 + 1u][col_n]   = half(uw1);
            }
        } else {
            uint k_start = sub_k * 8u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                w_or_up.w.gate[k_start + i][col_n] = 0.0h;
                w_or_up.w.up[k_start + i][col_n]   = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k_step = 0; k_step < 8; ++k_step) {
            simdgroup_matrix<half, 8, 8> b_gate0, b_gate1;
            simdgroup_matrix<half, 8, 8> b_up0, b_up1;
            simdgroup_load(b_gate0, &w_or_up.w.gate[k_step * 8u][n_sub], TGP_N);
            simdgroup_load(b_gate1, &w_or_up.w.gate[k_step * 8u][n_sub + 8u], TGP_N);
            simdgroup_load(b_up0,   &w_or_up.w.up[k_step * 8u][n_sub],   TGP_N);
            simdgroup_load(b_up1,   &w_or_up.w.up[k_step * 8u][n_sub + 8u],   TGP_N);

            simdgroup_matrix<half, 8, 8> a_mat0, a_mat1;
            simdgroup_load(a_mat0, &x_tile[m_sub][k_step * 8u], STRIDE_K);
            simdgroup_load(a_mat1, &x_tile[m_sub + 8u][k_step * 8u], STRIDE_K);

            simdgroup_multiply_accumulate(acc_gate00, a_mat0, b_gate0, acc_gate00);
            simdgroup_multiply_accumulate(acc_gate01, a_mat0, b_gate1, acc_gate01);
            simdgroup_multiply_accumulate(acc_gate10, a_mat1, b_gate0, acc_gate10);
            simdgroup_multiply_accumulate(acc_gate11, a_mat1, b_gate1, acc_gate11);

            simdgroup_multiply_accumulate(acc_up00,   a_mat0, b_up0,   acc_up00);
            simdgroup_multiply_accumulate(acc_up01,   a_mat0, b_up1,   acc_up01);
            simdgroup_multiply_accumulate(acc_up10,   a_mat1, b_up0,   acc_up10);
            simdgroup_multiply_accumulate(acc_up11,   a_mat1, b_up1,   acc_up11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Weight tiles are completely consumed; safe to store into gate_out_tile and aliased up_out
    simdgroup_store(acc_gate00, &gate_out_tile[m_sub][n_sub], TGP_N);
    simdgroup_store(acc_gate01, &gate_out_tile[m_sub][n_sub + 8u], TGP_N);
    simdgroup_store(acc_gate10, &gate_out_tile[m_sub + 8u][n_sub], TGP_N);
    simdgroup_store(acc_gate11, &gate_out_tile[m_sub + 8u][n_sub + 8u], TGP_N);

    simdgroup_store(acc_up00,   &w_or_up.up_out[m_sub][n_sub],   TGP_N);
    simdgroup_store(acc_up01,   &w_or_up.up_out[m_sub][n_sub + 8u],   TGP_N);
    simdgroup_store(acc_up10,   &w_or_up.up_out[m_sub + 8u][n_sub],   TGP_N);
    simdgroup_store(acc_up11,   &w_or_up.up_out[m_sub + 8u][n_sub + 8u],   TGP_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint step = 0; step < 8; ++step) {
        uint elem = linear_tid * 8u + step;
        if (elem < TGP_M * TGP_N) {
            uint tm = elem / TGP_N;
            uint tn = elem % TGP_N;
            uint gm = global_m_base + tm;
            uint gn = global_n_base + tn;
            if (gm < params.M && gn < params.intermediate_size) {
                float g = gate_out_tile[tm][tn];
                float u = w_or_up.up_out[tm][tn];
                mlp_out[gm * params.intermediate_size + gn] =
                    f32_to_bf16(eval_gated_activation(g, params.activation_variant) * u);
            }
        }
    }
}

// ============================================================================
// 8. Sub-Block 8-Lane-Per-Block Aligned Q4 Decode GEMVs (100% Coalesced & High Occupancy)
// ============================================================================

/// Helper: computes 8-element dot product for 1 word (4 bytes = 8 nibbles) against 8 BF16 activations.
inline void q4_sub8_dot_1row(
    uint q_word,
    uint4 x_vec,
    thread float& sum_qx,
    thread float& sum_x
) {
    float x0 = as_type<float>((x_vec.x & 0xFFFFu) << 16u);
    float x1 = as_type<float>(x_vec.x & 0xFFFF0000u);
    float x2 = as_type<float>((x_vec.y & 0xFFFFu) << 16u);
    float x3 = as_type<float>(x_vec.y & 0xFFFF0000u);
    float x4 = as_type<float>((x_vec.z & 0xFFFFu) << 16u);
    float x5 = as_type<float>(x_vec.z & 0xFFFF0000u);
    float x6 = as_type<float>((x_vec.w & 0xFFFFu) << 16u);
    float x7 = as_type<float>(x_vec.w & 0xFFFF0000u);

    sum_x = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));

    sum_qx = fma(float(q_word & 0x0Fu), x0,
             fma(float((q_word >> 4u)  & 0x0Fu), x1,
             fma(float((q_word >> 8u)  & 0x0Fu), x2,
             fma(float((q_word >> 12u) & 0x0Fu), x3,
             fma(float((q_word >> 16u) & 0x0Fu), x4,
             fma(float((q_word >> 20u) & 0x0Fu), x5,
             fma(float((q_word >> 24u) & 0x0Fu), x6,
                 float((q_word >> 28u) & 0x0Fu) * x7)))))));
}

/// 8-Lanes-Per-Block 4-Row Aligned Q4 Decode GEMV.
/// Each 32-lane SIMDgroup processes 4 Q4 blocks (256 weights) per iteration across 4 output rows.
/// Grid: N.div_ceil(16) (or capped), Threads: 128 (4 SIMDgroups).
kernel void q4_aligned_decode_gemv_sub8_4row(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 15u) / 16u;
    const uint num_blocks  = params.num_k_blocks;
    const uint blk_in_step = simd_lane >> 3u; // 0..3
    const uint sub_lane    = simd_lane & 7u;  // 0..7

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint base_row = tile_x * 16u + simd_id * 4u;
        const uint row0 = base_row;
        const uint row1 = base_row + 1u;
        const uint row2 = base_row + 2u;
        const uint row3 = base_row + 3u;
        if (row0 >= params.N) {
            continue;
        }

        const bool has_r1 = (row1 < params.N);
        const bool has_r2 = (row2 < params.N);
        const bool has_r3 = (row3 < params.N);

        device const ScaledAlignedQ4Block* r0_w  = weights + (row0 * num_blocks);
        device const ushort2*              r0_sb = scales_and_biases + (row0 * num_blocks);
        device const ScaledAlignedQ4Block* r1_w  = has_r1 ? (weights + (row1 * num_blocks)) : r0_w;
        device const ushort2*              r1_sb = has_r1 ? (scales_and_biases + (row1 * num_blocks)) : r0_sb;
        device const ScaledAlignedQ4Block* r2_w  = has_r2 ? (weights + (row2 * num_blocks)) : r0_w;
        device const ushort2*              r2_sb = has_r2 ? (scales_and_biases + (row2 * num_blocks)) : r0_sb;
        device const ScaledAlignedQ4Block* r3_w  = has_r3 ? (weights + (row3 * num_blocks)) : r0_w;
        device const ushort2*              r3_sb = has_r3 ? (scales_and_biases + (row3 * num_blocks)) : r0_sb;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (has_r3) {
            for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + (blk_idx * 64u + sub_lane * 8u));
                float x0 = as_type<float>((x_vec.x & 0xFFFFu) << 16u);
                float x1 = as_type<float>(x_vec.x & 0xFFFF0000u);
                float x2 = as_type<float>((x_vec.y & 0xFFFFu) << 16u);
                float x3 = as_type<float>(x_vec.y & 0xFFFF0000u);
                float x4 = as_type<float>((x_vec.z & 0xFFFFu) << 16u);
                float x5 = as_type<float>(x_vec.z & 0xFFFF0000u);
                float x6 = as_type<float>((x_vec.w & 0xFFFFu) << 16u);
                float x7 = as_type<float>(x_vec.w & 0xFFFF0000u);
                float sum_x = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));

                uint w0 = reinterpret_cast<device const uint*>(r0_w + blk_idx)[sub_lane];
                uint w1 = reinterpret_cast<device const uint*>(r1_w + blk_idx)[sub_lane];
                uint w2 = reinterpret_cast<device const uint*>(r2_w + blk_idx)[sub_lane];
                uint w3 = reinterpret_cast<device const uint*>(r3_w + blk_idx)[sub_lane];

                ushort2 sb0 = r0_sb[blk_idx];
                ushort2 sb1 = r1_sb[blk_idx];
                ushort2 sb2 = r2_sb[blk_idx];
                ushort2 sb3 = r3_sb[blk_idx];

                float qx0 = fma(float(w0 & 0x0Fu), x0, fma(float((w0 >> 4u) & 0x0Fu), x1, fma(float((w0 >> 8u) & 0x0Fu), x2, fma(float((w0 >> 12u) & 0x0Fu), x3, fma(float((w0 >> 16u) & 0x0Fu), x4, fma(float((w0 >> 20u) & 0x0Fu), x5, fma(float((w0 >> 24u) & 0x0Fu), x6, float((w0 >> 28u) & 0x0Fu) * x7)))))));
                float qx1 = fma(float(w1 & 0x0Fu), x0, fma(float((w1 >> 4u) & 0x0Fu), x1, fma(float((w1 >> 8u) & 0x0Fu), x2, fma(float((w1 >> 12u) & 0x0Fu), x3, fma(float((w1 >> 16u) & 0x0Fu), x4, fma(float((w1 >> 20u) & 0x0Fu), x5, fma(float((w1 >> 24u) & 0x0Fu), x6, float((w1 >> 28u) & 0x0Fu) * x7)))))));
                float qx2 = fma(float(w2 & 0x0Fu), x0, fma(float((w2 >> 4u) & 0x0Fu), x1, fma(float((w2 >> 8u) & 0x0Fu), x2, fma(float((w2 >> 12u) & 0x0Fu), x3, fma(float((w2 >> 16u) & 0x0Fu), x4, fma(float((w2 >> 20u) & 0x0Fu), x5, fma(float((w2 >> 24u) & 0x0Fu), x6, float((w2 >> 28u) & 0x0Fu) * x7)))))));
                float qx3 = fma(float(w3 & 0x0Fu), x0, fma(float((w3 >> 4u) & 0x0Fu), x1, fma(float((w3 >> 8u) & 0x0Fu), x2, fma(float((w3 >> 12u) & 0x0Fu), x3, fma(float((w3 >> 16u) & 0x0Fu), x4, fma(float((w3 >> 20u) & 0x0Fu), x5, fma(float((w3 >> 24u) & 0x0Fu), x6, float((w3 >> 28u) & 0x0Fu) * x7)))))));

                acc0 += fma(qx0, bf16_to_f32(sb0.x), sum_x * bf16_to_f32(sb0.y));
                acc1 += fma(qx1, bf16_to_f32(sb1.x), sum_x * bf16_to_f32(sb1.y));
                acc2 += fma(qx2, bf16_to_f32(sb2.x), sum_x * bf16_to_f32(sb2.y));
                acc3 += fma(qx3, bf16_to_f32(sb3.x), sum_x * bf16_to_f32(sb3.y));
            }
        } else {
            for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + (blk_idx * 64u + sub_lane * 8u));
                float sum_qx, sum_x;
                uint w0 = reinterpret_cast<device const uint*>(r0_w + blk_idx)[sub_lane];
                q4_sub8_dot_1row(w0, x_vec, sum_qx, sum_x);
                ushort2 sb0 = r0_sb[blk_idx];
                acc0 += fma(sum_qx, bf16_to_f32(sb0.x), sum_x * bf16_to_f32(sb0.y));
                if (has_r1) {
                    uint w1 = reinterpret_cast<device const uint*>(r1_w + blk_idx)[sub_lane];
                    q4_sub8_dot_1row(w1, x_vec, sum_qx, sum_x);
                    ushort2 sb1 = r1_sb[blk_idx];
                    acc1 += fma(sum_qx, bf16_to_f32(sb1.x), sum_x * bf16_to_f32(sb1.y));
                }
                if (has_r2) {
                    uint w2 = reinterpret_cast<device const uint*>(r2_w + blk_idx)[sub_lane];
                    q4_sub8_dot_1row(w2, x_vec, sum_qx, sum_x);
                    ushort2 sb2 = r2_sb[blk_idx];
                    acc2 += fma(sum_qx, bf16_to_f32(sb2.x), sum_x * bf16_to_f32(sb2.y));
                }
            }
        }

        float res0 = simd_sum(acc0);
        float res1 = has_r1 ? simd_sum(acc1) : 0.0f;
        float res2 = has_r2 ? simd_sum(acc2) : 0.0f;
        float res3 = has_r3 ? simd_sum(acc3) : 0.0f;

        if (simd_lane == 0u) {
            output_y[row0] = f32_to_bf16(res0);
            if (has_r1) output_y[row1] = f32_to_bf16(res1);
            if (has_r2) output_y[row2] = f32_to_bf16(res2);
            if (has_r3) output_y[row3] = f32_to_bf16(res3);
        }
    }
}

/// 8-Lanes-Per-Block 4-Row Aligned Q4 Decode GEMV + Residual Accumulate.
kernel void q4_aligned_decode_gemv_sub8_accumulate_4row(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     residual_inout    [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 15u) / 16u;
    const uint num_blocks  = params.num_k_blocks;
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint base_row = tile_x * 16u + simd_id * 4u;
        const uint row0 = base_row;
        const uint row1 = base_row + 1u;
        const uint row2 = base_row + 2u;
        const uint row3 = base_row + 3u;
        if (row0 >= params.N) {
            continue;
        }

        const bool has_r1 = (row1 < params.N);
        const bool has_r2 = (row2 < params.N);
        const bool has_r3 = (row3 < params.N);

        device const ScaledAlignedQ4Block* r0_w  = weights + (row0 * num_blocks);
        device const ushort2*              r0_sb = scales_and_biases + (row0 * num_blocks);
        device const ScaledAlignedQ4Block* r1_w  = has_r1 ? (weights + (row1 * num_blocks)) : r0_w;
        device const ushort2*              r1_sb = has_r1 ? (scales_and_biases + (row1 * num_blocks)) : r0_sb;
        device const ScaledAlignedQ4Block* r2_w  = has_r2 ? (weights + (row2 * num_blocks)) : r0_w;
        device const ushort2*              r2_sb = has_r2 ? (scales_and_biases + (row2 * num_blocks)) : r0_sb;
        device const ScaledAlignedQ4Block* r3_w  = has_r3 ? (weights + (row3 * num_blocks)) : r0_w;
        device const ushort2*              r3_sb = has_r3 ? (scales_and_biases + (row3 * num_blocks)) : r0_sb;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (has_r3) {
            for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + (blk_idx * 64u + sub_lane * 8u));
                float x0 = as_type<float>((x_vec.x & 0xFFFFu) << 16u);
                float x1 = as_type<float>(x_vec.x & 0xFFFF0000u);
                float x2 = as_type<float>((x_vec.y & 0xFFFFu) << 16u);
                float x3 = as_type<float>(x_vec.y & 0xFFFF0000u);
                float x4 = as_type<float>((x_vec.z & 0xFFFFu) << 16u);
                float x5 = as_type<float>(x_vec.z & 0xFFFF0000u);
                float x6 = as_type<float>((x_vec.w & 0xFFFFu) << 16u);
                float x7 = as_type<float>(x_vec.w & 0xFFFF0000u);
                float sum_x = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));

                uint w0 = reinterpret_cast<device const uint*>(r0_w + blk_idx)[sub_lane];
                uint w1 = reinterpret_cast<device const uint*>(r1_w + blk_idx)[sub_lane];
                uint w2 = reinterpret_cast<device const uint*>(r2_w + blk_idx)[sub_lane];
                uint w3 = reinterpret_cast<device const uint*>(r3_w + blk_idx)[sub_lane];

                ushort2 sb0 = r0_sb[blk_idx];
                ushort2 sb1 = r1_sb[blk_idx];
                ushort2 sb2 = r2_sb[blk_idx];
                ushort2 sb3 = r3_sb[blk_idx];

                float qx0 = fma(float(w0 & 0x0Fu), x0, fma(float((w0 >> 4u) & 0x0Fu), x1, fma(float((w0 >> 8u) & 0x0Fu), x2, fma(float((w0 >> 12u) & 0x0Fu), x3, fma(float((w0 >> 16u) & 0x0Fu), x4, fma(float((w0 >> 20u) & 0x0Fu), x5, fma(float((w0 >> 24u) & 0x0Fu), x6, float((w0 >> 28u) & 0x0Fu) * x7)))))));
                float qx1 = fma(float(w1 & 0x0Fu), x0, fma(float((w1 >> 4u) & 0x0Fu), x1, fma(float((w1 >> 8u) & 0x0Fu), x2, fma(float((w1 >> 12u) & 0x0Fu), x3, fma(float((w1 >> 16u) & 0x0Fu), x4, fma(float((w1 >> 20u) & 0x0Fu), x5, fma(float((w1 >> 24u) & 0x0Fu), x6, float((w1 >> 28u) & 0x0Fu) * x7)))))));
                float qx2 = fma(float(w2 & 0x0Fu), x0, fma(float((w2 >> 4u) & 0x0Fu), x1, fma(float((w2 >> 8u) & 0x0Fu), x2, fma(float((w2 >> 12u) & 0x0Fu), x3, fma(float((w2 >> 16u) & 0x0Fu), x4, fma(float((w2 >> 20u) & 0x0Fu), x5, fma(float((w2 >> 24u) & 0x0Fu), x6, float((w2 >> 28u) & 0x0Fu) * x7)))))));
                float qx3 = fma(float(w3 & 0x0Fu), x0, fma(float((w3 >> 4u) & 0x0Fu), x1, fma(float((w3 >> 8u) & 0x0Fu), x2, fma(float((w3 >> 12u) & 0x0Fu), x3, fma(float((w3 >> 16u) & 0x0Fu), x4, fma(float((w3 >> 20u) & 0x0Fu), x5, fma(float((w3 >> 24u) & 0x0Fu), x6, float((w3 >> 28u) & 0x0Fu) * x7)))))));

                acc0 += fma(qx0, bf16_to_f32(sb0.x), sum_x * bf16_to_f32(sb0.y));
                acc1 += fma(qx1, bf16_to_f32(sb1.x), sum_x * bf16_to_f32(sb1.y));
                acc2 += fma(qx2, bf16_to_f32(sb2.x), sum_x * bf16_to_f32(sb2.y));
                acc3 += fma(qx3, bf16_to_f32(sb3.x), sum_x * bf16_to_f32(sb3.y));
            }
        } else {
            for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + (blk_idx * 64u + sub_lane * 8u));
                float sum_qx, sum_x;
                uint w0 = reinterpret_cast<device const uint*>(r0_w + blk_idx)[sub_lane];
                q4_sub8_dot_1row(w0, x_vec, sum_qx, sum_x);
                ushort2 sb0 = r0_sb[blk_idx];
                acc0 += fma(sum_qx, bf16_to_f32(sb0.x), sum_x * bf16_to_f32(sb0.y));
                if (has_r1) {
                    uint w1 = reinterpret_cast<device const uint*>(r1_w + blk_idx)[sub_lane];
                    q4_sub8_dot_1row(w1, x_vec, sum_qx, sum_x);
                    ushort2 sb1 = r1_sb[blk_idx];
                    acc1 += fma(sum_qx, bf16_to_f32(sb1.x), sum_x * bf16_to_f32(sb1.y));
                }
                if (has_r2) {
                    uint w2 = reinterpret_cast<device const uint*>(r2_w + blk_idx)[sub_lane];
                    q4_sub8_dot_1row(w2, x_vec, sum_qx, sum_x);
                    ushort2 sb2 = r2_sb[blk_idx];
                    acc2 += fma(sum_qx, bf16_to_f32(sb2.x), sum_x * bf16_to_f32(sb2.y));
                }
            }
        }

        float res0 = simd_sum(acc0);
        float res1 = has_r1 ? simd_sum(acc1) : 0.0f;
        float res2 = has_r2 ? simd_sum(acc2) : 0.0f;
        float res3 = has_r3 ? simd_sum(acc3) : 0.0f;

        if (simd_lane == 0u) {
            residual_inout[row0] = f32_to_bf16(res0 + bf16_to_f32(residual_inout[row0]));
            if (has_r1) residual_inout[row1] = f32_to_bf16(res1 + bf16_to_f32(residual_inout[row1]));
            if (has_r2) residual_inout[row2] = f32_to_bf16(res2 + bf16_to_f32(residual_inout[row2]));
            if (has_r3) residual_inout[row3] = f32_to_bf16(res3 + bf16_to_f32(residual_inout[row3]));
        }
    }
}

/// 8-Lanes-Per-Block 4-Row Coalesced Aligned Q4 Routed Expert GEMV.
/// Grid: `(out_dim.div_ceil(16), num_active_experts, num_tokens)`, Threads: `(128, 1, 1)`.
/// Eliminates the legacy 32-iteration scalar byte loop via coalesced `uint4` BF16 activation
/// loads and `uint` weight word reads shared across 4 output rows per SIMDgroup.
kernel void q4_aligned_routed_moe_gemv_sub8(
    device const ScaledAlignedQ4Block* expert_weights       [[buffer(0)]],
    device const ushort2*              expert_scales_biases [[buffer(1)]],
    device const ushort*               input_x              [[buffer(2)]],
    device const uint*                 selected_experts     [[buffer(3)]],
    device ushort*                     expert_outputs       [[buffer(4)]],
    constant RoutedExpertGemvParams&   params               [[buffer(5)]],
    constant uint&                     input_is_per_slot    [[buffer(6)]],
    uint3                              tgp_pos              [[threadgroup_position_in_grid]],
    uint                               simd_id              [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane            [[thread_index_in_simdgroup]]
) {
    const uint row0     = tgp_pos.x * 16u + simd_id * 4u;
    const uint slot_idx = tgp_pos.y;
    const uint tok_idx  = tgp_pos.z;

    if (row0 >= params.out_dim || slot_idx >= params.num_active_experts || tok_idx >= params.num_tokens) {
        return;
    }

    const uint row1 = row0 + 1u;
    const uint row2 = row0 + 2u;
    const uint row3 = row0 + 3u;
    const bool has_r1 = (row1 < params.out_dim);
    const bool has_r2 = (row2 < params.out_dim);
    const bool has_r3 = (row3 < params.out_dim);

    const uint assign_idx      = tok_idx * params.num_active_experts + slot_idx;
    const uint expert_id       = selected_experts[assign_idx];
    const uint num_blocks      = params.num_k_blocks;
    const uint expert_blk_base = expert_id * params.expert_stride_blks;

    device const ScaledAlignedQ4Block* r0_w  = expert_weights + expert_blk_base + (row0 * num_blocks);
    device const ushort2*              r0_sb = expert_scales_biases + expert_blk_base + (row0 * num_blocks);
    device const ScaledAlignedQ4Block* r1_w  = has_r1 ? (expert_weights + expert_blk_base + (row1 * num_blocks)) : r0_w;
    device const ushort2*              r1_sb = has_r1 ? (expert_scales_biases + expert_blk_base + (row1 * num_blocks)) : r0_sb;
    device const ScaledAlignedQ4Block* r2_w  = has_r2 ? (expert_weights + expert_blk_base + (row2 * num_blocks)) : r0_w;
    device const ushort2*              r2_sb = has_r2 ? (expert_scales_biases + expert_blk_base + (row2 * num_blocks)) : r0_sb;
    device const ScaledAlignedQ4Block* r3_w  = has_r3 ? (expert_weights + expert_blk_base + (row3 * num_blocks)) : r0_w;
    device const ushort2*              r3_sb = has_r3 ? (expert_scales_biases + expert_blk_base + (row3 * num_blocks)) : r0_sb;

    const uint x_offset = (input_is_per_slot != 0u)
        ? (assign_idx * params.in_dim)
        : (tok_idx * params.in_dim);
    device const ushort* x_ptr_base = input_x + x_offset;

    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (has_r3) {
        for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
            uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr_base + (blk_idx * 64u + sub_lane * 8u));
            float x0 = as_type<float>((x_vec.x & 0xFFFFu) << 16u);
            float x1 = as_type<float>(x_vec.x & 0xFFFF0000u);
            float x2 = as_type<float>((x_vec.y & 0xFFFFu) << 16u);
            float x3 = as_type<float>(x_vec.y & 0xFFFF0000u);
            float x4 = as_type<float>((x_vec.z & 0xFFFFu) << 16u);
            float x5 = as_type<float>(x_vec.z & 0xFFFF0000u);
            float x6 = as_type<float>((x_vec.w & 0xFFFFu) << 16u);
            float x7 = as_type<float>(x_vec.w & 0xFFFF0000u);
            float sum_x = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));

            uint w0 = reinterpret_cast<device const uint*>(r0_w + blk_idx)[sub_lane];
            uint w1 = reinterpret_cast<device const uint*>(r1_w + blk_idx)[sub_lane];
            uint w2 = reinterpret_cast<device const uint*>(r2_w + blk_idx)[sub_lane];
            uint w3 = reinterpret_cast<device const uint*>(r3_w + blk_idx)[sub_lane];

            ushort2 sb0 = r0_sb[blk_idx];
            ushort2 sb1 = r1_sb[blk_idx];
            ushort2 sb2 = r2_sb[blk_idx];
            ushort2 sb3 = r3_sb[blk_idx];

            float qx0 = fma(float(w0 & 0x0Fu), x0, fma(float((w0 >> 4u) & 0x0Fu), x1, fma(float((w0 >> 8u) & 0x0Fu), x2, fma(float((w0 >> 12u) & 0x0Fu), x3, fma(float((w0 >> 16u) & 0x0Fu), x4, fma(float((w0 >> 20u) & 0x0Fu), x5, fma(float((w0 >> 24u) & 0x0Fu), x6, float((w0 >> 28u) & 0x0Fu) * x7)))))));
            float qx1 = fma(float(w1 & 0x0Fu), x0, fma(float((w1 >> 4u) & 0x0Fu), x1, fma(float((w1 >> 8u) & 0x0Fu), x2, fma(float((w1 >> 12u) & 0x0Fu), x3, fma(float((w1 >> 16u) & 0x0Fu), x4, fma(float((w1 >> 20u) & 0x0Fu), x5, fma(float((w1 >> 24u) & 0x0Fu), x6, float((w1 >> 28u) & 0x0Fu) * x7)))))));
            float qx2 = fma(float(w2 & 0x0Fu), x0, fma(float((w2 >> 4u) & 0x0Fu), x1, fma(float((w2 >> 8u) & 0x0Fu), x2, fma(float((w2 >> 12u) & 0x0Fu), x3, fma(float((w2 >> 16u) & 0x0Fu), x4, fma(float((w2 >> 20u) & 0x0Fu), x5, fma(float((w2 >> 24u) & 0x0Fu), x6, float((w2 >> 28u) & 0x0Fu) * x7)))))));
            float qx3 = fma(float(w3 & 0x0Fu), x0, fma(float((w3 >> 4u) & 0x0Fu), x1, fma(float((w3 >> 8u) & 0x0Fu), x2, fma(float((w3 >> 12u) & 0x0Fu), x3, fma(float((w3 >> 16u) & 0x0Fu), x4, fma(float((w3 >> 20u) & 0x0Fu), x5, fma(float((w3 >> 24u) & 0x0Fu), x6, float((w3 >> 28u) & 0x0Fu) * x7)))))));

            acc0 += fma(qx0, bf16_to_f32(sb0.x), sum_x * bf16_to_f32(sb0.y));
            acc1 += fma(qx1, bf16_to_f32(sb1.x), sum_x * bf16_to_f32(sb1.y));
            acc2 += fma(qx2, bf16_to_f32(sb2.x), sum_x * bf16_to_f32(sb2.y));
            acc3 += fma(qx3, bf16_to_f32(sb3.x), sum_x * bf16_to_f32(sb3.y));
        }
    } else {
        for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
            uint4 x_vec = *reinterpret_cast<device const uint4*>(x_ptr_base + (blk_idx * 64u + sub_lane * 8u));
            float sum_qx, sum_x;
            uint w0 = reinterpret_cast<device const uint*>(r0_w + blk_idx)[sub_lane];
            q4_sub8_dot_1row(w0, x_vec, sum_qx, sum_x);
            ushort2 sb0 = r0_sb[blk_idx];
            acc0 += fma(sum_qx, bf16_to_f32(sb0.x), sum_x * bf16_to_f32(sb0.y));
            if (has_r1) {
                uint w1 = reinterpret_cast<device const uint*>(r1_w + blk_idx)[sub_lane];
                q4_sub8_dot_1row(w1, x_vec, sum_qx, sum_x);
                ushort2 sb1 = r1_sb[blk_idx];
                acc1 += fma(sum_qx, bf16_to_f32(sb1.x), sum_x * bf16_to_f32(sb1.y));
            }
            if (has_r2) {
                uint w2 = reinterpret_cast<device const uint*>(r2_w + blk_idx)[sub_lane];
                q4_sub8_dot_1row(w2, x_vec, sum_qx, sum_x);
                ushort2 sb2 = r2_sb[blk_idx];
                acc2 += fma(sum_qx, bf16_to_f32(sb2.x), sum_x * bf16_to_f32(sb2.y));
            }
        }
    }

    float res0 = simd_sum(acc0);
    float res1 = has_r1 ? simd_sum(acc1) : 0.0f;
    float res2 = has_r2 ? simd_sum(acc2) : 0.0f;
    float res3 = has_r3 ? simd_sum(acc3) : 0.0f;

    if (simd_lane == 0u) {
        const uint out_base = assign_idx * params.out_dim;
        expert_outputs[out_base + row0] = f32_to_bf16(res0);
        if (has_r1) expert_outputs[out_base + row1] = f32_to_bf16(res1);
        if (has_r2) expert_outputs[out_base + row2] = f32_to_bf16(res2);
        if (has_r3) expert_outputs[out_base + row3] = f32_to_bf16(res3);
    }
}

/// 8-Lanes-Per-Block 2-Channel Fused Aligned Gate+Up+SwiGLU Decode GEMV Kernel.
kernel void q4_aligned_decode_gate_up_swiglu_gemv_sub8_2chan(
    device const ScaledAlignedQ4Block* gate_weights      [[buffer(0)]],
    device const ushort2*              gate_scales_bias  [[buffer(1)]],
    device const ScaledAlignedQ4Block* up_weights        [[buffer(2)]],
    device const ushort2*              up_scales_bias    [[buffer(3)]],
    device const ushort*               input_x           [[buffer(4)]],
    device ushort*                     mlp_out           [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params            [[buffer(6)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.intermediate_size + 7u) / 8u;
    const uint num_blocks  = params.num_k_blocks;
    const uint act_var     = (get_fc_activation_variant() != 0u) ? get_fc_activation_variant() : params.activation_variant;
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint chan0 = tile_x * 8u + simd_id * 2u;
        const uint chan1 = chan0 + 1u;
        if (chan0 >= params.intermediate_size) {
            continue;
        }

        const bool has_chan1 = (chan1 < params.intermediate_size);

        device const ScaledAlignedQ4Block* g0_w  = gate_weights + (chan0 * num_blocks);
        device const ushort2*              g0_sb = gate_scales_bias + (chan0 * num_blocks);
        device const ScaledAlignedQ4Block* u0_w  = up_weights + (chan0 * num_blocks);
        device const ushort2*              u0_sb = up_scales_bias + (chan0 * num_blocks);

        device const ScaledAlignedQ4Block* g1_w  = has_chan1 ? (gate_weights + (chan1 * num_blocks)) : g0_w;
        device const ushort2*              g1_sb = has_chan1 ? (gate_scales_bias + (chan1 * num_blocks)) : g0_sb;
        device const ScaledAlignedQ4Block* u1_w  = has_chan1 ? (up_weights + (chan1 * num_blocks)) : u0_w;
        device const ushort2*              u1_sb = has_chan1 ? (up_scales_bias + (chan1 * num_blocks)) : u0_sb;

        float acc_g0 = 0.0f, acc_u0 = 0.0f;
        float acc_g1 = 0.0f, acc_u1 = 0.0f;

        if (has_chan1) {
            for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + (blk_idx * 64u + sub_lane * 8u));
                float x0 = as_type<float>((x_vec.x & 0xFFFFu) << 16u);
                float x1 = as_type<float>(x_vec.x & 0xFFFF0000u);
                float x2 = as_type<float>((x_vec.y & 0xFFFFu) << 16u);
                float x3 = as_type<float>(x_vec.y & 0xFFFF0000u);
                float x4 = as_type<float>((x_vec.z & 0xFFFFu) << 16u);
                float x5 = as_type<float>(x_vec.z & 0xFFFF0000u);
                float x6 = as_type<float>((x_vec.w & 0xFFFFu) << 16u);
                float x7 = as_type<float>(x_vec.w & 0xFFFF0000u);
                float sum_x = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));

                uint wg0 = reinterpret_cast<device const uint*>(g0_w + blk_idx)[sub_lane];
                uint wu0 = reinterpret_cast<device const uint*>(u0_w + blk_idx)[sub_lane];
                uint wg1 = reinterpret_cast<device const uint*>(g1_w + blk_idx)[sub_lane];
                uint wu1 = reinterpret_cast<device const uint*>(u1_w + blk_idx)[sub_lane];

                ushort2 sbg0 = g0_sb[blk_idx];
                ushort2 sbu0 = u0_sb[blk_idx];
                ushort2 sbg1 = g1_sb[blk_idx];
                ushort2 sbu1 = u1_sb[blk_idx];

                float qg0 = fma(float(wg0 & 0x0Fu), x0, fma(float((wg0 >> 4u) & 0x0Fu), x1, fma(float((wg0 >> 8u) & 0x0Fu), x2, fma(float((wg0 >> 12u) & 0x0Fu), x3, fma(float((wg0 >> 16u) & 0x0Fu), x4, fma(float((wg0 >> 20u) & 0x0Fu), x5, fma(float((wg0 >> 24u) & 0x0Fu), x6, float((wg0 >> 28u) & 0x0Fu) * x7)))))));
                float qu0 = fma(float(wu0 & 0x0Fu), x0, fma(float((wu0 >> 4u) & 0x0Fu), x1, fma(float((wu0 >> 8u) & 0x0Fu), x2, fma(float((wu0 >> 12u) & 0x0Fu), x3, fma(float((wu0 >> 16u) & 0x0Fu), x4, fma(float((wu0 >> 20u) & 0x0Fu), x5, fma(float((wu0 >> 24u) & 0x0Fu), x6, float((wu0 >> 28u) & 0x0Fu) * x7)))))));
                float qg1 = fma(float(wg1 & 0x0Fu), x0, fma(float((wg1 >> 4u) & 0x0Fu), x1, fma(float((wg1 >> 8u) & 0x0Fu), x2, fma(float((wg1 >> 12u) & 0x0Fu), x3, fma(float((wg1 >> 16u) & 0x0Fu), x4, fma(float((wg1 >> 20u) & 0x0Fu), x5, fma(float((wg1 >> 24u) & 0x0Fu), x6, float((wg1 >> 28u) & 0x0Fu) * x7)))))));
                float qu1 = fma(float(wu1 & 0x0Fu), x0, fma(float((wu1 >> 4u) & 0x0Fu), x1, fma(float((wu1 >> 8u) & 0x0Fu), x2, fma(float((wu1 >> 12u) & 0x0Fu), x3, fma(float((wu1 >> 16u) & 0x0Fu), x4, fma(float((wu1 >> 20u) & 0x0Fu), x5, fma(float((wu1 >> 24u) & 0x0Fu), x6, float((wu1 >> 28u) & 0x0Fu) * x7)))))));

                acc_g0 += fma(qg0, bf16_to_f32(sbg0.x), sum_x * bf16_to_f32(sbg0.y));
                acc_u0 += fma(qu0, bf16_to_f32(sbu0.x), sum_x * bf16_to_f32(sbu0.y));
                acc_g1 += fma(qg1, bf16_to_f32(sbg1.x), sum_x * bf16_to_f32(sbg1.y));
                acc_u1 += fma(qu1, bf16_to_f32(sbu1.x), sum_x * bf16_to_f32(sbu1.y));
            }
        } else {
            for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + (blk_idx * 64u + sub_lane * 8u));
                float sum_qx, sum_x;
                uint wg0 = reinterpret_cast<device const uint*>(g0_w + blk_idx)[sub_lane];
                q4_sub8_dot_1row(wg0, x_vec, sum_qx, sum_x);
                ushort2 sbg0 = g0_sb[blk_idx];
                acc_g0 += fma(sum_qx, bf16_to_f32(sbg0.x), sum_x * bf16_to_f32(sbg0.y));

                uint wu0 = reinterpret_cast<device const uint*>(u0_w + blk_idx)[sub_lane];
                q4_sub8_dot_1row(wu0, x_vec, sum_qx, sum_x);
                ushort2 sbu0 = u0_sb[blk_idx];
                acc_u0 += fma(sum_qx, bf16_to_f32(sbu0.x), sum_x * bf16_to_f32(sbu0.y));
            }
        }

        float g0 = simd_sum(acc_g0);
        float u0 = simd_sum(acc_u0);
        float g1 = has_chan1 ? simd_sum(acc_g1) : 0.0f;
        float u1 = has_chan1 ? simd_sum(acc_u1) : 0.0f;

        if (simd_lane == 0u) {
            mlp_out[chan0] = f32_to_bf16(eval_gated_activation(g0, act_var) * u0);
            if (has_chan1) {
                mlp_out[chan1] = f32_to_bf16(eval_gated_activation(g1, act_var) * u1);
            }
        }
    }
}

/// Hardware simdgroup_matrix Batched Prefill GEMM for M >= 2 (TGP_M=16, TGP_N=32, TILE_K=64, 128 threads)
/// Replaces scalar q4_g64_prefill_gemm for 2 <= M < 64 with 8x8 tensor cores!
/// Aligned Split Q4 version (`ScaledAlignedQ4Block` + `ushort2`).
kernel void q4_aligned_batched_simdgroup_gemm_m16(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint2                              tgp_id            [[threadgroup_position_in_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 16u;
    constexpr uint TGP_N    = 32u;
    constexpr uint TILE_K   = 64u;
    constexpr uint STRIDE_K = 68u;

    threadgroup half  x_tile[TGP_M][STRIDE_K]; // [16, 68]
    threadgroup half  w_tile[TILE_K][TGP_N];   // [64, 32]
    threadgroup float out_tile[TGP_M][TGP_N];  // [16, 32]

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane; // 0..127

    // 4 SIMDgroups map to 2x2 grid of 8x16 output tiles:
    const uint m_sub = (simd_id / 2u) * 8u;
    const uint n_sub = (simd_id % 2u) * 16u;

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk_idx = 0; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base = blk_idx * TILE_K;

        // 128 threads load 16x64 X tile (8 elements/thread)
        const uint tm_base = linear_tid >> 3u;        // 0..15
        const uint tk_base = (linear_tid & 7u) * 8u;  // 0, 8..56
        const uint gm      = global_m_base + tm_base;
        const uint gk_base = k_base + tk_base;

        if (gm < params.M && gk_base + 7u < params.K) {
            uint4 x_raw = *reinterpret_cast<device const uint4*>(input_x + gm * params.K + gk_base);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint pair = (w == 0u) ? x_raw.x : ((w == 1u) ? x_raw.y : ((w == 2u) ? x_raw.z : x_raw.w));
                x_tile[tm_base][tk_base + w * 2u]      = half(as_type<float>((pair & 0xFFFFu) << 16u));
                x_tile[tm_base][tk_base + w * 2u + 1u] = half(as_type<float>(pair & 0xFFFF0000u));
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                uint gk = gk_base + i;
                x_tile[tm_base][tk_base + i] = (gm < params.M && gk < params.K)
                    ? half(bf16_to_f32(input_x[gm * params.K + gk]))
                    : 0.0h;
            }
        }

        // 128 threads load and dequantize 64x32 W tile (16 elements/thread)
        const uint col_n = linear_tid >> 2u;       // 0..31
        const uint sub_k = linear_tid & 3u;        // 0..3
        const uint gn    = global_n_base + col_n;

        if (gn < params.N) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            device const uint* w_u = reinterpret_cast<device const uint*>(weights + idx);
            ushort2 sb = scales_and_biases[idx];
            float scale = bf16_to_f32(sb.x);
            float bias  = bf16_to_f32(sb.y);

            uint q0 = w_u[sub_k * 2u];
            uint q1 = w_u[sub_k * 2u + 1u];
            uint k0 = sub_k * 16u;
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                uint byte0 = (q0 >> (b * 8u)) & 0xFFu;
                uint byte1 = (q1 >> (b * 8u)) & 0xFFu;
                w_tile[k0 + b * 2u][col_n]          = half(fma(float(byte0 & 0x0Fu), scale, bias));
                w_tile[k0 + b * 2u + 1u][col_n]     = half(fma(float(byte0 >> 4u),   scale, bias));
                w_tile[k0 + 8u + b * 2u][col_n]     = half(fma(float(byte1 & 0x0Fu), scale, bias));
                w_tile[k0 + 8u + b * 2u + 1u][col_n]= half(fma(float(byte1 >> 4u),   scale, bias));
            }
        } else {
            uint k_start = sub_k * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                w_tile[k_start + i][col_n] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k_step = 0u; k_step < 8u; ++k_step) {
            simdgroup_matrix<half, 8, 8> a_mat, b_mat0, b_mat1;
            simdgroup_load(a_mat,  &x_tile[m_sub][k_step * 8u], STRIDE_K);
            simdgroup_load(b_mat0, &w_tile[k_step * 8u][n_sub], TGP_N);
            simdgroup_load(b_mat1, &w_tile[k_step * 8u][n_sub + 8u], TGP_N);
            simdgroup_multiply_accumulate(acc0, a_mat, b_mat0, acc0);
            simdgroup_multiply_accumulate(acc1, a_mat, b_mat1, acc1);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, &out_tile[m_sub][n_sub], TGP_N);
    simdgroup_store(acc1, &out_tile[m_sub][n_sub + 8u], TGP_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint step = 0u; step < 4u; ++step) {
        uint elem = linear_tid * 4u + step;
        if (elem < TGP_M * TGP_N) {
            uint tm = elem / TGP_N;
            uint tn = elem % TGP_N;
            uint gm = global_m_base + tm;
            uint gn = global_n_base + tn;
            if (gm < params.M && gn < params.N) {
                output_y[gm * params.N + gn] = f32_to_bf16(out_tile[tm][tn]);
            }
        }
    }
}

/// Hardware simdgroup_matrix Batched Prefill GEMM for M >= 64 (Aligned Split Q4 version).
kernel void q4_aligned_batched_simdgroup_gemm_m64(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint2                              tgp_id            [[threadgroup_position_in_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 64u;
    constexpr uint TGP_N    = 32u;
    constexpr uint TILE_K   = 64u;
    constexpr uint STRIDE_K = 68u;

    threadgroup half  x_tile[TGP_M][STRIDE_K];
    threadgroup half  w_tile[TILE_K][TGP_N];
    threadgroup float out_tile[TGP_M][TGP_N];

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane;

    const uint m_sub = (simd_id / 2u) * 16u;
    const uint n_sub = (simd_id % 2u) * 16u;

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk_idx = 0; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base = blk_idx * TILE_K;

        const uint tm_base = linear_tid >> 2u;
        const uint tk_base = (linear_tid & 3u) * 16u;
        const uint gm      = global_m_base + tm_base;
        const uint gk_base = k_base + tk_base;

        if (gm < params.M && gk_base + 15u < params.K) {
            uint4 x_raw0 = *reinterpret_cast<device const uint4*>(input_x + gm * params.K + gk_base);
            uint4 x_raw1 = *reinterpret_cast<device const uint4*>(input_x + gm * params.K + gk_base + 8u);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint pair0 = (w == 0u) ? x_raw0.x : ((w == 1u) ? x_raw0.y : ((w == 2u) ? x_raw0.z : x_raw0.w));
                uint pair1 = (w == 0u) ? x_raw1.x : ((w == 1u) ? x_raw1.y : ((w == 2u) ? x_raw1.z : x_raw1.w));
                x_tile[tm_base][tk_base + w * 2u]          = half(as_type<float>((pair0 & 0xFFFFu) << 16u));
                x_tile[tm_base][tk_base + w * 2u + 1u]     = half(as_type<float>(pair0 & 0xFFFF0000u));
                x_tile[tm_base][tk_base + 8u + w * 2u]     = half(as_type<float>((pair1 & 0xFFFFu) << 16u));
                x_tile[tm_base][tk_base + 8u + w * 2u + 1u] = half(as_type<float>(pair1 & 0xFFFF0000u));
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint gk = gk_base + i;
                x_tile[tm_base][tk_base + i] = (gm < params.M && gk < params.K)
                    ? half(bf16_to_f32(input_x[gm * params.K + gk]))
                    : 0.0h;
            }
        }

        const uint col_n = linear_tid >> 3u;
        const uint sub_k = linear_tid & 7u;
        const uint gn    = global_n_base + col_n;

        if (gn < params.N) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            uint q_words = reinterpret_cast<device const uint*>(weights + idx)[sub_k];
            ushort2 sb   = scales_and_biases[idx];
            float scale  = bf16_to_f32(sb.x);
            float bias   = bf16_to_f32(sb.y);
            uint k0      = sub_k * 8u;
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                uchar packed = uchar((q_words >> (b * 8u)) & 0xFFu);
                w_tile[k0 + b * 2u][col_n]      = half(fma(float(packed & 0x0Fu), scale, bias));
                w_tile[k0 + b * 2u + 1u][col_n] = half(fma(float(packed >> 4u),   scale, bias));
            }
        } else {
            uint k_start = sub_k * 8u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                w_tile[k_start + i][col_n] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k_step = 0u; k_step < 8u; ++k_step) {
            simdgroup_matrix<half, 8, 8> b_mat0, b_mat1, a_mat0, a_mat1;
            simdgroup_load(b_mat0, &w_tile[k_step * 8u][n_sub], TGP_N);
            simdgroup_load(b_mat1, &w_tile[k_step * 8u][n_sub + 8u], TGP_N);
            simdgroup_load(a_mat0, &x_tile[m_sub][k_step * 8u], STRIDE_K);
            simdgroup_load(a_mat1, &x_tile[m_sub + 8u][k_step * 8u], STRIDE_K);
            simdgroup_multiply_accumulate(acc00, a_mat0, b_mat0, acc00);
            simdgroup_multiply_accumulate(acc01, a_mat0, b_mat1, acc01);
            simdgroup_multiply_accumulate(acc10, a_mat1, b_mat0, acc10);
            simdgroup_multiply_accumulate(acc11, a_mat1, b_mat1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &out_tile[m_sub][n_sub], TGP_N);
    simdgroup_store(acc01, &out_tile[m_sub][n_sub + 8u], TGP_N);
    simdgroup_store(acc10, &out_tile[m_sub + 8u][n_sub], TGP_N);
    simdgroup_store(acc11, &out_tile[m_sub + 8u][n_sub + 8u], TGP_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint step = 0u; step < 8u; ++step) {
        uint elem = linear_tid * 8u + step;
        if (elem < TGP_M * TGP_N) {
            uint tm = elem / TGP_N;
            uint tn = elem % TGP_N;
            uint gm = global_m_base + tm;
            uint gn = global_n_base + tn;
            if (gm < params.M && gn < params.N) {
                output_y[gm * params.N + gn] = f32_to_bf16(out_tile[tm][tn]);
            }
        }
    }
}

/// Hardware simdgroup_matrix Batched Prefill GEMM for M >= 2 (BlockQ4Group64 fallback).
kernel void q4_g64_batched_simdgroup_gemm_m16(
    device const BlockQ4Group64* weights   [[buffer(0)]],
    device const ushort*         input_x   [[buffer(1)]],
    device ushort*               output_y  [[buffer(2)]],
    constant GemmParams&         params    [[buffer(3)]],
    uint2                        tgp_id    [[threadgroup_position_in_grid]],
    uint                         simd_id   [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 16u;
    constexpr uint TGP_N    = 32u;
    constexpr uint TILE_K   = 64u;
    constexpr uint STRIDE_K = 68u;

    threadgroup half  x_tile[TGP_M][STRIDE_K];
    threadgroup half  w_tile[TILE_K][TGP_N];
    threadgroup float out_tile[TGP_M][TGP_N];

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane;

    const uint m_sub = (simd_id / 2u) * 8u;
    const uint n_sub = (simd_id % 2u) * 16u;

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk_idx = 0; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base = blk_idx * TILE_K;

        const uint tm_base = linear_tid >> 3u;
        const uint tk_base = (linear_tid & 7u) * 8u;
        const uint gm      = global_m_base + tm_base;
        const uint gk_base = k_base + tk_base;

        if (gm < params.M && gk_base + 7u < params.K) {
            uint4 x_raw = *reinterpret_cast<device const uint4*>(input_x + gm * params.K + gk_base);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint pair = (w == 0u) ? x_raw.x : ((w == 1u) ? x_raw.y : ((w == 2u) ? x_raw.z : x_raw.w));
                x_tile[tm_base][tk_base + w * 2u]      = half(as_type<float>((pair & 0xFFFFu) << 16u));
                x_tile[tm_base][tk_base + w * 2u + 1u] = half(as_type<float>(pair & 0xFFFF0000u));
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                uint gk = gk_base + i;
                x_tile[tm_base][tk_base + i] = (gm < params.M && gk < params.K)
                    ? half(bf16_to_f32(input_x[gm * params.K + gk]))
                    : 0.0h;
            }
        }

        const uint col_n = linear_tid >> 2u;
        const uint sub_k = linear_tid & 3u;
        const uint gn    = global_n_base + col_n;

        if (gn < params.N) {
            device const BlockQ4Group64& blk = weights[gn * params.num_k_blocks + blk_idx];
            uint sb_raw = *reinterpret_cast<device const uint*>(&blk);
            float scale = as_type<float>((sb_raw & 0xFFFFu) << 16u);
            float bias  = as_type<float>(sb_raw & 0xFFFF0000u);

            uint byte_start = sub_k * 8u;
            uint q0 = *reinterpret_cast<device const uint*>(blk.qs + byte_start);
            uint q1 = *reinterpret_cast<device const uint*>(blk.qs + byte_start + 4u);
            uint k0 = sub_k * 16u;
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                uint byte0 = (q0 >> (b * 8u)) & 0xFFu;
                uint byte1 = (q1 >> (b * 8u)) & 0xFFu;
                w_tile[k0 + b * 2u][col_n]          = half(fma(float(byte0 & 0x0Fu), scale, bias));
                w_tile[k0 + b * 2u + 1u][col_n]     = half(fma(float(byte0 >> 4u),   scale, bias));
                w_tile[k0 + 8u + b * 2u][col_n]     = half(fma(float(byte1 & 0x0Fu), scale, bias));
                w_tile[k0 + 8u + b * 2u + 1u][col_n]= half(fma(float(byte1 >> 4u),   scale, bias));
            }
        } else {
            uint k_start = sub_k * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                w_tile[k_start + i][col_n] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k_step = 0u; k_step < 8u; ++k_step) {
            simdgroup_matrix<half, 8, 8> a_mat, b_mat0, b_mat1;
            simdgroup_load(a_mat,  &x_tile[m_sub][k_step * 8u], STRIDE_K);
            simdgroup_load(b_mat0, &w_tile[k_step * 8u][n_sub], TGP_N);
            simdgroup_load(b_mat1, &w_tile[k_step * 8u][n_sub + 8u], TGP_N);
            simdgroup_multiply_accumulate(acc0, a_mat, b_mat0, acc0);
            simdgroup_multiply_accumulate(acc1, a_mat, b_mat1, acc1);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, &out_tile[m_sub][n_sub], TGP_N);
    simdgroup_store(acc1, &out_tile[m_sub][n_sub + 8u], TGP_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint step = 0u; step < 4u; ++step) {
        uint elem = linear_tid * 4u + step;
        if (elem < TGP_M * TGP_N) {
            uint tm = elem / TGP_N;
            uint tn = elem % TGP_N;
            uint gm = global_m_base + tm;
            uint gn = global_n_base + tn;
            if (gm < params.M && gn < params.N) {
                output_y[gm * params.N + gn] = f32_to_bf16(out_tile[tm][tn]);
            }
        }
    }
}

/// Hardware simdgroup_matrix Batched QKV Prefill GEMM for 2 <= M < 64 (TGP_M=16, TGP_N=32, TILE_K=64).
kernel void q4_g64_batched_simdgroup_qkv_gemm_m16(
    device const BlockQ4Group64* q_weights [[buffer(0)]],
    device const BlockQ4Group64* k_weights [[buffer(1)]],
    device const BlockQ4Group64* v_weights [[buffer(2)]],
    device const ushort*         input_x   [[buffer(3)]],
    device ushort*               q_out     [[buffer(4)]],
    device ushort*               k_out     [[buffer(5)]],
    device ushort*               v_out     [[buffer(6)]],
    device const ushort*         q_bias    [[buffer(7)]],
    device const ushort*         k_bias    [[buffer(8)]],
    device const ushort*         v_bias    [[buffer(9)]],
    constant QkvGemmParams&      params    [[buffer(10)]],
    uint2                        tgp_id    [[threadgroup_position_in_grid]],
    uint                         simd_id   [[simdgroup_index_in_threadgroup]],
    uint                         simd_lane [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 16u;
    constexpr uint TGP_N    = 32u;
    constexpr uint TILE_K   = 64u;
    constexpr uint STRIDE_K = 68u;

    const uint total_n = params.q_dim + params.k_dim + params.v_dim;
    const bool has_bias = get_fc_has_qkv_bias() || (params.has_bias != 0u);

    threadgroup half  x_tile[TGP_M][STRIDE_K];
    threadgroup half  w_tile[TILE_K][TGP_N];
    threadgroup float out_tile[TGP_M][TGP_N];

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane;

    const uint m_sub = (simd_id / 2u) * 8u;
    const uint n_sub = (simd_id % 2u) * 16u;

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base = blk_idx * TILE_K;

        const uint tm_base = linear_tid >> 3u;
        const uint tk_base = (linear_tid & 7u) * 8u;
        const uint gm      = global_m_base + tm_base;
        const uint gk_base = k_base + tk_base;

        if (gm < params.M && gk_base + 7u < params.K) {
            uint4 x_raw = *reinterpret_cast<device const uint4*>(input_x + gm * params.K + gk_base);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint pair = (w == 0u) ? x_raw.x : ((w == 1u) ? x_raw.y : ((w == 2u) ? x_raw.z : x_raw.w));
                x_tile[tm_base][tk_base + w * 2u]      = half(as_type<float>((pair & 0xFFFFu) << 16u));
                x_tile[tm_base][tk_base + w * 2u + 1u] = half(as_type<float>(pair & 0xFFFF0000u));
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                uint gk = gk_base + i;
                x_tile[tm_base][tk_base + i] = (gm < params.M && gk < params.K)
                    ? half(bf16_to_f32(input_x[gm * params.K + gk]))
                    : 0.0h;
            }
        }

        const uint col_n = linear_tid >> 2u;
        const uint sub_k = linear_tid & 3u;
        const uint gn    = global_n_base + col_n;

        if (gn < total_n) {
            device const BlockQ4Group64* w_ptr;
            uint local_row;
            if (gn < params.q_dim) {
                w_ptr = q_weights;
                local_row = gn;
            } else if (gn < params.q_dim + params.k_dim) {
                w_ptr = k_weights;
                local_row = gn - params.q_dim;
            } else {
                w_ptr = v_weights;
                local_row = gn - (params.q_dim + params.k_dim);
            }

            device const BlockQ4Group64& blk = w_ptr[local_row * params.num_k_blocks + blk_idx];
            uint sb_raw = *reinterpret_cast<device const uint*>(&blk);
            float scale = as_type<float>((sb_raw & 0xFFFFu) << 16u);
            float bias  = as_type<float>(sb_raw & 0xFFFF0000u);

            uint byte_start = sub_k * 8u;
            uint q0 = *reinterpret_cast<device const uint*>(blk.qs + byte_start);
            uint q1 = *reinterpret_cast<device const uint*>(blk.qs + byte_start + 4u);
            uint k0 = sub_k * 16u;
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                uint byte0 = (q0 >> (b * 8u)) & 0xFFu;
                uint byte1 = (q1 >> (b * 8u)) & 0xFFu;
                w_tile[k0 + b * 2u][col_n]          = half(fma(float(byte0 & 0x0Fu), scale, bias));
                w_tile[k0 + b * 2u + 1u][col_n]     = half(fma(float(byte0 >> 4u),   scale, bias));
                w_tile[k0 + 8u + b * 2u][col_n]     = half(fma(float(byte1 & 0x0Fu), scale, bias));
                w_tile[k0 + 8u + b * 2u + 1u][col_n]= half(fma(float(byte1 >> 4u),   scale, bias));
            }
        } else {
            uint k_start = sub_k * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                w_tile[k_start + i][col_n] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k_step = 0u; k_step < 8u; ++k_step) {
            simdgroup_matrix<half, 8, 8> a_mat, b_mat0, b_mat1;
            simdgroup_load(a_mat,  &x_tile[m_sub][k_step * 8u], STRIDE_K);
            simdgroup_load(b_mat0, &w_tile[k_step * 8u][n_sub], TGP_N);
            simdgroup_load(b_mat1, &w_tile[k_step * 8u][n_sub + 8u], TGP_N);
            simdgroup_multiply_accumulate(acc0, a_mat, b_mat0, acc0);
            simdgroup_multiply_accumulate(acc1, a_mat, b_mat1, acc1);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, &out_tile[m_sub][n_sub], TGP_N);
    simdgroup_store(acc1, &out_tile[m_sub][n_sub + 8u], TGP_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint step = 0u; step < 4u; ++step) {
        uint elem = linear_tid * 4u + step;
        if (elem < TGP_M * TGP_N) {
            uint tm = elem / TGP_N;
            uint tn = elem % TGP_N;
            uint gm = global_m_base + tm;
            uint gn = global_n_base + tn;
            if (gm < params.M && gn < total_n) {
                float val = out_tile[tm][tn];
                if (gn < params.q_dim) {
                    if (has_bias) val += bf16_to_f32(q_bias[gn]);
                    q_out[gm * params.q_dim + gn] = f32_to_bf16(val);
                } else if (gn < params.q_dim + params.k_dim) {
                    uint k_idx = gn - params.q_dim;
                    if (has_bias) val += bf16_to_f32(k_bias[k_idx]);
                    k_out[gm * params.k_dim + k_idx] = f32_to_bf16(val);
                } else {
                    uint v_idx = gn - (params.q_dim + params.k_dim);
                    if (has_bias) val += bf16_to_f32(v_bias[v_idx]);
                    v_out[gm * params.v_dim + v_idx] = f32_to_bf16(val);
                }
            }
        }
    }
}

/// Hardware simdgroup_matrix Fused Gate+Up+SwiGLU Prefill GEMM for 2 <= M < 64 (Aligned Split Q4).
kernel void q4_aligned_batched_simdgroup_gate_up_swiglu_gemm_m16(
    device const ScaledAlignedQ4Block* gate_weights     [[buffer(0)]],
    device const ushort2*              gate_scales_bias [[buffer(1)]],
    device const ScaledAlignedQ4Block* up_weights       [[buffer(2)]],
    device const ushort2*              up_scales_bias   [[buffer(3)]],
    device const ushort*               input_x          [[buffer(4)]],
    device ushort*                     mlp_out          [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params           [[buffer(6)]],
    uint2                              tgp_id           [[threadgroup_position_in_grid]],
    uint                               simd_id          [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane        [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 16u;
    constexpr uint TGP_N    = 32u;
    constexpr uint TILE_K   = 64u;
    constexpr uint STRIDE_K = 68u;

    const uint act_var = (get_fc_activation_variant() != 0u) ? get_fc_activation_variant() : params.activation_variant;

    threadgroup half  x_tile[TGP_M][STRIDE_K];
    threadgroup half  wg_tile[TILE_K][TGP_N];
    threadgroup half  wu_tile[TILE_K][TGP_N];
    threadgroup float gate_out_tile[TGP_M][TGP_N];
    threadgroup float up_out_tile[TGP_M][TGP_N];

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane;

    const uint m_sub = (simd_id / 2u) * 8u;
    const uint n_sub = (simd_id % 2u) * 16u;

    simdgroup_matrix<float, 8, 8> acc_g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base  = blk_idx * TILE_K;
        const uint tm_base = linear_tid >> 3u;
        const uint tk_base = (linear_tid & 7u) * 8u;
        const uint gm      = global_m_base + tm_base;
        const uint gk_base = k_base + tk_base;

        if (gm < params.M && gk_base + 7u < params.K) {
            uint4 x_raw = *reinterpret_cast<device const uint4*>(input_x + gm * params.K + gk_base);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint pair = (w == 0u) ? x_raw.x : ((w == 1u) ? x_raw.y : ((w == 2u) ? x_raw.z : x_raw.w));
                x_tile[tm_base][tk_base + w * 2u]      = half(as_type<float>((pair & 0xFFFFu) << 16u));
                x_tile[tm_base][tk_base + w * 2u + 1u] = half(as_type<float>(pair & 0xFFFF0000u));
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                uint gk = gk_base + i;
                x_tile[tm_base][tk_base + i] = (gm < params.M && gk < params.K)
                    ? half(bf16_to_f32(input_x[gm * params.K + gk]))
                    : 0.0h;
            }
        }

        const uint col_n = linear_tid >> 2u;
        const uint sub_k = linear_tid & 3u;
        const uint gn    = global_n_base + col_n;

        if (gn < params.intermediate_size) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            device const uint* wg_u = reinterpret_cast<device const uint*>(gate_weights + idx);
            device const uint* wu_u = reinterpret_cast<device const uint*>(up_weights + idx);
            ushort2 sbg = gate_scales_bias[idx];
            ushort2 sbu = up_scales_bias[idx];
            float sg = bf16_to_f32(sbg.x), bg = bf16_to_f32(sbg.y);
            float su = bf16_to_f32(sbu.x), bu = bf16_to_f32(sbu.y);

            uint qg0 = wg_u[sub_k * 2u], qg1 = wg_u[sub_k * 2u + 1u];
            uint qu0 = wu_u[sub_k * 2u], qu1 = wu_u[sub_k * 2u + 1u];
            uint k0  = sub_k * 16u;
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                uint bg0 = (qg0 >> (b * 8u)) & 0xFFu, bg1 = (qg1 >> (b * 8u)) & 0xFFu;
                uint bu0 = (qu0 >> (b * 8u)) & 0xFFu, bu1 = (qu1 >> (b * 8u)) & 0xFFu;
                wg_tile[k0 + b * 2u][col_n]           = half(fma(float(bg0 & 0x0Fu), sg, bg));
                wg_tile[k0 + b * 2u + 1u][col_n]      = half(fma(float(bg0 >> 4u),   sg, bg));
                wg_tile[k0 + 8u + b * 2u][col_n]      = half(fma(float(bg1 & 0x0Fu), sg, bg));
                wg_tile[k0 + 8u + b * 2u + 1u][col_n] = half(fma(float(bg1 >> 4u),   sg, bg));

                wu_tile[k0 + b * 2u][col_n]           = half(fma(float(bu0 & 0x0Fu), su, bu));
                wu_tile[k0 + b * 2u + 1u][col_n]      = half(fma(float(bu0 >> 4u),   su, bu));
                wu_tile[k0 + 8u + b * 2u][col_n]      = half(fma(float(bu1 & 0x0Fu), su, bu));
                wu_tile[k0 + 8u + b * 2u + 1u][col_n] = half(fma(float(bu1 >> 4u),   su, bu));
            }
        } else {
            uint k_start = sub_k * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                wg_tile[k_start + i][col_n] = 0.0h;
                wu_tile[k_start + i][col_n] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k_step = 0u; k_step < 8u; ++k_step) {
            simdgroup_matrix<half, 8, 8> a_mat, bg0, bg1, bu0, bu1;
            simdgroup_load(a_mat, &x_tile[m_sub][k_step * 8u], STRIDE_K);
            simdgroup_load(bg0,   &wg_tile[k_step * 8u][n_sub], TGP_N);
            simdgroup_load(bg1,   &wg_tile[k_step * 8u][n_sub + 8u], TGP_N);
            simdgroup_load(bu0,   &wu_tile[k_step * 8u][n_sub], TGP_N);
            simdgroup_load(bu1,   &wu_tile[k_step * 8u][n_sub + 8u], TGP_N);
            simdgroup_multiply_accumulate(acc_g0, a_mat, bg0, acc_g0);
            simdgroup_multiply_accumulate(acc_g1, a_mat, bg1, acc_g1);
            simdgroup_multiply_accumulate(acc_u0, a_mat, bu0, acc_u0);
            simdgroup_multiply_accumulate(acc_u1, a_mat, bu1, acc_u1);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc_g0, &gate_out_tile[m_sub][n_sub], TGP_N);
    simdgroup_store(acc_g1, &gate_out_tile[m_sub][n_sub + 8u], TGP_N);
    simdgroup_store(acc_u0, &up_out_tile[m_sub][n_sub], TGP_N);
    simdgroup_store(acc_u1, &up_out_tile[m_sub][n_sub + 8u], TGP_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint step = 0u; step < 4u; ++step) {
        uint elem = linear_tid * 4u + step;
        if (elem < TGP_M * TGP_N) {
            uint tm = elem / TGP_N;
            uint tn = elem % TGP_N;
            uint gm = global_m_base + tm;
            uint gn = global_n_base + tn;
            if (gm < params.M && gn < params.intermediate_size) {
                float g = gate_out_tile[tm][tn];
                float u = up_out_tile[tm][tn];
                mlp_out[gm * params.intermediate_size + gn] =
                    f32_to_bf16(eval_gated_activation(g, act_var) * u);
            }
        }
    }
}

/// Skinny Batched Decode GEMM for 2 <= M <= 8 (Aligned Split Q4, zero SRAM barriers).
/// Streams each weight block once from DRAM across 8 lanes/block and multiplies against M vectors.
/// Grid: N.div_ceil(4) threadgroups, Threads: 128 (4 SIMDgroups = 4 rows/threadgroup).
kernel void q4_aligned_decode_skinny_gemm(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]], // bf16 [M, K]
    device ushort*                     output_y          [[buffer(3)]], // bf16 [M, N]
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint num_blocks  = params.num_k_blocks;
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;
    const uint M           = min(params.M, 8u);

    for (uint tile_x = tgp_pos.x; tile_x < (params.N + 3u) / 4u; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 4u + simd_id;
        if (row_idx >= params.N) {
            continue;
        }

        device const ScaledAlignedQ4Block* r_w  = weights + (row_idx * num_blocks);
        device const ushort2*              r_sb = scales_and_biases + (row_idx * num_blocks);

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
            uint w_word = reinterpret_cast<device const uint*>(r_w + blk_idx)[sub_lane];
            ushort2 sb  = r_sb[blk_idx];
            float scale = bf16_to_f32(sb.x);
            float bias  = bf16_to_f32(sb.y);

            float q0 = float(w_word & 0x0Fu);
            float q1 = float((w_word >> 4u)  & 0x0Fu);
            float q2 = float((w_word >> 8u)  & 0x0Fu);
            float q3 = float((w_word >> 12u) & 0x0Fu);
            float q4 = float((w_word >> 16u) & 0x0Fu);
            float q5 = float((w_word >> 20u) & 0x0Fu);
            float q6 = float((w_word >> 24u) & 0x0Fu);
            float q7 = float((w_word >> 28u) & 0x0Fu);

            uint k_off = blk_idx * 64u + sub_lane * 8u;
            for (uint m = 0u; m < M; ++m) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + m * params.K + k_off);
                float x0 = as_type<float>((x_vec.x & 0xFFFFu) << 16u);
                float x1 = as_type<float>(x_vec.x & 0xFFFF0000u);
                float x2 = as_type<float>((x_vec.y & 0xFFFFu) << 16u);
                float x3 = as_type<float>(x_vec.y & 0xFFFF0000u);
                float x4 = as_type<float>((x_vec.z & 0xFFFFu) << 16u);
                float x5 = as_type<float>(x_vec.z & 0xFFFF0000u);
                float x6 = as_type<float>((x_vec.w & 0xFFFFu) << 16u);
                float x7 = as_type<float>(x_vec.w & 0xFFFF0000u);
                float sum_x  = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                float sum_qx = fma(q0, x0, fma(q1, x1, fma(q2, x2, fma(q3, x3,
                               fma(q4, x4, fma(q5, x5, fma(q6, x6, q7 * x7)))))));
                acc[m] += fma(sum_qx, scale, sum_x * bias);
            }
        }

        for (uint m = 0u; m < M; ++m) {
            float res = simd_sum(acc[m]);
            if (simd_lane == 0u) {
                output_y[m * params.N + row_idx] = f32_to_bf16(res);
            }
        }
    }
}

// ============================================================================
// 9. GGUF Q8_0 Decode GEMV Kernel (32-element symmetric INT8 blocks, 34B/block)
// ============================================================================

struct BlockQ8_0 {
    half d;
    char qs[32];
};

kernel void q8_0_decode_gemv(
    device const BlockQ8_0* weights  [[buffer(0)]],
    device const ushort*    input_x  [[buffer(1)]],
    device ushort*          output_y [[buffer(2)]],
    constant GemmParams&    params   [[buffer(3)]],
    uint3                   tgp_pos  [[threadgroup_position_in_grid]],
    uint3                   grid_dim [[threadgroups_per_grid]],
    uint                    simd_id  [[simdgroup_index_in_threadgroup]],
    uint                    simd_lane [[thread_index_in_simdgroup]]
) {
    const uint num_q8_blocks = (params.K + 31u) / 32u;
    for (uint tile_x = tgp_pos.x; tile_x < (params.N + 3u) / 4u; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 4u + simd_id;
        if (row_idx >= params.N) {
            continue;
        }
        device const BlockQ8_0* row_blocks = weights + (row_idx * num_q8_blocks);
        float acc = 0.0f;
        for (uint blk_idx = simd_lane; blk_idx < num_q8_blocks; blk_idx += 32u) {
            device const BlockQ8_0& blk = row_blocks[blk_idx];
            float d = float(blk.d);
            float sum_qx = 0.0f;
            uint x_base = blk_idx * 32u;
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                sum_qx = fma(float(blk.qs[i]), bf16_to_f32(input_x[x_base + i]), sum_qx);
            }
            acc += d * sum_qx;
        }
        float res = simd_sum(acc);
        if (simd_lane == 0u) {
            output_y[row_idx] = f32_to_bf16(res);
        }
    }
}

// ============================================================================
// 10. GGUF Q4_K Decode GEMV Kernel (256-element super-blocks, 144B/block)
// ============================================================================

struct BlockQ4K {
    half  d;
    half  dmin;
    uchar scales[12];
    uchar qs[128];
};

inline void q4_k_get_scale_min(
    uint j,
    device const uchar* scales,
    thread uchar& sc_out,
    thread uchar& min_out
) {
    if (j < 4u) {
        sc_out  = scales[j] & 63u;
        min_out = scales[j + 4u] & 63u;
    } else {
        sc_out  = (scales[j + 4u] & 0x0Fu) | ((scales[j - 4u] >> 6u) << 4u);
        min_out = (scales[j + 4u] >> 4u)   | ((scales[j] >> 6u) << 4u);
    }
}

kernel void q4_k_decode_gemv(
    device const BlockQ4K* weights  [[buffer(0)]],
    device const ushort*   input_x  [[buffer(1)]],
    device ushort*         output_y [[buffer(2)]],
    constant GemmParams&   params   [[buffer(3)]],
    uint3                  tgp_pos  [[threadgroup_position_in_grid]],
    uint3                  grid_dim [[threadgroups_per_grid]],
    uint                   simd_id  [[simdgroup_index_in_threadgroup]],
    uint                   simd_lane [[thread_index_in_simdgroup]]
) {
    const uint num_k_blocks = (params.K + 255u) / 256u;
    for (uint tile_x = tgp_pos.x; tile_x < (params.N + 3u) / 4u; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 4u + simd_id;
        if (row_idx >= params.N) {
            continue;
        }
        device const BlockQ4K* row_blocks = weights + (row_idx * num_k_blocks);
        float acc = 0.0f;

        for (uint blk_idx = 0u; blk_idx < num_k_blocks; ++blk_idx) {
            device const BlockQ4K& blk = row_blocks[blk_idx];
            const float d    = float(blk.d);
            const float dmin = float(blk.dmin);
            const uint blk_k_base = blk_idx * 256u;

            for (uint chunk = 0u; chunk < 4u; ++chunk) {
                uchar sc0, m0, sc1, m1;
                q4_k_get_scale_min(chunk * 2u,      blk.scales, sc0, m0);
                q4_k_get_scale_min(chunk * 2u + 1u, blk.scales, sc1, m1);

                const uchar packed = blk.qs[chunk * 32u + simd_lane];
                const float q_lo   = float(packed & 0x0Fu);
                const float q_hi   = float(packed >> 4u);

                const uint idx_lo = blk_k_base + chunk * 64u + simd_lane;
                const uint idx_hi = idx_lo + 32u;

                const float x_lo = (idx_lo < params.K) ? bf16_to_f32(input_x[idx_lo]) : 0.0f;
                const float x_hi = (idx_hi < params.K) ? bf16_to_f32(input_x[idx_hi]) : 0.0f;

                acc += d * float(sc0) * (q_lo * x_lo) - dmin * float(m0) * x_lo;
                acc += d * float(sc1) * (q_hi * x_hi) - dmin * float(m1) * x_hi;
            }
        }

        float res = simd_sum(acc);
        if (simd_lane == 0u) {
            output_y[row_idx] = f32_to_bf16(res);
        }
    }
}

// ============================================================================
// Shared Prefill GEMM Helpers (Swizzle, Native half Dequant, Vector Epilogue)
// ============================================================================

/// L2/SLC tile swizzling for 64x64 grids: groups N-strips of 4 tiles across M-rows
/// so concurrent threadgroups across GPU cores share weight & activation blocks in L2/SLC.
inline uint2 swizzle_tgp_m64_n64(uint2 tgp_id, uint2 grid_dim) {
    constexpr uint SWIZZLE_N = 4u;
    const uint linear_tg  = tgp_id.y * grid_dim.x + tgp_id.x;
    const uint strip_size = SWIZZLE_N * grid_dim.y;
    const uint strip_idx  = linear_tg / strip_size;
    const uint in_strip   = linear_tg - strip_idx * strip_size;
    const uint n_base_tg  = strip_idx * SWIZZLE_N;
    const uint strip_w    = min(SWIZZLE_N, grid_dim.x - n_base_tg);
    return uint2(n_base_tg + (in_strip % strip_w), in_strip / strip_w);
}

struct Half8 {
    half4 lo;
    half4 hi;
};

/// Native half4 Q4 dequantization of 8 nibbles packed in one 32-bit word.
inline Half8 q4_dequant_8_half(uint q_word, half h_scale, half h_bias) {
    uchar4 bytes    = as_type<uchar4>(q_word);
    uchar4 lo_bytes = bytes & uchar4(0x0Fu);
    uchar4 hi_bytes = bytes >> uchar4(4u);
    half4 q_lo = half4(uchar4(lo_bytes.x, hi_bytes.x, lo_bytes.y, hi_bytes.y));
    half4 q_hi = half4(uchar4(lo_bytes.z, hi_bytes.z, lo_bytes.w, hi_bytes.w));
    half4 s4 = half4(h_scale);
    half4 b4 = half4(h_bias);
    return Half8{fma(q_lo, s4, b4), fma(q_hi, s4, b4)};
}

/// Dequantizes 8 Q4 weights via native half4 FMA and stores them along one K-column in SMEM.
inline void q4_store_8_col(
    uint q_word,
    half h_scale,
    half h_bias,
    threadgroup half* w_col_ptr,
    uint stride_n
) {
    Half8 d = q4_dequant_8_half(q_word, h_scale, h_bias);
    w_col_ptr[0u * stride_n] = d.lo.x;
    w_col_ptr[1u * stride_n] = d.lo.y;
    w_col_ptr[2u * stride_n] = d.lo.z;
    w_col_ptr[3u * stride_n] = d.lo.w;
    w_col_ptr[4u * stride_n] = d.hi.x;
    w_col_ptr[5u * stride_n] = d.hi.y;
    w_col_ptr[6u * stride_n] = d.hi.z;
    w_col_ptr[7u * stride_n] = d.hi.w;
}

/// Dequantizes 4 Q8 weights via native half4 FMA and stores them along one K-column in SMEM.
inline void q8_store_4_col(
    uint q_word,
    half h_scale,
    half h_bias,
    threadgroup half* w_col_ptr,
    uint stride_n
) {
    half4 d = fma(half4(as_type<uchar4>(q_word)), half4(h_scale), half4(h_bias));
    w_col_ptr[0u * stride_n] = d.x;
    w_col_ptr[1u * stride_n] = d.y;
    w_col_ptr[2u * stride_n] = d.z;
    w_col_ptr[3u * stride_n] = d.w;
}

/// Loads 8 BF16 activations (128-bit coalesced uint4 when aligned & in-bounds) into SMEM as half.
inline void load_x_bf16_8(
    device const ushort* input_x,
    uint gm,
    uint gk_base,
    uint M,
    uint K,
    threadgroup half* dst
) {
    if (gm < M && gk_base + 7u < K) {
        uint4 x_raw = *reinterpret_cast<device const uint4*>(input_x + gm * K + gk_base);
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            uint pair = x_raw[w];
            dst[w * 2u]      = half(as_type<float>((pair & 0xFFFFu) << 16u));
            dst[w * 2u + 1u] = half(as_type<float>(pair & 0xFFFF0000u));
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint gk = gk_base + i;
            dst[i] = (gm < M && gk < K) ? half(bf16_to_f32(input_x[gm * K + gk])) : 0.0h;
        }
    }
}

/// Packs 4 f32 values into a single 8-byte uint2 of raw BF16 words.
inline uint2 pack_bf16x4(float v0, float v1, float v2, float v3) {
    uint b0 = uint(f32_to_bf16(v0));
    uint b1 = uint(f32_to_bf16(v1));
    uint b2 = uint(f32_to_bf16(v2));
    uint b3 = uint(f32_to_bf16(v3));
    return uint2(b0 | (b1 << 16u), b2 | (b3 << 16u));
}

/// Packs 8 f32 values into a single 16-byte uint4 of raw BF16 words.
inline uint4 pack_bf16x8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    uint2 lo = pack_bf16x4(v0, v1, v2, v3);
    uint2 hi = pack_bf16x4(v4, v5, v6, v7);
    return uint4(lo.x, lo.y, hi.x, hi.y);
}

/// Shared 9.0 KB SRAM tile for 4-warp 64x32x32 fused Gate+Up+Activation GEMMs (3 tgp/core on M1).
union SharedSwiglu64x32 {
    struct {
        half x[64][36];   // 64 * 36 * 2 = 4,608 B
        half wg[32][36];  // 32 * 36 * 2 = 2,304 B
        half wu[32][36];  // 32 * 36 * 2 = 2,304 B
    } kw;                 // 9,216 B total
    struct {
        float gate[32][32]; // 32 * 32 * 4 = 4,096 B
        float up[32][32];   // 32 * 32 * 4 = 4,096 B
    } out;                  // 8,192 B
};

/// 4-warp MMA inner loop across a 32-element K-half tile for 64x32x32 fused Gate+Up kernels.
inline void gate_up_m64_n32_mma_k32(
    threadgroup SharedSwiglu64x32& smem,
    uint m_sub,
    thread simdgroup_matrix<float, 8, 8>& acc_g00,
    thread simdgroup_matrix<float, 8, 8>& acc_g01,
    thread simdgroup_matrix<float, 8, 8>& acc_g02,
    thread simdgroup_matrix<float, 8, 8>& acc_g03,
    thread simdgroup_matrix<float, 8, 8>& acc_g10,
    thread simdgroup_matrix<float, 8, 8>& acc_g11,
    thread simdgroup_matrix<float, 8, 8>& acc_g12,
    thread simdgroup_matrix<float, 8, 8>& acc_g13,
    thread simdgroup_matrix<float, 8, 8>& acc_u00,
    thread simdgroup_matrix<float, 8, 8>& acc_u01,
    thread simdgroup_matrix<float, 8, 8>& acc_u02,
    thread simdgroup_matrix<float, 8, 8>& acc_u03,
    thread simdgroup_matrix<float, 8, 8>& acc_u10,
    thread simdgroup_matrix<float, 8, 8>& acc_u11,
    thread simdgroup_matrix<float, 8, 8>& acc_u12,
    thread simdgroup_matrix<float, 8, 8>& acc_u13
) {
    constexpr uint STRIDE_K = 36u;
    constexpr uint STRIDE_N = 36u;
    #pragma unroll
    for (uint k_step = 0u; k_step < 4u; ++k_step) {
        simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
        simdgroup_load(a0, &smem.kw.x[m_sub][k_step * 8u], STRIDE_K);
        simdgroup_load(a1, &smem.kw.x[m_sub + 8u][k_step * 8u], STRIDE_K);

        simdgroup_load(b0, &smem.kw.wg[k_step * 8u][0u], STRIDE_N);
        simdgroup_load(b1, &smem.kw.wg[k_step * 8u][8u], STRIDE_N);
        simdgroup_load(b2, &smem.kw.wg[k_step * 8u][16u], STRIDE_N);
        simdgroup_load(b3, &smem.kw.wg[k_step * 8u][24u], STRIDE_N);
        simdgroup_multiply_accumulate(acc_g00, a0, b0, acc_g00);
        simdgroup_multiply_accumulate(acc_g01, a0, b1, acc_g01);
        simdgroup_multiply_accumulate(acc_g02, a0, b2, acc_g02);
        simdgroup_multiply_accumulate(acc_g03, a0, b3, acc_g03);
        simdgroup_multiply_accumulate(acc_g10, a1, b0, acc_g10);
        simdgroup_multiply_accumulate(acc_g11, a1, b1, acc_g11);
        simdgroup_multiply_accumulate(acc_g12, a1, b2, acc_g12);
        simdgroup_multiply_accumulate(acc_g13, a1, b3, acc_g13);

        simdgroup_load(b0, &smem.kw.wu[k_step * 8u][0u], STRIDE_N);
        simdgroup_load(b1, &smem.kw.wu[k_step * 8u][8u], STRIDE_N);
        simdgroup_load(b2, &smem.kw.wu[k_step * 8u][16u], STRIDE_N);
        simdgroup_load(b3, &smem.kw.wu[k_step * 8u][24u], STRIDE_N);
        simdgroup_multiply_accumulate(acc_u00, a0, b0, acc_u00);
        simdgroup_multiply_accumulate(acc_u01, a0, b1, acc_u01);
        simdgroup_multiply_accumulate(acc_u02, a0, b2, acc_u02);
        simdgroup_multiply_accumulate(acc_u03, a0, b3, acc_u03);
        simdgroup_multiply_accumulate(acc_u10, a1, b0, acc_u10);
        simdgroup_multiply_accumulate(acc_u11, a1, b1, acc_u11);
        simdgroup_multiply_accumulate(acc_u12, a1, b2, acc_u12);
        simdgroup_multiply_accumulate(acc_u13, a1, b3, acc_u13);
    }
}

/// 2-pass epilogue with coalesced uint4 BF16 stores for 4-warp 64x32x32 fused Gate+Up kernels.
inline void gate_up_m64_n32_epilogue(
    threadgroup SharedSwiglu64x32& smem,
    device ushort* mlp_out,
    uint M,
    uint intermediate_size,
    uint global_m_base,
    uint global_n_base,
    uint simd_id,
    uint linear_tid,
    uint act_var,
    simdgroup_matrix<float, 8, 8> acc_g00,
    simdgroup_matrix<float, 8, 8> acc_g01,
    simdgroup_matrix<float, 8, 8> acc_g02,
    simdgroup_matrix<float, 8, 8> acc_g03,
    simdgroup_matrix<float, 8, 8> acc_g10,
    simdgroup_matrix<float, 8, 8> acc_g11,
    simdgroup_matrix<float, 8, 8> acc_g12,
    simdgroup_matrix<float, 8, 8> acc_g13,
    simdgroup_matrix<float, 8, 8> acc_u00,
    simdgroup_matrix<float, 8, 8> acc_u01,
    simdgroup_matrix<float, 8, 8> acc_u02,
    simdgroup_matrix<float, 8, 8> acc_u03,
    simdgroup_matrix<float, 8, 8> acc_u10,
    simdgroup_matrix<float, 8, 8> acc_u11,
    simdgroup_matrix<float, 8, 8> acc_u12,
    simdgroup_matrix<float, 8, 8> acc_u13
) {
    constexpr uint TGP_N = 32u;
    const uint row_out     = linear_tid >> 2u;         // 0..31
    const uint col_group   = (linear_tid & 3u) * 8u;   // 0, 8, 16, 24
    const bool full_n_tile = (global_n_base + 31u < intermediate_size) && ((intermediate_size & 7u) == 0u);

    #pragma unroll
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        if ((simd_id >> 1u) == half_m) {
            uint row_base = (simd_id & 1u) * 16u;
            simdgroup_store(acc_g00, &smem.out.gate[row_base][0u], TGP_N);
            simdgroup_store(acc_g01, &smem.out.gate[row_base][8u], TGP_N);
            simdgroup_store(acc_g02, &smem.out.gate[row_base][16u], TGP_N);
            simdgroup_store(acc_g03, &smem.out.gate[row_base][24u], TGP_N);
            simdgroup_store(acc_g10, &smem.out.gate[row_base + 8u][0u], TGP_N);
            simdgroup_store(acc_g11, &smem.out.gate[row_base + 8u][8u], TGP_N);
            simdgroup_store(acc_g12, &smem.out.gate[row_base + 8u][16u], TGP_N);
            simdgroup_store(acc_g13, &smem.out.gate[row_base + 8u][24u], TGP_N);

            simdgroup_store(acc_u00, &smem.out.up[row_base][0u], TGP_N);
            simdgroup_store(acc_u01, &smem.out.up[row_base][8u], TGP_N);
            simdgroup_store(acc_u02, &smem.out.up[row_base][16u], TGP_N);
            simdgroup_store(acc_u03, &smem.out.up[row_base][24u], TGP_N);
            simdgroup_store(acc_u10, &smem.out.up[row_base + 8u][0u], TGP_N);
            simdgroup_store(acc_u11, &smem.out.up[row_base + 8u][8u], TGP_N);
            simdgroup_store(acc_u12, &smem.out.up[row_base + 8u][16u], TGP_N);
            simdgroup_store(acc_u13, &smem.out.up[row_base + 8u][24u], TGP_N);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gm_out = global_m_base + half_m * 32u + row_out;
        if (gm_out < M) {
            if (full_n_tile) {
                float r0 = eval_gated_activation(smem.out.gate[row_out][col_group],      act_var) * smem.out.up[row_out][col_group];
                float r1 = eval_gated_activation(smem.out.gate[row_out][col_group + 1u], act_var) * smem.out.up[row_out][col_group + 1u];
                float r2 = eval_gated_activation(smem.out.gate[row_out][col_group + 2u], act_var) * smem.out.up[row_out][col_group + 2u];
                float r3 = eval_gated_activation(smem.out.gate[row_out][col_group + 3u], act_var) * smem.out.up[row_out][col_group + 3u];
                float r4 = eval_gated_activation(smem.out.gate[row_out][col_group + 4u], act_var) * smem.out.up[row_out][col_group + 4u];
                float r5 = eval_gated_activation(smem.out.gate[row_out][col_group + 5u], act_var) * smem.out.up[row_out][col_group + 5u];
                float r6 = eval_gated_activation(smem.out.gate[row_out][col_group + 6u], act_var) * smem.out.up[row_out][col_group + 6u];
                float r7 = eval_gated_activation(smem.out.gate[row_out][col_group + 7u], act_var) * smem.out.up[row_out][col_group + 7u];
                *reinterpret_cast<device uint4*>(
                    mlp_out + gm_out * intermediate_size + global_n_base + col_group
                ) = pack_bf16x8(r0, r1, r2, r3, r4, r5, r6, r7);
            } else {
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    uint gn_out = global_n_base + col_group + s;
                    if (gn_out < intermediate_size) {
                        float r = eval_gated_activation(smem.out.gate[row_out][col_group + s], act_var) * smem.out.up[row_out][col_group + s];
                        mlp_out[gm_out * intermediate_size + gn_out] = f32_to_bf16(r);
                    }
                }
            }
        }
        if (half_m == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/// High-occupancy 64x64x32 Aligned Split Q4 Batched Prefill GEMM (8 warps, 8.96 KB SRAM = 3 tgp/core).
/// Halves activation DRAM traffic vs BN=32, uses L2/SLC swizzling, native half dequant, and uint2 stores.
kernel void q4_aligned_batched_simdgroup_gemm_m64_n64(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint2                              tgp_id            [[threadgroup_position_in_grid]],
    uint2                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 64u;
    constexpr uint TGP_N    = 64u;
    constexpr uint TILE_K   = 32u;
    constexpr uint STRIDE_K = 36u;
    constexpr uint STRIDE_N = 68u;

    union SharedTile64 {
        struct {
            half x[TGP_M][STRIDE_K];   // 64 * 36 * 2 = 4,608 B
            half w[TILE_K][STRIDE_N];  // 32 * 68 * 2 = 4,352 B
        } kw;
        float out[32][TGP_N];          // 32 * 64 * 4 = 8,192 B
    };
    threadgroup SharedTile64 smem;

    const uint2 tile_id      = swizzle_tgp_m64_n64(tgp_id, grid_dim);
    const uint global_m_base = tile_id.y * TGP_M;
    const uint global_n_base = tile_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane; // 0..255

    // 4x2 warp layout: each warp owns 16x32 (2x4 accumulators of 8x8)
    const uint m_sub = (simd_id >> 1u) * 16u; // 0, 0, 16, 16, 32, 32, 48, 48
    const uint n_sub = (simd_id & 1u) * 32u;  // 0, 32

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint tm_base = linear_tid >> 2u;        // 0..63
    const uint tk_base = (linear_tid & 3u) * 8u;  // 0, 8, 16, 24
    const uint gm      = global_m_base + tm_base;

    const uint col_n = linear_tid >> 2u;          // 0..63
    const uint sub_k = linear_tid & 3u;           // 0..3
    const uint gn    = global_n_base + col_n;

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_blk_base = blk_idx * 64u;
        half h_scale = 0.0h;
        half h_bias  = 0.0h;
        device const uint* w_u = nullptr;
        if (gn < params.N) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            w_u = reinterpret_cast<device const uint*>(weights + idx);
            ushort2 sb = scales_and_biases[idx];
            h_scale = half(bf16_to_f32(sb.x));
            h_bias  = half(bf16_to_f32(sb.y));
        }

        #pragma unroll
        for (uint k_half = 0u; k_half < 2u; ++k_half) {
            const uint gk_base = k_blk_base + k_half * 32u + tk_base;
            load_x_bf16_8(input_x, gm, gk_base, params.M, params.K, &smem.kw.x[tm_base][tk_base]);

            uint k0 = sub_k * 8u;
            if (gn < params.N) {
                uint q_word = w_u[k_half * 4u + sub_k];
                q4_store_8_col(q_word, h_scale, h_bias, &smem.kw.w[k0][col_n], STRIDE_N);
            } else {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    smem.kw.w[k0 + i][col_n] = 0.0h;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint k_step = 0u; k_step < 4u; ++k_step) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &smem.kw.x[m_sub][k_step * 8u], STRIDE_K);
                simdgroup_load(a1, &smem.kw.x[m_sub + 8u][k_step * 8u], STRIDE_K);
                simdgroup_load(b0, &smem.kw.w[k_step * 8u][n_sub], STRIDE_N);
                simdgroup_load(b1, &smem.kw.w[k_step * 8u][n_sub + 8u], STRIDE_N);
                simdgroup_load(b2, &smem.kw.w[k_step * 8u][n_sub + 16u], STRIDE_N);
                simdgroup_load(b3, &smem.kw.w[k_step * 8u][n_sub + 24u], STRIDE_N);

                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint ep_tm = linear_tid >> 3u;        // 0..31
    const uint ep_tn = (linear_tid & 7u) * 8u;  // 0, 8, ..., 56
    const bool full_n_tile = (global_n_base + 63u < params.N) && ((params.N & 3u) == 0u);

    #pragma unroll
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        if ((half_m == 0u && simd_id < 4u) || (half_m == 1u && simd_id >= 4u)) {
            uint m_local = (half_m == 0u) ? m_sub : (m_sub - 32u);
            simdgroup_store(acc00, &smem.out[m_local][n_sub], TGP_N);
            simdgroup_store(acc01, &smem.out[m_local][n_sub + 8u], TGP_N);
            simdgroup_store(acc02, &smem.out[m_local][n_sub + 16u], TGP_N);
            simdgroup_store(acc03, &smem.out[m_local][n_sub + 24u], TGP_N);
            simdgroup_store(acc10, &smem.out[m_local + 8u][n_sub], TGP_N);
            simdgroup_store(acc11, &smem.out[m_local + 8u][n_sub + 8u], TGP_N);
            simdgroup_store(acc12, &smem.out[m_local + 8u][n_sub + 16u], TGP_N);
            simdgroup_store(acc13, &smem.out[m_local + 8u][n_sub + 24u], TGP_N);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gm_out = global_m_base + half_m * 32u + ep_tm;
        if (gm_out < params.M) {
            if (full_n_tile) {
                device uint2* dst = reinterpret_cast<device uint2*>(
                    output_y + gm_out * params.N + global_n_base + ep_tn
                );
                dst[0] = pack_bf16x4(
                    smem.out[ep_tm][ep_tn],
                    smem.out[ep_tm][ep_tn + 1u],
                    smem.out[ep_tm][ep_tn + 2u],
                    smem.out[ep_tm][ep_tn + 3u]
                );
                dst[1] = pack_bf16x4(
                    smem.out[ep_tm][ep_tn + 4u],
                    smem.out[ep_tm][ep_tn + 5u],
                    smem.out[ep_tm][ep_tn + 6u],
                    smem.out[ep_tm][ep_tn + 7u]
                );
            } else {
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    uint gn_out = global_n_base + ep_tn + s;
                    if (gn_out < params.N) {
                        output_y[gm_out * params.N + gn_out] = f32_to_bf16(smem.out[ep_tm][ep_tn + s]);
                    }
                }
            }
        }
        if (half_m == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/// 32x64x64 Aligned Split Q4 Batched Prefill GEMM (4 warps = 128 threads, 13 KB SRAM = 2 tgp/core).
/// Covers M in [17, 63] in a single pass for M <= 32 and gives 128-bit uint4 coalesced W loads.
kernel void q4_aligned_batched_simdgroup_gemm_m32_n64(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint2                              tgp_id            [[threadgroup_position_in_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 32u;
    constexpr uint TGP_N    = 64u;
    constexpr uint TILE_K   = 64u;
    constexpr uint STRIDE_K = 68u;
    constexpr uint STRIDE_N = 68u;

    union SharedTile32 {
        struct {
            half x[TGP_M][STRIDE_K];   // 32 * 68 * 2 = 4,352 B
            half w[TILE_K][STRIDE_N];  // 64 * 68 * 2 = 8,704 B
        } kw;                          // 13,056 B
        float out[TGP_M][TGP_N];       // 32 * 64 * 4 = 8,192 B
    };
    threadgroup SharedTile32 smem;

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane; // 0..127

    const uint m_sub = (simd_id >> 1u) * 16u; // 0, 0, 16, 16
    const uint n_sub = (simd_id & 1u) * 32u;  // 0, 32

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint tm_base = linear_tid >> 2u;         // 0..31
    const uint tk_base = (linear_tid & 3u) * 16u;  // 0, 16, 32, 48
    const uint gm      = global_m_base + tm_base;

    const uint col_n   = linear_tid >> 1u;         // 0..63
    const uint sub_h   = linear_tid & 1u;          // 0 or 1 (32 weights = uint4)
    const uint gn      = global_n_base + col_n;

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base  = blk_idx * TILE_K;
        const uint gk_base = k_base + tk_base;

        load_x_bf16_8(input_x, gm, gk_base,      params.M, params.K, &smem.kw.x[tm_base][tk_base]);
        load_x_bf16_8(input_x, gm, gk_base + 8u, params.M, params.K, &smem.kw.x[tm_base][tk_base + 8u]);

        uint k_base_w = sub_h * 32u;
        if (gn < params.N) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            uint4 q_vec = reinterpret_cast<device const uint4*>(weights + idx)[sub_h];
            ushort2 sb  = scales_and_biases[idx];
            half h_scale = half(bf16_to_f32(sb.x));
            half h_bias  = half(bf16_to_f32(sb.y));
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                q4_store_8_col(q_vec[w], h_scale, h_bias, &smem.kw.w[k_base_w + w * 8u][col_n], STRIDE_N);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                smem.kw.w[k_base_w + i][col_n] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k_step = 0u; k_step < 8u; ++k_step) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &smem.kw.x[m_sub][k_step * 8u], STRIDE_K);
            simdgroup_load(a1, &smem.kw.x[m_sub + 8u][k_step * 8u], STRIDE_K);
            simdgroup_load(b0, &smem.kw.w[k_step * 8u][n_sub], STRIDE_N);
            simdgroup_load(b1, &smem.kw.w[k_step * 8u][n_sub + 8u], STRIDE_N);
            simdgroup_load(b2, &smem.kw.w[k_step * 8u][n_sub + 16u], STRIDE_N);
            simdgroup_load(b3, &smem.kw.w[k_step * 8u][n_sub + 24u], STRIDE_N);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &smem.out[m_sub][n_sub], TGP_N);
    simdgroup_store(acc01, &smem.out[m_sub][n_sub + 8u], TGP_N);
    simdgroup_store(acc02, &smem.out[m_sub][n_sub + 16u], TGP_N);
    simdgroup_store(acc03, &smem.out[m_sub][n_sub + 24u], TGP_N);
    simdgroup_store(acc10, &smem.out[m_sub + 8u][n_sub], TGP_N);
    simdgroup_store(acc11, &smem.out[m_sub + 8u][n_sub + 8u], TGP_N);
    simdgroup_store(acc12, &smem.out[m_sub + 8u][n_sub + 16u], TGP_N);
    simdgroup_store(acc13, &smem.out[m_sub + 8u][n_sub + 24u], TGP_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ep_row_base = linear_tid >> 3u;       // 0..15
    const uint ep_tn       = (linear_tid & 7u) * 8u; // 0, 8, ..., 56
    const bool full_n_tile = (global_n_base + 63u < params.N) && ((params.N & 3u) == 0u);

    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint tm     = pass * 16u + ep_row_base;
        uint gm_out = global_m_base + tm;
        if (gm_out < params.M) {
            if (full_n_tile) {
                device uint2* dst = reinterpret_cast<device uint2*>(
                    output_y + gm_out * params.N + global_n_base + ep_tn
                );
                dst[0] = pack_bf16x4(
                    smem.out[tm][ep_tn],
                    smem.out[tm][ep_tn + 1u],
                    smem.out[tm][ep_tn + 2u],
                    smem.out[tm][ep_tn + 3u]
                );
                dst[1] = pack_bf16x4(
                    smem.out[tm][ep_tn + 4u],
                    smem.out[tm][ep_tn + 5u],
                    smem.out[tm][ep_tn + 6u],
                    smem.out[tm][ep_tn + 7u]
                );
            } else {
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    uint gn_out = global_n_base + ep_tn + s;
                    if (gn_out < params.N) {
                        output_y[gm_out * params.N + gn_out] = f32_to_bf16(smem.out[tm][ep_tn + s]);
                    }
                }
            }
        }
    }
}

/// 32x64x32 Fused Gate+Up+Activation Aligned Split Q4 Prefill GEMM (4 warps, 10.75 KB SRAM = 2 tgp/core).
kernel void q4_aligned_batched_simdgroup_gate_up_swiglu_gemm_m32_n64(
    device const ScaledAlignedQ4Block* gate_weights     [[buffer(0)]],
    device const ushort2*              gate_scales_bias [[buffer(1)]],
    device const ScaledAlignedQ4Block* up_weights       [[buffer(2)]],
    device const ushort2*              up_scales_bias   [[buffer(3)]],
    device const ushort*               input_x          [[buffer(4)]],
    device ushort*                     mlp_out          [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params           [[buffer(6)]],
    uint2                              tgp_id           [[threadgroup_position_in_grid]],
    uint                               simd_id          [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane        [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 32u;
    constexpr uint TGP_N    = 64u;
    constexpr uint TILE_K   = 32u;
    constexpr uint STRIDE_K = 36u;
    constexpr uint STRIDE_N = 68u;

    const uint act_var = (get_fc_activation_variant() != 0u) ? get_fc_activation_variant() : params.activation_variant;

    union SharedSwiglu32 {
        struct {
            half x[TGP_M][STRIDE_K];    // 2,304 B
            half wg[TILE_K][STRIDE_N];  // 4,352 B
            half wu[TILE_K][STRIDE_N];  // 4,352 B
        } kw;                           // 11,008 B
        struct {
            float gate[16][TGP_N];      // 4,096 B
            float up[16][TGP_N];        // 4,096 B
        } out;                          // 8,192 B
    };
    threadgroup SharedSwiglu32 smem;

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane; // 0..127

    const uint m_sub = (simd_id >> 1u) * 16u; // 0, 0, 16, 16
    const uint n_sub = (simd_id & 1u) * 32u;  // 0, 32

    simdgroup_matrix<float, 8, 8> acc_g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_matrix<float, 8, 8> acc_u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint tm_base = linear_tid >> 2u;        // 0..31
    const uint tk_base = (linear_tid & 3u) * 8u;  // 0, 8, 16, 24
    const uint gm      = global_m_base + tm_base;

    const uint col_n = linear_tid >> 1u;          // 0..63
    const uint sub_h = linear_tid & 1u;           // 0..1 (16 bytes = 32 weights per k_half)
    const uint gn    = global_n_base + col_n;

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_blk_base = blk_idx * 64u;
        half h_sg = 0.0h, h_bg = 0.0h, h_su = 0.0h, h_bu = 0.0h;
        device const uint4* wg_v = nullptr;
        device const uint4* wu_v = nullptr;
        if (gn < params.intermediate_size) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            wg_v = reinterpret_cast<device const uint4*>(gate_weights + idx);
            wu_v = reinterpret_cast<device const uint4*>(up_weights + idx);
            ushort2 sbg = gate_scales_bias[idx];
            ushort2 sbu = up_scales_bias[idx];
            h_sg = half(bf16_to_f32(sbg.x));
            h_bg = half(bf16_to_f32(sbg.y));
            h_su = half(bf16_to_f32(sbu.x));
            h_bu = half(bf16_to_f32(sbu.y));
        }

        #pragma unroll
        for (uint k_half = 0u; k_half < 2u; ++k_half) {
            const uint gk_base = k_blk_base + k_half * 32u + tk_base;
            load_x_bf16_8(input_x, gm, gk_base, params.M, params.K, &smem.kw.x[tm_base][tk_base]);

            uint k0 = sub_h * 16u;
            if (gn < params.intermediate_size) {
                uint4 qg_vec = wg_v[k_half];
                uint4 qu_vec = wu_v[k_half];
                uint qg_w0 = (sub_h == 0u) ? qg_vec.x : qg_vec.z;
                uint qg_w1 = (sub_h == 0u) ? qg_vec.y : qg_vec.w;
                uint qu_w0 = (sub_h == 0u) ? qu_vec.x : qu_vec.z;
                uint qu_w1 = (sub_h == 0u) ? qu_vec.y : qu_vec.w;
                q4_store_8_col(qg_w0, h_sg, h_bg, &smem.kw.wg[k0][col_n], STRIDE_N);
                q4_store_8_col(qg_w1, h_sg, h_bg, &smem.kw.wg[k0 + 8u][col_n], STRIDE_N);
                q4_store_8_col(qu_w0, h_su, h_bu, &smem.kw.wu[k0][col_n], STRIDE_N);
                q4_store_8_col(qu_w1, h_su, h_bu, &smem.kw.wu[k0 + 8u][col_n], STRIDE_N);
            } else {
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    smem.kw.wg[k0 + i][col_n] = 0.0h;
                    smem.kw.wu[k0 + i][col_n] = 0.0h;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint k_step = 0u; k_step < 4u; ++k_step) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &smem.kw.x[m_sub][k_step * 8u], STRIDE_K);
                simdgroup_load(a1, &smem.kw.x[m_sub + 8u][k_step * 8u], STRIDE_K);

                simdgroup_load(b0, &smem.kw.wg[k_step * 8u][n_sub], STRIDE_N);
                simdgroup_load(b1, &smem.kw.wg[k_step * 8u][n_sub + 8u], STRIDE_N);
                simdgroup_load(b2, &smem.kw.wg[k_step * 8u][n_sub + 16u], STRIDE_N);
                simdgroup_load(b3, &smem.kw.wg[k_step * 8u][n_sub + 24u], STRIDE_N);
                simdgroup_multiply_accumulate(acc_g00, a0, b0, acc_g00);
                simdgroup_multiply_accumulate(acc_g01, a0, b1, acc_g01);
                simdgroup_multiply_accumulate(acc_g02, a0, b2, acc_g02);
                simdgroup_multiply_accumulate(acc_g03, a0, b3, acc_g03);
                simdgroup_multiply_accumulate(acc_g10, a1, b0, acc_g10);
                simdgroup_multiply_accumulate(acc_g11, a1, b1, acc_g11);
                simdgroup_multiply_accumulate(acc_g12, a1, b2, acc_g12);
                simdgroup_multiply_accumulate(acc_g13, a1, b3, acc_g13);

                simdgroup_load(b0, &smem.kw.wu[k_step * 8u][n_sub], STRIDE_N);
                simdgroup_load(b1, &smem.kw.wu[k_step * 8u][n_sub + 8u], STRIDE_N);
                simdgroup_load(b2, &smem.kw.wu[k_step * 8u][n_sub + 16u], STRIDE_N);
                simdgroup_load(b3, &smem.kw.wu[k_step * 8u][n_sub + 24u], STRIDE_N);
                simdgroup_multiply_accumulate(acc_u00, a0, b0, acc_u00);
                simdgroup_multiply_accumulate(acc_u01, a0, b1, acc_u01);
                simdgroup_multiply_accumulate(acc_u02, a0, b2, acc_u02);
                simdgroup_multiply_accumulate(acc_u03, a0, b3, acc_u03);
                simdgroup_multiply_accumulate(acc_u10, a1, b0, acc_u10);
                simdgroup_multiply_accumulate(acc_u11, a1, b1, acc_u11);
                simdgroup_multiply_accumulate(acc_u12, a1, b2, acc_u12);
                simdgroup_multiply_accumulate(acc_u13, a1, b3, acc_u13);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint warp_pair   = simd_id >> 1u; // 0 or 1
    const uint ep_tm       = linear_tid >> 3u;       // 0..15
    const uint ep_tn       = (linear_tid & 7u) * 8u; // 0, 8, ..., 56
    const bool full_n_tile = (global_n_base + 63u < params.intermediate_size) && ((params.intermediate_size & 3u) == 0u);

    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        if (warp_pair == p) {
            simdgroup_store(acc_g00, &smem.out.gate[0][n_sub], TGP_N);
            simdgroup_store(acc_g01, &smem.out.gate[0][n_sub + 8u], TGP_N);
            simdgroup_store(acc_g02, &smem.out.gate[0][n_sub + 16u], TGP_N);
            simdgroup_store(acc_g03, &smem.out.gate[0][n_sub + 24u], TGP_N);
            simdgroup_store(acc_g10, &smem.out.gate[8u][n_sub], TGP_N);
            simdgroup_store(acc_g11, &smem.out.gate[8u][n_sub + 8u], TGP_N);
            simdgroup_store(acc_g12, &smem.out.gate[8u][n_sub + 16u], TGP_N);
            simdgroup_store(acc_g13, &smem.out.gate[8u][n_sub + 24u], TGP_N);

            simdgroup_store(acc_u00, &smem.out.up[0][n_sub], TGP_N);
            simdgroup_store(acc_u01, &smem.out.up[0][n_sub + 8u], TGP_N);
            simdgroup_store(acc_u02, &smem.out.up[0][n_sub + 16u], TGP_N);
            simdgroup_store(acc_u03, &smem.out.up[0][n_sub + 24u], TGP_N);
            simdgroup_store(acc_u10, &smem.out.up[8u][n_sub], TGP_N);
            simdgroup_store(acc_u11, &smem.out.up[8u][n_sub + 8u], TGP_N);
            simdgroup_store(acc_u12, &smem.out.up[8u][n_sub + 16u], TGP_N);
            simdgroup_store(acc_u13, &smem.out.up[8u][n_sub + 24u], TGP_N);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gm_out = global_m_base + p * 16u + ep_tm;
        if (gm_out < params.M) {
            if (full_n_tile) {
                float r0 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn],      act_var) * smem.out.up[ep_tm][ep_tn];
                float r1 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 1u], act_var) * smem.out.up[ep_tm][ep_tn + 1u];
                float r2 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 2u], act_var) * smem.out.up[ep_tm][ep_tn + 2u];
                float r3 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 3u], act_var) * smem.out.up[ep_tm][ep_tn + 3u];
                float r4 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 4u], act_var) * smem.out.up[ep_tm][ep_tn + 4u];
                float r5 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 5u], act_var) * smem.out.up[ep_tm][ep_tn + 5u];
                float r6 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 6u], act_var) * smem.out.up[ep_tm][ep_tn + 6u];
                float r7 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 7u], act_var) * smem.out.up[ep_tm][ep_tn + 7u];
                device uint2* dst = reinterpret_cast<device uint2*>(
                    mlp_out + gm_out * params.intermediate_size + global_n_base + ep_tn
                );
                dst[0] = pack_bf16x4(r0, r1, r2, r3);
                dst[1] = pack_bf16x4(r4, r5, r6, r7);
            } else {
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    uint gn_out = global_n_base + ep_tn + s;
                    if (gn_out < params.intermediate_size) {
                        float r = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + s], act_var) * smem.out.up[ep_tm][ep_tn + s];
                        mlp_out[gm_out * params.intermediate_size + gn_out] = f32_to_bf16(r);
                    }
                }
            }
        }
        if (p == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/// 64x32x32 Fused Gate+Up+Activation Aligned Split Q4 Prefill GEMM (4 warps = 128 threads, 9.0 KB SRAM = 3 tgp/core).
/// Eliminates intermediate gate/up DRAM roundtrips for M > 32 with half threadgroup registers vs 64x64, L2/SLC swizzle, and uint4 stores.
kernel void q4_aligned_batched_simdgroup_gate_up_swiglu_gemm_m64_n32(
    device const ScaledAlignedQ4Block* gate_weights     [[buffer(0)]],
    device const ushort2*              gate_scales_bias [[buffer(1)]],
    device const ScaledAlignedQ4Block* up_weights       [[buffer(2)]],
    device const ushort2*              up_scales_bias   [[buffer(3)]],
    device const ushort*               input_x          [[buffer(4)]],
    device ushort*                     mlp_out          [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params           [[buffer(6)]],
    uint2                              tgp_id           [[threadgroup_position_in_grid]],
    uint2                              grid_dim         [[threadgroups_per_grid]],
    uint                               simd_id          [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane        [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 64u;
    constexpr uint TGP_N    = 32u;
    constexpr uint STRIDE_N = 36u;

    const uint act_var = (get_fc_activation_variant() != 0u) ? get_fc_activation_variant() : params.activation_variant;

    threadgroup SharedSwiglu64x32 smem;

    const uint2 tile_id      = swizzle_tgp_m64_n64(tgp_id, grid_dim);
    const uint global_m_base = tile_id.y * TGP_M;
    const uint global_n_base = tile_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane; // 0..127

    const uint m_sub = simd_id * 16u; // 0, 16, 32, 48

    simdgroup_matrix<float, 8, 8> acc_g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_matrix<float, 8, 8> acc_u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint tm0     = linear_tid >> 2u;        // 0..31
    const uint tm1     = tm0 + 32u;               // 32..63
    const uint tk_base = (linear_tid & 3u) * 8u;  // 0, 8, 16, 24
    const uint gm0     = global_m_base + tm0;
    const uint gm1     = global_m_base + tm1;

    const uint col_n = linear_tid >> 2u;          // 0..31
    const uint sub_k = linear_tid & 3u;           // 0..3
    const uint gn    = global_n_base + col_n;

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_blk_base = blk_idx * 64u;
        half h_sg = 0.0h, h_bg = 0.0h, h_su = 0.0h, h_bu = 0.0h;
        device const uint* wg_u = nullptr;
        device const uint* wu_u = nullptr;
        if (gn < params.intermediate_size) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            wg_u = reinterpret_cast<device const uint*>(gate_weights + idx);
            wu_u = reinterpret_cast<device const uint*>(up_weights + idx);
            ushort2 sbg = gate_scales_bias[idx];
            ushort2 sbu = up_scales_bias[idx];
            h_sg = half(bf16_to_f32(sbg.x));
            h_bg = half(bf16_to_f32(sbg.y));
            h_su = half(bf16_to_f32(sbu.x));
            h_bu = half(bf16_to_f32(sbu.y));
        }

        #pragma unroll
        for (uint k_half = 0u; k_half < 2u; ++k_half) {
            const uint gk_base = k_blk_base + k_half * 32u + tk_base;
            load_x_bf16_8(input_x, gm0, gk_base, params.M, params.K, &smem.kw.x[tm0][tk_base]);
            load_x_bf16_8(input_x, gm1, gk_base, params.M, params.K, &smem.kw.x[tm1][tk_base]);

            uint k0 = sub_k * 8u;
            if (gn < params.intermediate_size) {
                uint qg_word = wg_u[k_half * 4u + sub_k];
                uint qu_word = wu_u[k_half * 4u + sub_k];
                q4_store_8_col(qg_word, h_sg, h_bg, &smem.kw.wg[k0][col_n], STRIDE_N);
                q4_store_8_col(qu_word, h_su, h_bu, &smem.kw.wu[k0][col_n], STRIDE_N);
            } else {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    smem.kw.wg[k0 + i][col_n] = 0.0h;
                    smem.kw.wu[k0 + i][col_n] = 0.0h;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            gate_up_m64_n32_mma_k32(
                smem, m_sub,
                acc_g00, acc_g01, acc_g02, acc_g03, acc_g10, acc_g11, acc_g12, acc_g13,
                acc_u00, acc_u01, acc_u02, acc_u03, acc_u10, acc_u11, acc_u12, acc_u13
            );

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    gate_up_m64_n32_epilogue(
        smem, mlp_out, params.M, params.intermediate_size,
        global_m_base, global_n_base, simd_id, linear_tid, act_var,
        acc_g00, acc_g01, acc_g02, acc_g03, acc_g10, acc_g11, acc_g12, acc_g13,
        acc_u00, acc_u01, acc_u02, acc_u03, acc_u10, acc_u11, acc_u12, acc_u13
    );
}

/// Consolidated Aligned Split Q4 QKV Prefill GEMM (64x64x32, 8 warps, 8.96 KB SRAM).
kernel void q4_aligned_batched_simdgroup_qkv_gemm_m64_n64(
    device const ScaledAlignedQ4Block* qkv_weights       [[buffer(0)]],
    device const ushort2*              qkv_scales_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     q_out             [[buffer(3)]],
    device ushort*                     k_out             [[buffer(4)]],
    device ushort*                     v_out             [[buffer(5)]],
    device const ushort*               qkv_bias          [[buffer(6)]],
    constant QkvGemmParams&            params            [[buffer(7)]],
    uint2                              tgp_id            [[threadgroup_position_in_grid]],
    uint2                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 64u;
    constexpr uint TGP_N    = 64u;
    constexpr uint TILE_K   = 32u;
    constexpr uint STRIDE_K = 36u;
    constexpr uint STRIDE_N = 68u;

    const uint qk_dim   = params.q_dim + params.k_dim;
    const uint total_n  = qk_dim + params.v_dim;
    const bool has_bias = get_fc_has_qkv_bias() || (params.has_bias != 0u);

    union SharedQkv64 {
        struct {
            half x[TGP_M][STRIDE_K];
            half w[TILE_K][STRIDE_N];
        } kw;
        float out[32][TGP_N];
    };
    threadgroup SharedQkv64 smem;

    const uint2 tile_id      = swizzle_tgp_m64_n64(tgp_id, grid_dim);
    const uint global_m_base = tile_id.y * TGP_M;
    const uint global_n_base = tile_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane;

    const uint m_sub = (simd_id >> 1u) * 16u;
    const uint n_sub = (simd_id & 1u) * 32u;

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint tm_base = linear_tid >> 2u;
    const uint tk_base = (linear_tid & 3u) * 8u;
    const uint gm      = global_m_base + tm_base;

    const uint col_n = linear_tid >> 2u;
    const uint sub_k = linear_tid & 3u;
    const uint gn    = global_n_base + col_n;

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_blk_base = blk_idx * 64u;
        half h_scale = 0.0h, h_bias = 0.0h;
        device const uint* w_u = nullptr;
        if (gn < total_n) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            w_u = reinterpret_cast<device const uint*>(qkv_weights + idx);
            ushort2 sb = qkv_scales_biases[idx];
            h_scale = half(bf16_to_f32(sb.x));
            h_bias  = half(bf16_to_f32(sb.y));
        }

        #pragma unroll
        for (uint k_half = 0u; k_half < 2u; ++k_half) {
            const uint gk_base = k_blk_base + k_half * 32u + tk_base;
            load_x_bf16_8(input_x, gm, gk_base, params.M, params.K, &smem.kw.x[tm_base][tk_base]);

            uint k0 = sub_k * 8u;
            if (gn < total_n) {
                uint q_word = w_u[k_half * 4u + sub_k];
                q4_store_8_col(q_word, h_scale, h_bias, &smem.kw.w[k0][col_n], STRIDE_N);
            } else {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    smem.kw.w[k0 + i][col_n] = 0.0h;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint k_step = 0u; k_step < 4u; ++k_step) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &smem.kw.x[m_sub][k_step * 8u], STRIDE_K);
                simdgroup_load(a1, &smem.kw.x[m_sub + 8u][k_step * 8u], STRIDE_K);
                simdgroup_load(b0, &smem.kw.w[k_step * 8u][n_sub], STRIDE_N);
                simdgroup_load(b1, &smem.kw.w[k_step * 8u][n_sub + 8u], STRIDE_N);
                simdgroup_load(b2, &smem.kw.w[k_step * 8u][n_sub + 16u], STRIDE_N);
                simdgroup_load(b3, &smem.kw.w[k_step * 8u][n_sub + 24u], STRIDE_N);

                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device ushort* tile_out_ptr = nullptr;
    uint tile_out_stride = 0u;
    uint tile_n_offset   = 0u;
    if (global_n_base + 63u < params.q_dim && (params.q_dim & 3u) == 0u) {
        tile_out_ptr    = q_out;
        tile_out_stride = params.q_dim;
        tile_n_offset   = global_n_base;
    } else if (global_n_base >= params.q_dim && global_n_base + 63u < qk_dim && ((params.q_dim | params.k_dim) & 3u) == 0u) {
        tile_out_ptr    = k_out;
        tile_out_stride = params.k_dim;
        tile_n_offset   = global_n_base - params.q_dim;
    } else if (global_n_base >= qk_dim && global_n_base + 63u < total_n && ((qk_dim | params.v_dim) & 3u) == 0u) {
        tile_out_ptr    = v_out;
        tile_out_stride = params.v_dim;
        tile_n_offset   = global_n_base - qk_dim;
    }

    const uint ep_tm = linear_tid >> 3u;
    const uint ep_tn = (linear_tid & 7u) * 8u;

    #pragma unroll
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        if ((half_m == 0u && simd_id < 4u) || (half_m == 1u && simd_id >= 4u)) {
            uint m_local = (half_m == 0u) ? m_sub : (m_sub - 32u);
            simdgroup_store(acc00, &smem.out[m_local][n_sub], TGP_N);
            simdgroup_store(acc01, &smem.out[m_local][n_sub + 8u], TGP_N);
            simdgroup_store(acc02, &smem.out[m_local][n_sub + 16u], TGP_N);
            simdgroup_store(acc03, &smem.out[m_local][n_sub + 24u], TGP_N);
            simdgroup_store(acc10, &smem.out[m_local + 8u][n_sub], TGP_N);
            simdgroup_store(acc11, &smem.out[m_local + 8u][n_sub + 8u], TGP_N);
            simdgroup_store(acc12, &smem.out[m_local + 8u][n_sub + 16u], TGP_N);
            simdgroup_store(acc13, &smem.out[m_local + 8u][n_sub + 24u], TGP_N);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gm_out = global_m_base + half_m * 32u + ep_tm;
        if (gm_out < params.M) {
            if (tile_out_ptr != nullptr) {
                float v0 = smem.out[ep_tm][ep_tn];
                float v1 = smem.out[ep_tm][ep_tn + 1u];
                float v2 = smem.out[ep_tm][ep_tn + 2u];
                float v3 = smem.out[ep_tm][ep_tn + 3u];
                float v4 = smem.out[ep_tm][ep_tn + 4u];
                float v5 = smem.out[ep_tm][ep_tn + 5u];
                float v6 = smem.out[ep_tm][ep_tn + 6u];
                float v7 = smem.out[ep_tm][ep_tn + 7u];
                if (has_bias) {
                    uint4 qb = *reinterpret_cast<device const uint4*>(qkv_bias + global_n_base + ep_tn);
                    v0 += bf16_to_f32(ushort(qb.x & 0xFFFFu));
                    v1 += bf16_to_f32(ushort(qb.x >> 16u));
                    v2 += bf16_to_f32(ushort(qb.y & 0xFFFFu));
                    v3 += bf16_to_f32(ushort(qb.y >> 16u));
                    v4 += bf16_to_f32(ushort(qb.z & 0xFFFFu));
                    v5 += bf16_to_f32(ushort(qb.z >> 16u));
                    v6 += bf16_to_f32(ushort(qb.w & 0xFFFFu));
                    v7 += bf16_to_f32(ushort(qb.w >> 16u));
                }
                device uint2* dst = reinterpret_cast<device uint2*>(
                    tile_out_ptr + gm_out * tile_out_stride + tile_n_offset + ep_tn
                );
                dst[0] = pack_bf16x4(v0, v1, v2, v3);
                dst[1] = pack_bf16x4(v4, v5, v6, v7);
            } else {
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    uint gn_out = global_n_base + ep_tn + s;
                    if (gn_out < total_n) {
                        float val = smem.out[ep_tm][ep_tn + s] + (has_bias ? bf16_to_f32(qkv_bias[gn_out]) : 0.0f);
                        if (gn_out < params.q_dim) {
                            q_out[gm_out * params.q_dim + gn_out] = f32_to_bf16(val);
                        } else if (gn_out < qk_dim) {
                            k_out[gm_out * params.k_dim + (gn_out - params.q_dim)] = f32_to_bf16(val);
                        } else {
                            v_out[gm_out * params.v_dim + (gn_out - qk_dim)] = f32_to_bf16(val);
                        }
                    }
                }
            }
        }
        if (half_m == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/// Consolidated Aligned Split Q4 QKV Prefill GEMM (32x64x64, 4 warps, 13 KB SRAM).
kernel void q4_aligned_batched_simdgroup_qkv_gemm_m32_n64(
    device const ScaledAlignedQ4Block* qkv_weights       [[buffer(0)]],
    device const ushort2*              qkv_scales_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     q_out             [[buffer(3)]],
    device ushort*                     k_out             [[buffer(4)]],
    device ushort*                     v_out             [[buffer(5)]],
    device const ushort*               qkv_bias          [[buffer(6)]],
    constant QkvGemmParams&            params            [[buffer(7)]],
    uint2                              tgp_id            [[threadgroup_position_in_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 32u;
    constexpr uint TGP_N    = 64u;
    constexpr uint TILE_K   = 64u;
    constexpr uint STRIDE_K = 68u;
    constexpr uint STRIDE_N = 68u;

    const uint qk_dim   = params.q_dim + params.k_dim;
    const uint total_n  = qk_dim + params.v_dim;
    const bool has_bias = get_fc_has_qkv_bias() || (params.has_bias != 0u);

    union SharedQkv32 {
        struct {
            half x[TGP_M][STRIDE_K];
            half w[TILE_K][STRIDE_N];
        } kw;
        float out[TGP_M][TGP_N];
    };
    threadgroup SharedQkv32 smem;

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane;

    const uint m_sub = (simd_id >> 1u) * 16u;
    const uint n_sub = (simd_id & 1u) * 32u;

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint tm_base = linear_tid >> 2u;
    const uint tk_base = (linear_tid & 3u) * 16u;
    const uint gm      = global_m_base + tm_base;

    const uint col_n   = linear_tid >> 1u;
    const uint sub_h   = linear_tid & 1u;
    const uint gn      = global_n_base + col_n;

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base  = blk_idx * TILE_K;
        const uint gk_base = k_base + tk_base;

        load_x_bf16_8(input_x, gm, gk_base,      params.M, params.K, &smem.kw.x[tm_base][tk_base]);
        load_x_bf16_8(input_x, gm, gk_base + 8u, params.M, params.K, &smem.kw.x[tm_base][tk_base + 8u]);

        uint k_base_w = sub_h * 32u;
        if (gn < total_n) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            uint4 q_vec = reinterpret_cast<device const uint4*>(qkv_weights + idx)[sub_h];
            ushort2 sb  = qkv_scales_biases[idx];
            half h_scale = half(bf16_to_f32(sb.x));
            half h_bias  = half(bf16_to_f32(sb.y));
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                q4_store_8_col(q_vec[w], h_scale, h_bias, &smem.kw.w[k_base_w + w * 8u][col_n], STRIDE_N);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                smem.kw.w[k_base_w + i][col_n] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k_step = 0u; k_step < 8u; ++k_step) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &smem.kw.x[m_sub][k_step * 8u], STRIDE_K);
            simdgroup_load(a1, &smem.kw.x[m_sub + 8u][k_step * 8u], STRIDE_K);
            simdgroup_load(b0, &smem.kw.w[k_step * 8u][n_sub], STRIDE_N);
            simdgroup_load(b1, &smem.kw.w[k_step * 8u][n_sub + 8u], STRIDE_N);
            simdgroup_load(b2, &smem.kw.w[k_step * 8u][n_sub + 16u], STRIDE_N);
            simdgroup_load(b3, &smem.kw.w[k_step * 8u][n_sub + 24u], STRIDE_N);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &smem.out[m_sub][n_sub], TGP_N);
    simdgroup_store(acc01, &smem.out[m_sub][n_sub + 8u], TGP_N);
    simdgroup_store(acc02, &smem.out[m_sub][n_sub + 16u], TGP_N);
    simdgroup_store(acc03, &smem.out[m_sub][n_sub + 24u], TGP_N);
    simdgroup_store(acc10, &smem.out[m_sub + 8u][n_sub], TGP_N);
    simdgroup_store(acc11, &smem.out[m_sub + 8u][n_sub + 8u], TGP_N);
    simdgroup_store(acc12, &smem.out[m_sub + 8u][n_sub + 16u], TGP_N);
    simdgroup_store(acc13, &smem.out[m_sub + 8u][n_sub + 24u], TGP_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device ushort* tile_out_ptr = nullptr;
    uint tile_out_stride = 0u;
    uint tile_n_offset   = 0u;
    if (global_n_base + 63u < params.q_dim && (params.q_dim & 3u) == 0u) {
        tile_out_ptr    = q_out;
        tile_out_stride = params.q_dim;
        tile_n_offset   = global_n_base;
    } else if (global_n_base >= params.q_dim && global_n_base + 63u < qk_dim && ((params.q_dim | params.k_dim) & 3u) == 0u) {
        tile_out_ptr    = k_out;
        tile_out_stride = params.k_dim;
        tile_n_offset   = global_n_base - params.q_dim;
    } else if (global_n_base >= qk_dim && global_n_base + 63u < total_n && ((qk_dim | params.v_dim) & 3u) == 0u) {
        tile_out_ptr    = v_out;
        tile_out_stride = params.v_dim;
        tile_n_offset   = global_n_base - qk_dim;
    }

    const uint ep_row_base = linear_tid >> 3u;
    const uint ep_tn       = (linear_tid & 7u) * 8u;

    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint tm     = pass * 16u + ep_row_base;
        uint gm_out = global_m_base + tm;
        if (gm_out < params.M) {
            if (tile_out_ptr != nullptr) {
                float v0 = smem.out[tm][ep_tn];
                float v1 = smem.out[tm][ep_tn + 1u];
                float v2 = smem.out[tm][ep_tn + 2u];
                float v3 = smem.out[tm][ep_tn + 3u];
                float v4 = smem.out[tm][ep_tn + 4u];
                float v5 = smem.out[tm][ep_tn + 5u];
                float v6 = smem.out[tm][ep_tn + 6u];
                float v7 = smem.out[tm][ep_tn + 7u];
                if (has_bias) {
                    uint4 qb = *reinterpret_cast<device const uint4*>(qkv_bias + global_n_base + ep_tn);
                    v0 += bf16_to_f32(ushort(qb.x & 0xFFFFu));
                    v1 += bf16_to_f32(ushort(qb.x >> 16u));
                    v2 += bf16_to_f32(ushort(qb.y & 0xFFFFu));
                    v3 += bf16_to_f32(ushort(qb.y >> 16u));
                    v4 += bf16_to_f32(ushort(qb.z & 0xFFFFu));
                    v5 += bf16_to_f32(ushort(qb.z >> 16u));
                    v6 += bf16_to_f32(ushort(qb.w & 0xFFFFu));
                    v7 += bf16_to_f32(ushort(qb.w >> 16u));
                }
                device uint2* dst = reinterpret_cast<device uint2*>(
                    tile_out_ptr + gm_out * tile_out_stride + tile_n_offset + ep_tn
                );
                dst[0] = pack_bf16x4(v0, v1, v2, v3);
                dst[1] = pack_bf16x4(v4, v5, v6, v7);
            } else {
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    uint gn_out = global_n_base + ep_tn + s;
                    if (gn_out < total_n) {
                        float val = smem.out[tm][ep_tn + s] + (has_bias ? bf16_to_f32(qkv_bias[gn_out]) : 0.0f);
                        if (gn_out < params.q_dim) {
                            q_out[gm_out * params.q_dim + gn_out] = f32_to_bf16(val);
                        } else if (gn_out < qk_dim) {
                            k_out[gm_out * params.k_dim + (gn_out - params.q_dim)] = f32_to_bf16(val);
                        } else {
                            v_out[gm_out * params.v_dim + (gn_out - qk_dim)] = f32_to_bf16(val);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 11. Aligned Split Q8_G64 Kernels (Lossless 8-Bit OptiQ Weights)
// ============================================================================

inline float q8_sub8_dot_unpacked(
    uint2 w_pair,
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7
) {
    float a = fma(float(w_pair.x & 0xFFu), x0,
              fma(float((w_pair.x >> 8u) & 0xFFu), x1,
              fma(float((w_pair.x >> 16u) & 0xFFu), x2,
                  float((w_pair.x >> 24u) & 0xFFu) * x3)));
    float b = fma(float(w_pair.y & 0xFFu), x4,
              fma(float((w_pair.y >> 8u) & 0xFFu), x5,
              fma(float((w_pair.y >> 16u) & 0xFFu), x6,
                  float((w_pair.y >> 24u) & 0xFFu) * x7)));
    return a + b;
}

inline void q8_unpack_x_vec(
    uint4         x_vec,
    thread float& x0, thread float& x1, thread float& x2, thread float& x3,
    thread float& x4, thread float& x5, thread float& x6, thread float& x7,
    thread float& sum_x
) {
    x0 = as_type<float>((x_vec.x & 0xFFFFu) << 16u);
    x1 = as_type<float>(x_vec.x & 0xFFFF0000u);
    x2 = as_type<float>((x_vec.y & 0xFFFFu) << 16u);
    x3 = as_type<float>(x_vec.y & 0xFFFF0000u);
    x4 = as_type<float>((x_vec.z & 0xFFFFu) << 16u);
    x5 = as_type<float>(x_vec.z & 0xFFFF0000u);
    x6 = as_type<float>((x_vec.w & 0xFFFFu) << 16u);
    x7 = as_type<float>(x_vec.w & 0xFFFF0000u);
    sum_x = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
}

inline void q8_sub8_dot_1row(
    uint2        w_pair,
    uint4        x_vec,
    thread float& sum_qx,
    thread float& sum_x
) {
    float x0, x1, x2, x3, x4, x5, x6, x7;
    q8_unpack_x_vec(x_vec, x0, x1, x2, x3, x4, x5, x6, x7, sum_x);
    sum_qx = q8_sub8_dot_unpacked(w_pair, x0, x1, x2, x3, x4, x5, x6, x7);
}

kernel void q8_aligned_decode_gemv_sub8_4row(
    device const ScaledAlignedQ8Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 15u) / 16u;
    const uint num_blocks  = params.num_k_blocks;
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint base_row = tile_x * 16u + simd_id * 4u;
        const uint row0 = base_row;
        const uint row1 = base_row + 1u;
        const uint row2 = base_row + 2u;
        const uint row3 = base_row + 3u;
        if (row0 >= params.N) {
            continue;
        }

        const bool has_r1 = (row1 < params.N);
        const bool has_r2 = (row2 < params.N);
        const bool has_r3 = (row3 < params.N);

        device const ScaledAlignedQ8Block* r0_w  = weights + (row0 * num_blocks);
        device const ushort2*              r0_sb = scales_and_biases + (row0 * num_blocks);
        device const ScaledAlignedQ8Block* r1_w  = has_r1 ? (weights + (row1 * num_blocks)) : r0_w;
        device const ushort2*              r1_sb = has_r1 ? (scales_and_biases + (row1 * num_blocks)) : r0_sb;
        device const ScaledAlignedQ8Block* r2_w  = has_r2 ? (weights + (row2 * num_blocks)) : r0_w;
        device const ushort2*              r2_sb = has_r2 ? (scales_and_biases + (row2 * num_blocks)) : r0_sb;
        device const ScaledAlignedQ8Block* r3_w  = has_r3 ? (weights + (row3 * num_blocks)) : r0_w;
        device const ushort2*              r3_sb = has_r3 ? (scales_and_biases + (row3 * num_blocks)) : r0_sb;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (has_r3) {
            for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + (blk_idx * 64u + sub_lane * 8u));
                float x0, x1, x2, x3, x4, x5, x6, x7, sum_x;
                q8_unpack_x_vec(x_vec, x0, x1, x2, x3, x4, x5, x6, x7, sum_x);

                uint2 w0 = reinterpret_cast<device const uint2*>(r0_w + blk_idx)[sub_lane];
                uint2 w1 = reinterpret_cast<device const uint2*>(r1_w + blk_idx)[sub_lane];
                uint2 w2 = reinterpret_cast<device const uint2*>(r2_w + blk_idx)[sub_lane];
                uint2 w3 = reinterpret_cast<device const uint2*>(r3_w + blk_idx)[sub_lane];

                ushort2 sb0 = r0_sb[blk_idx];
                ushort2 sb1 = r1_sb[blk_idx];
                ushort2 sb2 = r2_sb[blk_idx];
                ushort2 sb3 = r3_sb[blk_idx];

                float qx0 = q8_sub8_dot_unpacked(w0, x0, x1, x2, x3, x4, x5, x6, x7);
                float qx1 = q8_sub8_dot_unpacked(w1, x0, x1, x2, x3, x4, x5, x6, x7);
                float qx2 = q8_sub8_dot_unpacked(w2, x0, x1, x2, x3, x4, x5, x6, x7);
                float qx3 = q8_sub8_dot_unpacked(w3, x0, x1, x2, x3, x4, x5, x6, x7);

                acc0 += fma(qx0, bf16_to_f32(sb0.x), sum_x * bf16_to_f32(sb0.y));
                acc1 += fma(qx1, bf16_to_f32(sb1.x), sum_x * bf16_to_f32(sb1.y));
                acc2 += fma(qx2, bf16_to_f32(sb2.x), sum_x * bf16_to_f32(sb2.y));
                acc3 += fma(qx3, bf16_to_f32(sb3.x), sum_x * bf16_to_f32(sb3.y));
            }
        } else {
            for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + (blk_idx * 64u + sub_lane * 8u));
                float x0, x1, x2, x3, x4, x5, x6, x7, sum_x;
                q8_unpack_x_vec(x_vec, x0, x1, x2, x3, x4, x5, x6, x7, sum_x);

                uint2 w0 = reinterpret_cast<device const uint2*>(r0_w + blk_idx)[sub_lane];
                ushort2 sb0 = r0_sb[blk_idx];
                float qx0 = q8_sub8_dot_unpacked(w0, x0, x1, x2, x3, x4, x5, x6, x7);
                acc0 += fma(qx0, bf16_to_f32(sb0.x), sum_x * bf16_to_f32(sb0.y));
                if (has_r1) {
                    uint2 w1 = reinterpret_cast<device const uint2*>(r1_w + blk_idx)[sub_lane];
                    ushort2 sb1 = r1_sb[blk_idx];
                    float qx1 = q8_sub8_dot_unpacked(w1, x0, x1, x2, x3, x4, x5, x6, x7);
                    acc1 += fma(qx1, bf16_to_f32(sb1.x), sum_x * bf16_to_f32(sb1.y));
                }
                if (has_r2) {
                    uint2 w2 = reinterpret_cast<device const uint2*>(r2_w + blk_idx)[sub_lane];
                    ushort2 sb2 = r2_sb[blk_idx];
                    float qx2 = q8_sub8_dot_unpacked(w2, x0, x1, x2, x3, x4, x5, x6, x7);
                    acc2 += fma(qx2, bf16_to_f32(sb2.x), sum_x * bf16_to_f32(sb2.y));
                }
            }
        }

        float res0 = simd_sum(acc0);
        float res1 = has_r1 ? simd_sum(acc1) : 0.0f;
        float res2 = has_r2 ? simd_sum(acc2) : 0.0f;
        float res3 = has_r3 ? simd_sum(acc3) : 0.0f;

        if (simd_lane == 0u) {
            output_y[row0] = f32_to_bf16(res0);
            if (has_r1) output_y[row1] = f32_to_bf16(res1);
            if (has_r2) output_y[row2] = f32_to_bf16(res2);
            if (has_r3) output_y[row3] = f32_to_bf16(res3);
        }
    }
}

kernel void q8_aligned_decode_gemv_sub8_accumulate_4row(
    device const ScaledAlignedQ8Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     residual_inout    [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.N + 15u) / 16u;
    const uint num_blocks  = params.num_k_blocks;
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint base_row = tile_x * 16u + simd_id * 4u;
        const uint row0 = base_row;
        const uint row1 = base_row + 1u;
        const uint row2 = base_row + 2u;
        const uint row3 = base_row + 3u;
        if (row0 >= params.N) {
            continue;
        }

        const bool has_r1 = (row1 < params.N);
        const bool has_r2 = (row2 < params.N);
        const bool has_r3 = (row3 < params.N);

        device const ScaledAlignedQ8Block* r0_w  = weights + (row0 * num_blocks);
        device const ushort2*              r0_sb = scales_and_biases + (row0 * num_blocks);
        device const ScaledAlignedQ8Block* r1_w  = has_r1 ? (weights + (row1 * num_blocks)) : r0_w;
        device const ushort2*              r1_sb = has_r1 ? (scales_and_biases + (row1 * num_blocks)) : r0_sb;
        device const ScaledAlignedQ8Block* r2_w  = has_r2 ? (weights + (row2 * num_blocks)) : r0_w;
        device const ushort2*              r2_sb = has_r2 ? (scales_and_biases + (row2 * num_blocks)) : r0_sb;
        device const ScaledAlignedQ8Block* r3_w  = has_r3 ? (weights + (row3 * num_blocks)) : r0_w;
        device const ushort2*              r3_sb = has_r3 ? (scales_and_biases + (row3 * num_blocks)) : r0_sb;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (has_r3) {
            for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + (blk_idx * 64u + sub_lane * 8u));
                float x0, x1, x2, x3, x4, x5, x6, x7, sum_x;
                q8_unpack_x_vec(x_vec, x0, x1, x2, x3, x4, x5, x6, x7, sum_x);

                uint2 w0 = reinterpret_cast<device const uint2*>(r0_w + blk_idx)[sub_lane];
                uint2 w1 = reinterpret_cast<device const uint2*>(r1_w + blk_idx)[sub_lane];
                uint2 w2 = reinterpret_cast<device const uint2*>(r2_w + blk_idx)[sub_lane];
                uint2 w3 = reinterpret_cast<device const uint2*>(r3_w + blk_idx)[sub_lane];

                ushort2 sb0 = r0_sb[blk_idx];
                ushort2 sb1 = r1_sb[blk_idx];
                ushort2 sb2 = r2_sb[blk_idx];
                ushort2 sb3 = r3_sb[blk_idx];

                float qx0 = q8_sub8_dot_unpacked(w0, x0, x1, x2, x3, x4, x5, x6, x7);
                float qx1 = q8_sub8_dot_unpacked(w1, x0, x1, x2, x3, x4, x5, x6, x7);
                float qx2 = q8_sub8_dot_unpacked(w2, x0, x1, x2, x3, x4, x5, x6, x7);
                float qx3 = q8_sub8_dot_unpacked(w3, x0, x1, x2, x3, x4, x5, x6, x7);

                acc0 += fma(qx0, bf16_to_f32(sb0.x), sum_x * bf16_to_f32(sb0.y));
                acc1 += fma(qx1, bf16_to_f32(sb1.x), sum_x * bf16_to_f32(sb1.y));
                acc2 += fma(qx2, bf16_to_f32(sb2.x), sum_x * bf16_to_f32(sb2.y));
                acc3 += fma(qx3, bf16_to_f32(sb3.x), sum_x * bf16_to_f32(sb3.y));
            }
        } else {
            for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + (blk_idx * 64u + sub_lane * 8u));
                float x0, x1, x2, x3, x4, x5, x6, x7, sum_x;
                q8_unpack_x_vec(x_vec, x0, x1, x2, x3, x4, x5, x6, x7, sum_x);

                uint2 w0 = reinterpret_cast<device const uint2*>(r0_w + blk_idx)[sub_lane];
                ushort2 sb0 = r0_sb[blk_idx];
                float qx0 = q8_sub8_dot_unpacked(w0, x0, x1, x2, x3, x4, x5, x6, x7);
                acc0 += fma(qx0, bf16_to_f32(sb0.x), sum_x * bf16_to_f32(sb0.y));
                if (has_r1) {
                    uint2 w1 = reinterpret_cast<device const uint2*>(r1_w + blk_idx)[sub_lane];
                    ushort2 sb1 = r1_sb[blk_idx];
                    float qx1 = q8_sub8_dot_unpacked(w1, x0, x1, x2, x3, x4, x5, x6, x7);
                    acc1 += fma(qx1, bf16_to_f32(sb1.x), sum_x * bf16_to_f32(sb1.y));
                }
                if (has_r2) {
                    uint2 w2 = reinterpret_cast<device const uint2*>(r2_w + blk_idx)[sub_lane];
                    ushort2 sb2 = r2_sb[blk_idx];
                    float qx2 = q8_sub8_dot_unpacked(w2, x0, x1, x2, x3, x4, x5, x6, x7);
                    acc2 += fma(qx2, bf16_to_f32(sb2.x), sum_x * bf16_to_f32(sb2.y));
                }
            }
        }

        float res0 = simd_sum(acc0);
        float res1 = has_r1 ? simd_sum(acc1) : 0.0f;
        float res2 = has_r2 ? simd_sum(acc2) : 0.0f;
        float res3 = has_r3 ? simd_sum(acc3) : 0.0f;

        if (simd_lane == 0u) {
            residual_inout[row0] = f32_to_bf16(res0 + bf16_to_f32(residual_inout[row0]));
            if (has_r1) residual_inout[row1] = f32_to_bf16(res1 + bf16_to_f32(residual_inout[row1]));
            if (has_r2) residual_inout[row2] = f32_to_bf16(res2 + bf16_to_f32(residual_inout[row2]));
            if (has_r3) residual_inout[row3] = f32_to_bf16(res3 + bf16_to_f32(residual_inout[row3]));
        }
    }
}

kernel void q8_aligned_decode_qkv_gemv_2row(
    device const ScaledAlignedQ8Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     q_out             [[buffer(3)]],
    device ushort*                     k_out             [[buffer(4)]],
    device ushort*                     v_out             [[buffer(5)]],
    device const ushort*               qkv_bias          [[buffer(6)]],
    constant QkvGemmParams&            params            [[buffer(7)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint total_rows  = params.q_dim + params.k_dim + params.v_dim;
    const uint total_tiles = (total_rows + 7u) / 8u;
    const uint num_blocks  = params.num_k_blocks;
    const bool has_bias    = get_fc_has_qkv_bias() || (params.has_bias != 0u);
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row0 = tile_x * 8u + simd_id * 2u;
        const uint row1 = row0 + 1u;
        if (row0 >= total_rows) {
            continue;
        }

        const bool has_row1 = (row1 < total_rows);
        device const ScaledAlignedQ8Block* row0_w  = weights + (row0 * num_blocks);
        device const ushort2*              row0_sb = scales_and_biases + (row0 * num_blocks);
        device const ScaledAlignedQ8Block* row1_w  = has_row1 ? (weights + (row1 * num_blocks)) : row0_w;
        device const ushort2*              row1_sb = has_row1 ? (scales_and_biases + (row1 * num_blocks)) : row0_sb;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
            uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + (blk_idx * 64u + sub_lane * 8u));
            float x0, x1, x2, x3, x4, x5, x6, x7, sum_x;
            q8_unpack_x_vec(x_vec, x0, x1, x2, x3, x4, x5, x6, x7, sum_x);

            uint2 w0 = reinterpret_cast<device const uint2*>(row0_w + blk_idx)[sub_lane];
            ushort2 sb0 = row0_sb[blk_idx];
            float qx0 = q8_sub8_dot_unpacked(w0, x0, x1, x2, x3, x4, x5, x6, x7);
            acc0 += fma(qx0, bf16_to_f32(sb0.x), sum_x * bf16_to_f32(sb0.y));

            if (has_row1) {
                uint2 w1 = reinterpret_cast<device const uint2*>(row1_w + blk_idx)[sub_lane];
                ushort2 sb1 = row1_sb[blk_idx];
                float qx1 = q8_sub8_dot_unpacked(w1, x0, x1, x2, x3, x4, x5, x6, x7);
                acc1 += fma(qx1, bf16_to_f32(sb1.x), sum_x * bf16_to_f32(sb1.y));
            }
        }

        float res0 = simd_sum(acc0);
        float res1 = has_row1 ? simd_sum(acc1) : 0.0f;

        if (simd_lane == 0u) {
            if (has_bias && qkv_bias != nullptr) {
                res0 += bf16_to_f32(qkv_bias[row0]);
            }
            if (row0 < params.q_dim) {
                q_out[row0] = f32_to_bf16(res0);
            } else if (row0 < params.q_dim + params.k_dim) {
                k_out[row0 - params.q_dim] = f32_to_bf16(res0);
            } else {
                v_out[row0 - (params.q_dim + params.k_dim)] = f32_to_bf16(res0);
            }

            if (has_row1) {
                if (has_bias && qkv_bias != nullptr) {
                    res1 += bf16_to_f32(qkv_bias[row1]);
                }
                if (row1 < params.q_dim) {
                    q_out[row1] = f32_to_bf16(res1);
                } else if (row1 < params.q_dim + params.k_dim) {
                    k_out[row1 - params.q_dim] = f32_to_bf16(res1);
                } else {
                    v_out[row1 - (params.q_dim + params.k_dim)] = f32_to_bf16(res1);
                }
            }
        }
    }
}

kernel void q8_aligned_decode_gate_up_swiglu_gemv_sub8_2chan(
    device const ScaledAlignedQ8Block* gate_weights      [[buffer(0)]],
    device const ushort2*              gate_scales_bias  [[buffer(1)]],
    device const ScaledAlignedQ8Block* up_weights        [[buffer(2)]],
    device const ushort2*              up_scales_bias    [[buffer(3)]],
    device const ushort*               input_x           [[buffer(4)]],
    device ushort*                     mlp_out           [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params            [[buffer(6)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint total_tiles = (params.intermediate_size + 7u) / 8u;
    const uint num_blocks  = params.num_k_blocks;
    const uint act_var     = (get_fc_activation_variant() != 0u) ? get_fc_activation_variant() : params.activation_variant;
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint chan0 = tile_x * 8u + simd_id * 2u;
        const uint chan1 = chan0 + 1u;
        if (chan0 >= params.intermediate_size) {
            continue;
        }
        const bool has_chan1 = (chan1 < params.intermediate_size);

        device const ScaledAlignedQ8Block* g0_w  = gate_weights + (chan0 * num_blocks);
        device const ushort2*              g0_sb = gate_scales_bias + (chan0 * num_blocks);
        device const ScaledAlignedQ8Block* u0_w  = up_weights + (chan0 * num_blocks);
        device const ushort2*              u0_sb = up_scales_bias + (chan0 * num_blocks);

        device const ScaledAlignedQ8Block* g1_w  = has_chan1 ? (gate_weights + (chan1 * num_blocks)) : g0_w;
        device const ushort2*              g1_sb = has_chan1 ? (gate_scales_bias + (chan1 * num_blocks)) : g0_sb;
        device const ScaledAlignedQ8Block* u1_w  = has_chan1 ? (up_weights + (chan1 * num_blocks)) : u0_w;
        device const ushort2*              u1_sb = has_chan1 ? (up_scales_bias + (chan1 * num_blocks)) : u0_sb;

        float acc_g0 = 0.0f, acc_u0 = 0.0f;
        float acc_g1 = 0.0f, acc_u1 = 0.0f;

        if (has_chan1) {
            for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + (blk_idx * 64u + sub_lane * 8u));
                float x0, x1, x2, x3, x4, x5, x6, x7, sum_x;
                q8_unpack_x_vec(x_vec, x0, x1, x2, x3, x4, x5, x6, x7, sum_x);

                uint2 wg0 = reinterpret_cast<device const uint2*>(g0_w + blk_idx)[sub_lane];
                uint2 wu0 = reinterpret_cast<device const uint2*>(u0_w + blk_idx)[sub_lane];
                uint2 wg1 = reinterpret_cast<device const uint2*>(g1_w + blk_idx)[sub_lane];
                uint2 wu1 = reinterpret_cast<device const uint2*>(u1_w + blk_idx)[sub_lane];

                ushort2 sbg0 = g0_sb[blk_idx];
                ushort2 sbu0 = u0_sb[blk_idx];
                ushort2 sbg1 = g1_sb[blk_idx];
                ushort2 sbu1 = u1_sb[blk_idx];

                float qxg0 = q8_sub8_dot_unpacked(wg0, x0, x1, x2, x3, x4, x5, x6, x7);
                float qxu0 = q8_sub8_dot_unpacked(wu0, x0, x1, x2, x3, x4, x5, x6, x7);
                float qxg1 = q8_sub8_dot_unpacked(wg1, x0, x1, x2, x3, x4, x5, x6, x7);
                float qxu1 = q8_sub8_dot_unpacked(wu1, x0, x1, x2, x3, x4, x5, x6, x7);

                acc_g0 += fma(qxg0, bf16_to_f32(sbg0.x), sum_x * bf16_to_f32(sbg0.y));
                acc_u0 += fma(qxu0, bf16_to_f32(sbu0.x), sum_x * bf16_to_f32(sbu0.y));
                acc_g1 += fma(qxg1, bf16_to_f32(sbg1.x), sum_x * bf16_to_f32(sbg1.y));
                acc_u1 += fma(qxu1, bf16_to_f32(sbu1.x), sum_x * bf16_to_f32(sbu1.y));
            }
        } else {
            for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + (blk_idx * 64u + sub_lane * 8u));
                float x0, x1, x2, x3, x4, x5, x6, x7, sum_x;
                q8_unpack_x_vec(x_vec, x0, x1, x2, x3, x4, x5, x6, x7, sum_x);

                uint2 wg0 = reinterpret_cast<device const uint2*>(g0_w + blk_idx)[sub_lane];
                uint2 wu0 = reinterpret_cast<device const uint2*>(u0_w + blk_idx)[sub_lane];
                ushort2 sbg0 = g0_sb[blk_idx];
                ushort2 sbu0 = u0_sb[blk_idx];

                float qxg0 = q8_sub8_dot_unpacked(wg0, x0, x1, x2, x3, x4, x5, x6, x7);
                float qxu0 = q8_sub8_dot_unpacked(wu0, x0, x1, x2, x3, x4, x5, x6, x7);

                acc_g0 += fma(qxg0, bf16_to_f32(sbg0.x), sum_x * bf16_to_f32(sbg0.y));
                acc_u0 += fma(qxu0, bf16_to_f32(sbu0.x), sum_x * bf16_to_f32(sbu0.y));
            }
        }

        float g0 = simd_sum(acc_g0);
        float u0 = simd_sum(acc_u0);
        float g1 = has_chan1 ? simd_sum(acc_g1) : 0.0f;
        float u1 = has_chan1 ? simd_sum(acc_u1) : 0.0f;

        if (simd_lane == 0u) {
            mlp_out[chan0] = f32_to_bf16(eval_gated_activation(g0, act_var) * u0);
            if (has_chan1) {
                mlp_out[chan1] = f32_to_bf16(eval_gated_activation(g1, act_var) * u1);
            }
        }
    }
}

kernel void q8_aligned_decode_skinny_gemm(
    device const ScaledAlignedQ8Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    const uint num_blocks  = params.num_k_blocks;
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;
    const uint M           = min(params.M, 8u);

    for (uint tile_x = tgp_pos.x; tile_x < (params.N + 3u) / 4u; tile_x += grid_dim.x) {
        const uint row_idx = tile_x * 4u + simd_id;
        if (row_idx >= params.N) {
            continue;
        }

        device const ScaledAlignedQ8Block* r_w  = weights + (row_idx * num_blocks);
        device const ushort2*              r_sb = scales_and_biases + (row_idx * num_blocks);

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
            uint2 w_pair = reinterpret_cast<device const uint2*>(r_w + blk_idx)[sub_lane];
            ushort2 sb   = r_sb[blk_idx];
            float scale  = bf16_to_f32(sb.x);
            float bias   = bf16_to_f32(sb.y);

            uint k_off = blk_idx * 64u + sub_lane * 8u;
            for (uint m = 0u; m < M; ++m) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + m * params.K + k_off);
                float sum_qx, sum_x;
                q8_sub8_dot_1row(w_pair, x_vec, sum_qx, sum_x);
                acc[m] += fma(sum_qx, scale, sum_x * bias);
            }
        }

        for (uint m = 0u; m < M; ++m) {
            float res = simd_sum(acc[m]);
            if (simd_lane == 0u) {
                output_y[m * params.N + row_idx] = f32_to_bf16(res);
            }
        }
    }
}

/// 32x64x64 Aligned Split Q8 Batched Prefill GEMM (4 warps, 13 KB SRAM = 2 tgp/core).
kernel void q8_aligned_batched_simdgroup_gemm_m32_n64(
    device const ScaledAlignedQ8Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint2                              tgp_id            [[threadgroup_position_in_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 32u;
    constexpr uint TGP_N    = 64u;
    constexpr uint TILE_K   = 64u;
    constexpr uint STRIDE_K = 68u;
    constexpr uint STRIDE_N = 68u;

    union SharedQ8Tile32 {
        struct {
            half x[TGP_M][STRIDE_K];
            half w[TILE_K][STRIDE_N];
        } kw;
        float out[TGP_M][TGP_N];
    };
    threadgroup SharedQ8Tile32 smem;

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane;

    const uint m_sub = (simd_id >> 1u) * 16u;
    const uint n_sub = (simd_id & 1u) * 32u;

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint tm_base = linear_tid >> 2u;
    const uint tk_base = (linear_tid & 3u) * 16u;
    const uint gm      = global_m_base + tm_base;

    const uint col_n   = linear_tid >> 1u;
    const uint sub_h   = linear_tid & 1u;
    const uint gn      = global_n_base + col_n;

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base  = blk_idx * TILE_K;
        const uint gk_base = k_base + tk_base;

        load_x_bf16_8(input_x, gm, gk_base,      params.M, params.K, &smem.kw.x[tm_base][tk_base]);
        load_x_bf16_8(input_x, gm, gk_base + 8u, params.M, params.K, &smem.kw.x[tm_base][tk_base + 8u]);

        uint k_base_w = sub_h * 32u;
        if (gn < params.N) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            device const uint4* w_u4 = reinterpret_cast<device const uint4*>(weights + idx);
            uint4 q_vec0 = w_u4[sub_h * 2u];
            uint4 q_vec1 = w_u4[sub_h * 2u + 1u];
            ushort2 sb  = scales_and_biases[idx];
            half h_scale = half(bf16_to_f32(sb.x));
            half h_bias  = half(bf16_to_f32(sb.y));
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                q8_store_4_col(q_vec0[w], h_scale, h_bias, &smem.kw.w[k_base_w + w * 4u][col_n], STRIDE_N);
                q8_store_4_col(q_vec1[w], h_scale, h_bias, &smem.kw.w[k_base_w + 16u + w * 4u][col_n], STRIDE_N);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                smem.kw.w[k_base_w + i][col_n] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k_step = 0u; k_step < 8u; ++k_step) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &smem.kw.x[m_sub][k_step * 8u], STRIDE_K);
            simdgroup_load(a1, &smem.kw.x[m_sub + 8u][k_step * 8u], STRIDE_K);
            simdgroup_load(b0, &smem.kw.w[k_step * 8u][n_sub], STRIDE_N);
            simdgroup_load(b1, &smem.kw.w[k_step * 8u][n_sub + 8u], STRIDE_N);
            simdgroup_load(b2, &smem.kw.w[k_step * 8u][n_sub + 16u], STRIDE_N);
            simdgroup_load(b3, &smem.kw.w[k_step * 8u][n_sub + 24u], STRIDE_N);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &smem.out[m_sub][n_sub], TGP_N);
    simdgroup_store(acc01, &smem.out[m_sub][n_sub + 8u], TGP_N);
    simdgroup_store(acc02, &smem.out[m_sub][n_sub + 16u], TGP_N);
    simdgroup_store(acc03, &smem.out[m_sub][n_sub + 24u], TGP_N);
    simdgroup_store(acc10, &smem.out[m_sub + 8u][n_sub], TGP_N);
    simdgroup_store(acc11, &smem.out[m_sub + 8u][n_sub + 8u], TGP_N);
    simdgroup_store(acc12, &smem.out[m_sub + 8u][n_sub + 16u], TGP_N);
    simdgroup_store(acc13, &smem.out[m_sub + 8u][n_sub + 24u], TGP_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ep_row_base = linear_tid >> 3u;
    const uint ep_tn       = (linear_tid & 7u) * 8u;
    const bool full_n_tile = (global_n_base + 63u < params.N) && ((params.N & 3u) == 0u);

    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint tm     = pass * 16u + ep_row_base;
        uint gm_out = global_m_base + tm;
        if (gm_out < params.M) {
            if (full_n_tile) {
                device uint2* dst = reinterpret_cast<device uint2*>(
                    output_y + gm_out * params.N + global_n_base + ep_tn
                );
                dst[0] = pack_bf16x4(
                    smem.out[tm][ep_tn],
                    smem.out[tm][ep_tn + 1u],
                    smem.out[tm][ep_tn + 2u],
                    smem.out[tm][ep_tn + 3u]
                );
                dst[1] = pack_bf16x4(
                    smem.out[tm][ep_tn + 4u],
                    smem.out[tm][ep_tn + 5u],
                    smem.out[tm][ep_tn + 6u],
                    smem.out[tm][ep_tn + 7u]
                );
            } else {
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    uint gn_out = global_n_base + ep_tn + s;
                    if (gn_out < params.N) {
                        output_y[gm_out * params.N + gn_out] = f32_to_bf16(smem.out[tm][ep_tn + s]);
                    }
                }
            }
        }
    }
}

/// High-occupancy 64x64x32 Aligned Split Q8 Batched Prefill GEMM (8 warps, 8.96 KB SRAM = 3 tgp/core).
kernel void q8_aligned_batched_simdgroup_gemm_m64_n64(
    device const ScaledAlignedQ8Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint2                              tgp_id            [[threadgroup_position_in_grid]],
    uint2                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 64u;
    constexpr uint TGP_N    = 64u;
    constexpr uint TILE_K   = 32u;
    constexpr uint STRIDE_K = 36u;
    constexpr uint STRIDE_N = 68u;

    union SharedQ8Tile64 {
        struct {
            half x[TGP_M][STRIDE_K];
            half w[TILE_K][STRIDE_N];
        } kw;
        float out[32][TGP_N];
    };
    threadgroup SharedQ8Tile64 smem;

    const uint2 tile_id      = swizzle_tgp_m64_n64(tgp_id, grid_dim);
    const uint global_m_base = tile_id.y * TGP_M;
    const uint global_n_base = tile_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane;

    const uint m_sub = (simd_id >> 1u) * 16u;
    const uint n_sub = (simd_id & 1u) * 32u;

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint tm_base = linear_tid >> 2u;
    const uint tk_base = (linear_tid & 3u) * 8u;
    const uint gm      = global_m_base + tm_base;

    const uint col_n = linear_tid >> 2u;
    const uint sub_k = linear_tid & 3u;
    const uint gn    = global_n_base + col_n;

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_blk_base = blk_idx * 64u;
        half h_scale = 0.0h;
        half h_bias  = 0.0h;
        device const uint2* w_u2 = nullptr;
        if (gn < params.N) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            w_u2 = reinterpret_cast<device const uint2*>(weights + idx);
            ushort2 sb = scales_and_biases[idx];
            h_scale = half(bf16_to_f32(sb.x));
            h_bias  = half(bf16_to_f32(sb.y));
        }

        #pragma unroll
        for (uint k_half = 0u; k_half < 2u; ++k_half) {
            const uint gk_base = k_blk_base + k_half * 32u + tk_base;
            load_x_bf16_8(input_x, gm, gk_base, params.M, params.K, &smem.kw.x[tm_base][tk_base]);

            uint k0 = sub_k * 8u;
            if (gn < params.N) {
                uint2 q_pair = w_u2[k_half * 4u + sub_k];
                q8_store_4_col(q_pair.x, h_scale, h_bias, &smem.kw.w[k0][col_n], STRIDE_N);
                q8_store_4_col(q_pair.y, h_scale, h_bias, &smem.kw.w[k0 + 4u][col_n], STRIDE_N);
            } else {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    smem.kw.w[k0 + i][col_n] = 0.0h;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint k_step = 0u; k_step < 4u; ++k_step) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &smem.kw.x[m_sub][k_step * 8u], STRIDE_K);
                simdgroup_load(a1, &smem.kw.x[m_sub + 8u][k_step * 8u], STRIDE_K);
                simdgroup_load(b0, &smem.kw.w[k_step * 8u][n_sub], STRIDE_N);
                simdgroup_load(b1, &smem.kw.w[k_step * 8u][n_sub + 8u], STRIDE_N);
                simdgroup_load(b2, &smem.kw.w[k_step * 8u][n_sub + 16u], STRIDE_N);
                simdgroup_load(b3, &smem.kw.w[k_step * 8u][n_sub + 24u], STRIDE_N);

                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint ep_tm = linear_tid >> 3u;
    const uint ep_tn = (linear_tid & 7u) * 8u;
    const bool full_n_tile = (global_n_base + 63u < params.N) && ((params.N & 3u) == 0u);

    #pragma unroll
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        if ((half_m == 0u && simd_id < 4u) || (half_m == 1u && simd_id >= 4u)) {
            uint m_local = (half_m == 0u) ? m_sub : (m_sub - 32u);
            simdgroup_store(acc00, &smem.out[m_local][n_sub], TGP_N);
            simdgroup_store(acc01, &smem.out[m_local][n_sub + 8u], TGP_N);
            simdgroup_store(acc02, &smem.out[m_local][n_sub + 16u], TGP_N);
            simdgroup_store(acc03, &smem.out[m_local][n_sub + 24u], TGP_N);
            simdgroup_store(acc10, &smem.out[m_local + 8u][n_sub], TGP_N);
            simdgroup_store(acc11, &smem.out[m_local + 8u][n_sub + 8u], TGP_N);
            simdgroup_store(acc12, &smem.out[m_local + 8u][n_sub + 16u], TGP_N);
            simdgroup_store(acc13, &smem.out[m_local + 8u][n_sub + 24u], TGP_N);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gm_out = global_m_base + half_m * 32u + ep_tm;
        if (gm_out < params.M) {
            if (full_n_tile) {
                device uint2* dst = reinterpret_cast<device uint2*>(
                    output_y + gm_out * params.N + global_n_base + ep_tn
                );
                dst[0] = pack_bf16x4(
                    smem.out[ep_tm][ep_tn],
                    smem.out[ep_tm][ep_tn + 1u],
                    smem.out[ep_tm][ep_tn + 2u],
                    smem.out[ep_tm][ep_tn + 3u]
                );
                dst[1] = pack_bf16x4(
                    smem.out[ep_tm][ep_tn + 4u],
                    smem.out[ep_tm][ep_tn + 5u],
                    smem.out[ep_tm][ep_tn + 6u],
                    smem.out[ep_tm][ep_tn + 7u]
                );
            } else {
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    uint gn_out = global_n_base + ep_tn + s;
                    if (gn_out < params.N) {
                        output_y[gm_out * params.N + gn_out] = f32_to_bf16(smem.out[ep_tm][ep_tn + s]);
                    }
                }
            }
        }
        if (half_m == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/// 32x64x32 Fused Gate+Up+Activation Aligned Split Q8 Prefill GEMM (4 warps, 10.75 KB SRAM = 2 tgp/core).
kernel void q8_aligned_batched_simdgroup_gate_up_swiglu_gemm_m32_n64(
    device const ScaledAlignedQ8Block* gate_weights     [[buffer(0)]],
    device const ushort2*              gate_scales_bias [[buffer(1)]],
    device const ScaledAlignedQ8Block* up_weights       [[buffer(2)]],
    device const ushort2*              up_scales_bias   [[buffer(3)]],
    device const ushort*               input_x          [[buffer(4)]],
    device ushort*                     mlp_out          [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params           [[buffer(6)]],
    uint2                              tgp_id           [[threadgroup_position_in_grid]],
    uint                               simd_id          [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane        [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 32u;
    constexpr uint TGP_N    = 64u;
    constexpr uint TILE_K   = 32u;
    constexpr uint STRIDE_K = 36u;
    constexpr uint STRIDE_N = 68u;

    const uint act_var = (get_fc_activation_variant() != 0u) ? get_fc_activation_variant() : params.activation_variant;

    union SharedQ8Swiglu32 {
        struct {
            half x[TGP_M][STRIDE_K];    // 2,304 B
            half wg[TILE_K][STRIDE_N];  // 4,352 B
            half wu[TILE_K][STRIDE_N];  // 4,352 B
        } kw;                           // 11,008 B
        struct {
            float gate[16][TGP_N];      // 4,096 B
            float up[16][TGP_N];        // 4,096 B
        } out;                          // 8,192 B
    };
    threadgroup SharedQ8Swiglu32 smem;

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane; // 0..127

    const uint m_sub = (simd_id >> 1u) * 16u;
    const uint n_sub = (simd_id & 1u) * 32u;

    simdgroup_matrix<float, 8, 8> acc_g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_matrix<float, 8, 8> acc_u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint tm_base = linear_tid >> 2u;        // 0..31
    const uint tk_base = (linear_tid & 3u) * 8u;  // 0, 8, 16, 24
    const uint gm      = global_m_base + tm_base;

    const uint col_n = linear_tid >> 1u;          // 0..63
    const uint sub_h = linear_tid & 1u;           // 0..1 (16 bytes = 16 Q8 weights per k_half)
    const uint gn    = global_n_base + col_n;

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_blk_base = blk_idx * 64u;
        half h_sg = 0.0h, h_bg = 0.0h, h_su = 0.0h, h_bu = 0.0h;
        device const uint4* wg_v = nullptr;
        device const uint4* wu_v = nullptr;
        if (gn < params.intermediate_size) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            wg_v = reinterpret_cast<device const uint4*>(gate_weights + idx);
            wu_v = reinterpret_cast<device const uint4*>(up_weights + idx);
            ushort2 sbg = gate_scales_bias[idx];
            ushort2 sbu = up_scales_bias[idx];
            h_sg = half(bf16_to_f32(sbg.x));
            h_bg = half(bf16_to_f32(sbg.y));
            h_su = half(bf16_to_f32(sbu.x));
            h_bu = half(bf16_to_f32(sbu.y));
        }

        #pragma unroll
        for (uint k_half = 0u; k_half < 2u; ++k_half) {
            const uint gk_base = k_blk_base + k_half * 32u + tk_base;
            load_x_bf16_8(input_x, gm, gk_base, params.M, params.K, &smem.kw.x[tm_base][tk_base]);

            uint k0 = sub_h * 16u;
            if (gn < params.intermediate_size) {
                uint4 qg_vec = wg_v[k_half * 2u + sub_h];
                uint4 qu_vec = wu_v[k_half * 2u + sub_h];
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    q8_store_4_col(qg_vec[w], h_sg, h_bg, &smem.kw.wg[k0 + w * 4u][col_n], STRIDE_N);
                    q8_store_4_col(qu_vec[w], h_su, h_bu, &smem.kw.wu[k0 + w * 4u][col_n], STRIDE_N);
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    smem.kw.wg[k0 + i][col_n] = 0.0h;
                    smem.kw.wu[k0 + i][col_n] = 0.0h;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint k_step = 0u; k_step < 4u; ++k_step) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &smem.kw.x[m_sub][k_step * 8u], STRIDE_K);
                simdgroup_load(a1, &smem.kw.x[m_sub + 8u][k_step * 8u], STRIDE_K);

                simdgroup_load(b0, &smem.kw.wg[k_step * 8u][n_sub], STRIDE_N);
                simdgroup_load(b1, &smem.kw.wg[k_step * 8u][n_sub + 8u], STRIDE_N);
                simdgroup_load(b2, &smem.kw.wg[k_step * 8u][n_sub + 16u], STRIDE_N);
                simdgroup_load(b3, &smem.kw.wg[k_step * 8u][n_sub + 24u], STRIDE_N);
                simdgroup_multiply_accumulate(acc_g00, a0, b0, acc_g00);
                simdgroup_multiply_accumulate(acc_g01, a0, b1, acc_g01);
                simdgroup_multiply_accumulate(acc_g02, a0, b2, acc_g02);
                simdgroup_multiply_accumulate(acc_g03, a0, b3, acc_g03);
                simdgroup_multiply_accumulate(acc_g10, a1, b0, acc_g10);
                simdgroup_multiply_accumulate(acc_g11, a1, b1, acc_g11);
                simdgroup_multiply_accumulate(acc_g12, a1, b2, acc_g12);
                simdgroup_multiply_accumulate(acc_g13, a1, b3, acc_g13);

                simdgroup_load(b0, &smem.kw.wu[k_step * 8u][n_sub], STRIDE_N);
                simdgroup_load(b1, &smem.kw.wu[k_step * 8u][n_sub + 8u], STRIDE_N);
                simdgroup_load(b2, &smem.kw.wu[k_step * 8u][n_sub + 16u], STRIDE_N);
                simdgroup_load(b3, &smem.kw.wu[k_step * 8u][n_sub + 24u], STRIDE_N);
                simdgroup_multiply_accumulate(acc_u00, a0, b0, acc_u00);
                simdgroup_multiply_accumulate(acc_u01, a0, b1, acc_u01);
                simdgroup_multiply_accumulate(acc_u02, a0, b2, acc_u02);
                simdgroup_multiply_accumulate(acc_u03, a0, b3, acc_u03);
                simdgroup_multiply_accumulate(acc_u10, a1, b0, acc_u10);
                simdgroup_multiply_accumulate(acc_u11, a1, b1, acc_u11);
                simdgroup_multiply_accumulate(acc_u12, a1, b2, acc_u12);
                simdgroup_multiply_accumulate(acc_u13, a1, b3, acc_u13);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint warp_pair   = simd_id >> 1u;
    const uint ep_tm       = linear_tid >> 3u;
    const uint ep_tn       = (linear_tid & 7u) * 8u;
    const bool full_n_tile = (global_n_base + 63u < params.intermediate_size) && ((params.intermediate_size & 3u) == 0u);

    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        if (warp_pair == p) {
            simdgroup_store(acc_g00, &smem.out.gate[0][n_sub], TGP_N);
            simdgroup_store(acc_g01, &smem.out.gate[0][n_sub + 8u], TGP_N);
            simdgroup_store(acc_g02, &smem.out.gate[0][n_sub + 16u], TGP_N);
            simdgroup_store(acc_g03, &smem.out.gate[0][n_sub + 24u], TGP_N);
            simdgroup_store(acc_g10, &smem.out.gate[8u][n_sub], TGP_N);
            simdgroup_store(acc_g11, &smem.out.gate[8u][n_sub + 8u], TGP_N);
            simdgroup_store(acc_g12, &smem.out.gate[8u][n_sub + 16u], TGP_N);
            simdgroup_store(acc_g13, &smem.out.gate[8u][n_sub + 24u], TGP_N);

            simdgroup_store(acc_u00, &smem.out.up[0][n_sub], TGP_N);
            simdgroup_store(acc_u01, &smem.out.up[0][n_sub + 8u], TGP_N);
            simdgroup_store(acc_u02, &smem.out.up[0][n_sub + 16u], TGP_N);
            simdgroup_store(acc_u03, &smem.out.up[0][n_sub + 24u], TGP_N);
            simdgroup_store(acc_u10, &smem.out.up[8u][n_sub], TGP_N);
            simdgroup_store(acc_u11, &smem.out.up[8u][n_sub + 8u], TGP_N);
            simdgroup_store(acc_u12, &smem.out.up[8u][n_sub + 16u], TGP_N);
            simdgroup_store(acc_u13, &smem.out.up[8u][n_sub + 24u], TGP_N);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gm_out = global_m_base + p * 16u + ep_tm;
        if (gm_out < params.M) {
            if (full_n_tile) {
                float r0 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn],      act_var) * smem.out.up[ep_tm][ep_tn];
                float r1 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 1u], act_var) * smem.out.up[ep_tm][ep_tn + 1u];
                float r2 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 2u], act_var) * smem.out.up[ep_tm][ep_tn + 2u];
                float r3 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 3u], act_var) * smem.out.up[ep_tm][ep_tn + 3u];
                float r4 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 4u], act_var) * smem.out.up[ep_tm][ep_tn + 4u];
                float r5 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 5u], act_var) * smem.out.up[ep_tm][ep_tn + 5u];
                float r6 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 6u], act_var) * smem.out.up[ep_tm][ep_tn + 6u];
                float r7 = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + 7u], act_var) * smem.out.up[ep_tm][ep_tn + 7u];
                device uint2* dst = reinterpret_cast<device uint2*>(
                    mlp_out + gm_out * params.intermediate_size + global_n_base + ep_tn
                );
                dst[0] = pack_bf16x4(r0, r1, r2, r3);
                dst[1] = pack_bf16x4(r4, r5, r6, r7);
            } else {
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    uint gn_out = global_n_base + ep_tn + s;
                    if (gn_out < params.intermediate_size) {
                        float r = eval_gated_activation(smem.out.gate[ep_tm][ep_tn + s], act_var) * smem.out.up[ep_tm][ep_tn + s];
                        mlp_out[gm_out * params.intermediate_size + gn_out] = f32_to_bf16(r);
                    }
                }
            }
        }
        if (p == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/// 64x32x32 Fused Gate+Up+Activation Aligned Split Q8 Prefill GEMM (4 warps = 128 threads, 9.0 KB SRAM = 3 tgp/core).
kernel void q8_aligned_batched_simdgroup_gate_up_swiglu_gemm_m64_n32(
    device const ScaledAlignedQ8Block* gate_weights     [[buffer(0)]],
    device const ushort2*              gate_scales_bias [[buffer(1)]],
    device const ScaledAlignedQ8Block* up_weights       [[buffer(2)]],
    device const ushort2*              up_scales_bias   [[buffer(3)]],
    device const ushort*               input_x          [[buffer(4)]],
    device ushort*                     mlp_out          [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params           [[buffer(6)]],
    uint2                              tgp_id           [[threadgroup_position_in_grid]],
    uint2                              grid_dim         [[threadgroups_per_grid]],
    uint                               simd_id          [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane        [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 64u;
    constexpr uint TGP_N    = 32u;
    constexpr uint STRIDE_N = 36u;

    const uint act_var = (get_fc_activation_variant() != 0u) ? get_fc_activation_variant() : params.activation_variant;

    threadgroup SharedSwiglu64x32 smem;

    const uint2 tile_id      = swizzle_tgp_m64_n64(tgp_id, grid_dim);
    const uint global_m_base = tile_id.y * TGP_M;
    const uint global_n_base = tile_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane; // 0..127

    const uint m_sub = simd_id * 16u;

    simdgroup_matrix<float, 8, 8> acc_g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_g13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_matrix<float, 8, 8> acc_u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint tm0     = linear_tid >> 2u;        // 0..31
    const uint tm1     = tm0 + 32u;               // 32..63
    const uint tk_base = (linear_tid & 3u) * 8u;  // 0, 8, 16, 24
    const uint gm0     = global_m_base + tm0;
    const uint gm1     = global_m_base + tm1;

    const uint col_n = linear_tid >> 2u;          // 0..31
    const uint sub_k = linear_tid & 3u;           // 0..3
    const uint gn    = global_n_base + col_n;

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_blk_base = blk_idx * 64u;
        half h_sg = 0.0h, h_bg = 0.0h, h_su = 0.0h, h_bu = 0.0h;
        device const uint2* wg_u2 = nullptr;
        device const uint2* wu_u2 = nullptr;
        if (gn < params.intermediate_size) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            wg_u2 = reinterpret_cast<device const uint2*>(gate_weights + idx);
            wu_u2 = reinterpret_cast<device const uint2*>(up_weights + idx);
            ushort2 sbg = gate_scales_bias[idx];
            ushort2 sbu = up_scales_bias[idx];
            h_sg = half(bf16_to_f32(sbg.x));
            h_bg = half(bf16_to_f32(sbg.y));
            h_su = half(bf16_to_f32(sbu.x));
            h_bu = half(bf16_to_f32(sbu.y));
        }

        #pragma unroll
        for (uint k_half = 0u; k_half < 2u; ++k_half) {
            const uint gk_base = k_blk_base + k_half * 32u + tk_base;
            load_x_bf16_8(input_x, gm0, gk_base, params.M, params.K, &smem.kw.x[tm0][tk_base]);
            load_x_bf16_8(input_x, gm1, gk_base, params.M, params.K, &smem.kw.x[tm1][tk_base]);

            uint k0 = sub_k * 8u;
            if (gn < params.intermediate_size) {
                uint2 qg_pair = wg_u2[k_half * 4u + sub_k];
                uint2 qu_pair = wu_u2[k_half * 4u + sub_k];
                q8_store_4_col(qg_pair.x, h_sg, h_bg, &smem.kw.wg[k0][col_n],      STRIDE_N);
                q8_store_4_col(qg_pair.y, h_sg, h_bg, &smem.kw.wg[k0 + 4u][col_n], STRIDE_N);
                q8_store_4_col(qu_pair.x, h_su, h_bu, &smem.kw.wu[k0][col_n],      STRIDE_N);
                q8_store_4_col(qu_pair.y, h_su, h_bu, &smem.kw.wu[k0 + 4u][col_n], STRIDE_N);
            } else {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    smem.kw.wg[k0 + i][col_n] = 0.0h;
                    smem.kw.wu[k0 + i][col_n] = 0.0h;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            gate_up_m64_n32_mma_k32(
                smem, m_sub,
                acc_g00, acc_g01, acc_g02, acc_g03, acc_g10, acc_g11, acc_g12, acc_g13,
                acc_u00, acc_u01, acc_u02, acc_u03, acc_u10, acc_u11, acc_u12, acc_u13
            );

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    gate_up_m64_n32_epilogue(
        smem, mlp_out, params.M, params.intermediate_size,
        global_m_base, global_n_base, simd_id, linear_tid, act_var,
        acc_g00, acc_g01, acc_g02, acc_g03, acc_g10, acc_g11, acc_g12, acc_g13,
        acc_u00, acc_u01, acc_u02, acc_u03, acc_u10, acc_u11, acc_u12, acc_u13
    );
}

/// Consolidated Aligned Split Q8 QKV Prefill GEMM (32x64x64, 4 warps, 13 KB SRAM).
kernel void q8_aligned_batched_simdgroup_qkv_gemm_m32_n64(
    device const ScaledAlignedQ8Block* qkv_weights       [[buffer(0)]],
    device const ushort2*              qkv_scales_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     q_out             [[buffer(3)]],
    device ushort*                     k_out             [[buffer(4)]],
    device ushort*                     v_out             [[buffer(5)]],
    device const ushort*               qkv_bias          [[buffer(6)]],
    constant QkvGemmParams&            params            [[buffer(7)]],
    uint2                              tgp_id            [[threadgroup_position_in_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 32u;
    constexpr uint TGP_N    = 64u;
    constexpr uint TILE_K   = 64u;
    constexpr uint STRIDE_K = 68u;
    constexpr uint STRIDE_N = 68u;

    const uint qk_dim   = params.q_dim + params.k_dim;
    const uint total_n  = qk_dim + params.v_dim;
    const bool has_bias = get_fc_has_qkv_bias() || (params.has_bias != 0u);

    union SharedQ8Qkv32 {
        struct {
            half x[TGP_M][STRIDE_K];
            half w[TILE_K][STRIDE_N];
        } kw;
        float out[TGP_M][TGP_N];
    };
    threadgroup SharedQ8Qkv32 smem;

    const uint global_m_base = tgp_id.y * TGP_M;
    const uint global_n_base = tgp_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane;

    const uint m_sub = (simd_id >> 1u) * 16u;
    const uint n_sub = (simd_id & 1u) * 32u;

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint tm_base = linear_tid >> 2u;
    const uint tk_base = (linear_tid & 3u) * 16u;
    const uint gm      = global_m_base + tm_base;

    const uint col_n   = linear_tid >> 1u;
    const uint sub_h   = linear_tid & 1u;
    const uint gn      = global_n_base + col_n;

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_base  = blk_idx * TILE_K;
        const uint gk_base = k_base + tk_base;

        load_x_bf16_8(input_x, gm, gk_base,      params.M, params.K, &smem.kw.x[tm_base][tk_base]);
        load_x_bf16_8(input_x, gm, gk_base + 8u, params.M, params.K, &smem.kw.x[tm_base][tk_base + 8u]);

        uint k_base_w = sub_h * 32u;
        if (gn < total_n) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            device const uint4* w_u4 = reinterpret_cast<device const uint4*>(qkv_weights + idx);
            uint4 q_vec0 = w_u4[sub_h * 2u];
            uint4 q_vec1 = w_u4[sub_h * 2u + 1u];
            ushort2 sb  = qkv_scales_biases[idx];
            half h_scale = half(bf16_to_f32(sb.x));
            half h_bias  = half(bf16_to_f32(sb.y));
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                q8_store_4_col(q_vec0[w], h_scale, h_bias, &smem.kw.w[k_base_w + w * 4u][col_n], STRIDE_N);
                q8_store_4_col(q_vec1[w], h_scale, h_bias, &smem.kw.w[k_base_w + 16u + w * 4u][col_n], STRIDE_N);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                smem.kw.w[k_base_w + i][col_n] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k_step = 0u; k_step < 8u; ++k_step) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &smem.kw.x[m_sub][k_step * 8u], STRIDE_K);
            simdgroup_load(a1, &smem.kw.x[m_sub + 8u][k_step * 8u], STRIDE_K);
            simdgroup_load(b0, &smem.kw.w[k_step * 8u][n_sub], STRIDE_N);
            simdgroup_load(b1, &smem.kw.w[k_step * 8u][n_sub + 8u], STRIDE_N);
            simdgroup_load(b2, &smem.kw.w[k_step * 8u][n_sub + 16u], STRIDE_N);
            simdgroup_load(b3, &smem.kw.w[k_step * 8u][n_sub + 24u], STRIDE_N);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &smem.out[m_sub][n_sub], TGP_N);
    simdgroup_store(acc01, &smem.out[m_sub][n_sub + 8u], TGP_N);
    simdgroup_store(acc02, &smem.out[m_sub][n_sub + 16u], TGP_N);
    simdgroup_store(acc03, &smem.out[m_sub][n_sub + 24u], TGP_N);
    simdgroup_store(acc10, &smem.out[m_sub + 8u][n_sub], TGP_N);
    simdgroup_store(acc11, &smem.out[m_sub + 8u][n_sub + 8u], TGP_N);
    simdgroup_store(acc12, &smem.out[m_sub + 8u][n_sub + 16u], TGP_N);
    simdgroup_store(acc13, &smem.out[m_sub + 8u][n_sub + 24u], TGP_N);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device ushort* tile_out_ptr = nullptr;
    uint tile_out_stride = 0u;
    uint tile_n_offset   = 0u;
    if (global_n_base + 63u < params.q_dim && (params.q_dim & 3u) == 0u) {
        tile_out_ptr    = q_out;
        tile_out_stride = params.q_dim;
        tile_n_offset   = global_n_base;
    } else if (global_n_base >= params.q_dim && global_n_base + 63u < qk_dim && ((params.q_dim | params.k_dim) & 3u) == 0u) {
        tile_out_ptr    = k_out;
        tile_out_stride = params.k_dim;
        tile_n_offset   = global_n_base - params.q_dim;
    } else if (global_n_base >= qk_dim && global_n_base + 63u < total_n && ((qk_dim | params.v_dim) & 3u) == 0u) {
        tile_out_ptr    = v_out;
        tile_out_stride = params.v_dim;
        tile_n_offset   = global_n_base - qk_dim;
    }

    const uint ep_row_base = linear_tid >> 3u;
    const uint ep_tn       = (linear_tid & 7u) * 8u;

    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint tm     = pass * 16u + ep_row_base;
        uint gm_out = global_m_base + tm;
        if (gm_out < params.M) {
            if (tile_out_ptr != nullptr) {
                float v0 = smem.out[tm][ep_tn];
                float v1 = smem.out[tm][ep_tn + 1u];
                float v2 = smem.out[tm][ep_tn + 2u];
                float v3 = smem.out[tm][ep_tn + 3u];
                float v4 = smem.out[tm][ep_tn + 4u];
                float v5 = smem.out[tm][ep_tn + 5u];
                float v6 = smem.out[tm][ep_tn + 6u];
                float v7 = smem.out[tm][ep_tn + 7u];
                if (has_bias) {
                    uint4 qb = *reinterpret_cast<device const uint4*>(qkv_bias + global_n_base + ep_tn);
                    v0 += bf16_to_f32(ushort(qb.x & 0xFFFFu));
                    v1 += bf16_to_f32(ushort(qb.x >> 16u));
                    v2 += bf16_to_f32(ushort(qb.y & 0xFFFFu));
                    v3 += bf16_to_f32(ushort(qb.y >> 16u));
                    v4 += bf16_to_f32(ushort(qb.z & 0xFFFFu));
                    v5 += bf16_to_f32(ushort(qb.z >> 16u));
                    v6 += bf16_to_f32(ushort(qb.w & 0xFFFFu));
                    v7 += bf16_to_f32(ushort(qb.w >> 16u));
                }
                device uint2* dst = reinterpret_cast<device uint2*>(
                    tile_out_ptr + gm_out * tile_out_stride + tile_n_offset + ep_tn
                );
                dst[0] = pack_bf16x4(v0, v1, v2, v3);
                dst[1] = pack_bf16x4(v4, v5, v6, v7);
            } else {
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    uint gn_out = global_n_base + ep_tn + s;
                    if (gn_out < total_n) {
                        float val = smem.out[tm][ep_tn + s] + (has_bias ? bf16_to_f32(qkv_bias[gn_out]) : 0.0f);
                        if (gn_out < params.q_dim) {
                            q_out[gm_out * params.q_dim + gn_out] = f32_to_bf16(val);
                        } else if (gn_out < qk_dim) {
                            k_out[gm_out * params.k_dim + (gn_out - params.q_dim)] = f32_to_bf16(val);
                        } else {
                            v_out[gm_out * params.v_dim + (gn_out - qk_dim)] = f32_to_bf16(val);
                        }
                    }
                }
            }
        }
    }
}

/// Consolidated Aligned Split Q8 QKV Prefill GEMM (64x64x32, 8 warps, 8.96 KB SRAM).
kernel void q8_aligned_batched_simdgroup_qkv_gemm_m64_n64(
    device const ScaledAlignedQ8Block* qkv_weights       [[buffer(0)]],
    device const ushort2*              qkv_scales_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     q_out             [[buffer(3)]],
    device ushort*                     k_out             [[buffer(4)]],
    device ushort*                     v_out             [[buffer(5)]],
    device const ushort*               qkv_bias          [[buffer(6)]],
    constant QkvGemmParams&            params            [[buffer(7)]],
    uint2                              tgp_id            [[threadgroup_position_in_grid]],
    uint2                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    constexpr uint TGP_M    = 64u;
    constexpr uint TGP_N    = 64u;
    constexpr uint TILE_K   = 32u;
    constexpr uint STRIDE_K = 36u;
    constexpr uint STRIDE_N = 68u;

    const uint qk_dim   = params.q_dim + params.k_dim;
    const uint total_n  = qk_dim + params.v_dim;
    const bool has_bias = get_fc_has_qkv_bias() || (params.has_bias != 0u);

    union SharedQ8Qkv64 {
        struct {
            half x[TGP_M][STRIDE_K];
            half w[TILE_K][STRIDE_N];
        } kw;
        float out[32][TGP_N];
    };
    threadgroup SharedQ8Qkv64 smem;

    const uint2 tile_id      = swizzle_tgp_m64_n64(tgp_id, grid_dim);
    const uint global_m_base = tile_id.y * TGP_M;
    const uint global_n_base = tile_id.x * TGP_N;
    const uint linear_tid    = simd_id * 32u + simd_lane;

    const uint m_sub = (simd_id >> 1u) * 16u;
    const uint n_sub = (simd_id & 1u) * 32u;

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint tm_base = linear_tid >> 2u;
    const uint tk_base = (linear_tid & 3u) * 8u;
    const uint gm      = global_m_base + tm_base;

    const uint col_n = linear_tid >> 2u;
    const uint sub_k = linear_tid & 3u;
    const uint gn    = global_n_base + col_n;

    for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
        const uint k_blk_base = blk_idx * 64u;
        half h_scale = 0.0h, h_bias = 0.0h;
        device const uint2* w_u2 = nullptr;
        if (gn < total_n) {
            const uint idx = gn * params.num_k_blocks + blk_idx;
            w_u2 = reinterpret_cast<device const uint2*>(qkv_weights + idx);
            ushort2 sb = qkv_scales_biases[idx];
            h_scale = half(bf16_to_f32(sb.x));
            h_bias  = half(bf16_to_f32(sb.y));
        }

        #pragma unroll
        for (uint k_half = 0u; k_half < 2u; ++k_half) {
            const uint gk_base = k_blk_base + k_half * 32u + tk_base;
            load_x_bf16_8(input_x, gm, gk_base, params.M, params.K, &smem.kw.x[tm_base][tk_base]);

            uint k0 = sub_k * 8u;
            if (gn < total_n) {
                uint2 q_pair = w_u2[k_half * 4u + sub_k];
                q8_store_4_col(q_pair.x, h_scale, h_bias, &smem.kw.w[k0][col_n],      STRIDE_N);
                q8_store_4_col(q_pair.y, h_scale, h_bias, &smem.kw.w[k0 + 4u][col_n], STRIDE_N);
            } else {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    smem.kw.w[k0 + i][col_n] = 0.0h;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint k_step = 0u; k_step < 4u; ++k_step) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &smem.kw.x[m_sub][k_step * 8u], STRIDE_K);
                simdgroup_load(a1, &smem.kw.x[m_sub + 8u][k_step * 8u], STRIDE_K);
                simdgroup_load(b0, &smem.kw.w[k_step * 8u][n_sub], STRIDE_N);
                simdgroup_load(b1, &smem.kw.w[k_step * 8u][n_sub + 8u], STRIDE_N);
                simdgroup_load(b2, &smem.kw.w[k_step * 8u][n_sub + 16u], STRIDE_N);
                simdgroup_load(b3, &smem.kw.w[k_step * 8u][n_sub + 24u], STRIDE_N);

                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device ushort* tile_out_ptr = nullptr;
    uint tile_out_stride = 0u;
    uint tile_n_offset   = 0u;
    if (global_n_base + 63u < params.q_dim && (params.q_dim & 3u) == 0u) {
        tile_out_ptr    = q_out;
        tile_out_stride = params.q_dim;
        tile_n_offset   = global_n_base;
    } else if (global_n_base >= params.q_dim && global_n_base + 63u < qk_dim && ((params.q_dim | params.k_dim) & 3u) == 0u) {
        tile_out_ptr    = k_out;
        tile_out_stride = params.k_dim;
        tile_n_offset   = global_n_base - params.q_dim;
    } else if (global_n_base >= qk_dim && global_n_base + 63u < total_n && ((qk_dim | params.v_dim) & 3u) == 0u) {
        tile_out_ptr    = v_out;
        tile_out_stride = params.v_dim;
        tile_n_offset   = global_n_base - qk_dim;
    }

    const uint ep_tm = linear_tid >> 3u;
    const uint ep_tn = (linear_tid & 7u) * 8u;

    #pragma unroll
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        if ((half_m == 0u && simd_id < 4u) || (half_m == 1u && simd_id >= 4u)) {
            uint m_local = (half_m == 0u) ? m_sub : (m_sub - 32u);
            simdgroup_store(acc00, &smem.out[m_local][n_sub], TGP_N);
            simdgroup_store(acc01, &smem.out[m_local][n_sub + 8u], TGP_N);
            simdgroup_store(acc02, &smem.out[m_local][n_sub + 16u], TGP_N);
            simdgroup_store(acc03, &smem.out[m_local][n_sub + 24u], TGP_N);
            simdgroup_store(acc10, &smem.out[m_local + 8u][n_sub], TGP_N);
            simdgroup_store(acc11, &smem.out[m_local + 8u][n_sub + 8u], TGP_N);
            simdgroup_store(acc12, &smem.out[m_local + 8u][n_sub + 16u], TGP_N);
            simdgroup_store(acc13, &smem.out[m_local + 8u][n_sub + 24u], TGP_N);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gm_out = global_m_base + half_m * 32u + ep_tm;
        if (gm_out < params.M) {
            if (tile_out_ptr != nullptr) {
                float v0 = smem.out[ep_tm][ep_tn];
                float v1 = smem.out[ep_tm][ep_tn + 1u];
                float v2 = smem.out[ep_tm][ep_tn + 2u];
                float v3 = smem.out[ep_tm][ep_tn + 3u];
                float v4 = smem.out[ep_tm][ep_tn + 4u];
                float v5 = smem.out[ep_tm][ep_tn + 5u];
                float v6 = smem.out[ep_tm][ep_tn + 6u];
                float v7 = smem.out[ep_tm][ep_tn + 7u];
                if (has_bias) {
                    uint4 qb = *reinterpret_cast<device const uint4*>(qkv_bias + global_n_base + ep_tn);
                    v0 += bf16_to_f32(ushort(qb.x & 0xFFFFu));
                    v1 += bf16_to_f32(ushort(qb.x >> 16u));
                    v2 += bf16_to_f32(ushort(qb.y & 0xFFFFu));
                    v3 += bf16_to_f32(ushort(qb.y >> 16u));
                    v4 += bf16_to_f32(ushort(qb.z & 0xFFFFu));
                    v5 += bf16_to_f32(ushort(qb.z >> 16u));
                    v6 += bf16_to_f32(ushort(qb.w & 0xFFFFu));
                    v7 += bf16_to_f32(ushort(qb.w >> 16u));
                }
                device uint2* dst = reinterpret_cast<device uint2*>(
                    tile_out_ptr + gm_out * tile_out_stride + tile_n_offset + ep_tn
                );
                dst[0] = pack_bf16x4(v0, v1, v2, v3);
                dst[1] = pack_bf16x4(v4, v5, v6, v7);
            } else {
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    uint gn_out = global_n_base + ep_tn + s;
                    if (gn_out < total_n) {
                        float val = smem.out[ep_tm][ep_tn + s] + (has_bias ? bf16_to_f32(qkv_bias[gn_out]) : 0.0f);
                        if (gn_out < params.q_dim) {
                            q_out[gm_out * params.q_dim + gn_out] = f32_to_bf16(val);
                        } else if (gn_out < qk_dim) {
                            k_out[gm_out * params.k_dim + (gn_out - params.q_dim)] = f32_to_bf16(val);
                        } else {
                            v_out[gm_out * params.v_dim + (gn_out - qk_dim)] = f32_to_bf16(val);
                        }
                    }
                }
            }
        }
        if (half_m == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}


// ============================================================================
// 12. Register-Unrolled & AMX Small-M Kernels (2 <= M <= 8)
// ============================================================================

inline void unpack_bf16_vec4(uint4 x_vec, thread half4& x_lo, thread half4& x_hi, thread float& sum_x) {
    float4 fl = float4(
        as_type<float>((x_vec.x & 0xFFFFu) << 16u),
        as_type<float>(x_vec.x & 0xFFFF0000u),
        as_type<float>((x_vec.y & 0xFFFFu) << 16u),
        as_type<float>(x_vec.y & 0xFFFF0000u)
    );
    float4 fh = float4(
        as_type<float>((x_vec.z & 0xFFFFu) << 16u),
        as_type<float>(x_vec.z & 0xFFFF0000u),
        as_type<float>((x_vec.w & 0xFFFFu) << 16u),
        as_type<float>(x_vec.w & 0xFFFF0000u)
    );
    sum_x = (fl.x + fl.y + fl.z + fl.w) + (fh.x + fh.y + fh.z + fh.w);
    x_lo = half4(fl);
    x_hi = half4(fh);
}

inline void unpack_bf16_vec4(uint4 x_vec, thread float4& x_lo, thread float4& x_hi, thread float& sum_x) {
    x_lo = float4(
        as_type<float>((x_vec.x & 0xFFFFu) << 16u),
        as_type<float>(x_vec.x & 0xFFFF0000u),
        as_type<float>((x_vec.y & 0xFFFFu) << 16u),
        as_type<float>(x_vec.y & 0xFFFF0000u)
    );
    x_hi = float4(
        as_type<float>((x_vec.z & 0xFFFFu) << 16u),
        as_type<float>(x_vec.z & 0xFFFF0000u),
        as_type<float>((x_vec.w & 0xFFFFu) << 16u),
        as_type<float>(x_vec.w & 0xFFFF0000u)
    );
    sum_x = (x_lo.x + x_lo.y + x_lo.z + x_lo.w) + (x_hi.x + x_hi.y + x_hi.z + x_hi.w);
}

inline void unpack_bf16_x8_f32(
    uint4 x_vec,
    thread float& x0, thread float& x1, thread float& x2, thread float& x3,
    thread float& x4, thread float& x5, thread float& x6, thread float& x7,
    thread float& sum_x
) {
    float4 lo, hi;
    unpack_bf16_vec4(x_vec, lo, hi, sum_x);
    x0 = lo.x; x1 = lo.y; x2 = lo.z; x3 = lo.w;
    x4 = hi.x; x5 = hi.y; x6 = hi.z; x7 = hi.w;
}

inline void load_sub8_vec4(
    device const ScaledAlignedQ4Block* row_w,
    uint blk_idx,
    uint sub_lane,
    thread half4& q_lo,
    thread half4& q_hi
) {
    uint w_word = reinterpret_cast<device const uint*>(row_w + blk_idx)[sub_lane];
    q_lo = half4(
        half(w_word & 0x0Fu),
        half((w_word >> 4u) & 0x0Fu),
        half((w_word >> 8u) & 0x0Fu),
        half((w_word >> 12u) & 0x0Fu)
    );
    q_hi = half4(
        half((w_word >> 16u) & 0x0Fu),
        half((w_word >> 20u) & 0x0Fu),
        half((w_word >> 24u) & 0x0Fu),
        half((w_word >> 28u) & 0x0Fu)
    );
}

inline void load_sub8_vec4(
    device const ScaledAlignedQ8Block* row_w,
    uint blk_idx,
    uint sub_lane,
    thread float4& q_lo,
    thread float4& q_hi
) {
    uint2 w_pair = reinterpret_cast<device const uint2*>(row_w + blk_idx)[sub_lane];
    q_lo = float4(
        float(w_pair.x & 0xFFu),
        float((w_pair.x >> 8u) & 0xFFu),
        float((w_pair.x >> 16u) & 0xFFu),
        float((w_pair.x >> 24u) & 0xFFu)
    );
    q_hi = float4(
        float(w_pair.y & 0xFFu),
        float((w_pair.y >> 8u) & 0xFFu),
        float((w_pair.y >> 16u) & 0xFFu),
        float((w_pair.y >> 24u) & 0xFFu)
    );
}

inline void load_sub8_f32(
    device const ScaledAlignedQ4Block* row_w,
    uint blk_idx,
    uint sub_lane,
    thread float& q0, thread float& q1, thread float& q2, thread float& q3,
    thread float& q4, thread float& q5, thread float& q6, thread float& q7
) {
    uint w_word = reinterpret_cast<device const uint*>(row_w + blk_idx)[sub_lane];
    q0 = float(w_word & 0x0Fu);
    q1 = float((w_word >> 4u) & 0x0Fu);
    q2 = float((w_word >> 8u) & 0x0Fu);
    q3 = float((w_word >> 12u) & 0x0Fu);
    q4 = float((w_word >> 16u) & 0x0Fu);
    q5 = float((w_word >> 20u) & 0x0Fu);
    q6 = float((w_word >> 24u) & 0x0Fu);
    q7 = float((w_word >> 28u) & 0x0Fu);
}

inline void load_sub8_f32(
    device const ScaledAlignedQ8Block* row_w,
    uint blk_idx,
    uint sub_lane,
    thread float& q0, thread float& q1, thread float& q2, thread float& q3,
    thread float& q4, thread float& q5, thread float& q6, thread float& q7
) {
    float4 q_lo, q_hi;
    load_sub8_vec4(row_w, blk_idx, sub_lane, q_lo, q_hi);
    q0 = q_lo.x; q1 = q_lo.y; q2 = q_lo.z; q3 = q_lo.w;
    q4 = q_hi.x; q5 = q_hi.y; q6 = q_hi.z; q7 = q_hi.w;
}

inline void qkv_store_row(
    device ushort*          q_out,
    device ushort*          k_out,
    device ushort*          v_out,
    constant QkvGemmParams& params,
    uint                    row,
    uint                    m,
    float                   val
) {
    if (row < params.q_dim) {
        q_out[m * params.q_dim + row] = f32_to_bf16(val);
    } else if (row < params.q_dim + params.k_dim) {
        k_out[m * params.k_dim + (row - params.q_dim)] = f32_to_bf16(val);
    } else {
        v_out[m * params.v_dim + (row - (params.q_dim + params.k_dim))] = f32_to_bf16(val);
    }
}

inline void dequant_blk_w_tile_n32(
    device const ScaledAlignedQ4Block* weights,
    device const ushort2*              scales_and_biases,
    uint                               idx,
    uint                               q_k,
    uint                               col_n,
    threadgroup half                   w_tile[64][36]
) {
    uint2 q2 = reinterpret_cast<device const uint2*>(weights + idx)[q_k];
    ushort2 sb = scales_and_biases[idx];
    float s = bf16_to_f32(sb.x), b = bf16_to_f32(sb.y);
    uint k0 = q_k * 16u;
    #pragma unroll
    for (uint nib = 0u; nib < 8u; ++nib) {
        w_tile[k0 + nib][col_n]      = half(fma(float((q2.x >> (nib * 4u)) & 0x0Fu), s, b));
        w_tile[k0 + 8u + nib][col_n] = half(fma(float((q2.y >> (nib * 4u)) & 0x0Fu), s, b));
    }
}

inline void dequant_blk_w_tile_n32(
    device const ScaledAlignedQ8Block* weights,
    device const ushort2*              scales_and_biases,
    uint                               idx,
    uint                               q_k,
    uint                               col_n,
    threadgroup half                   w_tile[64][36]
) {
    uint4 q4 = reinterpret_cast<device const uint4*>(weights + idx)[q_k];
    ushort2 sb = scales_and_biases[idx];
    float s = bf16_to_f32(sb.x), b = bf16_to_f32(sb.y);
    uint k0 = q_k * 16u;
    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        uint qw = q4[u];
        #pragma unroll
        for (uint byte_i = 0u; byte_i < 4u; ++byte_i) {
            w_tile[k0 + u * 4u + byte_i][col_n] =
                half(fma(float((qw >> (byte_i * 8u)) & 0xFFu), s, b));
        }
    }
}

inline void dequant_blk_w_tile_n64(
    device const ScaledAlignedQ4Block* weights,
    device const ushort2*              scales_and_biases,
    uint                               idx,
    uint                               half_k,
    uint                               col_n,
    threadgroup half                   w_tile[64][68]
) {
    uint4 q4 = reinterpret_cast<device const uint4*>(weights + idx)[half_k];
    ushort2 sb = scales_and_biases[idx];
    float s = bf16_to_f32(sb.x), b = bf16_to_f32(sb.y);
    uint k0 = half_k * 32u;
    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        uint qw = q4[u];
        #pragma unroll
        for (uint nib = 0u; nib < 8u; ++nib) {
            w_tile[k0 + u * 8u + nib][col_n] =
                half(fma(float((qw >> (nib * 4u)) & 0x0Fu), s, b));
        }
    }
}

inline void dequant_blk_w_tile_n64(
    device const ScaledAlignedQ8Block* weights,
    device const ushort2*              scales_and_biases,
    uint                               idx,
    uint                               half_k,
    uint                               col_n,
    threadgroup half                   w_tile[64][68]
) {
    uint4 q4_lo = reinterpret_cast<device const uint4*>(weights + idx)[half_k * 2u];
    uint4 q4_hi = reinterpret_cast<device const uint4*>(weights + idx)[half_k * 2u + 1u];
    ushort2 sb = scales_and_biases[idx];
    float s = bf16_to_f32(sb.x), b = bf16_to_f32(sb.y);
    uint k0 = half_k * 32u;
    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        uint qw0 = q4_lo[u];
        uint qw1 = q4_hi[u];
        #pragma unroll
        for (uint byte_i = 0u; byte_i < 4u; ++byte_i) {
            w_tile[k0 + u * 4u + byte_i][col_n] =
                half(fma(float((qw0 >> (byte_i * 8u)) & 0xFFu), s, b));
            w_tile[k0 + 16u + u * 4u + byte_i][col_n] =
                half(fma(float((qw1 >> (byte_i * 8u)) & 0xFFu), s, b));
        }
    }
}

inline void load_x_tile_8x64(
    device const ushort* input_x,
    uint                 active_m,
    uint                 k_dim,
    uint                 blk_idx,
    uint                 tm,
    uint                 tk,
    threadgroup half     x_tile[8][68]
) {
    if (tm < active_m && blk_idx * 64u + tk + 3u < k_dim) {
        uint2 xr = *reinterpret_cast<device const uint2*>(input_x + tm * k_dim + blk_idx * 64u + tk);
        x_tile[tm][tk]      = half(as_type<float>((xr.x & 0xFFFFu) << 16u));
        x_tile[tm][tk + 1u] = half(as_type<float>(xr.x & 0xFFFF0000u));
        x_tile[tm][tk + 2u] = half(as_type<float>((xr.y & 0xFFFFu) << 16u));
        x_tile[tm][tk + 3u] = half(as_type<float>(xr.y & 0xFFFF0000u));
    } else {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint gk = blk_idx * 64u + tk + i;
            x_tile[tm][tk + i] = (tm < active_m && gk < k_dim)
                ? half(bf16_to_f32(input_x[tm * k_dim + gk]))
                : 0.0h;
        }
    }
}

template <typename BlockT, typename Vec4T>
inline void small_m_lin_4row_nosram_m2_impl(
    device const BlockT*   weights,
    device const ushort2*  scales_and_biases,
    device const ushort*   input_x,
    device ushort*         output_y,
    constant GemmParams&   params,
    uint3                  tgp_pos,
    uint                   simd_id,
    uint                   simd_lane
) {
    const uint active_m = min(params.M, 2u);
    if (active_m == 0u) return;

    const uint num_blocks  = params.num_k_blocks;
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;
    const uint row0        = tgp_pos.x * 16u + simd_id * 4u;
    if (row0 >= params.N) return;

    const bool has_r1 = (row0 + 1u < params.N);
    const bool has_r2 = (row0 + 2u < params.N);
    const bool has_r3 = (row0 + 3u < params.N);
    device const BlockT*  rw0 = weights + row0 * num_blocks;
    device const ushort2* sb0 = scales_and_biases + row0 * num_blocks;
    device const BlockT*  rw1 = has_r1 ? (weights + (row0 + 1u) * num_blocks) : rw0;
    device const ushort2* sb1 = has_r1 ? (scales_and_biases + (row0 + 1u) * num_blocks) : sb0;
    device const BlockT*  rw2 = has_r2 ? (weights + (row0 + 2u) * num_blocks) : rw0;
    device const ushort2* sb2 = has_r2 ? (scales_and_biases + (row0 + 2u) * num_blocks) : sb0;
    device const BlockT*  rw3 = has_r3 ? (weights + (row0 + 3u) * num_blocks) : rw0;
    device const ushort2* sb3 = has_r3 ? (scales_and_biases + (row0 + 3u) * num_blocks) : sb0;

    float2 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint off1 = (1u < active_m) ? params.K : 0u;

    for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
        const uint k_off = blk_idx * 64u + sub_lane * 8u;
        Vec4T xl0, xh0, xl1, xh1;
        float sx0, sx1;
        unpack_bf16_vec4(*reinterpret_cast<device const uint4*>(input_x + k_off), xl0, xh0, sx0);
        unpack_bf16_vec4(*reinterpret_cast<device const uint4*>(input_x + off1 + k_off), xl1, xh1, sx1);

        Vec4T q_lo, q_hi;
        #define ACCUM_M2_ROW(rw_ptr, sb_ptr, acc_v)                                 \
            load_sub8_vec4(rw_ptr, blk_idx, sub_lane, q_lo, q_hi);                  \
            {                                                                       \
                ushort2 s = sb_ptr[blk_idx];                                        \
                float sc = bf16_to_f32(s.x), bi = bf16_to_f32(s.y);                 \
                acc_v.x += fma(float(dot(q_lo, xl0) + dot(q_hi, xh0)), sc, sx0 * bi); \
                acc_v.y += fma(float(dot(q_lo, xl1) + dot(q_hi, xh1)), sc, sx1 * bi); \
            }
        ACCUM_M2_ROW(rw0, sb0, acc0)
        ACCUM_M2_ROW(rw1, sb1, acc1)
        ACCUM_M2_ROW(rw2, sb2, acc2)
        ACCUM_M2_ROW(rw3, sb3, acc3)
        #undef ACCUM_M2_ROW
    }

    float2 r0 = float2(simd_sum(acc0.x), (1u < active_m) ? simd_sum(acc0.y) : 0.0f);
    float2 r1 = has_r1 ? float2(simd_sum(acc1.x), (1u < active_m) ? simd_sum(acc1.y) : 0.0f) : 0.0f;
    float2 r2 = has_r2 ? float2(simd_sum(acc2.x), (1u < active_m) ? simd_sum(acc2.y) : 0.0f) : 0.0f;
    float2 r3 = has_r3 ? float2(simd_sum(acc3.x), (1u < active_m) ? simd_sum(acc3.y) : 0.0f) : 0.0f;
    if (simd_lane == 0u) {
        output_y[row0] = f32_to_bf16(r0.x);
        if (has_r1) output_y[row0 + 1u] = f32_to_bf16(r1.x);
        if (has_r2) output_y[row0 + 2u] = f32_to_bf16(r2.x);
        if (has_r3) output_y[row0 + 3u] = f32_to_bf16(r3.x);
        if (1u < active_m) {
            output_y[params.N + row0] = f32_to_bf16(r0.y);
            if (has_r1) output_y[params.N + row0 + 1u] = f32_to_bf16(r1.y);
            if (has_r2) output_y[params.N + row0 + 2u] = f32_to_bf16(r2.y);
            if (has_r3) output_y[params.N + row0 + 3u] = f32_to_bf16(r3.y);
        }
    }
}

template <typename BlockT, typename Vec4T>
inline void small_m_lin_4row_nosram_m4_impl(
    device const BlockT*   weights,
    device const ushort2*  scales_and_biases,
    device const ushort*   input_x,
    device ushort*         output_y,
    constant GemmParams&   params,
    uint3                  tgp_pos,
    uint                   simd_id,
    uint                   simd_lane
) {
    const uint active_m = min(params.M, 4u);
    if (active_m == 0u) return;

    const uint num_blocks  = params.num_k_blocks;
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;
    const uint row0        = tgp_pos.x * 16u + simd_id * 4u;
    if (row0 >= params.N) return;

    const bool has_r1 = (row0 + 1u < params.N);
    const bool has_r2 = (row0 + 2u < params.N);
    const bool has_r3 = (row0 + 3u < params.N);
    device const BlockT*  rw0 = weights + row0 * num_blocks;
    device const ushort2* sb0 = scales_and_biases + row0 * num_blocks;
    device const BlockT*  rw1 = has_r1 ? (weights + (row0 + 1u) * num_blocks) : rw0;
    device const ushort2* sb1 = has_r1 ? (scales_and_biases + (row0 + 1u) * num_blocks) : sb0;
    device const BlockT*  rw2 = has_r2 ? (weights + (row0 + 2u) * num_blocks) : rw0;
    device const ushort2* sb2 = has_r2 ? (scales_and_biases + (row0 + 2u) * num_blocks) : sb0;
    device const BlockT*  rw3 = has_r3 ? (weights + (row0 + 3u) * num_blocks) : rw0;
    device const ushort2* sb3 = has_r3 ? (scales_and_biases + (row0 + 3u) * num_blocks) : sb0;

    float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint off1 = (1u < active_m) ? params.K : 0u;
    const uint off2 = (2u < active_m) ? 2u * params.K : 0u;
    const uint off3 = (3u < active_m) ? 3u * params.K : 0u;

    for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
        const uint k_off = blk_idx * 64u + sub_lane * 8u;
        Vec4T xl0, xh0, xl1, xh1, xl2, xh2, xl3, xh3;
        float sx0, sx1, sx2, sx3;
        unpack_bf16_vec4(*reinterpret_cast<device const uint4*>(input_x + k_off), xl0, xh0, sx0);
        unpack_bf16_vec4(*reinterpret_cast<device const uint4*>(input_x + off1 + k_off), xl1, xh1, sx1);
        unpack_bf16_vec4(*reinterpret_cast<device const uint4*>(input_x + off2 + k_off), xl2, xh2, sx2);
        unpack_bf16_vec4(*reinterpret_cast<device const uint4*>(input_x + off3 + k_off), xl3, xh3, sx3);

        Vec4T q_lo, q_hi;
        #define ACCUM_M4_ROW(rw_ptr, sb_ptr, acc_v)                                 \
            load_sub8_vec4(rw_ptr, blk_idx, sub_lane, q_lo, q_hi);                  \
            {                                                                       \
                ushort2 s = sb_ptr[blk_idx];                                        \
                float sc = bf16_to_f32(s.x), bi = bf16_to_f32(s.y);                 \
                acc_v.x += fma(float(dot(q_lo, xl0) + dot(q_hi, xh0)), sc, sx0 * bi); \
                acc_v.y += fma(float(dot(q_lo, xl1) + dot(q_hi, xh1)), sc, sx1 * bi); \
                acc_v.z += fma(float(dot(q_lo, xl2) + dot(q_hi, xh2)), sc, sx2 * bi); \
                acc_v.w += fma(float(dot(q_lo, xl3) + dot(q_hi, xh3)), sc, sx3 * bi); \
            }
        ACCUM_M4_ROW(rw0, sb0, acc0)
        ACCUM_M4_ROW(rw1, sb1, acc1)
        ACCUM_M4_ROW(rw2, sb2, acc2)
        ACCUM_M4_ROW(rw3, sb3, acc3)
        #undef ACCUM_M4_ROW
    }

    float4 r0 = float4(simd_sum(acc0.x), simd_sum(acc0.y), simd_sum(acc0.z), simd_sum(acc0.w));
    float4 r1 = float4(simd_sum(acc1.x), simd_sum(acc1.y), simd_sum(acc1.z), simd_sum(acc1.w));
    float4 r2 = float4(simd_sum(acc2.x), simd_sum(acc2.y), simd_sum(acc2.z), simd_sum(acc2.w));
    float4 r3 = float4(simd_sum(acc3.x), simd_sum(acc3.y), simd_sum(acc3.z), simd_sum(acc3.w));
    if (simd_lane == 0u) {
        for (uint m = 0u; m < active_m; ++m) {
            output_y[m * params.N + row0] = f32_to_bf16(r0[m]);
            if (has_r1) output_y[m * params.N + row0 + 1u] = f32_to_bf16(r1[m]);
            if (has_r2) output_y[m * params.N + row0 + 2u] = f32_to_bf16(r2[m]);
            if (has_r3) output_y[m * params.N + row0 + 3u] = f32_to_bf16(r3[m]);
        }
    }
}

template <typename BlockT, typename Vec4T>
inline void small_m_lin_4row_sram_m4_impl(
    device const BlockT*   weights,
    device const ushort2*  scales_and_biases,
    device const ushort*   input_x,
    device ushort*         output_y,
    constant GemmParams&   params,
    uint3                  tgp_pos,
    uint3                  grid_dim,
    uint                   simd_id,
    uint                   simd_lane,
    threadgroup Vec4T      x_lo_sram[4][32],
    threadgroup Vec4T      x_hi_sram[4][32],
    threadgroup float      sx_sram[4][32]
) {
    const uint active_m = min(params.M, 4u);
    if (active_m == 0u) return;

    const uint total_tiles = (params.N + 15u) / 16u;
    const uint num_blocks  = params.num_k_blocks;
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;
    const uint m_load      = (simd_id < active_m) ? simd_id : 0u;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row0 = tile_x * 16u + simd_id * 4u;
        const bool valid0 = (row0 < params.N);
        const bool has_r1 = (row0 + 1u < params.N);
        const bool has_r2 = (row0 + 2u < params.N);
        const bool has_r3 = (row0 + 3u < params.N);

        device const BlockT*  rw0 = valid0 ? (weights + row0 * num_blocks) : weights;
        device const ushort2* sb0 = valid0 ? (scales_and_biases + row0 * num_blocks) : scales_and_biases;
        device const BlockT*  rw1 = has_r1 ? (weights + (row0 + 1u) * num_blocks) : rw0;
        device const ushort2* sb1 = has_r1 ? (scales_and_biases + (row0 + 1u) * num_blocks) : sb0;
        device const BlockT*  rw2 = has_r2 ? (weights + (row0 + 2u) * num_blocks) : rw0;
        device const ushort2* sb2 = has_r2 ? (scales_and_biases + (row0 + 2u) * num_blocks) : sb0;
        device const BlockT*  rw3 = has_r3 ? (weights + (row0 + 3u) * num_blocks) : rw0;
        device const ushort2* sb3 = has_r3 ? (scales_and_biases + (row0 + 3u) * num_blocks) : sb0;

        float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (uint blk_base = 0u; blk_base < num_blocks; blk_base += 4u) {
            uint load_blk = blk_base + blk_in_step;
            if (load_blk < num_blocks) {
                uint4 x_vec = *reinterpret_cast<device const uint4*>(
                    input_x + m_load * params.K + load_blk * 64u + sub_lane * 8u
                );
                Vec4T xl, xh;
                float sx;
                unpack_bf16_vec4(x_vec, xl, xh, sx);
                x_lo_sram[simd_id][simd_lane] = xl;
                x_hi_sram[simd_id][simd_lane] = xh;
                sx_sram[simd_id][simd_lane]   = sx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (load_blk < num_blocks && valid0) {
                Vec4T q_lo, q_hi;
                ushort2 s0 = sb0[load_blk], s1 = sb1[load_blk], s2 = sb2[load_blk], s3 = sb3[load_blk];
                float sc0 = bf16_to_f32(s0.x), bi0 = bf16_to_f32(s0.y);
                float sc1 = bf16_to_f32(s1.x), bi1 = bf16_to_f32(s1.y);
                float sc2 = bf16_to_f32(s2.x), bi2 = bf16_to_f32(s2.y);
                float sc3 = bf16_to_f32(s3.x), bi3 = bf16_to_f32(s3.y);

                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < active_m) {
                        Vec4T xl = x_lo_sram[m][simd_lane], xh = x_hi_sram[m][simd_lane];
                        float sx = sx_sram[m][simd_lane];
                        load_sub8_vec4(rw0, load_blk, sub_lane, q_lo, q_hi);
                        acc0[m] += fma(float(dot(q_lo, xl) + dot(q_hi, xh)), sc0, sx * bi0);
                        if (has_r1) {
                            load_sub8_vec4(rw1, load_blk, sub_lane, q_lo, q_hi);
                            acc1[m] += fma(float(dot(q_lo, xl) + dot(q_hi, xh)), sc1, sx * bi1);
                        }
                        if (has_r2) {
                            load_sub8_vec4(rw2, load_blk, sub_lane, q_lo, q_hi);
                            acc2[m] += fma(float(dot(q_lo, xl) + dot(q_hi, xh)), sc2, sx * bi2);
                        }
                        if (has_r3) {
                            load_sub8_vec4(rw3, load_blk, sub_lane, q_lo, q_hi);
                            acc3[m] += fma(float(dot(q_lo, xl) + dot(q_hi, xh)), sc3, sx * bi3);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid0) {
            float4 r0 = float4(
                simd_sum(acc0.x),
                (1u < active_m) ? simd_sum(acc0.y) : 0.0f,
                (2u < active_m) ? simd_sum(acc0.z) : 0.0f,
                (3u < active_m) ? simd_sum(acc0.w) : 0.0f
            );
            float4 r1 = has_r1 ? float4(
                simd_sum(acc1.x),
                (1u < active_m) ? simd_sum(acc1.y) : 0.0f,
                (2u < active_m) ? simd_sum(acc1.z) : 0.0f,
                (3u < active_m) ? simd_sum(acc1.w) : 0.0f
            ) : 0.0f;
            float4 r2 = has_r2 ? float4(
                simd_sum(acc2.x),
                (1u < active_m) ? simd_sum(acc2.y) : 0.0f,
                (2u < active_m) ? simd_sum(acc2.z) : 0.0f,
                (3u < active_m) ? simd_sum(acc2.w) : 0.0f
            ) : 0.0f;
            float4 r3 = has_r3 ? float4(
                simd_sum(acc3.x),
                (1u < active_m) ? simd_sum(acc3.y) : 0.0f,
                (2u < active_m) ? simd_sum(acc3.z) : 0.0f,
                (3u < active_m) ? simd_sum(acc3.w) : 0.0f
            ) : 0.0f;
            if (simd_lane == 0u) {
                for (uint m = 0u; m < active_m; ++m) {
                    output_y[m * params.N + row0] = f32_to_bf16(r0[m]);
                    if (has_r1) output_y[m * params.N + row0 + 1u] = f32_to_bf16(r1[m]);
                    if (has_r2) output_y[m * params.N + row0 + 2u] = f32_to_bf16(r2[m]);
                    if (has_r3) output_y[m * params.N + row0 + 3u] = f32_to_bf16(r3[m]);
                }
            }
        }
    }
}

template <uint M_CAP, typename BlockT>
inline void small_m_qkv_2row_impl(
    device const BlockT*    weights,
    device const ushort2*   scales_and_biases,
    device const ushort*    input_x,
    device ushort*          q_out,
    device ushort*          k_out,
    device ushort*          v_out,
    device const ushort*    qkv_bias,
    constant QkvGemmParams& params,
    uint3                   tgp_pos,
    uint3                   grid_dim,
    uint                    simd_id,
    uint                    simd_lane
) {
    const uint active_m = min(params.M, M_CAP);
    if (active_m == 0u) return;

    const uint total_rows  = params.q_dim + params.k_dim + params.v_dim;
    const uint total_tiles = (total_rows + 7u) / 8u;
    const uint num_blocks  = params.num_k_blocks;
    const bool has_bias    = get_fc_has_qkv_bias() || (params.has_bias != 0u);
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint row0 = tile_x * 8u + simd_id * 2u;
        const uint row1 = row0 + 1u;
        if (row0 >= total_rows) continue;
        const bool has_row1 = (row1 < total_rows);

        device const BlockT*  r0_w  = weights + (row0 * num_blocks);
        device const ushort2* r0_sb = scales_and_biases + (row0 * num_blocks);
        device const BlockT*  r1_w  = has_row1 ? (weights + (row1 * num_blocks)) : r0_w;
        device const ushort2* r1_sb = has_row1 ? (scales_and_biases + (row1 * num_blocks)) : r0_sb;

        float acc0[M_CAP];
        float acc1[M_CAP];
        #pragma unroll
        for (uint m = 0u; m < M_CAP; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
            float q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7;
            float q1_0 = 0.0f, q1_1 = 0.0f, q1_2 = 0.0f, q1_3 = 0.0f, q1_4 = 0.0f, q1_5 = 0.0f, q1_6 = 0.0f, q1_7 = 0.0f;
            load_sub8_f32(r0_w, blk_idx, sub_lane, q0_0, q0_1, q0_2, q0_3, q0_4, q0_5, q0_6, q0_7);
            if (has_row1) {
                load_sub8_f32(r1_w, blk_idx, sub_lane, q1_0, q1_1, q1_2, q1_3, q1_4, q1_5, q1_6, q1_7);
            }
            ushort2 sb0 = r0_sb[blk_idx];
            ushort2 sb1 = r1_sb[blk_idx];
            float scale0 = bf16_to_f32(sb0.x), bias0 = bf16_to_f32(sb0.y);
            float scale1 = bf16_to_f32(sb1.x), bias1 = bf16_to_f32(sb1.y);

            const uint k_off = blk_idx * 64u + sub_lane * 8u;
            #pragma unroll
            for (uint m = 0u; m < M_CAP; ++m) {
                if (m < active_m) {
                    uint4 x_vec = *reinterpret_cast<device const uint4*>(input_x + m * params.K + k_off);
                    float x0, x1, x2, x3, x4, x5, x6, x7, sum_x;
                    unpack_bf16_x8_f32(x_vec, x0, x1, x2, x3, x4, x5, x6, x7, sum_x);
                    float qx0 = fma(q0_0, x0, fma(q0_1, x1, fma(q0_2, x2, fma(q0_3, x3,
                                fma(q0_4, x4, fma(q0_5, x5, fma(q0_6, x6, q0_7 * x7)))))));
                    acc0[m] += fma(qx0, scale0, sum_x * bias0);
                    if (has_row1) {
                        float qx1 = fma(q1_0, x0, fma(q1_1, x1, fma(q1_2, x2, fma(q1_3, x3,
                                    fma(q1_4, x4, fma(q1_5, x5, fma(q1_6, x6, q1_7 * x7)))))));
                        acc1[m] += fma(qx1, scale1, sum_x * bias1);
                    }
                }
            }
        }

        const float b0 = (has_bias && qkv_bias != nullptr) ? bf16_to_f32(qkv_bias[row0]) : 0.0f;
        const float b1 = (has_row1 && has_bias && qkv_bias != nullptr) ? bf16_to_f32(qkv_bias[row1]) : 0.0f;

        #pragma unroll
        for (uint m = 0u; m < M_CAP; ++m) {
            if (m < active_m) {
                float res0 = simd_sum(acc0[m]);
                float res1 = has_row1 ? simd_sum(acc1[m]) : 0.0f;
                if (simd_lane == 0u) {
                    qkv_store_row(q_out, k_out, v_out, params, row0, m, res0 + b0);
                    if (has_row1) {
                        qkv_store_row(q_out, k_out, v_out, params, row1, m, res1 + b1);
                    }
                }
            }
        }
    }
}

template <typename BlockT, typename Vec4T>
inline void small_m_gu_2chan_nosram_m2_impl(
    device const BlockT*             gate_weights,
    device const ushort2*            gate_scales_bias,
    device const BlockT*             up_weights,
    device const ushort2*            up_scales_bias,
    device const ushort*             input_x,
    device ushort*                   mlp_out,
    constant GateUpSwigluGemmParams& params,
    uint3                            tgp_pos,
    uint                             simd_id,
    uint                             simd_lane
) {
    const uint active_m = min(params.M, 2u);
    if (active_m == 0u) return;

    const uint num_blocks  = params.num_k_blocks;
    const uint act_var     = (get_fc_activation_variant() != 0u) ? get_fc_activation_variant() : params.activation_variant;
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;
    const uint off1        = (1u < active_m) ? params.K : 0u;
    const uint chan0       = tgp_pos.x * 8u + simd_id * 2u;
    const uint chan1       = chan0 + 1u;
    if (chan0 >= params.intermediate_size) return;
    const bool valid1      = (chan1 < params.intermediate_size);

    device const BlockT*  g_w0  = gate_weights + chan0 * num_blocks;
    device const ushort2* g_sb0 = gate_scales_bias + chan0 * num_blocks;
    device const BlockT*  u_w0  = up_weights + chan0 * num_blocks;
    device const ushort2* u_sb0 = up_scales_bias + chan0 * num_blocks;
    device const BlockT*  g_w1  = valid1 ? (gate_weights + chan1 * num_blocks) : g_w0;
    device const ushort2* g_sb1 = valid1 ? (gate_scales_bias + chan1 * num_blocks) : g_sb0;
    device const BlockT*  u_w1  = valid1 ? (up_weights + chan1 * num_blocks) : u_w0;
    device const ushort2* u_sb1 = valid1 ? (up_scales_bias + chan1 * num_blocks) : u_sb0;

    float2 acc_g0 = 0.0f, acc_u0 = 0.0f, acc_g1 = 0.0f, acc_u1 = 0.0f;

    for (uint blk_idx = blk_in_step; blk_idx < num_blocks; blk_idx += 4u) {
        const uint k_off = blk_idx * 64u + sub_lane * 8u;
        Vec4T xl0, xh0, xl1, xh1;
        float sx0, sx1;
        unpack_bf16_vec4(*reinterpret_cast<device const uint4*>(input_x + k_off), xl0, xh0, sx0);
        unpack_bf16_vec4(*reinterpret_cast<device const uint4*>(input_x + off1 + k_off), xl1, xh1, sx1);

        Vec4T q_lo, q_hi;
        {
            load_sub8_vec4(g_w0, blk_idx, sub_lane, q_lo, q_hi);
            ushort2 sb = g_sb0[blk_idx]; float s = bf16_to_f32(sb.x), b = bf16_to_f32(sb.y);
            acc_g0.x += fma(float(dot(q_lo, xl0) + dot(q_hi, xh0)), s, sx0 * b);
            acc_g0.y += fma(float(dot(q_lo, xl1) + dot(q_hi, xh1)), s, sx1 * b);
        }
        {
            load_sub8_vec4(u_w0, blk_idx, sub_lane, q_lo, q_hi);
            ushort2 sb = u_sb0[blk_idx]; float s = bf16_to_f32(sb.x), b = bf16_to_f32(sb.y);
            acc_u0.x += fma(float(dot(q_lo, xl0) + dot(q_hi, xh0)), s, sx0 * b);
            acc_u0.y += fma(float(dot(q_lo, xl1) + dot(q_hi, xh1)), s, sx1 * b);
        }
        {
            load_sub8_vec4(g_w1, blk_idx, sub_lane, q_lo, q_hi);
            ushort2 sb = g_sb1[blk_idx]; float s = bf16_to_f32(sb.x), b = bf16_to_f32(sb.y);
            acc_g1.x += fma(float(dot(q_lo, xl0) + dot(q_hi, xh0)), s, sx0 * b);
            acc_g1.y += fma(float(dot(q_lo, xl1) + dot(q_hi, xh1)), s, sx1 * b);
        }
        {
            load_sub8_vec4(u_w1, blk_idx, sub_lane, q_lo, q_hi);
            ushort2 sb = u_sb1[blk_idx]; float s = bf16_to_f32(sb.x), b = bf16_to_f32(sb.y);
            acc_u1.x += fma(float(dot(q_lo, xl0) + dot(q_hi, xh0)), s, sx0 * b);
            acc_u1.y += fma(float(dot(q_lo, xl1) + dot(q_hi, xh1)), s, sx1 * b);
        }
    }

    float2 g0v = float2(simd_sum(acc_g0.x), (1u < active_m) ? simd_sum(acc_g0.y) : 0.0f);
    float2 u0v = float2(simd_sum(acc_u0.x), (1u < active_m) ? simd_sum(acc_u0.y) : 0.0f);
    float2 g1v = valid1 ? float2(simd_sum(acc_g1.x), (1u < active_m) ? simd_sum(acc_g1.y) : 0.0f) : 0.0f;
    float2 u1v = valid1 ? float2(simd_sum(acc_u1.x), (1u < active_m) ? simd_sum(acc_u1.y) : 0.0f) : 0.0f;
    if (simd_lane == 0u) {
        mlp_out[chan0] = f32_to_bf16(eval_gated_activation(g0v.x, act_var) * u0v.x);
        if (valid1) mlp_out[chan1] = f32_to_bf16(eval_gated_activation(g1v.x, act_var) * u1v.x);
        if (1u < active_m) {
            mlp_out[params.intermediate_size + chan0] =
                f32_to_bf16(eval_gated_activation(g0v.y, act_var) * u0v.y);
            if (valid1) {
                mlp_out[params.intermediate_size + chan1] =
                    f32_to_bf16(eval_gated_activation(g1v.y, act_var) * u1v.y);
            }
        }
    }
}

template <typename BlockT, typename Vec4T>
inline void small_m_gu_2chan_sram_m4_impl(
    device const BlockT*             gate_weights,
    device const ushort2*            gate_scales_bias,
    device const BlockT*             up_weights,
    device const ushort2*            up_scales_bias,
    device const ushort*             input_x,
    device ushort*                   mlp_out,
    constant GateUpSwigluGemmParams& params,
    uint3                            tgp_pos,
    uint                             simd_id,
    uint                             simd_lane,
    threadgroup Vec4T                x_lo_sram[4][32],
    threadgroup Vec4T                x_hi_sram[4][32],
    threadgroup float                sx_sram[4][32]
) {
    const uint active_m = min(params.M, 4u);
    if (active_m == 0u) return;

    const uint num_blocks  = params.num_k_blocks;
    const uint act_var     = (get_fc_activation_variant() != 0u) ? get_fc_activation_variant() : params.activation_variant;
    const uint blk_in_step = simd_lane >> 3u;
    const uint sub_lane    = simd_lane & 7u;
    const uint m_load      = (simd_id < active_m) ? simd_id : 0u;
    const uint chan0       = tgp_pos.x * 8u + simd_id * 2u;
    const uint chan1       = chan0 + 1u;
    const bool valid0      = (chan0 < params.intermediate_size);
    const bool valid1      = (chan1 < params.intermediate_size);

    device const BlockT*  g_w0  = valid0 ? (gate_weights + chan0 * num_blocks) : gate_weights;
    device const ushort2* g_sb0 = valid0 ? (gate_scales_bias + chan0 * num_blocks) : gate_scales_bias;
    device const BlockT*  u_w0  = valid0 ? (up_weights + chan0 * num_blocks) : up_weights;
    device const ushort2* u_sb0 = valid0 ? (up_scales_bias + chan0 * num_blocks) : up_scales_bias;
    device const BlockT*  g_w1  = valid1 ? (gate_weights + chan1 * num_blocks) : g_w0;
    device const ushort2* g_sb1 = valid1 ? (gate_scales_bias + chan1 * num_blocks) : g_sb0;
    device const BlockT*  u_w1  = valid1 ? (up_weights + chan1 * num_blocks) : u_w0;
    device const ushort2* u_sb1 = valid1 ? (up_scales_bias + chan1 * num_blocks) : u_sb0;

    float4 acc_g0 = 0.0f, acc_u0 = 0.0f, acc_g1 = 0.0f, acc_u1 = 0.0f;

    for (uint blk_base = 0u; blk_base < num_blocks; blk_base += 4u) {
        uint load_blk = blk_base + blk_in_step;
        if (load_blk < num_blocks) {
            uint4 x_vec = *reinterpret_cast<device const uint4*>(
                input_x + m_load * params.K + load_blk * 64u + sub_lane * 8u
            );
            Vec4T xl, xh;
            float sx;
            unpack_bf16_vec4(x_vec, xl, xh, sx);
            x_lo_sram[simd_id][simd_lane] = xl;
            x_hi_sram[simd_id][simd_lane] = xh;
            sx_sram[simd_id][simd_lane]   = sx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (load_blk < num_blocks && valid0) {
            Vec4T qg0_lo, qg0_hi, qu0_lo, qu0_hi, qg1_lo, qg1_hi, qu1_lo, qu1_hi;
            load_sub8_vec4(g_w0, load_blk, sub_lane, qg0_lo, qg0_hi);
            load_sub8_vec4(u_w0, load_blk, sub_lane, qu0_lo, qu0_hi);
            load_sub8_vec4(g_w1, load_blk, sub_lane, qg1_lo, qg1_hi);
            load_sub8_vec4(u_w1, load_blk, sub_lane, qu1_lo, qu1_hi);

            ushort2 sbg0 = g_sb0[load_blk], sbu0 = u_sb0[load_blk];
            ushort2 sbg1 = g_sb1[load_blk], sbu1 = u_sb1[load_blk];
            float sg0 = bf16_to_f32(sbg0.x), bg0 = bf16_to_f32(sbg0.y);
            float su0 = bf16_to_f32(sbu0.x), bu0 = bf16_to_f32(sbu0.y);
            float sg1 = bf16_to_f32(sbg1.x), bg1 = bf16_to_f32(sbg1.y);
            float su1 = bf16_to_f32(sbu1.x), bu1 = bf16_to_f32(sbu1.y);

            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                Vec4T xl = x_lo_sram[m][simd_lane], xh = x_hi_sram[m][simd_lane];
                float sx = sx_sram[m][simd_lane];
                acc_g0[m] += fma(float(dot(qg0_lo, xl) + dot(qg0_hi, xh)), sg0, sx * bg0);
                acc_u0[m] += fma(float(dot(qu0_lo, xl) + dot(qu0_hi, xh)), su0, sx * bu0);
                acc_g1[m] += fma(float(dot(qg1_lo, xl) + dot(qg1_hi, xh)), sg1, sx * bg1);
                acc_u1[m] += fma(float(dot(qu1_lo, xl) + dot(qu1_hi, xh)), su1, sx * bu1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid0) return;
    float4 g0v = float4(simd_sum(acc_g0.x), simd_sum(acc_g0.y), simd_sum(acc_g0.z), simd_sum(acc_g0.w));
    float4 u0v = float4(simd_sum(acc_u0.x), simd_sum(acc_u0.y), simd_sum(acc_u0.z), simd_sum(acc_u0.w));
    float4 g1v = valid1 ? float4(simd_sum(acc_g1.x), simd_sum(acc_g1.y), simd_sum(acc_g1.z), simd_sum(acc_g1.w)) : 0.0f;
    float4 u1v = valid1 ? float4(simd_sum(acc_u1.x), simd_sum(acc_u1.y), simd_sum(acc_u1.z), simd_sum(acc_u1.w)) : 0.0f;
    if (simd_lane == 0u) {
        for (uint m = 0u; m < active_m; ++m) {
            mlp_out[m * params.intermediate_size + chan0] =
                f32_to_bf16(eval_gated_activation(g0v[m], act_var) * u0v[m]);
            if (valid1) {
                mlp_out[m * params.intermediate_size + chan1] =
                    f32_to_bf16(eval_gated_activation(g1v[m], act_var) * u1v[m]);
            }
        }
    }
}

template <typename BlockT>
inline void small_m_amx_linear_m8_impl(
    device const BlockT*   weights,
    device const ushort2*  scales_and_biases,
    device const ushort*   input_x,
    device ushort*         output_y,
    constant GemmParams&   params,
    uint3                  tgp_pos,
    uint3                  grid_dim,
    uint                   simd_id,
    uint                   simd_lane,
    threadgroup half       x_tile[8][68],
    threadgroup half       w_tile[64][68],
    threadgroup float      out_tile[8][64]
) {
    constexpr uint TGP_M = 8u;
    constexpr uint TGP_N = 64u;
    constexpr uint STRIDE_K = 68u;
    constexpr uint STRIDE_N = 68u;

    const uint active_m = min(params.M, TGP_M);
    if (active_m == 0u) return;

    const uint linear_tid  = simd_id * 32u + simd_lane;
    const uint n_sub       = simd_id * 16u;
    const uint total_tiles = (params.N + TGP_N - 1u) / TGP_N;
    const uint tm          = linear_tid >> 4u;
    const uint tk          = (linear_tid & 15u) * 4u;
    const uint col_n       = linear_tid >> 1u;
    const uint half_k      = linear_tid & 1u;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint global_n_base = tile_x * TGP_N;
        const uint gn = global_n_base + col_n;
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
            load_x_tile_8x64(input_x, active_m, params.K, blk_idx, tm, tk, x_tile);
            if (gn < params.N) {
                dequant_blk_w_tile_n64(weights, scales_and_biases, gn * params.num_k_blocks + blk_idx, half_k, col_n, w_tile);
            } else {
                uint k0 = half_k * 32u;
                for (uint i = 0u; i < 32u; ++i) w_tile[k0 + i][col_n] = 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_matrix<half, 8, 8> a, b0, b1;
                simdgroup_load(a,  &x_tile[0][ks * 8u], STRIDE_K);
                simdgroup_load(b0, &w_tile[ks * 8u][n_sub], STRIDE_N);
                simdgroup_load(b1, &w_tile[ks * 8u][n_sub + 8u], STRIDE_N);
                simdgroup_multiply_accumulate(acc0, a, b0, acc0);
                simdgroup_multiply_accumulate(acc1, a, b1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc0, &out_tile[0][n_sub], TGP_N);
        simdgroup_store(acc1, &out_tile[0][n_sub + 8u], TGP_N);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = linear_tid; idx < active_m * TGP_N; idx += 128u) {
            uint lm = idx / TGP_N;
            uint ln = idx % TGP_N;
            uint out_c = global_n_base + ln;
            if (out_c < params.N) {
                output_y[lm * params.N + out_c] = f32_to_bf16(out_tile[lm][ln]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <typename BlockT>
inline void small_m_amx_qkv_m8_impl(
    device const BlockT*    weights,
    device const ushort2*   scales_and_biases,
    device const ushort*    input_x,
    device ushort*          q_out,
    device ushort*          k_out,
    device ushort*          v_out,
    device const ushort*    qkv_bias,
    constant QkvGemmParams& params,
    uint3                   tgp_pos,
    uint3                   grid_dim,
    uint                    simd_id,
    uint                    simd_lane,
    threadgroup half        x_tile[8][68],
    threadgroup half        w_tile[64][36],
    threadgroup float       out_tile[8][32]
) {
    constexpr uint TGP_M = 8u;
    constexpr uint TGP_N = 32u;
    constexpr uint STRIDE_K = 68u;
    constexpr uint STRIDE_N = 36u;

    const uint active_m = min(params.M, TGP_M);
    if (active_m == 0u) return;

    const uint total_rows  = params.q_dim + params.k_dim + params.v_dim;
    const uint total_tiles = (total_rows + TGP_N - 1u) / TGP_N;
    const bool has_bias    = get_fc_has_qkv_bias() || (params.has_bias != 0u);
    const uint linear_tid  = simd_id * 32u + simd_lane;
    const uint n_sub       = simd_id * 8u;
    const uint tm          = linear_tid >> 4u;
    const uint tk          = (linear_tid & 15u) * 4u;
    const uint col_n       = linear_tid >> 2u;
    const uint q_k         = linear_tid & 3u;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint global_n_base = tile_x * TGP_N;
        const uint gn = global_n_base + col_n;
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
            load_x_tile_8x64(input_x, active_m, params.K, blk_idx, tm, tk, x_tile);
            if (gn < total_rows) {
                dequant_blk_w_tile_n32(weights, scales_and_biases, gn * params.num_k_blocks + blk_idx, q_k, col_n, w_tile);
            } else {
                uint k0 = q_k * 16u;
                for (uint i = 0u; i < 16u; ++i) w_tile[k0 + i][col_n] = 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_matrix<half, 8, 8> a, b;
                simdgroup_load(a, &x_tile[0][ks * 8u], STRIDE_K);
                simdgroup_load(b, &w_tile[ks * 8u][n_sub], STRIDE_N);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc, &out_tile[0][n_sub], TGP_N);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = linear_tid; idx < active_m * TGP_N; idx += 128u) {
            uint lm = idx / TGP_N;
            uint ln = idx % TGP_N;
            uint out_c = global_n_base + ln;
            if (out_c < total_rows) {
                float b_val = (has_bias && qkv_bias != nullptr) ? bf16_to_f32(qkv_bias[out_c]) : 0.0f;
                qkv_store_row(q_out, k_out, v_out, params, out_c, lm, out_tile[lm][ln] + b_val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <typename BlockT>
inline void small_m_amx_gate_up_m8_impl(
    device const BlockT*             gate_weights,
    device const ushort2*            gate_scales_bias,
    device const BlockT*             up_weights,
    device const ushort2*            up_scales_bias,
    device const ushort*             input_x,
    device ushort*                   mlp_out,
    constant GateUpSwigluGemmParams& params,
    uint3                            tgp_pos,
    uint3                            grid_dim,
    uint                             simd_id,
    uint                             simd_lane,
    threadgroup half                 x_tile[8][68],
    threadgroup half                 w_tile[64][36],
    threadgroup float                g_out[8][32],
    threadgroup float                u_out[8][32]
) {
    constexpr uint TGP_M = 8u;
    constexpr uint TGP_N = 32u;
    constexpr uint STRIDE_K = 68u;
    constexpr uint STRIDE_N = 36u;

    const uint active_m = min(params.M, TGP_M);
    if (active_m == 0u) return;

    const uint total_tiles = (params.intermediate_size + TGP_N - 1u) / TGP_N;
    const uint act_var     = (get_fc_activation_variant() != 0u) ? get_fc_activation_variant() : params.activation_variant;
    const uint linear_tid  = simd_id * 32u + simd_lane;
    const uint n_sub       = simd_id * 8u;
    const uint tm          = linear_tid >> 4u;
    const uint tk          = (linear_tid & 15u) * 4u;
    const uint col_n       = linear_tid >> 2u;
    const uint q_k         = linear_tid & 3u;

    for (uint tile_x = tgp_pos.x; tile_x < total_tiles; tile_x += grid_dim.x) {
        const uint global_n_base = tile_x * TGP_N;
        const uint gn = global_n_base + col_n;
        simdgroup_matrix<float, 8, 8> acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk_idx = 0u; blk_idx < params.num_k_blocks; ++blk_idx) {
            load_x_tile_8x64(input_x, active_m, params.K, blk_idx, tm, tk, x_tile);
            if (gn < params.intermediate_size) {
                dequant_blk_w_tile_n32(gate_weights, gate_scales_bias, gn * params.num_k_blocks + blk_idx, q_k, col_n, w_tile);
            } else {
                uint k0 = q_k * 16u;
                for (uint i = 0u; i < 16u; ++i) w_tile[k0 + i][col_n] = 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_matrix<half, 8, 8> a, b;
                simdgroup_load(a, &x_tile[0][ks * 8u], STRIDE_K);
                simdgroup_load(b, &w_tile[ks * 8u][n_sub], STRIDE_N);
                simdgroup_multiply_accumulate(acc_g, a, b, acc_g);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (gn < params.intermediate_size) {
                dequant_blk_w_tile_n32(up_weights, up_scales_bias, gn * params.num_k_blocks + blk_idx, q_k, col_n, w_tile);
            } else {
                uint k0 = q_k * 16u;
                for (uint i = 0u; i < 16u; ++i) w_tile[k0 + i][col_n] = 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_matrix<half, 8, 8> a, b;
                simdgroup_load(a, &x_tile[0][ks * 8u], STRIDE_K);
                simdgroup_load(b, &w_tile[ks * 8u][n_sub], STRIDE_N);
                simdgroup_multiply_accumulate(acc_u, a, b, acc_u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc_g, &g_out[0][n_sub], TGP_N);
        simdgroup_store(acc_u, &u_out[0][n_sub], TGP_N);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = linear_tid; idx < active_m * TGP_N; idx += 128u) {
            uint lm = idx / TGP_N;
            uint ln = idx % TGP_N;
            uint out_c = global_n_base + ln;
            if (out_c < params.intermediate_size) {
                mlp_out[lm * params.intermediate_size + out_c] =
                    f32_to_bf16(eval_gated_activation(g_out[lm][ln], act_var) * u_out[lm][ln]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// --- Q4_G64 Small-M Linear Entry Points ---

kernel void q4_aligned_small_m_gemm_m2(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    small_m_lin_4row_nosram_m2_impl<ScaledAlignedQ4Block, half4>(weights, scales_and_biases, input_x, output_y, params, tgp_pos, simd_id, simd_lane);
}

kernel void q4_aligned_small_m_gemm_m4(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    small_m_lin_4row_nosram_m4_impl<ScaledAlignedQ4Block, half4>(weights, scales_and_biases, input_x, output_y, params, tgp_pos, simd_id, simd_lane);
}

kernel void q4_aligned_small_m_gemm_m8(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    threadgroup half  x_tile[8][68];
    threadgroup half  w_tile[64][68];
    threadgroup float out_tile[8][64];
    small_m_amx_linear_m8_impl(weights, scales_and_biases, input_x, output_y, params, tgp_pos, grid_dim, simd_id, simd_lane, x_tile, w_tile, out_tile);
}

// --- Q8_G64 Small-M Linear Entry Points ---

kernel void q8_aligned_small_m_gemm_m2(
    device const ScaledAlignedQ8Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    small_m_lin_4row_nosram_m2_impl<ScaledAlignedQ8Block, float4>(weights, scales_and_biases, input_x, output_y, params, tgp_pos, simd_id, simd_lane);
}

kernel void q8_aligned_small_m_gemm_m4(
    device const ScaledAlignedQ8Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    threadgroup float4 x_lo_sram[4][32];
    threadgroup float4 x_hi_sram[4][32];
    threadgroup float  sx_sram[4][32];
    small_m_lin_4row_sram_m4_impl<ScaledAlignedQ8Block, float4>(weights, scales_and_biases, input_x, output_y, params, tgp_pos, grid_dim, simd_id, simd_lane, x_lo_sram, x_hi_sram, sx_sram);
}

kernel void q8_aligned_small_m_gemm_m8(
    device const ScaledAlignedQ8Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     output_y          [[buffer(3)]],
    constant GemmParams&               params            [[buffer(4)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    threadgroup half  x_tile[8][68];
    threadgroup half  w_tile[64][68];
    threadgroup float out_tile[8][64];
    small_m_amx_linear_m8_impl(weights, scales_and_biases, input_x, output_y, params, tgp_pos, grid_dim, simd_id, simd_lane, x_tile, w_tile, out_tile);
}

// --- Q4_G64 Small-M Consolidated QKV Entry Points ---

kernel void q4_aligned_small_m_qkv_gemm_m2(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     q_out             [[buffer(3)]],
    device ushort*                     k_out             [[buffer(4)]],
    device ushort*                     v_out             [[buffer(5)]],
    device const ushort*               qkv_bias          [[buffer(6)]],
    constant QkvGemmParams&            params            [[buffer(7)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    small_m_qkv_2row_impl<2u>(weights, scales_and_biases, input_x, q_out, k_out, v_out, qkv_bias, params, tgp_pos, grid_dim, simd_id, simd_lane);
}

kernel void q4_aligned_small_m_qkv_gemm_m4(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     q_out             [[buffer(3)]],
    device ushort*                     k_out             [[buffer(4)]],
    device ushort*                     v_out             [[buffer(5)]],
    device const ushort*               qkv_bias          [[buffer(6)]],
    constant QkvGemmParams&            params            [[buffer(7)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    small_m_qkv_2row_impl<4u>(weights, scales_and_biases, input_x, q_out, k_out, v_out, qkv_bias, params, tgp_pos, grid_dim, simd_id, simd_lane);
}

kernel void q4_aligned_small_m_qkv_gemm_m8(
    device const ScaledAlignedQ4Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     q_out             [[buffer(3)]],
    device ushort*                     k_out             [[buffer(4)]],
    device ushort*                     v_out             [[buffer(5)]],
    device const ushort*               qkv_bias          [[buffer(6)]],
    constant QkvGemmParams&            params            [[buffer(7)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    threadgroup half  x_tile[8][68];
    threadgroup half  w_tile[64][36];
    threadgroup float out_tile[8][32];
    small_m_amx_qkv_m8_impl(weights, scales_and_biases, input_x, q_out, k_out, v_out, qkv_bias, params, tgp_pos, grid_dim, simd_id, simd_lane, x_tile, w_tile, out_tile);
}

// --- Q8_G64 Small-M Consolidated QKV Entry Points ---

kernel void q8_aligned_small_m_qkv_gemm_m2(
    device const ScaledAlignedQ8Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     q_out             [[buffer(3)]],
    device ushort*                     k_out             [[buffer(4)]],
    device ushort*                     v_out             [[buffer(5)]],
    device const ushort*               qkv_bias          [[buffer(6)]],
    constant QkvGemmParams&            params            [[buffer(7)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    small_m_qkv_2row_impl<2u>(weights, scales_and_biases, input_x, q_out, k_out, v_out, qkv_bias, params, tgp_pos, grid_dim, simd_id, simd_lane);
}

kernel void q8_aligned_small_m_qkv_gemm_m4(
    device const ScaledAlignedQ8Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     q_out             [[buffer(3)]],
    device ushort*                     k_out             [[buffer(4)]],
    device ushort*                     v_out             [[buffer(5)]],
    device const ushort*               qkv_bias          [[buffer(6)]],
    constant QkvGemmParams&            params            [[buffer(7)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    small_m_qkv_2row_impl<4u>(weights, scales_and_biases, input_x, q_out, k_out, v_out, qkv_bias, params, tgp_pos, grid_dim, simd_id, simd_lane);
}

kernel void q8_aligned_small_m_qkv_gemm_m8(
    device const ScaledAlignedQ8Block* weights           [[buffer(0)]],
    device const ushort2*              scales_and_biases [[buffer(1)]],
    device const ushort*               input_x           [[buffer(2)]],
    device ushort*                     q_out             [[buffer(3)]],
    device ushort*                     k_out             [[buffer(4)]],
    device ushort*                     v_out             [[buffer(5)]],
    device const ushort*               qkv_bias          [[buffer(6)]],
    constant QkvGemmParams&            params            [[buffer(7)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    threadgroup half  x_tile[8][68];
    threadgroup half  w_tile[64][36];
    threadgroup float out_tile[8][32];
    small_m_amx_qkv_m8_impl(weights, scales_and_biases, input_x, q_out, k_out, v_out, qkv_bias, params, tgp_pos, grid_dim, simd_id, simd_lane, x_tile, w_tile, out_tile);
}

// --- Q4_G64 Small-M Fused Gate+Up+Activation Entry Points ---

kernel void q4_aligned_small_m_gate_up_swiglu_gemm_m2(
    device const ScaledAlignedQ4Block* gate_weights      [[buffer(0)]],
    device const ushort2*              gate_scales_bias  [[buffer(1)]],
    device const ScaledAlignedQ4Block* up_weights        [[buffer(2)]],
    device const ushort2*              up_scales_bias    [[buffer(3)]],
    device const ushort*               input_x           [[buffer(4)]],
    device ushort*                     mlp_out           [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params            [[buffer(6)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    small_m_gu_2chan_nosram_m2_impl<ScaledAlignedQ4Block, half4>(gate_weights, gate_scales_bias, up_weights, up_scales_bias, input_x, mlp_out, params, tgp_pos, simd_id, simd_lane);
}

kernel void q4_aligned_small_m_gate_up_swiglu_gemm_m4(
    device const ScaledAlignedQ4Block* gate_weights      [[buffer(0)]],
    device const ushort2*              gate_scales_bias  [[buffer(1)]],
    device const ScaledAlignedQ4Block* up_weights        [[buffer(2)]],
    device const ushort2*              up_scales_bias    [[buffer(3)]],
    device const ushort*               input_x           [[buffer(4)]],
    device ushort*                     mlp_out           [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params            [[buffer(6)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    threadgroup half4 x_lo_sram[4][32];
    threadgroup half4 x_hi_sram[4][32];
    threadgroup float sx_sram[4][32];
    small_m_gu_2chan_sram_m4_impl<ScaledAlignedQ4Block, half4>(gate_weights, gate_scales_bias, up_weights, up_scales_bias, input_x, mlp_out, params, tgp_pos, simd_id, simd_lane, x_lo_sram, x_hi_sram, sx_sram);
}

kernel void q4_aligned_small_m_gate_up_swiglu_gemm_m8(
    device const ScaledAlignedQ4Block* gate_weights      [[buffer(0)]],
    device const ushort2*              gate_scales_bias  [[buffer(1)]],
    device const ScaledAlignedQ4Block* up_weights        [[buffer(2)]],
    device const ushort2*              up_scales_bias    [[buffer(3)]],
    device const ushort*               input_x           [[buffer(4)]],
    device ushort*                     mlp_out           [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params            [[buffer(6)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    threadgroup half  x_tile[8][68];
    threadgroup half  w_tile[64][36];
    threadgroup float g_out[8][32];
    threadgroup float u_out[8][32];
    small_m_amx_gate_up_m8_impl(gate_weights, gate_scales_bias, up_weights, up_scales_bias, input_x, mlp_out, params, tgp_pos, grid_dim, simd_id, simd_lane, x_tile, w_tile, g_out, u_out);
}

// --- Q8_G64 Small-M Fused Gate+Up+Activation Entry Points ---

kernel void q8_aligned_small_m_gate_up_swiglu_gemm_m2(
    device const ScaledAlignedQ8Block* gate_weights      [[buffer(0)]],
    device const ushort2*              gate_scales_bias  [[buffer(1)]],
    device const ScaledAlignedQ8Block* up_weights        [[buffer(2)]],
    device const ushort2*              up_scales_bias    [[buffer(3)]],
    device const ushort*               input_x           [[buffer(4)]],
    device ushort*                     mlp_out           [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params            [[buffer(6)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    small_m_gu_2chan_nosram_m2_impl<ScaledAlignedQ8Block, float4>(gate_weights, gate_scales_bias, up_weights, up_scales_bias, input_x, mlp_out, params, tgp_pos, simd_id, simd_lane);
}

kernel void q8_aligned_small_m_gate_up_swiglu_gemm_m4(
    device const ScaledAlignedQ8Block* gate_weights      [[buffer(0)]],
    device const ushort2*              gate_scales_bias  [[buffer(1)]],
    device const ScaledAlignedQ8Block* up_weights        [[buffer(2)]],
    device const ushort2*              up_scales_bias    [[buffer(3)]],
    device const ushort*               input_x           [[buffer(4)]],
    device ushort*                     mlp_out           [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params            [[buffer(6)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    threadgroup float4 x_lo_sram[4][32];
    threadgroup float4 x_hi_sram[4][32];
    threadgroup float  sx_sram[4][32];
    small_m_gu_2chan_sram_m4_impl<ScaledAlignedQ8Block, float4>(gate_weights, gate_scales_bias, up_weights, up_scales_bias, input_x, mlp_out, params, tgp_pos, simd_id, simd_lane, x_lo_sram, x_hi_sram, sx_sram);
}

kernel void q8_aligned_small_m_gate_up_swiglu_gemm_m8(
    device const ScaledAlignedQ8Block* gate_weights      [[buffer(0)]],
    device const ushort2*              gate_scales_bias  [[buffer(1)]],
    device const ScaledAlignedQ8Block* up_weights        [[buffer(2)]],
    device const ushort2*              up_scales_bias    [[buffer(3)]],
    device const ushort*               input_x           [[buffer(4)]],
    device ushort*                     mlp_out           [[buffer(5)]],
    constant GateUpSwigluGemmParams&   params            [[buffer(6)]],
    uint3                              tgp_pos           [[threadgroup_position_in_grid]],
    uint3                              grid_dim          [[threadgroups_per_grid]],
    uint                               simd_id           [[simdgroup_index_in_threadgroup]],
    uint                               simd_lane         [[thread_index_in_simdgroup]]
) {
    threadgroup half  x_tile[8][68];
    threadgroup half  w_tile[64][36];
    threadgroup float g_out[8][32];
    threadgroup float u_out[8][32];
    small_m_amx_gate_up_m8_impl(gate_weights, gate_scales_bias, up_weights, up_scales_bias, input_x, mlp_out, params, tgp_pos, grid_dim, simd_id, simd_lane, x_tile, w_tile, g_out, u_out);
}
