// SPDX-License-Identifier: Apache-2.0
// Apple Silicon Metal 3.x SIMD-group QBox Dual-Channel & Prefill Kernels for RustMesh HorizonKV.
// 32-wide SIMD-group per Key-Box with zero-copy unified memory reads and IEEE-754 Higham margin.
#include <metal_stdlib>
using namespace metal;

struct QBoxParams {
    float margin_coeff;
    uint head_dim;
    uint num_boxes;
};

kernel void qbox_score_decode_metal(
    device const float* q_pos [[buffer(0)]],
    device const float* q_neg [[buffer(1)]],
    device const float* q_raw [[buffer(2)]],
    device const char* b_min [[buffer(3)]],
    device const char* b_max [[buffer(4)]],
    device const float* b_scale [[buffer(5)]],
    device const float* b_l2_env [[buffer(6)]],
    device float* out_ub [[buffer(7)]],
    device float* out_mid [[buffer(8)]],
    constant QBoxParams& params [[buffer(9)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    uint box_idx = tg_id * 4u + simd_id;
    if (box_idx >= params.num_boxes) {
        return;
    }
    uint dim = params.head_dim;
    uint base = box_idx * dim;

    float acc_ub = 0.0f;
    float acc_mid = 0.0f;
    for (uint d = simd_lane; d < dim; d += 32u) {
        float lo = float(b_min[base + d]);
        float hi = float(b_max[base + d]);
        acc_ub = fma(q_pos[d], hi, acc_ub);
        acc_ub = fma(q_neg[d], lo, acc_ub);
        acc_mid = fma(q_raw[d], lo + hi, acc_mid);
    }

    acc_ub = simd_sum(acc_ub);
    acc_mid = simd_sum(acc_mid);

    if (simd_lane == 0u) {
        float sc = b_scale[box_idx];
        out_ub[box_idx] = fma(params.margin_coeff, b_l2_env[box_idx], acc_ub * sc);
        out_mid[box_idx] = 0.5f * sc * acc_mid;
    }
}

kernel void qbox_score_prefill_metal(
    device const float* q_lo [[buffer(0)]],
    device const float* q_hi [[buffer(1)]],
    device const char* b_min [[buffer(2)]],
    device const char* b_max [[buffer(3)]],
    device const float* b_scale [[buffer(4)]],
    device const float* b_l2_env [[buffer(5)]],
    device float* out_ub [[buffer(6)]],
    constant QBoxParams& params [[buffer(7)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    uint box_idx = tg_id * 4u + simd_id;
    if (box_idx >= params.num_boxes) {
        return;
    }
    uint dim = params.head_dim;
    uint base = box_idx * dim;

    float acc_ub = 0.0f;
    for (uint d = simd_lane; d < dim; d += 32u) {
        float ql = q_lo[d];
        float qh = q_hi[d];
        float kl = float(b_min[base + d]);
        float kh = float(b_max[base + d]);
        acc_ub = fma(max(qh, 0.0f), max(kh, 0.0f), acc_ub);
        acc_ub = fma(min(ql, 0.0f), min(kl, 0.0f), acc_ub);
        acc_ub = fma(max(ql, 0.0f), min(kh, 0.0f), acc_ub);
        acc_ub = fma(min(qh, 0.0f), max(kl, 0.0f), acc_ub);
    }

    acc_ub = simd_sum(acc_ub);

    if (simd_lane == 0u) {
        out_ub[box_idx] = fma(params.margin_coeff, b_l2_env[box_idx], acc_ub * b_scale[box_idx]);
    }
}
