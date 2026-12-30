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

struct TurboQuantParams {
    uint has_qjl;
    uint n_tiles;
    uint num_keys;
};

kernel void turboquant_score_polar3_metal(
    device const float* q_polar [[buffer(0)]],
    device const float* q_qjl [[buffer(1)]],
    device const float* lut [[buffer(2)]],
    device const uchar* codes [[buffer(3)]],
    device const float* rms [[buffer(4)]],
    device const float* qjl_res_norm [[buffer(5)]],
    device const ulong* qjl_signs [[buffer(6)]],
    device float* out_scores [[buffer(7)]],
    constant TurboQuantParams& params [[buffer(8)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    uint key_idx = tg_id * 4u + simd_id;
    if (key_idx >= params.num_keys) {
        return;
    }
    uint j0 = simd_lane * 2u;
    uint grp_off = (simd_lane >> 2u) * 3u;
    uint sh0 = (simd_lane & 3u) * 6u;
    uint sh1 = sh0 + 3u;
    ulong key_tile_base = ulong(key_idx) * ulong(params.n_tiles);

    float acc_tot = 0.0f;
    for (uint t = 0u; t < params.n_tiles; ++t) {
        ulong tile_flat = key_tile_base + ulong(t);
        ulong cbase = tile_flat * 24ul + ulong(grp_off);
        uint acc24 = uint(codes[cbase])
            | (uint(codes[cbase + 1ul]) << 8u)
            | (uint(codes[cbase + 2ul]) << 16u);
        uint idx0 = (acc24 >> sh0) & 7u;
        uint idx1 = (acc24 >> sh1) & 7u;
        uint qbase = t * 64u + j0;
        float pol = fma(q_polar[qbase + 1u], lut[idx1], q_polar[qbase] * lut[idx0]);
        acc_tot = fma(pol, rms[tile_flat], acc_tot);

        if (params.has_qjl != 0u) {
            float res_norm = qjl_res_norm[tile_flat];
            if (res_norm > 0.0f) {
                ulong signs = qjl_signs[tile_flat];
                float qq0 = q_qjl[qbase];
                float qq1 = q_qjl[qbase + 1u];
                float v0 = (((signs >> j0) & 1ul) != 0ul) ? qq0 : -qq0;
                float v1 = (((signs >> (j0 + 1u)) & 1ul) != 0ul) ? qq1 : -qq1;
                acc_tot = fma(v0 + v1, 0.15666427f * res_norm, acc_tot);
            }
        }
    }

    acc_tot = simd_sum(acc_tot);
    if (simd_lane == 0u) {
        out_scores[key_idx] = acc_tot;
    }
}

kernel void turboquant_score_polar4_metal(
    device const float* q_polar [[buffer(0)]],
    device const float* q_qjl [[buffer(1)]],
    device const float* lut [[buffer(2)]],
    device const uchar* codes [[buffer(3)]],
    device const float* rms [[buffer(4)]],
    device const float* qjl_res_norm [[buffer(5)]],
    device const ulong* qjl_signs [[buffer(6)]],
    device float* out_scores [[buffer(7)]],
    constant TurboQuantParams& params [[buffer(8)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    uint key_idx = tg_id * 4u + simd_id;
    if (key_idx >= params.num_keys) {
        return;
    }
    uint j0 = simd_lane * 2u;
    ulong key_tile_base = ulong(key_idx) * ulong(params.n_tiles);

    float acc_tot = 0.0f;
    for (uint t = 0u; t < params.n_tiles; ++t) {
        ulong tile_flat = key_tile_base + ulong(t);
        uchar b = codes[tile_flat * 32ul + ulong(simd_lane)];
        uint idx0 = uint(b & 0x0Fu);
        uint idx1 = uint((b >> 4u) & 0x0Fu);
        uint qbase = t * 64u + j0;
        float pol = fma(q_polar[qbase + 1u], lut[idx1], q_polar[qbase] * lut[idx0]);
        acc_tot = fma(pol, rms[tile_flat], acc_tot);

        if (params.has_qjl != 0u) {
            float res_norm = qjl_res_norm[tile_flat];
            if (res_norm > 0.0f) {
                ulong signs = qjl_signs[tile_flat];
                float qq0 = q_qjl[qbase];
                float qq1 = q_qjl[qbase + 1u];
                float v0 = (((signs >> j0) & 1ul) != 0ul) ? qq0 : -qq0;
                float v1 = (((signs >> (j0 + 1u)) & 1ul) != 0ul) ? qq1 : -qq1;
                acc_tot = fma(v0 + v1, 0.15666427f * res_norm, acc_tot);
            }
        }
    }

    acc_tot = simd_sum(acc_tot);
    if (simd_lane == 0u) {
        out_scores[key_idx] = acc_tot;
    }
}
