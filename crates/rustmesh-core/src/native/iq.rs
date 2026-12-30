// SPDX-License-Identifier: Apache-2.0
//! Decode one block from the packed IQ wire format. The table rows are
//! unsigned, signs and local scale factors are payload fields.
use super::{
    grids::*,
    quant::{half, Grid},
};

#[inline]
fn signs(bits: u32) -> u8 {
    let seven = (bits & 127) as u8;
    seven | ((seven.count_ones() as u8 & 1) << 7)
}

#[inline]
fn pair(grid: &[u32], x: usize, y: usize) -> u64 {
    grid[x] as u64 | ((grid[y] as u64) << 32)
}

#[inline]
pub(super) fn block(kind: Grid, bytes: &[u8], data: &mut [f32; 256]) {
    let base = half(bytes, 0);
    for (i, dst) in data.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let group = i / 4;
        let lane = i % 4;
        let two_scale = |offset: usize| ((bytes[offset + group] >> ((lane / 2) * 4)) & 15) as f32;
        let (packed, mask, gain) = match kind {
            Grid::IQ1S => {
                let at = 34 + 2 * group;
                let flags = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
                let code = bytes[2 + i] as usize + 256 * ((flags as usize >> (3 * lane)) & 7);
                let ternary = IQ1S[code];
                let shift = if flags & 0x8000 == 0 { 0.125 } else { -0.125 };
                let scale = base * (1 + 2 * ((flags >> 12) & 7)) as f32;
                for (j, value) in dst.iter_mut().enumerate() {
                    let pair = (ternary >> (2 * j)) & 3;
                    *value = scale * (shift + (pair & 1) as f32 - (pair >> 1) as f32);
                }
                continue;
            }
            Grid::IQ2XXS | Grid::IQ3XXS => {
                let is_two = kind == Grid::IQ2XXS;
                let at = if is_two {
                    6 + 8 * group
                } else {
                    66 + 4 * group
                };
                let ctrl =
                    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
                let mag = if is_two {
                    IQ2XXS[bytes[2 + 8 * group + lane] as usize]
                } else {
                    pair(
                        &IQ3XXS,
                        bytes[2 + i * 2] as usize,
                        bytes[3 + i * 2] as usize,
                    )
                };
                (
                    mag,
                    signs(ctrl >> (7 * lane)),
                    (0.5 + (ctrl >> 28) as f32) * if is_two { 0.25 } else { 0.5 },
                )
            }
            Grid::IQ2XS => {
                let word = u16::from_le_bytes([bytes[2 + 2 * i], bytes[3 + 2 * i]]) as usize;
                (
                    IQ2XS[word & 511],
                    signs((word >> 9) as u32),
                    (two_scale(66) + 0.5) * 0.25,
                )
            }
            Grid::IQ2S => {
                let hi = (bytes[66 + group] >> (2 * lane)) & 3;
                (
                    IQ2S[(hi as usize) * 256 + bytes[2 + i] as usize],
                    bytes[34 + i],
                    (two_scale(74) + 0.5) * 0.25,
                )
            }
            Grid::IQ3S => {
                let code = |j: usize| {
                    bytes[2 + j] as usize | (((bytes[66 + group] >> (j % 8)) as usize & 1) << 8)
                };
                let exponent = (bytes[106 + group / 2] >> ((group % 2) * 4)) & 15;
                (
                    pair(&IQ3S, code(2 * i), code(2 * i + 1)),
                    bytes[74 + i],
                    (1 + 2 * exponent) as f32,
                )
            }
        };
        let values = packed.to_le_bytes();
        let scale = base * gain;
        for j in 0..8 {
            let value = values[j] as f32 * scale;
            dst[j] = f32::from_bits(value.to_bits() ^ (((mask as u32 >> j) & 1) << 31));
        }
    }
}

/// Consume each decoded lane directly in AVX registers. The arithmetic and
/// accumulation order match the scalar block decoder followed by an FP32 dot.
/// The caller checks AVX2/FMA availability and the row and input dimensions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot(kind: Grid, row: &[u8], input: &[f32]) -> f32 {
    match kind {
        Grid::IQ1S => dot_rows::<0, 50>(row, input),
        Grid::IQ2XXS => dot_rows::<1, 66>(row, input),
        Grid::IQ2XS => dot_rows::<2, 74>(row, input),
        Grid::IQ2S => dot_rows::<3, 82>(row, input),
        Grid::IQ3XXS => dot_rows::<4, 98>(row, input),
        Grid::IQ3S => dot_rows::<5, 110>(row, input),
    }
}

// The format is fixed for the complete row, so the inner loop has no type
// dispatch. Four consecutive eight-value lanes share each local scale.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_rows<const FORMAT: u8, const BYTES: usize>(row: &[u8], input: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let positions = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let sign_shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    for (bi, bytes) in row.as_chunks::<BYTES>().0.iter().enumerate() {
        let base = half(bytes, 0);
        for group in 0..8 {
            let ctrl = if FORMAT == 1 || FORMAT == 4 {
                let at = if FORMAT == 1 {
                    6 + 8 * group
                } else {
                    66 + 4 * group
                };
                u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
            } else {
                0
            };
            let flags = if FORMAT == 0 {
                u16::from_le_bytes([bytes[34 + 2 * group], bytes[35 + 2 * group]])
            } else {
                0
            };
            let gain = if FORMAT == 0 {
                (1 + 2 * ((flags >> 12) & 7)) as f32
            } else if FORMAT == 1 || FORMAT == 4 {
                (0.5 + (ctrl >> 28) as f32) * if FORMAT == 1 { 0.25 } else { 0.5 }
            } else if FORMAT == 5 {
                (1 + 2 * ((bytes[106 + group / 2] >> (4 * (group % 2))) & 15)) as f32
            } else {
                0.0
            };
            let group_scale = base * gain;
            for lane in 0..4 {
                let i = 4 * group + lane;
                let weights = if FORMAT == 0 {
                    let code = bytes[2 + i] as usize + 256 * ((flags as usize >> (3 * lane)) & 7);
                    let entries =
                        _mm256_srlv_epi32(_mm256_set1_epi32(IQ1S[code] as i32), positions);
                    let low = _mm256_cvtepi32_ps(_mm256_and_si256(entries, _mm256_set1_epi32(1)));
                    let high = _mm256_cvtepi32_ps(_mm256_and_si256(
                        _mm256_srli_epi32::<1>(entries),
                        _mm256_set1_epi32(1),
                    ));
                    let offset = _mm256_set1_ps(if flags & 0x8000 == 0 { 0.125 } else { -0.125 });
                    _mm256_mul_ps(
                        _mm256_set1_ps(group_scale),
                        _mm256_sub_ps(_mm256_add_ps(offset, low), high),
                    )
                } else {
                    let (packed, mask, scale) = if FORMAT == 1 {
                        (
                            IQ2XXS[bytes[2 + 8 * group + lane] as usize],
                            signs(ctrl >> (7 * lane)),
                            group_scale,
                        )
                    } else if FORMAT == 2 {
                        let word =
                            u16::from_le_bytes([bytes[2 + 2 * i], bytes[3 + 2 * i]]) as usize;
                        let gain =
                            (((bytes[66 + group] >> (4 * (lane / 2))) & 15) as f32 + 0.5) * 0.25;
                        (IQ2XS[word & 511], signs((word >> 9) as u32), base * gain)
                    } else if FORMAT == 3 {
                        let hi = (bytes[66 + group] >> (2 * lane)) & 3;
                        let gain =
                            (((bytes[74 + group] >> (4 * (lane / 2))) & 15) as f32 + 0.5) * 0.25;
                        (
                            IQ2S[256 * hi as usize + bytes[2 + i] as usize],
                            bytes[34 + i],
                            base * gain,
                        )
                    } else if FORMAT == 4 {
                        (
                            pair(
                                &IQ3XXS,
                                bytes[2 + 2 * i] as usize,
                                bytes[3 + 2 * i] as usize,
                            ),
                            signs(ctrl >> (7 * lane)),
                            group_scale,
                        )
                    } else {
                        let code = |j: usize| {
                            bytes[2 + j] as usize
                                | (((bytes[66 + group] >> (j % 8)) as usize & 1) << 8)
                        };
                        (
                            pair(&IQ3S, code(2 * i), code(2 * i + 1)),
                            bytes[74 + i],
                            group_scale,
                        )
                    };
                    let unsigned =
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(packed as i64)));
                    let magnitudes = _mm256_mul_ps(unsigned, _mm256_set1_ps(scale));
                    let sign = _mm256_and_si256(
                        _mm256_sllv_epi32(_mm256_set1_epi32(mask as i32), sign_shifts),
                        _mm256_set1_epi32(i32::MIN),
                    );
                    _mm256_xor_ps(magnitudes, _mm256_castsi256_ps(sign))
                };
                acc = _mm256_fmadd_ps(
                    weights,
                    _mm256_loadu_ps(input.as_ptr().add(bi * 256 + 8 * i)),
                    acc,
                );
            }
        }
    }
    let pair = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let pair = _mm_hadd_ps(pair, pair);
    _mm_cvtss_f32(_mm_hadd_ps(pair, pair))
}
