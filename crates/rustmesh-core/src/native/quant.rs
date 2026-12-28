//! Clean-room GGUF row decoding. Callers validate type, width and byte length.

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Kind {
    F32,
    F16,
    Q8,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Packed(Grid),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Grid {
    IQ1S,
    IQ2XXS,
    IQ2XS,
    IQ3XXS,
    IQ3S,
    IQ2S,
}

impl TryFrom<u32> for Kind {
    type Error = String;
    fn try_from(id: u32) -> Result<Self, String> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            8 => Ok(Self::Q8),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            16 => Ok(Self::Packed(Grid::IQ2XXS)),
            17 => Ok(Self::Packed(Grid::IQ2XS)),
            18 => Ok(Self::Packed(Grid::IQ3XXS)),
            19 => Ok(Self::Packed(Grid::IQ1S)),
            21 => Ok(Self::Packed(Grid::IQ3S)),
            22 => Ok(Self::Packed(Grid::IQ2S)),
            _ => Err(format!("Unsupported GGUF tensor type {id}")),
        }
    }
}
pub(super) fn row_bytes(kind: Kind, cols: usize) -> Result<usize, String> {
    let (block, bytes) = match kind {
        Kind::F32 => (1, 4),
        Kind::F16 => (1, 2),
        Kind::Q8 => (32, 34),
        Kind::Q2K => (256, 84),
        Kind::Q3K => (256, 110),
        Kind::Q4K => (256, 144),
        Kind::Q5K => (256, 176),
        Kind::Q6K => (256, 210),
        Kind::Packed(kind) => (256, iq_bytes(kind)),
    };
    if !cols.is_multiple_of(block) {
        return Err(format!(
            "GGUF type {kind:?} requires rows divisible by {block}"
        ));
    }
    (cols / block)
        .checked_mul(bytes)
        .ok_or_else(|| "GGUF row byte count overflow".into())
}

fn iq_bytes(kind: Grid) -> usize {
    match kind {
        Grid::IQ1S => 50,
        Grid::IQ2XXS => 66,
        Grid::IQ2XS => 74,
        Grid::IQ3XXS => 98,
        Grid::IQ3S => 110,
        Grid::IQ2S => 82,
    }
}

fn unpack_iq(kind: Grid, bytes: &[u8]) -> [f32; 256] {
    let mut out = [0.0; 256];
    super::iq::block(kind, bytes, &mut out);
    out
}

#[inline]
pub(super) fn half(row: &[u8], offset: usize) -> f32 {
    let h = u16::from_le_bytes([row[offset], row[offset + 1]]);
    let sign = ((h & 0x8000) as u32) << 16;
    let frac = (h & 1023) as u32;
    match (h >> 10) & 31 {
        0 if frac == 0 => f32::from_bits(sign),
        0 => {
            let value = frac as f32 * (1.0 / 16777216.0);
            if sign == 0 {
                value
            } else {
                -value
            }
        }
        31 => f32::from_bits(sign | 0x7f800000 | (frac << 13)),
        exp => f32::from_bits(sign | (((exp as u32) + 112) << 23) | (frac << 13)),
    }
}

#[inline]
pub(super) fn scale_min(sc: &[u8], s: usize) -> (f32, f32) {
    let (scale, min) = if s < 4 {
        (sc[s] & 63, sc[s + 4] & 63)
    } else {
        (
            (sc[s + 4] & 15) | ((sc[s - 4] >> 6) << 4),
            (sc[s + 4] >> 4) | ((sc[s] >> 6) << 4),
        )
    };
    (scale as f32, min as f32)
}

#[inline]
pub(super) fn q3_scale(sc: &[u8], s: usize) -> f32 {
    // Sixteen signed six-bit scales. The first eight bytes hold their
    // low nibbles, the remaining four bytes hold groups of two high bits.
    let lo = (sc[s % 8] >> (4 * (s / 8))) & 15;
    let hi = (sc[8 + s % 4] >> (2 * (s / 4))) & 3;
    ((lo | (hi << 4)) as i32 - 32) as f32
}

#[inline]
fn visit(kind: Kind, row: &[u8], mut put: impl FnMut(usize, f32)) {
    match kind {
        Kind::F32 => {
            for (i, b) in row.as_chunks::<4>().0.iter().enumerate() {
                put(i, f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
        }
        Kind::F16 => {
            for i in 0..row.len() / 2 {
                put(i, half(row, i * 2));
            }
        }
        Kind::Q8 => {
            for (bi, b) in row.as_chunks::<34>().0.iter().enumerate() {
                let d = half(b, 0);
                for i in 0..32 {
                    put(bi * 32 + i, d * (b[2 + i] as i8) as f32);
                }
            }
        }
        Kind::Q2K => {
            for (bi, b) in row.as_chunks::<84>().0.iter().enumerate() {
                let d = half(b, 80);
                let dm = half(b, 82);
                for (s, &scale) in b[..16].iter().enumerate() {
                    let ds = d * (scale & 15) as f32;
                    let ms = dm * (scale >> 4) as f32;
                    for j in 0..16 {
                        let i = s * 16 + j;
                        let q = (b[16 + i / 128 * 32 + i % 32] >> (2 * ((i % 128) / 32))) & 3;
                        put(bi * 256 + i, ds * q as f32 - ms);
                    }
                }
            }
        }
        Kind::Q3K => {
            for (bi, b) in row.as_chunks::<110>().0.iter().enumerate() {
                let d = half(b, 108);
                for s in 0..16 {
                    let ds = d * q3_scale(&b[96..108], s);
                    for j in 0..16 {
                        let i = s * 16 + j;
                        let low = (b[32 + i / 128 * 32 + i % 32] >> (2 * ((i % 128) / 32))) & 3;
                        let sign = if b[i % 32] & (1 << (i / 32)) == 0 {
                            4
                        } else {
                            0
                        };
                        put(bi * 256 + i, ds * (low as i32 - sign) as f32);
                    }
                }
            }
        }
        Kind::Q4K => {
            for (bi, b) in row.as_chunks::<144>().0.iter().enumerate() {
                let d = half(b, 0);
                let dm = half(b, 2);
                for s in 0..8 {
                    let (scale, min) = scale_min(&b[4..16], s);
                    let (ds, ms) = (d * scale, dm * min);
                    for j in 0..32 {
                        let q = (b[16 + 32 * (s / 2) + j] >> (4 * (s % 2))) & 15;
                        put(bi * 256 + s * 32 + j, ds * q as f32 - ms);
                    }
                }
            }
        }
        Kind::Q5K => {
            for (bi, b) in row.as_chunks::<176>().0.iter().enumerate() {
                let d = half(b, 0);
                let dm = half(b, 2);
                for s in 0..8 {
                    let (scale, min) = scale_min(&b[4..16], s);
                    let (ds, ms) = (d * scale, dm * min);
                    for j in 0..32 {
                        let lo = (b[48 + 32 * (s / 2) + j] >> (4 * (s % 2))) & 15;
                        let hi = (b[16 + j] >> s) & 1;
                        put(bi * 256 + s * 32 + j, ds * (lo | (hi << 4)) as f32 - ms);
                    }
                }
            }
        }
        Kind::Q6K => {
            for (bi, b) in row.as_chunks::<210>().0.iter().enumerate() {
                let d = half(b, 208);
                for h in 0..2 {
                    for g in 0..4 {
                        for j in 0..32 {
                            let lo = (b[h * 64 + (g % 2) * 32 + j] >> (4 * (g / 2))) & 15;
                            let hi = (b[128 + h * 32 + j] >> (2 * g)) & 3;
                            let q = (lo | (hi << 4)) as i32 - 32;
                            let i = h * 128 + g * 32 + j;
                            let ds = d * (b[192 + i / 16] as i8) as f32;
                            put(bi * 256 + i, ds * q as f32);
                        }
                    }
                }
            }
        }
        Kind::Packed(kind) => {
            for (bi, b) in row.chunks_exact(iq_bytes(kind)).enumerate() {
                for (j, value) in unpack_iq(kind, b).into_iter().enumerate() {
                    put(bi * 256 + j, value);
                }
            }
        }
    }
}

pub(super) fn unpack(kind: Kind, row: &[u8], out: &mut [f32]) {
    debug_assert_eq!(row_bytes(kind, out.len()).ok(), Some(row.len()));
    visit(kind, row, |i, value| out[i] = value);
}

pub(super) fn dot(kind: Kind, row: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes(kind, x.len()).ok(), Some(row.len()));
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // These kernels only use unaligned loads within the validated row.
        if kind == Kind::F16 {
            if std::is_x86_feature_detected!("f16c") {
                return unsafe { x86::dot_half(row, x) };
            }
        } else {
            return unsafe { x86::dot(kind, row, x) };
        }
    }
    let mut sum = 0.0;
    visit(kind, row, |i, value| sum += value * x[i]);
    sum
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{half, q3_scale, scale_min, Kind};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    unsafe fn sum(v: __m256) -> f32 {
        let pair = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let pair = _mm_hadd_ps(pair, pair);
        _mm_cvtss_f32(_mm_hadd_ps(pair, pair))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dot_half(row: &[u8], x: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let end = x.len() / 8 * 8;
        for i in (0..end).step_by(8) {
            let h = _mm_loadu_si128(row.as_ptr().add(i * 2).cast());
            acc = _mm256_fmadd_ps(_mm256_cvtph_ps(h), _mm256_loadu_ps(x.as_ptr().add(i)), acc);
        }
        let mut total = sum(acc);
        for (i, value) in x.iter().enumerate().skip(end) {
            total += half(row, i * 2) * value;
        }
        total
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot(kind: Kind, row: &[u8], x: &[f32]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let mask15 = _mm256_set1_epi32(15);
        match kind {
            Kind::F32 => {
                let end = x.len() / 8 * 8;
                for i in (0..end).step_by(8) {
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(row.as_ptr().add(i * 4).cast()),
                        _mm256_loadu_ps(x.as_ptr().add(i)),
                        acc,
                    );
                }
                let mut total = sum(acc);
                for i in end..x.len() {
                    let b = &row[i * 4..i * 4 + 4];
                    total += f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * x[i];
                }
                return total;
            }
            Kind::Q8 => {
                for (bi, b) in row.as_chunks::<34>().0.iter().enumerate() {
                    let d = _mm256_set1_ps(half(b, 0));
                    for j in (0..32).step_by(8) {
                        let q = _mm_loadl_epi64(b.as_ptr().add(2 + j).cast());
                        let w = _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)));
                        acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x.as_ptr().add(bi * 32 + j)), acc);
                    }
                }
            }
            Kind::Q2K => {
                for (bi, b) in row.as_chunks::<84>().0.iter().enumerate() {
                    let block_scale = half(b, 80);
                    let block_min = half(b, 82);
                    for (s, &scale) in b[..16].iter().enumerate() {
                        let d = _mm256_set1_ps(block_scale * (scale & 15) as f32);
                        let m = _mm256_set1_ps(block_min * (scale >> 4) as f32);
                        let shift = _mm256_set1_epi32((2 * ((s % 8) / 2)) as i32);
                        for j in (0..16).step_by(8) {
                            let raw = _mm_loadl_epi64(
                                b.as_ptr().add(16 + s / 8 * 32 + (s % 2) * 16 + j).cast(),
                            );
                            let q = _mm256_and_si256(
                                _mm256_srlv_epi32(_mm256_cvtepu8_epi32(raw), shift),
                                _mm256_set1_epi32(3),
                            );
                            let w = _mm256_sub_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(q)), m);
                            acc = _mm256_fmadd_ps(
                                w,
                                _mm256_loadu_ps(x.as_ptr().add(bi * 256 + s * 16 + j)),
                                acc,
                            );
                        }
                    }
                }
            }
            Kind::Q3K => {
                for (bi, b) in row.as_chunks::<110>().0.iter().enumerate() {
                    let block_scale = half(b, 108);
                    for s in 0..16 {
                        let d = _mm256_set1_ps(block_scale * q3_scale(&b[96..108], s));
                        let shift = _mm256_set1_epi32((2 * ((s % 8) / 2)) as i32);
                        let bit = _mm256_set1_epi32(1 << (s / 2));
                        for j in (0..16).step_by(8) {
                            let raw = _mm_loadl_epi64(
                                b.as_ptr().add(32 + s / 8 * 32 + (s % 2) * 16 + j).cast(),
                            );
                            let mask = _mm_loadl_epi64(b.as_ptr().add((s % 2) * 16 + j).cast());
                            let sign = _mm256_and_si256(
                                _mm256_cmpeq_epi32(
                                    _mm256_and_si256(_mm256_cvtepu8_epi32(mask), bit),
                                    _mm256_setzero_si256(),
                                ),
                                _mm256_set1_epi32(4),
                            );
                            let low = _mm256_and_si256(
                                _mm256_srlv_epi32(_mm256_cvtepu8_epi32(raw), shift),
                                _mm256_set1_epi32(3),
                            );
                            let w =
                                _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_sub_epi32(low, sign)));
                            acc = _mm256_fmadd_ps(
                                w,
                                _mm256_loadu_ps(x.as_ptr().add(bi * 256 + s * 16 + j)),
                                acc,
                            );
                        }
                    }
                }
            }
            Kind::Q4K => {
                for (bi, b) in row.as_chunks::<144>().0.iter().enumerate() {
                    let block_scale = half(b, 0);
                    let block_min = half(b, 2);
                    for s in 0..8 {
                        let (scale, min) = scale_min(&b[4..16], s);
                        let d = _mm256_set1_ps(block_scale * scale);
                        let m = _mm256_set1_ps(block_min * min);
                        for j in (0..32).step_by(8) {
                            let raw = _mm_loadl_epi64(b.as_ptr().add(16 + 32 * (s / 2) + j).cast());
                            let mut q = _mm256_cvtepu8_epi32(raw);
                            if s % 2 != 0 {
                                q = _mm256_srli_epi32::<4>(q);
                            }
                            let q = _mm256_cvtepi32_ps(_mm256_and_si256(q, mask15));
                            let w = _mm256_sub_ps(_mm256_mul_ps(d, q), m);
                            acc = _mm256_fmadd_ps(
                                w,
                                _mm256_loadu_ps(x.as_ptr().add(bi * 256 + s * 32 + j)),
                                acc,
                            );
                        }
                    }
                }
            }
            Kind::Q5K => {
                for (bi, b) in row.as_chunks::<176>().0.iter().enumerate() {
                    let block_scale = half(b, 0);
                    let block_min = half(b, 2);
                    for s in 0..8 {
                        let (scale, min) = scale_min(&b[4..16], s);
                        let d = _mm256_set1_ps(block_scale * scale);
                        let m = _mm256_set1_ps(block_min * min);
                        for j in (0..32).step_by(8) {
                            let raw = _mm_loadl_epi64(b.as_ptr().add(48 + 32 * (s / 2) + j).cast());
                            let mut low = _mm256_cvtepu8_epi32(raw);
                            if s % 2 != 0 {
                                low = _mm256_srli_epi32::<4>(low);
                            }
                            let high = _mm_loadl_epi64(b.as_ptr().add(16 + j).cast());
                            let high = _mm256_and_si256(
                                _mm256_srlv_epi32(
                                    _mm256_cvtepu8_epi32(high),
                                    _mm256_set1_epi32(s as i32),
                                ),
                                _mm256_set1_epi32(1),
                            );
                            let q = _mm256_or_si256(
                                _mm256_and_si256(low, mask15),
                                _mm256_slli_epi32::<4>(high),
                            );
                            let w = _mm256_sub_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(q)), m);
                            acc = _mm256_fmadd_ps(
                                w,
                                _mm256_loadu_ps(x.as_ptr().add(bi * 256 + s * 32 + j)),
                                acc,
                            );
                        }
                    }
                }
            }
            Kind::Q6K => {
                for (bi, b) in row.as_chunks::<210>().0.iter().enumerate() {
                    let block_scale = half(b, 208);
                    for h in 0..2 {
                        for g in 0..4 {
                            for j in (0..32).step_by(8) {
                                let lo = _mm_loadl_epi64(
                                    b.as_ptr().add(h * 64 + (g % 2) * 32 + j).cast(),
                                );
                                let hi = _mm_loadl_epi64(b.as_ptr().add(128 + h * 32 + j).cast());
                                let mut lo = _mm256_cvtepu8_epi32(lo);
                                if g >= 2 {
                                    lo = _mm256_srli_epi32::<4>(lo);
                                }
                                let hi = _mm256_srlv_epi32(
                                    _mm256_cvtepu8_epi32(hi),
                                    _mm256_set1_epi32((g * 2) as i32),
                                );
                                let hi = _mm256_slli_epi32::<4>(_mm256_and_si256(
                                    hi,
                                    _mm256_set1_epi32(3),
                                ));
                                let q = _mm256_sub_epi32(
                                    _mm256_or_si256(_mm256_and_si256(lo, mask15), hi),
                                    _mm256_set1_epi32(32),
                                );
                                let i = h * 128 + g * 32 + j;
                                let d =
                                    _mm256_set1_ps(block_scale * (b[192 + i / 16] as i8) as f32);
                                let w = _mm256_mul_ps(d, _mm256_cvtepi32_ps(q));
                                acc = _mm256_fmadd_ps(
                                    w,
                                    _mm256_loadu_ps(x.as_ptr().add(bi * 256 + i)),
                                    acc,
                                );
                            }
                        }
                    }
                }
            }
            Kind::Packed(kind) => {
                return super::super::iq::dot(kind, row, x);
            }
            Kind::F16 => {
                return x
                    .iter()
                    .enumerate()
                    .map(|(i, v)| half(row, i * 2) * v)
                    .sum()
            }
        }
        sum(acc)
    }
}
