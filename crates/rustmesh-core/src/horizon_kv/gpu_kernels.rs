// SPDX-License-Identifier: Apache-2.0
//! Dynamic GPU Acceleration Boundary for HorizonKV `QBox` Scoring:
//! - Windows/Linux `x86_64` NVIDIA: direct CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) loading
//!   embedded `qbox.ptx` (`sm_75+`) with persistent device box caching + automatic FP64 parity gate.
//! - macOS Apple Silicon (`aarch64-apple-darwin`): embedded Metal 3.x shader (`qbox.metal`) runtime
//!   source + Metal device availability probe via Objective-C runtime (`MTLCreateSystemDefaultDevice`).
//! - Universal fallback: multi-core Rayon SIMD Rust scorer (`score_decode_boxes_cpu`).

use serde::{Deserialize, Serialize};

#[cfg(any(
    target_os = "macos",
    all(
        target_arch = "x86_64",
        any(target_os = "windows", target_os = "linux")
    )
))]
use super::qbox::{higham_f32_margin_coeff, split_decode_query};
use super::qbox::score_decode_boxes_cpu;
#[cfg(any(
    target_os = "macos",
    all(
        target_arch = "x86_64",
        any(target_os = "windows", target_os = "linux")
    )
))]
use super::turboquant::{LLOYD_MAX_3BIT, LLOYD_MAX_4BIT, TurboQuantPrecision, TurboQuantVector};
use super::turboquant::{PackedTurboQuantKeys, TurboQuantPreparedQuery};

/// Embedded Apple Silicon Metal 3.x shader source for HorizonKV `QBox` SIMD-group scoring.
pub const QBOX_METAL_SHADER_SRC: &str = include_str!("qbox.metal");

/// Embedded NVIDIA SM 75+ PTX source for HorizonKV `QBox` warp-shuffle scoring.
pub const QBOX_CUDA_PTX_SRC: &str = include_str!("qbox.ptx");

/// Active HorizonKV `QBox` scoring backend reported truthfully to CLI, daemon, and Studio UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonAcceleratorInfo {
    pub backend: String,
    pub device_name: String,
    pub parity_verified: bool,
    pub cuda_ptx_embedded: bool,
    pub metal_msl_embedded: bool,
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "windows", target_os = "linux")
))]
mod cuda_qbox {
    use std::ffi::{c_void, CString};
    use std::mem::size_of_val;

    use libloading::Library;

    use super::{
        higham_f32_margin_coeff, score_decode_boxes_cpu, split_decode_query, LLOYD_MAX_3BIT,
        LLOYD_MAX_4BIT, PackedTurboQuantKeys, TurboQuantPrecision, TurboQuantPreparedQuery,
        TurboQuantVector, QBOX_CUDA_PTX_SRC,
    };

    type CuResult = i32;
    type Arg = *mut c_void;

    struct CuApi {
        init: unsafe extern "system" fn(u32) -> CuResult,
        device_count: unsafe extern "system" fn(*mut i32) -> CuResult,
        device_get: unsafe extern "system" fn(*mut i32, i32) -> CuResult,
        device_name: unsafe extern "system" fn(*mut u8, i32, i32) -> CuResult,
        ctx_retain: unsafe extern "system" fn(*mut usize, i32) -> CuResult,
        ctx_release: unsafe extern "system" fn(i32) -> CuResult,
        ctx_push: unsafe extern "system" fn(usize) -> CuResult,
        ctx_pop: unsafe extern "system" fn(*mut usize) -> CuResult,
        module_load: unsafe extern "system" fn(*mut usize, *const c_void) -> CuResult,
        module_get_fn: unsafe extern "system" fn(*mut usize, usize, *const u8) -> CuResult,
        module_unload: unsafe extern "system" fn(usize) -> CuResult,
        mem_alloc: unsafe extern "system" fn(*mut u64, usize) -> CuResult,
        mem_free: unsafe extern "system" fn(u64) -> CuResult,
        memcpy_htod: unsafe extern "system" fn(u64, *const c_void, usize) -> CuResult,
        memcpy_dtoh: unsafe extern "system" fn(*mut c_void, u64, usize) -> CuResult,
        ctx_sync: unsafe extern "system" fn() -> CuResult,
        launch: unsafe extern "system" fn(
            usize,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            usize,
            *mut Arg,
            *mut Arg,
        ) -> CuResult,
        _lib: Library,
    }

    impl CuApi {
        fn load() -> Result<Self, String> {
            // SAFETY: Loads the standard OS NVIDIA driver library and binds documented CUDA Driver API entry points.
            unsafe {
                #[cfg(windows)]
                let lib = libloading::os::windows::Library::load_with_flags("nvcuda.dll", 0x800)
                    .map(Library::from)
                    .map_err(|e| format!("nvcuda.dll unavailable: {e}"))?;
                #[cfg(not(windows))]
                let lib = Library::new("libcuda.so.1")
                    .or_else(|_| Library::new("/usr/lib/wsl/lib/libcuda.so.1"))
                    .map_err(|e| format!("libcuda.so.1 unavailable: {e}"))?;

                macro_rules! sym {
                    ($name:literal) => {
                        *lib.get(concat!($name, "\0").as_bytes())
                            .map_err(|_| concat!("Missing CUDA symbol ", $name).to_string())?
                    };
                }

                Ok(Self {
                    init: sym!("cuInit"),
                    device_count: sym!("cuDeviceGetCount"),
                    device_get: sym!("cuDeviceGet"),
                    device_name: sym!("cuDeviceGetName"),
                    ctx_retain: sym!("cuDevicePrimaryCtxRetain"),
                    ctx_release: sym!("cuDevicePrimaryCtxRelease_v2"),
                    ctx_push: sym!("cuCtxPushCurrent_v2"),
                    ctx_pop: sym!("cuCtxPopCurrent_v2"),
                    module_load: sym!("cuModuleLoadData"),
                    module_get_fn: sym!("cuModuleGetFunction"),
                    module_unload: sym!("cuModuleUnload"),
                    mem_alloc: sym!("cuMemAlloc_v2"),
                    mem_free: sym!("cuMemFree_v2"),
                    memcpy_htod: sym!("cuMemcpyHtoD_v2"),
                    memcpy_dtoh: sym!("cuMemcpyDtoH_v2"),
                    ctx_sync: sym!("cuCtxSynchronize"),
                    launch: sym!("cuLaunchKernel"),
                    _lib: lib,
                })
            }
        }
    }

    fn ok(rc: CuResult, op: &str) -> Result<(), String> {
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("CUDA QBox {op} failed (status={rc})"))
        }
    }

    struct CtxGuard {
        pop: unsafe extern "system" fn(*mut usize) -> CuResult,
    }
    impl Drop for CtxGuard {
        fn drop(&mut self) {
            let mut dummy = 0usize;
            // SAFETY: Paired with successful cuCtxPushCurrent_v2 on this thread.
            unsafe {
                let _ = (self.pop)(&mut dummy);
            }
        }
    }

    /// Persistent GPU-resident cache for Level-1 `PackedKeyBoxes` so repeated decode steps
    /// upload ONLY the tiny query vector (`3 * D * 4` = `1.5 KiB`) instead of re-uploading boxes!
    struct CachedGpuBoxes {
        fingerprint: u64,
        head_dim: usize,
        num_boxes: usize,
        d_bmin: u64,
        d_bmax: u64,
        d_scale: u64,
        d_l2_env: u64,
        d_out_ub: u64,
        d_out_mid: u64,
        /// Contiguous packed device buffer holding `[q_pos | q_neg | q_raw]` (`3 * q_cap_dim * 4` bytes)
        /// so each decode query performs ONE single 1.5 KiB `cuMemcpyHtoD` transfer instead of three.
        d_q_packed: u64,
        q_cap_dim: usize,
    }

    /// Persistent GPU-resident cache for packed TurboQuant keys so repeated decode queries
    /// upload ONLY the tiny rotated query tiles (`[q_polar | q_qjl]`).
    struct CachedGpuTurboQuant {
        fingerprint: u64,
        precision: TurboQuantPrecision,
        num_keys: usize,
        n_tiles: usize,
        code_stride: usize,
        d_codes: u64,
        d_rms: u64,
        d_qjl_res_norm: u64,
        d_qjl_signs: u64,
        d_out_scores: u64,
        d_q_packed: u64,
    }

    /// Live NVIDIA CUDA Driver API scorer for HorizonKV `qbox.ptx` (QBox + TurboQuant).
    pub struct CudaQBoxScorer {
        api: CuApi,
        device: i32,
        ctx: usize,
        module: usize,
        fn_decode: usize,
        fn_prefill: usize,
        fn_tq_polar3: usize,
        fn_tq_polar4: usize,
        d_lut_3bit: u64,
        d_lut_4bit: u64,
        pub device_name: String,
        pub parity_verified: bool,
        cache: Option<CachedGpuBoxes>,
        tq_cache: Option<CachedGpuTurboQuant>,
    }

    // SAFETY: Exclusively owned behind a Mutex when shared; all CUDA calls push/pop the retained primary context.
    unsafe impl Send for CudaQBoxScorer {}

    impl CudaQBoxScorer {
        pub fn open_default() -> Result<Self, String> {
            let api = CuApi::load()?;
            let mut count = 0i32;
            let mut device = 0i32;
            let mut ctx = 0usize;
            let mut name_buf = [0u8; 256];
            // SAFETY: Standard CUDA driver initialization and device query.
            unsafe {
                ok((api.init)(0), "cuInit")?;
                ok((api.device_count)(&mut count), "cuDeviceGetCount")?;
                if count <= 0 {
                    return Err("No CUDA devices present".into());
                }
                ok((api.device_get)(&mut device, 0), "cuDeviceGet")?;
                ok(
                    (api.device_name)(name_buf.as_mut_ptr(), name_buf.len() as i32, device),
                    "cuDeviceGetName",
                )?;
                ok((api.ctx_retain)(&mut ctx, device), "cuDevicePrimaryCtxRetain")?;
            }

            let device_name = String::from_utf8_lossy(&name_buf)
                .trim_end_matches('\0')
                .trim()
                .to_string();

            let mut scorer = Self {
                api,
                device,
                ctx,
                module: 0,
                fn_decode: 0,
                fn_prefill: 0,
                fn_tq_polar3: 0,
                fn_tq_polar4: 0,
                d_lut_3bit: 0,
                d_lut_4bit: 0,
                device_name,
                parity_verified: false,
                cache: None,
                tq_cache: None,
            };

            {
                let _g = scorer.bind()?;
                let ptx = CString::new(QBOX_CUDA_PTX_SRC)
                    .map_err(|_| "Embedded qbox.ptx contained NUL byte".to_string())?;
                // SAFETY: Valid NUL-terminated PTX source loaded into bound primary context.
                unsafe {
                    ok(
                        (scorer.api.module_load)(&mut scorer.module, ptx.as_ptr().cast()),
                        "cuModuleLoadData(qbox.ptx)",
                    )?;
                    ok(
                        (scorer.api.module_get_fn)(
                            &mut scorer.fn_decode,
                            scorer.module,
                            c"qbox_score_decode".as_ptr().cast(),
                        ),
                        "find qbox_score_decode",
                    )?;
                    ok(
                        (scorer.api.module_get_fn)(
                            &mut scorer.fn_prefill,
                            scorer.module,
                            c"qbox_score_prefill".as_ptr().cast(),
                        ),
                        "find qbox_score_prefill",
                    )?;
                    ok(
                        (scorer.api.module_get_fn)(
                            &mut scorer.fn_tq_polar3,
                            scorer.module,
                            c"turboquant_score_polar3".as_ptr().cast(),
                        ),
                        "find turboquant_score_polar3",
                    )?;
                    ok(
                        (scorer.api.module_get_fn)(
                            &mut scorer.fn_tq_polar4,
                            scorer.module,
                            c"turboquant_score_polar4".as_ptr().cast(),
                        ),
                        "find turboquant_score_polar4",
                    )?;
                }
                scorer.d_lut_3bit = scorer.alloc_dev(size_of_val(&LLOYD_MAX_3BIT))?;
                scorer.upload_raw(
                    scorer.d_lut_3bit,
                    LLOYD_MAX_3BIT.as_ptr().cast(),
                    size_of_val(&LLOYD_MAX_3BIT),
                )?;
                scorer.d_lut_4bit = scorer.alloc_dev(size_of_val(&LLOYD_MAX_4BIT))?;
                scorer.upload_raw(
                    scorer.d_lut_4bit,
                    LLOYD_MAX_4BIT.as_ptr().cast(),
                    size_of_val(&LLOYD_MAX_4BIT),
                )?;
            }

            // Mandatory live GPU parity gate before admission: compare CUDA PTX against CPU reference!
            scorer.verify_live_gpu_parity()?;
            scorer.parity_verified = true;
            Ok(scorer)
        }

        fn bind(&self) -> Result<CtxGuard, String> {
            // SAFETY: `self.ctx` is retained for the lifetime of `self`.
            ok(unsafe { (self.api.ctx_push)(self.ctx) }, "cuCtxPushCurrent")?;
            Ok(CtxGuard {
                pop: self.api.ctx_pop,
            })
        }

        fn free_cache_locked(&mut self) {
            if let Some(c) = self.cache.take() {
                // SAFETY: All pointers were allocated with `cuMemAlloc_v2` in `self.ctx`.
                unsafe {
                    for ptr in [
                        c.d_bmin,
                        c.d_bmax,
                        c.d_scale,
                        c.d_l2_env,
                        c.d_out_ub,
                        c.d_out_mid,
                        c.d_q_packed,
                    ] {
                        if ptr != 0 {
                            let _ = (self.api.mem_free)(ptr);
                        }
                    }
                }
            }
        }

        fn alloc_dev(&self, bytes: usize) -> Result<u64, String> {
            let mut ptr = 0u64;
            let sz = bytes.max(16);
            // SAFETY: Valid bound CUDA context.
            ok(unsafe { (self.api.mem_alloc)(&mut ptr, sz) }, "cuMemAlloc")?;
            Ok(ptr)
        }

        fn upload_raw(&self, dst: u64, src: *const c_void, bytes: usize) -> Result<(), String> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: Caller guarantees `dst` has at least `bytes` device memory and `src` is valid.
            ok(
                unsafe { (self.api.memcpy_htod)(dst, src, bytes) },
                "cuMemcpyHtoD",
            )
        }

        fn download_f32(&self, src: u64, dst: &mut [f32]) -> Result<(), String> {
            if dst.is_empty() {
                return Ok(());
            }
            // SAFETY: Caller guarantees `src` has at least `size_of_val(dst)` bytes.
            ok(
                unsafe { (self.api.memcpy_dtoh)(dst.as_mut_ptr().cast(), src, size_of_val(dst)) },
                "cuMemcpyDtoH",
            )
        }

        fn compute_boxes_fingerprint(
            b_min: &[i8],
            b_max: &[i8],
            b_scale: &[f32],
            head_dim: usize,
        ) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            let mix = |acc: &mut u64, v: u64| {
                *acc ^= v;
                *acc = acc.wrapping_mul(0x0100_0000_01b3);
            };
            mix(&mut h, head_dim as u64);
            mix(&mut h, b_scale.len() as u64);
            mix(&mut h, b_min.as_ptr() as u64);
            if let Some(&first) = b_scale.first() {
                mix(&mut h, u64::from(first.to_bits()));
            }
            if let Some(&last) = b_scale.last() {
                mix(&mut h, u64::from(last.to_bits()));
            }
            if let Some(&last_lo) = b_min.last() {
                mix(&mut h, (last_lo as u8) as u64);
            }
            if let Some(&last_hi) = b_max.last() {
                mix(&mut h, (last_hi as u8) as u64);
            }
            h
        }

        fn ensure_boxes_uploaded(
            &mut self,
            b_min: &[i8],
            b_max: &[i8],
            b_scale: &[f32],
            b_l2_env: &[f32],
            head_dim: usize,
        ) -> Result<(), String> {
            let n = b_scale.len();
            let fp = Self::compute_boxes_fingerprint(b_min, b_max, b_scale, head_dim);
            if let Some(ref c) = self.cache {
                if c.fingerprint == fp && c.num_boxes == n && c.head_dim == head_dim {
                    return Ok(());
                }
            }
            self.free_cache_locked();

            let d_bmin = self.alloc_dev(b_min.len())?;
            let d_bmax = self.alloc_dev(b_max.len())?;
            let d_scale = self.alloc_dev(size_of_val(b_scale))?;
            let d_l2_env = self.alloc_dev(size_of_val(b_l2_env))?;
            let d_out_ub = self.alloc_dev(n * 4)?;
            let d_out_mid = self.alloc_dev(n * 4)?;
            let d_q_packed = self.alloc_dev(head_dim * 3 * 4)?;

            self.upload_raw(d_bmin, b_min.as_ptr().cast(), b_min.len())?;
            self.upload_raw(d_bmax, b_max.as_ptr().cast(), b_max.len())?;
            self.upload_raw(d_scale, b_scale.as_ptr().cast(), size_of_val(b_scale))?;
            self.upload_raw(d_l2_env, b_l2_env.as_ptr().cast(), size_of_val(b_l2_env))?;

            self.cache = Some(CachedGpuBoxes {
                fingerprint: fp,
                head_dim,
                num_boxes: n,
                d_bmin,
                d_bmax,
                d_scale,
                d_l2_env,
                d_out_ub,
                d_out_mid,
                d_q_packed,
                q_cap_dim: head_dim,
            });
            Ok(())
        }

        /// Execute `qbox_score_decode` on NVIDIA GPU (reusing persistent GPU box cache across queries!).
        pub fn score_decode(
            &mut self,
            q: &[f32],
            b_min: &[i8],
            b_max: &[i8],
            b_scale: &[f32],
            b_l2_env: &[f32],
            head_dim: usize,
        ) -> Result<(Vec<f32>, Vec<f32>), String> {
            let n_boxes = b_scale.len();
            if n_boxes == 0 || q.len() != head_dim {
                return Ok((Vec::new(), Vec::new()));
            }
            let _g = self.bind()?;
            self.ensure_boxes_uploaded(b_min, b_max, b_scale, b_l2_env, head_dim)?;
            let (q_pos, q_neg, q_norm) = split_decode_query(q);
            let mut margin_coeff = higham_f32_margin_coeff(head_dim) * q_norm;
            let mut dim_u32 = head_dim as u32;
            let mut nbox_u32 = n_boxes as u32;

            let Some(ref c) = self.cache else {
                return Err("CUDA QBox cache missing".into());
            };
            if c.q_cap_dim < head_dim {
                return Err("CUDA QBox query buffer under-allocated".into());
            }

            let q_stride = (head_dim * 4) as u64;
            let mut d_qpos = c.d_q_packed;
            let mut d_qneg = c.d_q_packed + q_stride;
            let mut d_qraw = c.d_q_packed + q_stride * 2;
            let mut d_bmin = c.d_bmin;
            let mut d_bmax = c.d_bmax;
            let mut d_scale = c.d_scale;
            let mut d_l2_env = c.d_l2_env;
            let mut d_out_ub = c.d_out_ub;
            let mut d_out_mid = c.d_out_mid;

            let mut q_packed = Vec::with_capacity(head_dim * 3);
            q_packed.extend_from_slice(&q_pos);
            q_packed.extend_from_slice(&q_neg);
            q_packed.extend_from_slice(q);
            self.upload_raw(d_qpos, q_packed.as_ptr().cast(), size_of_val(q_packed.as_slice()))?;

            let mut params: [Arg; 12] = [
                (&mut d_qpos as *mut u64).cast(),
                (&mut d_qneg as *mut u64).cast(),
                (&mut d_qraw as *mut u64).cast(),
                (&mut d_bmin as *mut u64).cast(),
                (&mut d_bmax as *mut u64).cast(),
                (&mut d_scale as *mut u64).cast(),
                (&mut d_l2_env as *mut u64).cast(),
                (&mut d_out_ub as *mut u64).cast(),
                (&mut d_out_mid as *mut u64).cast(),
                (&mut margin_coeff as *mut f32).cast(),
                (&mut dim_u32 as *mut u32).cast(),
                (&mut nbox_u32 as *mut u32).cast(),
            ];

            let grid_x = nbox_u32.div_ceil(4);
            // SAFETY: Valid compiled PTX kernel, valid device pointers and launch grid.
            unsafe {
                ok(
                    (self.api.launch)(
                        self.fn_decode,
                        grid_x,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        0,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ),
                    "launch qbox_score_decode",
                )?;
                ok((self.api.ctx_sync)(), "cuCtxSynchronize")?;
            }

            let mut out_ub = vec![0.0f32; n_boxes];
            let mut out_mid = vec![0.0f32; n_boxes];
            self.download_f32(d_out_ub, &mut out_ub)?;
            self.download_f32(d_out_mid, &mut out_mid)?;
            Ok((out_ub, out_mid))
        }

        /// Execute `qbox_score_prefill` (double-sided 4-term sign-zone QBox upper bound) on NVIDIA GPU.
        #[allow(clippy::too_many_arguments)]
        pub fn score_prefill(
            &mut self,
            q_lo: &[f32],
            q_hi: &[f32],
            b_min: &[i8],
            b_max: &[i8],
            b_scale: &[f32],
            b_l2_env: &[f32],
            head_dim: usize,
        ) -> Result<Vec<f32>, String> {
            let n_boxes = b_scale.len();
            if n_boxes == 0 || q_lo.len() != head_dim || q_hi.len() != head_dim {
                return Ok(Vec::new());
            }
            let _g = self.bind()?;
            self.ensure_boxes_uploaded(b_min, b_max, b_scale, b_l2_env, head_dim)?;
            let mut q_env_sq = 0.0f64;
            for (&lo, &hi) in q_lo.iter().zip(q_hi) {
                let m = f64::from(lo.abs().max(hi.abs()));
                q_env_sq += m * m;
            }
            let mut margin_coeff = higham_f32_margin_coeff(head_dim) * (q_env_sq.sqrt() as f32);
            let mut dim_u32 = head_dim as u32;
            let mut nbox_u32 = n_boxes as u32;

            let Some(ref c) = self.cache else {
                return Err("CUDA QBox cache missing".into());
            };
            let q_stride = (head_dim * 4) as u64;
            let mut d_qlo = c.d_q_packed;
            let mut d_qhi = c.d_q_packed + q_stride;
            let mut d_bmin = c.d_bmin;
            let mut d_bmax = c.d_bmax;
            let mut d_scale = c.d_scale;
            let mut d_l2_env = c.d_l2_env;
            let mut d_out_ub = c.d_out_ub;

            let mut q_packed = Vec::with_capacity(head_dim * 2);
            q_packed.extend_from_slice(q_lo);
            q_packed.extend_from_slice(q_hi);
            self.upload_raw(d_qlo, q_packed.as_ptr().cast(), size_of_val(q_packed.as_slice()))?;

            let mut params: [Arg; 10] = [
                (&mut d_qlo as *mut u64).cast(),
                (&mut d_qhi as *mut u64).cast(),
                (&mut d_bmin as *mut u64).cast(),
                (&mut d_bmax as *mut u64).cast(),
                (&mut d_scale as *mut u64).cast(),
                (&mut d_l2_env as *mut u64).cast(),
                (&mut d_out_ub as *mut u64).cast(),
                (&mut margin_coeff as *mut f32).cast(),
                (&mut dim_u32 as *mut u32).cast(),
                (&mut nbox_u32 as *mut u32).cast(),
            ];

            let grid_x = nbox_u32.div_ceil(4);
            // SAFETY: Valid compiled PTX kernel and device allocations.
            unsafe {
                ok(
                    (self.api.launch)(
                        self.fn_prefill,
                        grid_x,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        0,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ),
                    "launch qbox_score_prefill",
                )?;
                ok((self.api.ctx_sync)(), "cuCtxSynchronize")?;
            }

            let mut out_ub = vec![0.0f32; n_boxes];
            self.download_f32(d_out_ub, &mut out_ub)?;
            Ok(out_ub)
        }

        fn free_tq_cache_locked(&mut self) {
            if let Some(c) = self.tq_cache.take() {
                // SAFETY: All pointers were allocated with `cuMemAlloc_v2` in `self.ctx`.
                unsafe {
                    for ptr in [
                        c.d_codes,
                        c.d_rms,
                        c.d_qjl_res_norm,
                        c.d_qjl_signs,
                        c.d_out_scores,
                        c.d_q_packed,
                    ] {
                        if ptr != 0 {
                            let _ = (self.api.mem_free)(ptr);
                        }
                    }
                }
            }
        }

        fn compute_tq_fingerprint(keys: &PackedTurboQuantKeys) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            let mix = |acc: &mut u64, v: u64| {
                *acc ^= v;
                *acc = acc.wrapping_mul(0x0100_0000_01b3);
            };
            mix(&mut h, keys.precision as u64);
            mix(&mut h, keys.num_keys as u64);
            mix(&mut h, keys.n_tiles as u64);
            mix(&mut h, keys.code_stride as u64);
            mix(&mut h, keys.codes.as_ptr() as u64);
            if let Some(&first) = keys.rms.first() {
                mix(&mut h, u64::from(first.to_bits()));
            }
            if let Some(&mid) = keys.rms.get(keys.rms.len() / 2) {
                mix(&mut h, u64::from(mid.to_bits()));
            }
            if let Some(&last) = keys.rms.last() {
                mix(&mut h, u64::from(last.to_bits()));
            }
            if let Some(&c0) = keys.codes.first() {
                mix(&mut h, u64::from(c0));
            }
            if let Some(&c1) = keys.codes.last() {
                mix(&mut h, u64::from(c1));
            }
            if let Some(&s0) = keys.qjl_signs.first() {
                mix(&mut h, s0);
            }
            if let Some(&s1) = keys.qjl_signs.last() {
                mix(&mut h, s1);
            }
            h
        }

        fn ensure_tq_keys_uploaded(&mut self, keys: &PackedTurboQuantKeys) -> Result<(), String> {
            let fp = Self::compute_tq_fingerprint(keys);
            if let Some(ref c) = self.tq_cache {
                if c.fingerprint == fp
                    && c.precision == keys.precision
                    && c.num_keys == keys.num_keys
                    && c.n_tiles == keys.n_tiles
                    && c.code_stride == keys.code_stride
                {
                    return Ok(());
                }
            }
            self.free_tq_cache_locked();

            let d_codes = self.alloc_dev(keys.codes.len())?;
            let d_rms = self.alloc_dev(size_of_val(keys.rms.as_slice()))?;
            let d_qjl_res_norm = self.alloc_dev(size_of_val(keys.qjl_res_norm.as_slice()))?;
            let d_qjl_signs = self.alloc_dev(size_of_val(keys.qjl_signs.as_slice()))?;
            let d_out_scores = self.alloc_dev(keys.num_keys * 4)?;
            let d_q_packed = self.alloc_dev(keys.n_tiles * 64 * 2 * 4)?;

            self.upload_raw(d_codes, keys.codes.as_ptr().cast(), keys.codes.len())?;
            self.upload_raw(d_rms, keys.rms.as_ptr().cast(), size_of_val(keys.rms.as_slice()))?;
            self.upload_raw(
                d_qjl_res_norm,
                keys.qjl_res_norm.as_ptr().cast(),
                size_of_val(keys.qjl_res_norm.as_slice()),
            )?;
            self.upload_raw(
                d_qjl_signs,
                keys.qjl_signs.as_ptr().cast(),
                size_of_val(keys.qjl_signs.as_slice()),
            )?;

            self.tq_cache = Some(CachedGpuTurboQuant {
                fingerprint: fp,
                precision: keys.precision,
                num_keys: keys.num_keys,
                n_tiles: keys.n_tiles,
                code_stride: keys.code_stride,
                d_codes,
                d_rms,
                d_qjl_res_norm,
                d_qjl_signs,
                d_out_scores,
                d_q_packed,
            });
            Ok(())
        }

        /// Execute `turboquant_score_polar3` or `turboquant_score_polar4` on NVIDIA GPU
        /// (reusing persistent GPU-resident packed keys across queries!).
        pub fn score_turboquant(
            &mut self,
            pq: &TurboQuantPreparedQuery,
            keys: &PackedTurboQuantKeys,
        ) -> Result<Vec<f32>, String> {
            if keys.num_keys == 0 || keys.n_tiles == 0 {
                return Ok(Vec::new());
            }
            if pq.polar_tiles.len() < keys.n_tiles || pq.qjl_tiles.len() < keys.n_tiles {
                return Err("TurboQuant query tile count smaller than packed key tile count".into());
            }
            let _g = self.bind()?;
            self.ensure_tq_keys_uploaded(keys)?;

            let Some(ref c) = self.tq_cache else {
                return Err("CUDA TurboQuant cache missing".into());
            };
            let q_elems = keys.n_tiles * 64;
            let mut q_packed = Vec::with_capacity(q_elems * 2);
            for tile in pq.polar_tiles.iter().take(keys.n_tiles) {
                q_packed.extend_from_slice(tile);
            }
            for tile in pq.qjl_tiles.iter().take(keys.n_tiles) {
                q_packed.extend_from_slice(tile);
            }
            let q_stride = (q_elems * 4) as u64;
            let mut d_q_polar = c.d_q_packed;
            let mut d_q_qjl = c.d_q_packed + q_stride;
            let mut d_lut = if keys.precision.is_3bit() {
                self.d_lut_3bit
            } else {
                self.d_lut_4bit
            };
            let mut d_codes = c.d_codes;
            let mut d_rms = c.d_rms;
            let mut d_qjl_res_norm = c.d_qjl_res_norm;
            let mut d_qjl_signs = c.d_qjl_signs;
            let mut d_out_scores = c.d_out_scores;
            let mut has_qjl_u32 = u32::from(keys.precision.has_qjl());
            let mut n_tiles_u32 = keys.n_tiles as u32;
            let mut num_keys_u32 = keys.num_keys as u32;
            let func = if keys.precision.is_3bit() {
                self.fn_tq_polar3
            } else {
                self.fn_tq_polar4
            };

            self.upload_raw(d_q_polar, q_packed.as_ptr().cast(), size_of_val(q_packed.as_slice()))?;

            let mut params: [Arg; 11] = [
                (&mut d_q_polar as *mut u64).cast(),
                (&mut d_q_qjl as *mut u64).cast(),
                (&mut d_lut as *mut u64).cast(),
                (&mut d_codes as *mut u64).cast(),
                (&mut d_rms as *mut u64).cast(),
                (&mut d_qjl_res_norm as *mut u64).cast(),
                (&mut d_qjl_signs as *mut u64).cast(),
                (&mut d_out_scores as *mut u64).cast(),
                (&mut has_qjl_u32 as *mut u32).cast(),
                (&mut n_tiles_u32 as *mut u32).cast(),
                (&mut num_keys_u32 as *mut u32).cast(),
            ];

            let grid_x = num_keys_u32.div_ceil(4);
            // SAFETY: Valid compiled PTX kernel, valid device pointers and launch grid.
            unsafe {
                ok(
                    (self.api.launch)(
                        func,
                        grid_x,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        0,
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ),
                    "launch turboquant_score",
                )?;
                ok((self.api.ctx_sync)(), "cuCtxSynchronize")?;
            }

            let mut out_scores = vec![0.0f32; keys.num_keys];
            self.download_f32(d_out_scores, &mut out_scores)?;
            Ok(out_scores)
        }

        fn verify_live_gpu_parity(&mut self) -> Result<(), String> {
            let dim = 128usize;
            let n = 16usize;
            let q: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).sin() * 1.4).collect();
            let mut b_min = vec![0i8; n * dim];
            let mut b_max = vec![0i8; n * dim];
            let mut b_scale = vec![0.0f32; n];
            let mut b_l2_env = vec![0.0f32; n];
            for b in 0..n {
                b_scale[b] = 0.015 + (b as f32) * 0.002;
                let mut sq = 0.0f64;
                for d in 0..dim {
                    let lo = (((b * 7 + d * 3) % 90) as i32 - 60) as i8;
                    let hi = (lo as i32 + ((b + d) % 35) as i32).clamp(-127, 127) as i8;
                    b_min[b * dim + d] = lo;
                    b_max[b * dim + d] = hi;
                    let mag = f64::from(lo.unsigned_abs().max(hi.unsigned_abs())) * f64::from(b_scale[b]);
                    sq += mag * mag;
                }
                b_l2_env[b] = sq.sqrt() as f32;
            }
            let (cpu_ub, cpu_mid) =
                score_decode_boxes_cpu(&q, &b_min, &b_max, &b_scale, &b_l2_env, dim, 0, n);
            let (gpu_ub, gpu_mid) =
                self.score_decode(&q, &b_min, &b_max, &b_scale, &b_l2_env, dim)?;
            for i in 0..n {
                let d_ub = (cpu_ub[i] - gpu_ub[i]).abs();
                let d_mid = (cpu_mid[i] - gpu_mid[i]).abs();
                if !d_ub.is_finite() || d_ub > 1e-3 || !d_mid.is_finite() || d_mid > 1e-3 {
                    return Err(format!(
                        "CUDA QBox parity check failed at box {i}: ub({} vs {}) mid({} vs {})",
                        cpu_ub[i], gpu_ub[i], cpu_mid[i], gpu_mid[i]
                    ));
                }
            }
            self.free_cache_locked();

            // Mandatory live GPU TurboQuant parity gate (Polar3 + Turbo4Qjl vs CPU reference)
            let pq = TurboQuantPreparedQuery::from_query(&q);
            let raw_keys: Vec<Vec<f32>> = (0..n)
                .map(|k| {
                    (0..dim)
                        .map(|j| {
                            let v = (((k * 11 + j * 5) as f32) * 0.09).cos() * 1.1;
                            if j == 0 || j == 17 { v * 18.0 } else { v }
                        })
                        .collect()
                })
                .collect();
            for prec in [TurboQuantPrecision::Polar3, TurboQuantPrecision::Turbo4Qjl] {
                let tq_vecs: Vec<TurboQuantVector> = raw_keys
                    .iter()
                    .map(|k| TurboQuantVector::quantize(k, prec))
                    .collect();
                let packed = PackedTurboQuantKeys::from_vectors(&tq_vecs);
                let cpu_sc = packed.score_cpu(&pq);
                let gpu_sc = self.score_turboquant(&pq, &packed)?;
                for i in 0..n {
                    let diff = (cpu_sc[i] - gpu_sc[i]).abs();
                    if !diff.is_finite() || diff > 1e-3 {
                        return Err(format!(
                            "CUDA TurboQuant {prec:?} parity check failed at key {i}: cpu={} vs gpu={}",
                            cpu_sc[i], gpu_sc[i]
                        ));
                    }
                }
            }
            self.free_tq_cache_locked();
            Ok(())
        }
    }

    impl Drop for CudaQBoxScorer {
        fn drop(&mut self) {
            if let Ok(_g) = self.bind() {
                self.free_cache_locked();
                self.free_tq_cache_locked();
                // SAFETY: Unloading module and freeing static LUTs owned by `self` in its retained context.
                unsafe {
                    if self.d_lut_3bit != 0 {
                        let _ = (self.api.mem_free)(self.d_lut_3bit);
                    }
                    if self.d_lut_4bit != 0 {
                        let _ = (self.api.mem_free)(self.d_lut_4bit);
                    }
                    if self.module != 0 {
                        let _ = (self.api.module_unload)(self.module);
                    }
                }
            }
            // SAFETY: Releases the primary context retained in `open_default`.
            unsafe {
                let _ = (self.api.ctx_release)(self.device);
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod metal_qbox {
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::mem::size_of_val;

    use super::{
        higham_f32_margin_coeff, score_decode_boxes_cpu, split_decode_query, LLOYD_MAX_3BIT,
        LLOYD_MAX_4BIT, PackedTurboQuantKeys, TurboQuantPrecision, TurboQuantPreparedQuery,
        TurboQuantVector, QBOX_METAL_SHADER_SRC,
    };

    type Id = *mut c_void;
    type Sel = *const c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MtlSize {
        width: usize,
        height: usize,
        depth: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QBoxMetalParams {
        margin_coeff: f32,
        head_dim: u32,
        num_boxes: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TurboQuantMetalParams {
        has_qjl: u32,
        n_tiles: u32,
        num_keys: u32,
    }

    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
    }

    #[link(name = "Foundation", kind = "framework")]
    extern "C" {}

    #[link(name = "objc")]
    extern "C" {
        fn objc_getClass(name: *const c_char) -> Id;
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_msgSend();
        fn objc_release(obj: Id);
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    struct AutoreleasePool(*mut c_void);
    impl AutoreleasePool {
        fn new() -> Self {
            // SAFETY: Paired with `objc_autoreleasePoolPop` in `Drop`.
            Self(unsafe { objc_autoreleasePoolPush() })
        }
    }
    impl Drop for AutoreleasePool {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Pops the pool pushed by `Self::new`.
                unsafe { objc_autoreleasePoolPop(self.0) };
            }
        }
    }

    #[inline]
    fn sel(name: &CStr) -> Sel {
        // SAFETY: `CStr` guarantees a valid NUL-terminated ASCII selector string.
        unsafe { sel_registerName(name.as_ptr()) }
    }

    #[inline]
    unsafe fn msg0_id(obj: Id, s: Sel) -> Id {
        let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc_msgSend as *const ());
        f(obj, s)
    }

    #[inline]
    unsafe fn msg0_void(obj: Id, s: Sel) {
        let f: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(objc_msgSend as *const ());
        f(obj, s);
    }

    #[inline]
    unsafe fn msg0_ptr(obj: Id, s: Sel) -> *mut c_void {
        let f: unsafe extern "C" fn(Id, Sel) -> *mut c_void =
            std::mem::transmute(objc_msgSend as *const ());
        f(obj, s)
    }

    #[inline]
    unsafe fn msg0_cstr(obj: Id, s: Sel) -> *const c_char {
        let f: unsafe extern "C" fn(Id, Sel) -> *const c_char =
            std::mem::transmute(objc_msgSend as *const ());
        f(obj, s)
    }

    #[inline]
    unsafe fn msg1_id_ptr(obj: Id, s: Sel, a1: *const c_char) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, *const c_char) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        f(obj, s, a1)
    }

    #[inline]
    unsafe fn msg1_id(obj: Id, s: Sel, a1: Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        f(obj, s, a1)
    }

    #[inline]
    unsafe fn msg1_void(obj: Id, s: Sel, a1: Id) {
        let f: unsafe extern "C" fn(Id, Sel, Id) = std::mem::transmute(objc_msgSend as *const ());
        f(obj, s, a1);
    }

    #[inline]
    unsafe fn msg2_id_err(obj: Id, s: Sel, a1: Id, err: *mut Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        f(obj, s, a1, err)
    }

    #[inline]
    unsafe fn msg3_lib(obj: Id, s: Sel, src: Id, opts: Id, err: *mut Id) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        f(obj, s, src, opts, err)
    }

    #[inline]
    unsafe fn msg2_buf_len(obj: Id, s: Sel, len: usize, opts: usize) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        f(obj, s, len, opts)
    }

    #[inline]
    unsafe fn msg3_buf_bytes(obj: Id, s: Sel, bytes: *const c_void, len: usize, opts: usize) -> Id {
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        f(obj, s, bytes, len, opts)
    }

    #[inline]
    unsafe fn msg3_set_buf(obj: Id, s: Sel, buf: Id, offset: usize, idx: usize) {
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
            std::mem::transmute(objc_msgSend as *const ());
        f(obj, s, buf, offset, idx);
    }

    #[inline]
    unsafe fn msg3_set_bytes(obj: Id, s: Sel, ptr: *const c_void, len: usize, idx: usize) {
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
            std::mem::transmute(objc_msgSend as *const ());
        f(obj, s, ptr, len, idx);
    }

    #[inline]
    unsafe fn msg2_dispatch(obj: Id, s: Sel, grid: MtlSize, tg: MtlSize) {
        let f: unsafe extern "C" fn(Id, Sel, MtlSize, MtlSize) =
            std::mem::transmute(objc_msgSend as *const ());
        f(obj, s, grid, tg);
    }

    fn ns_string(s: &str) -> Result<Id, String> {
        let cstr = CString::new(s).map_err(|_| "Interior NUL in Metal NSString".to_string())?;
        // SAFETY: Valid Objective-C class & selector lookup inside active autorelease pool.
        unsafe {
            let cls = objc_getClass(c"NSString".as_ptr());
            if cls.is_null() {
                return Err("NSString class unavailable".into());
            }
            let ns = msg1_id_ptr(cls, sel(c"stringWithUTF8String:"), cstr.as_ptr());
            if ns.is_null() {
                return Err("NSString stringWithUTF8String failed".into());
            }
            Ok(ns)
        }
    }

    fn describe_ns_error(err: Id) -> String {
        if err.is_null() {
            return "unknown Metal error".into();
        }
        // SAFETY: `err` is a valid NSError* returned by Metal.
        unsafe {
            let desc = msg0_id(err, sel(c"localizedDescription"));
            if desc.is_null() {
                return "unknown Metal error".into();
            }
            let cptr = msg0_cstr(desc, sel(c"UTF8String"));
            if cptr.is_null() {
                "unknown Metal error".into()
            } else {
                CStr::from_ptr(cptr).to_string_lossy().into_owned()
            }
        }
    }

    /// Persistent Unified Memory (`MTLResourceStorageModeShared`) Level-1 box buffers.
    struct CachedMetalBoxes {
        fingerprint: u64,
        head_dim: usize,
        num_boxes: usize,
        buf_bmin: Id,
        buf_bmax: Id,
        buf_scale: Id,
        buf_l2_env: Id,
        buf_out_ub: Id,
        buf_out_mid: Id,
    }

    /// Persistent Unified Memory (`MTLResourceStorageModeShared`) packed TurboQuant key buffers.
    struct CachedMetalTurboQuant {
        fingerprint: u64,
        precision: TurboQuantPrecision,
        num_keys: usize,
        n_tiles: usize,
        code_stride: usize,
        buf_codes: Id,
        buf_rms: Id,
        buf_qjl_res_norm: Id,
        buf_qjl_signs: Id,
        buf_out_scores: Id,
        buf_q_polar: Id,
        buf_q_qjl: Id,
    }

    pub struct MetalQBoxScorer {
        device: Id,
        queue: Id,
        pipe_decode: Id,
        pipe_prefill: Id,
        pipe_tq_polar3: Id,
        pipe_tq_polar4: Id,
        buf_lut_3bit: Id,
        buf_lut_4bit: Id,
        pub device_name: String,
        pub parity_verified: bool,
        cache: Option<CachedMetalBoxes>,
        tq_cache: Option<CachedMetalTurboQuant>,
    }

    // SAFETY: Metal device/queue/pipeline objects are thread-safe per Apple Metal documentation;
    // all mutable cache access is guarded by `&mut self`.
    unsafe impl Send for MetalQBoxScorer {}

    impl MetalQBoxScorer {
        pub fn open_default() -> Result<Self, String> {
            let _pool = AutoreleasePool::new();
            // SAFETY: Standard Apple Metal runtime initialization and shader compilation.
            let (
                device,
                queue,
                pipe_decode,
                pipe_prefill,
                pipe_tq_polar3,
                pipe_tq_polar4,
                buf_lut_3bit,
                buf_lut_4bit,
                device_name,
            ) = unsafe {
                let device = MTLCreateSystemDefaultDevice();
                if device.is_null() {
                    return Err("No Apple Metal GPU device found".into());
                }
                let name_ns = msg0_id(device, sel(c"name"));
                let device_name = if !name_ns.is_null() {
                    let p = msg0_cstr(name_ns, sel(c"UTF8String"));
                    if p.is_null() {
                        "Apple Silicon Metal".to_string()
                    } else {
                        CStr::from_ptr(p).to_string_lossy().into_owned()
                    }
                } else {
                    "Apple Silicon Metal".to_string()
                };

                let src_ns = match ns_string(QBOX_METAL_SHADER_SRC) {
                    Ok(v) => v,
                    Err(e) => {
                        objc_release(device);
                        return Err(e);
                    }
                };
                let mut err: Id = std::ptr::null_mut();
                let library = msg3_lib(
                    device,
                    sel(c"newLibraryWithSource:options:error:"),
                    src_ns,
                    std::ptr::null_mut(),
                    &mut err,
                );
                if library.is_null() {
                    let msg = describe_ns_error(err);
                    objc_release(device);
                    return Err(format!("Metal MSL compile failed: {msg}"));
                }

                let fn_dec = msg1_id(library, sel(c"newFunctionWithName:"), ns_string("qbox_score_decode_metal")?);
                let fn_pre = msg1_id(library, sel(c"newFunctionWithName:"), ns_string("qbox_score_prefill_metal")?);
                let fn_tq3 = msg1_id(library, sel(c"newFunctionWithName:"), ns_string("turboquant_score_polar3_metal")?);
                let fn_tq4 = msg1_id(library, sel(c"newFunctionWithName:"), ns_string("turboquant_score_polar4_metal")?);
                if fn_dec.is_null() || fn_pre.is_null() || fn_tq3.is_null() || fn_tq4.is_null() {
                    for f in [fn_dec, fn_pre, fn_tq3, fn_tq4] {
                        if !f.is_null() {
                            objc_release(f);
                        }
                    }
                    objc_release(library);
                    objc_release(device);
                    return Err("Missing Metal QBox/TurboQuant kernel entry points".into());
                }

                let s_pipe = sel(c"newComputePipelineStateWithFunction:error:");
                let mut err_dec: Id = std::ptr::null_mut();
                let pipe_decode = msg2_id_err(device, s_pipe, fn_dec, &mut err_dec);
                let mut err_pre: Id = std::ptr::null_mut();
                let pipe_prefill = msg2_id_err(device, s_pipe, fn_pre, &mut err_pre);
                let mut err_tq3: Id = std::ptr::null_mut();
                let pipe_tq_polar3 = msg2_id_err(device, s_pipe, fn_tq3, &mut err_tq3);
                let mut err_tq4: Id = std::ptr::null_mut();
                let pipe_tq_polar4 = msg2_id_err(device, s_pipe, fn_tq4, &mut err_tq4);
                objc_release(fn_dec);
                objc_release(fn_pre);
                objc_release(fn_tq3);
                objc_release(fn_tq4);
                objc_release(library);

                if pipe_decode.is_null()
                    || pipe_prefill.is_null()
                    || pipe_tq_polar3.is_null()
                    || pipe_tq_polar4.is_null()
                {
                    let msg = if pipe_decode.is_null() {
                        describe_ns_error(err_dec)
                    } else if pipe_prefill.is_null() {
                        describe_ns_error(err_pre)
                    } else if pipe_tq_polar3.is_null() {
                        describe_ns_error(err_tq3)
                    } else {
                        describe_ns_error(err_tq4)
                    };
                    for p in [pipe_decode, pipe_prefill, pipe_tq_polar3, pipe_tq_polar4] {
                        if !p.is_null() {
                            objc_release(p);
                        }
                    }
                    objc_release(device);
                    return Err(format!("Metal compute pipeline creation failed: {msg}"));
                }

                let s_bytes = sel(c"newBufferWithBytes:length:options:");
                let buf_lut_3bit = msg3_buf_bytes(
                    device,
                    s_bytes,
                    LLOYD_MAX_3BIT.as_ptr().cast(),
                    size_of_val(&LLOYD_MAX_3BIT),
                    0,
                );
                let buf_lut_4bit = msg3_buf_bytes(
                    device,
                    s_bytes,
                    LLOYD_MAX_4BIT.as_ptr().cast(),
                    size_of_val(&LLOYD_MAX_4BIT),
                    0,
                );
                let queue = msg0_id(device, sel(c"newCommandQueue"));
                if queue.is_null() || buf_lut_3bit.is_null() || buf_lut_4bit.is_null() {
                    for obj in [
                        queue,
                        buf_lut_3bit,
                        buf_lut_4bit,
                        pipe_decode,
                        pipe_prefill,
                        pipe_tq_polar3,
                        pipe_tq_polar4,
                        device,
                    ] {
                        if !obj.is_null() {
                            objc_release(obj);
                        }
                    }
                    return Err("Metal command queue or LUT allocation failed".into());
                }

                (
                    device,
                    queue,
                    pipe_decode,
                    pipe_prefill,
                    pipe_tq_polar3,
                    pipe_tq_polar4,
                    buf_lut_3bit,
                    buf_lut_4bit,
                    device_name,
                )
            };

            let mut scorer = Self {
                device,
                queue,
                pipe_decode,
                pipe_prefill,
                pipe_tq_polar3,
                pipe_tq_polar4,
                buf_lut_3bit,
                buf_lut_4bit,
                device_name,
                parity_verified: false,
                cache: None,
                tq_cache: None,
            };
            scorer.verify_live_gpu_parity()?;
            scorer.parity_verified = true;
            Ok(scorer)
        }

        fn free_cache(&mut self) {
            if let Some(c) = self.cache.take() {
                // SAFETY: Releases retained `MTLBuffer` objects owned by `self`.
                unsafe {
                    for b in [
                        c.buf_bmin,
                        c.buf_bmax,
                        c.buf_scale,
                        c.buf_l2_env,
                        c.buf_out_ub,
                        c.buf_out_mid,
                    ] {
                        if !b.is_null() {
                            objc_release(b);
                        }
                    }
                }
            }
        }

        fn fingerprint_boxes(b_min: &[i8], b_max: &[i8], b_scale: &[f32], head_dim: usize) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            let mix = |h: &mut u64, v: u64| {
                *h ^= v;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            };
            mix(&mut h, b_scale.len() as u64);
            mix(&mut h, head_dim as u64);
            if let Some(&first) = b_scale.first() {
                mix(&mut h, u64::from(first.to_bits()));
            }
            if let Some(&last) = b_scale.last() {
                mix(&mut h, u64::from(last.to_bits()));
            }
            if let Some(&mid) = b_scale.get(b_scale.len() / 2) {
                mix(&mut h, u64::from(mid.to_bits()));
            }
            if let Some(&b0) = b_min.first() {
                mix(&mut h, b0 as u8 as u64);
            }
            if let Some(&b1) = b_max.last() {
                mix(&mut h, b1 as u8 as u64);
            }
            h
        }

        fn ensure_boxes_uploaded(
            &mut self,
            b_min: &[i8],
            b_max: &[i8],
            b_scale: &[f32],
            b_l2_env: &[f32],
            head_dim: usize,
        ) -> Result<(), String> {
            let n = b_scale.len();
            let fp = Self::fingerprint_boxes(b_min, b_max, b_scale, head_dim);
            if let Some(ref c) = self.cache {
                if c.fingerprint == fp && c.head_dim == head_dim && c.num_boxes == n {
                    return Ok(());
                }
            }
            self.free_cache();
            // MTLResourceStorageModeShared = 0 (zero-copy CPU+GPU unified memory on Apple Silicon).
            let s_bytes = sel(c"newBufferWithBytes:length:options:");
            let s_len = sel(c"newBufferWithLength:options:");
            // SAFETY: Valid non-empty slices and live MTLDevice.
            unsafe {
                let buf_bmin = msg3_buf_bytes(self.device, s_bytes, b_min.as_ptr().cast(), b_min.len(), 0);
                let buf_bmax = msg3_buf_bytes(self.device, s_bytes, b_max.as_ptr().cast(), b_max.len(), 0);
                let buf_scale =
                    msg3_buf_bytes(self.device, s_bytes, b_scale.as_ptr().cast(), size_of_val(b_scale), 0);
                let buf_l2_env = msg3_buf_bytes(
                    self.device,
                    s_bytes,
                    b_l2_env.as_ptr().cast(),
                    size_of_val(b_l2_env),
                    0,
                );
                let buf_out_ub = msg2_buf_len(self.device, s_len, n * 4, 0);
                let buf_out_mid = msg2_buf_len(self.device, s_len, n * 4, 0);
                if buf_bmin.is_null()
                    || buf_bmax.is_null()
                    || buf_scale.is_null()
                    || buf_l2_env.is_null()
                    || buf_out_ub.is_null()
                    || buf_out_mid.is_null()
                {
                    for b in [buf_bmin, buf_bmax, buf_scale, buf_l2_env, buf_out_ub, buf_out_mid] {
                        if !b.is_null() {
                            objc_release(b);
                        }
                    }
                    return Err("Metal Unified Memory buffer allocation failed".into());
                }
                self.cache = Some(CachedMetalBoxes {
                    fingerprint: fp,
                    head_dim,
                    num_boxes: n,
                    buf_bmin,
                    buf_bmax,
                    buf_scale,
                    buf_l2_env,
                    buf_out_ub,
                    buf_out_mid,
                });
            }
            Ok(())
        }

        pub fn score_decode(
            &mut self,
            q: &[f32],
            b_min: &[i8],
            b_max: &[i8],
            b_scale: &[f32],
            b_l2_env: &[f32],
            head_dim: usize,
        ) -> Result<(Vec<f32>, Vec<f32>), String> {
            let n_boxes = b_scale.len();
            if n_boxes == 0 || q.len() != head_dim {
                return Ok((Vec::new(), Vec::new()));
            }
            let _pool = AutoreleasePool::new();
            self.ensure_boxes_uploaded(b_min, b_max, b_scale, b_l2_env, head_dim)?;
            let (q_pos, q_neg, q_norm) = split_decode_query(q);
            let params = QBoxMetalParams {
                margin_coeff: higham_f32_margin_coeff(head_dim) * q_norm,
                head_dim: head_dim as u32,
                num_boxes: n_boxes as u32,
            };
            let Some(ref c) = self.cache else {
                return Err("Metal QBox cache missing".into());
            };
            let grid = MtlSize {
                width: n_boxes.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 128,
                height: 1,
                depth: 1,
            };

            // SAFETY: Valid Metal command queue, compute pipeline, and Unified Memory buffers.
            unsafe {
                let cmd = msg0_id(self.queue, sel(c"commandBuffer"));
                if cmd.is_null() {
                    return Err("Metal commandBuffer allocation failed".into());
                }
                let enc = msg0_id(cmd, sel(c"computeCommandEncoder"));
                if enc.is_null() {
                    return Err("Metal computeCommandEncoder creation failed".into());
                }
                msg1_void(enc, sel(c"setComputePipelineState:"), self.pipe_decode);
                let s_set_bytes = sel(c"setBytes:length:atIndex:");
                let s_set_buf = sel(c"setBuffer:offset:atIndex:");
                msg3_set_bytes(enc, s_set_bytes, q_pos.as_ptr().cast(), size_of_val(q_pos.as_slice()), 0);
                msg3_set_bytes(enc, s_set_bytes, q_neg.as_ptr().cast(), size_of_val(q_neg.as_slice()), 1);
                msg3_set_bytes(enc, s_set_bytes, q.as_ptr().cast(), size_of_val(q), 2);
                msg3_set_buf(enc, s_set_buf, c.buf_bmin, 0, 3);
                msg3_set_buf(enc, s_set_buf, c.buf_bmax, 0, 4);
                msg3_set_buf(enc, s_set_buf, c.buf_scale, 0, 5);
                msg3_set_buf(enc, s_set_buf, c.buf_l2_env, 0, 6);
                msg3_set_buf(enc, s_set_buf, c.buf_out_ub, 0, 7);
                msg3_set_buf(enc, s_set_buf, c.buf_out_mid, 0, 8);
                msg3_set_bytes(
                    enc,
                    s_set_bytes,
                    (&params as *const QBoxMetalParams).cast(),
                    std::mem::size_of::<QBoxMetalParams>(),
                    9,
                );
                msg2_dispatch(enc, sel(c"dispatchThreadgroups:threadsPerThreadgroup:"), grid, tg);
                msg0_void(enc, sel(c"endEncoding"));
                msg0_void(cmd, sel(c"commit"));
                msg0_void(cmd, sel(c"waitUntilCompleted"));

                let ub_ptr = msg0_ptr(c.buf_out_ub, sel(c"contents")).cast::<f32>();
                let mid_ptr = msg0_ptr(c.buf_out_mid, sel(c"contents")).cast::<f32>();
                if ub_ptr.is_null() || mid_ptr.is_null() {
                    return Err("Metal output contents pointer null".into());
                }
                let out_ub = std::slice::from_raw_parts(ub_ptr, n_boxes).to_vec();
                let out_mid = std::slice::from_raw_parts(mid_ptr, n_boxes).to_vec();
                Ok((out_ub, out_mid))
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub fn score_prefill(
            &mut self,
            q_lo: &[f32],
            q_hi: &[f32],
            b_min: &[i8],
            b_max: &[i8],
            b_scale: &[f32],
            b_l2_env: &[f32],
            head_dim: usize,
        ) -> Result<Vec<f32>, String> {
            let n_boxes = b_scale.len();
            if n_boxes == 0 || q_lo.len() != head_dim || q_hi.len() != head_dim {
                return Ok(Vec::new());
            }
            let _pool = AutoreleasePool::new();
            self.ensure_boxes_uploaded(b_min, b_max, b_scale, b_l2_env, head_dim)?;
            let mut q_env_sq = 0.0f64;
            for (&lo, &hi) in q_lo.iter().zip(q_hi) {
                let m = f64::from(lo.abs().max(hi.abs()));
                q_env_sq += m * m;
            }
            let params = QBoxMetalParams {
                margin_coeff: higham_f32_margin_coeff(head_dim) * (q_env_sq.sqrt() as f32),
                head_dim: head_dim as u32,
                num_boxes: n_boxes as u32,
            };
            let Some(ref c) = self.cache else {
                return Err("Metal QBox cache missing".into());
            };
            let grid = MtlSize {
                width: n_boxes.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 128,
                height: 1,
                depth: 1,
            };

            // SAFETY: Valid Metal command queue, compute pipeline, and Unified Memory buffers.
            unsafe {
                let cmd = msg0_id(self.queue, sel(c"commandBuffer"));
                if cmd.is_null() {
                    return Err("Metal commandBuffer allocation failed".into());
                }
                let enc = msg0_id(cmd, sel(c"computeCommandEncoder"));
                if enc.is_null() {
                    return Err("Metal computeCommandEncoder creation failed".into());
                }
                msg1_void(enc, sel(c"setComputePipelineState:"), self.pipe_prefill);
                let s_set_bytes = sel(c"setBytes:length:atIndex:");
                let s_set_buf = sel(c"setBuffer:offset:atIndex:");
                msg3_set_bytes(enc, s_set_bytes, q_lo.as_ptr().cast(), size_of_val(q_lo), 0);
                msg3_set_bytes(enc, s_set_bytes, q_hi.as_ptr().cast(), size_of_val(q_hi), 1);
                msg3_set_buf(enc, s_set_buf, c.buf_bmin, 0, 2);
                msg3_set_buf(enc, s_set_buf, c.buf_bmax, 0, 3);
                msg3_set_buf(enc, s_set_buf, c.buf_scale, 0, 4);
                msg3_set_buf(enc, s_set_buf, c.buf_l2_env, 0, 5);
                msg3_set_buf(enc, s_set_buf, c.buf_out_ub, 0, 6);
                msg3_set_bytes(
                    enc,
                    s_set_bytes,
                    (&params as *const QBoxMetalParams).cast(),
                    std::mem::size_of::<QBoxMetalParams>(),
                    7,
                );
                msg2_dispatch(enc, sel(c"dispatchThreadgroups:threadsPerThreadgroup:"), grid, tg);
                msg0_void(enc, sel(c"endEncoding"));
                msg0_void(cmd, sel(c"commit"));
                msg0_void(cmd, sel(c"waitUntilCompleted"));

                let ub_ptr = msg0_ptr(c.buf_out_ub, sel(c"contents")).cast::<f32>();
                if ub_ptr.is_null() {
                    return Err("Metal prefill output contents pointer null".into());
                }
                Ok(std::slice::from_raw_parts(ub_ptr, n_boxes).to_vec())
            }
        }

        fn free_tq_cache(&mut self) {
            if let Some(c) = self.tq_cache.take() {
                // SAFETY: Releases retained `MTLBuffer` objects owned by `self`.
                unsafe {
                    for b in [
                        c.buf_codes,
                        c.buf_rms,
                        c.buf_qjl_res_norm,
                        c.buf_qjl_signs,
                        c.buf_out_scores,
                        c.buf_q_polar,
                        c.buf_q_qjl,
                    ] {
                        if !b.is_null() {
                            objc_release(b);
                        }
                    }
                }
            }
        }

        fn fingerprint_tq_keys(keys: &PackedTurboQuantKeys) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            let mix = |h: &mut u64, v: u64| {
                *h ^= v;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            };
            mix(&mut h, keys.precision as u64);
            mix(&mut h, keys.num_keys as u64);
            mix(&mut h, keys.n_tiles as u64);
            mix(&mut h, keys.code_stride as u64);
            mix(&mut h, keys.codes.as_ptr() as u64);
            if let Some(&first) = keys.rms.first() {
                mix(&mut h, u64::from(first.to_bits()));
            }
            if let Some(&mid) = keys.rms.get(keys.rms.len() / 2) {
                mix(&mut h, u64::from(mid.to_bits()));
            }
            if let Some(&last) = keys.rms.last() {
                mix(&mut h, u64::from(last.to_bits()));
            }
            if let Some(&c0) = keys.codes.first() {
                mix(&mut h, u64::from(c0));
            }
            if let Some(&c1) = keys.codes.last() {
                mix(&mut h, u64::from(c1));
            }
            if let Some(&s0) = keys.qjl_signs.first() {
                mix(&mut h, s0);
            }
            if let Some(&s1) = keys.qjl_signs.last() {
                mix(&mut h, s1);
            }
            h
        }

        fn ensure_tq_keys_uploaded(&mut self, keys: &PackedTurboQuantKeys) -> Result<(), String> {
            let fp = Self::fingerprint_tq_keys(keys);
            if let Some(ref c) = self.tq_cache {
                if c.fingerprint == fp
                    && c.precision == keys.precision
                    && c.num_keys == keys.num_keys
                    && c.n_tiles == keys.n_tiles
                    && c.code_stride == keys.code_stride
                {
                    return Ok(());
                }
            }
            self.free_tq_cache();
            let s_bytes = sel(c"newBufferWithBytes:length:options:");
            let s_len = sel(c"newBufferWithLength:options:");
            let q_bytes = (keys.n_tiles * 64 * 4).max(16);
            // SAFETY: Valid non-empty slices and live MTLDevice.
            unsafe {
                let buf_codes =
                    msg3_buf_bytes(self.device, s_bytes, keys.codes.as_ptr().cast(), keys.codes.len().max(16), 0);
                let buf_rms = msg3_buf_bytes(
                    self.device,
                    s_bytes,
                    keys.rms.as_ptr().cast(),
                    size_of_val(keys.rms.as_slice()).max(16),
                    0,
                );
                let buf_qjl_res_norm = msg3_buf_bytes(
                    self.device,
                    s_bytes,
                    keys.qjl_res_norm.as_ptr().cast(),
                    size_of_val(keys.qjl_res_norm.as_slice()).max(16),
                    0,
                );
                let buf_qjl_signs = msg3_buf_bytes(
                    self.device,
                    s_bytes,
                    keys.qjl_signs.as_ptr().cast(),
                    size_of_val(keys.qjl_signs.as_slice()).max(16),
                    0,
                );
                let buf_out_scores = msg2_buf_len(self.device, s_len, (keys.num_keys * 4).max(16), 0);
                let buf_q_polar = msg2_buf_len(self.device, s_len, q_bytes, 0);
                let buf_q_qjl = msg2_buf_len(self.device, s_len, q_bytes, 0);
                if buf_codes.is_null()
                    || buf_rms.is_null()
                    || buf_qjl_res_norm.is_null()
                    || buf_qjl_signs.is_null()
                    || buf_out_scores.is_null()
                    || buf_q_polar.is_null()
                    || buf_q_qjl.is_null()
                {
                    for b in [
                        buf_codes,
                        buf_rms,
                        buf_qjl_res_norm,
                        buf_qjl_signs,
                        buf_out_scores,
                        buf_q_polar,
                        buf_q_qjl,
                    ] {
                        if !b.is_null() {
                            objc_release(b);
                        }
                    }
                    return Err("Metal TurboQuant Unified Memory buffer allocation failed".into());
                }
                self.tq_cache = Some(CachedMetalTurboQuant {
                    fingerprint: fp,
                    precision: keys.precision,
                    num_keys: keys.num_keys,
                    n_tiles: keys.n_tiles,
                    code_stride: keys.code_stride,
                    buf_codes,
                    buf_rms,
                    buf_qjl_res_norm,
                    buf_qjl_signs,
                    buf_out_scores,
                    buf_q_polar,
                    buf_q_qjl,
                });
            }
            Ok(())
        }

        pub fn score_turboquant(
            &mut self,
            pq: &TurboQuantPreparedQuery,
            keys: &PackedTurboQuantKeys,
        ) -> Result<Vec<f32>, String> {
            if keys.num_keys == 0 || keys.n_tiles == 0 {
                return Ok(Vec::new());
            }
            if pq.polar_tiles.len() < keys.n_tiles || pq.qjl_tiles.len() < keys.n_tiles {
                return Err("Metal TurboQuant query tile count smaller than key tile count".into());
            }
            let _pool = AutoreleasePool::new();
            self.ensure_tq_keys_uploaded(keys)?;
            let Some(ref c) = self.tq_cache else {
                return Err("Metal TurboQuant cache missing".into());
            };
            let params = TurboQuantMetalParams {
                has_qjl: u32::from(keys.precision.has_qjl()),
                n_tiles: keys.n_tiles as u32,
                num_keys: keys.num_keys as u32,
            };
            let grid = MtlSize {
                width: keys.num_keys.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 128,
                height: 1,
                depth: 1,
            };
            let pipe = if keys.precision.is_3bit() {
                self.pipe_tq_polar3
            } else {
                self.pipe_tq_polar4
            };
            let buf_lut = if keys.precision.is_3bit() {
                self.buf_lut_3bit
            } else {
                self.buf_lut_4bit
            };

            // SAFETY: Valid Metal command queue, pipeline, and shared Unified Memory buffers.
            unsafe {
                let qp_ptr = msg0_ptr(c.buf_q_polar, sel(c"contents")).cast::<f32>();
                let qq_ptr = msg0_ptr(c.buf_q_qjl, sel(c"contents")).cast::<f32>();
                if qp_ptr.is_null() || qq_ptr.is_null() {
                    return Err("Metal TurboQuant query contents pointer null".into());
                }
                for t in 0..keys.n_tiles {
                    std::ptr::copy_nonoverlapping(
                        pq.polar_tiles[t].as_ptr(),
                        qp_ptr.add(t * 64),
                        64,
                    );
                    std::ptr::copy_nonoverlapping(
                        pq.qjl_tiles[t].as_ptr(),
                        qq_ptr.add(t * 64),
                        64,
                    );
                }

                let cmd = msg0_id(self.queue, sel(c"commandBuffer"));
                if cmd.is_null() {
                    return Err("Metal commandBuffer allocation failed".into());
                }
                let enc = msg0_id(cmd, sel(c"computeCommandEncoder"));
                if enc.is_null() {
                    return Err("Metal computeCommandEncoder creation failed".into());
                }
                msg1_void(enc, sel(c"setComputePipelineState:"), pipe);
                let s_set_bytes = sel(c"setBytes:length:atIndex:");
                let s_set_buf = sel(c"setBuffer:offset:atIndex:");
                msg3_set_buf(enc, s_set_buf, c.buf_q_polar, 0, 0);
                msg3_set_buf(enc, s_set_buf, c.buf_q_qjl, 0, 1);
                msg3_set_buf(enc, s_set_buf, buf_lut, 0, 2);
                msg3_set_buf(enc, s_set_buf, c.buf_codes, 0, 3);
                msg3_set_buf(enc, s_set_buf, c.buf_rms, 0, 4);
                msg3_set_buf(enc, s_set_buf, c.buf_qjl_res_norm, 0, 5);
                msg3_set_buf(enc, s_set_buf, c.buf_qjl_signs, 0, 6);
                msg3_set_buf(enc, s_set_buf, c.buf_out_scores, 0, 7);
                msg3_set_bytes(
                    enc,
                    s_set_bytes,
                    (&params as *const TurboQuantMetalParams).cast(),
                    std::mem::size_of::<TurboQuantMetalParams>(),
                    8,
                );
                msg2_dispatch(enc, sel(c"dispatchThreadgroups:threadsPerThreadgroup:"), grid, tg);
                msg0_void(enc, sel(c"endEncoding"));
                msg0_void(cmd, sel(c"commit"));
                msg0_void(cmd, sel(c"waitUntilCompleted"));

                let out_ptr = msg0_ptr(c.buf_out_scores, sel(c"contents")).cast::<f32>();
                if out_ptr.is_null() {
                    return Err("Metal TurboQuant output contents pointer null".into());
                }
                Ok(std::slice::from_raw_parts(out_ptr, keys.num_keys).to_vec())
            }
        }

        fn verify_live_gpu_parity(&mut self) -> Result<(), String> {
            let dim = 128usize;
            let n = 16usize;
            let q: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).sin() * 1.4).collect();
            let mut b_min = vec![0i8; n * dim];
            let mut b_max = vec![0i8; n * dim];
            let mut b_scale = vec![0.0f32; n];
            let mut b_l2_env = vec![0.0f32; n];
            for b in 0..n {
                b_scale[b] = 0.015 + (b as f32) * 0.002;
                let mut sq = 0.0f64;
                for d in 0..dim {
                    let lo = (((b * 7 + d * 3) % 90) as i32 - 60) as i8;
                    let hi = (lo as i32 + ((b + d) % 35) as i32).clamp(-127, 127) as i8;
                    b_min[b * dim + d] = lo;
                    b_max[b * dim + d] = hi;
                    let mag =
                        f64::from(lo.unsigned_abs().max(hi.unsigned_abs())) * f64::from(b_scale[b]);
                    sq += mag * mag;
                }
                b_l2_env[b] = sq.sqrt() as f32;
            }
            let (cpu_ub, cpu_mid) =
                score_decode_boxes_cpu(&q, &b_min, &b_max, &b_scale, &b_l2_env, dim, 0, n);
            let (gpu_ub, gpu_mid) =
                self.score_decode(&q, &b_min, &b_max, &b_scale, &b_l2_env, dim)?;
            for i in 0..n {
                let d_ub = (cpu_ub[i] - gpu_ub[i]).abs();
                let d_mid = (cpu_mid[i] - gpu_mid[i]).abs();
                if !d_ub.is_finite() || d_ub > 1e-3 || !d_mid.is_finite() || d_mid > 1e-3 {
                    return Err(format!(
                        "Metal QBox parity check failed at box {i}: ub({} vs {}) mid({} vs {})",
                        cpu_ub[i], gpu_ub[i], cpu_mid[i], gpu_mid[i]
                    ));
                }
            }
            self.free_cache();

            // Mandatory live Metal GPU TurboQuant parity gate (Polar3 + Turbo4Qjl vs CPU reference)
            let pq = TurboQuantPreparedQuery::from_query(&q);
            let raw_keys: Vec<Vec<f32>> = (0..n)
                .map(|k| {
                    (0..dim)
                        .map(|j| {
                            let v = (((k * 11 + j * 5) as f32) * 0.09).cos() * 1.1;
                            if j == 0 || j == 17 { v * 18.0 } else { v }
                        })
                        .collect()
                })
                .collect();
            for prec in [TurboQuantPrecision::Polar3, TurboQuantPrecision::Turbo4Qjl] {
                let tq_vecs: Vec<TurboQuantVector> = raw_keys
                    .iter()
                    .map(|k| TurboQuantVector::quantize(k, prec))
                    .collect();
                let packed = PackedTurboQuantKeys::from_vectors(&tq_vecs);
                let cpu_sc = packed.score_cpu(&pq);
                let gpu_sc = self.score_turboquant(&pq, &packed)?;
                for i in 0..n {
                    let diff = (cpu_sc[i] - gpu_sc[i]).abs();
                    if !diff.is_finite() || diff > 1e-3 {
                        return Err(format!(
                            "Metal TurboQuant {prec:?} parity check failed at key {i}: cpu={} vs gpu={}",
                            cpu_sc[i], gpu_sc[i]
                        ));
                    }
                }
            }
            self.free_tq_cache();
            Ok(())
        }
    }

    impl Drop for MetalQBoxScorer {
        fn drop(&mut self) {
            self.free_cache();
            self.free_tq_cache();
            // SAFETY: Releases retained Metal pipelines, LUT buffers, queue, and device owned by `self`.
            unsafe {
                for obj in [
                    self.buf_lut_3bit,
                    self.buf_lut_4bit,
                    self.pipe_tq_polar3,
                    self.pipe_tq_polar4,
                    self.pipe_decode,
                    self.pipe_prefill,
                    self.queue,
                    self.device,
                ] {
                    if !obj.is_null() {
                        objc_release(obj);
                    }
                }
            }
        }
    }
}

/// Unified runtime accelerator wrapper for HorizonKV `QBox` scoring across Windows, Linux, and macOS.
pub struct HorizonQBoxAccelerator {
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "windows", target_os = "linux")
    ))]
    cuda: Option<cuda_qbox::CudaQBoxScorer>,
    #[cfg(target_os = "macos")]
    metal: Option<metal_qbox::MetalQBoxScorer>,
    info: HorizonAcceleratorInfo,
}

impl HorizonQBoxAccelerator {
    /// Auto-probe the fastest verified hardware accelerator (CUDA PTX on NVIDIA -> Apple Metal on
    /// macOS -> Rayon SIMD Rust everywhere).
    pub fn auto_detect(prefer_gpu: bool) -> Self {
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "windows", target_os = "linux")
        ))]
        {
            if prefer_gpu {
                if let Ok(cuda) = cuda_qbox::CudaQBoxScorer::open_default() {
                    let info = HorizonAcceleratorInfo {
                        backend: "cuda_ptx_sm75".to_string(),
                        device_name: cuda.device_name.clone(),
                        parity_verified: cuda.parity_verified,
                        cuda_ptx_embedded: true,
                        metal_msl_embedded: true,
                    };
                    return Self {
                        cuda: Some(cuda),
                        info,
                    };
                }
            }
            let info = HorizonAcceleratorInfo {
                backend: "rust_rayon_simd".to_string(),
                device_name: "CPU (Rayon 8-way unrolled)".to_string(),
                parity_verified: true,
                cuda_ptx_embedded: true,
                metal_msl_embedded: true,
            };
            Self { cuda: None, info }
        }

        #[cfg(target_os = "macos")]
        {
            if prefer_gpu {
                if let Ok(metal) = metal_qbox::MetalQBoxScorer::open_default() {
                    let info = HorizonAcceleratorInfo {
                        backend: "metal_msl_gpu".to_string(),
                        device_name: metal.device_name.clone(),
                        parity_verified: metal.parity_verified,
                        cuda_ptx_embedded: true,
                        metal_msl_embedded: true,
                    };
                    return Self {
                        metal: Some(metal),
                        info,
                    };
                }
            }
            let info = HorizonAcceleratorInfo {
                backend: "rust_rayon_simd".to_string(),
                device_name: "Apple CPU (Rayon SIMD)".to_string(),
                parity_verified: true,
                cuda_ptx_embedded: true,
                metal_msl_embedded: true,
            };
            Self { metal: None, info }
        }

        #[cfg(not(any(
            target_os = "macos",
            all(
                target_arch = "x86_64",
                any(target_os = "windows", target_os = "linux")
            )
        )))]
        {
            let _ = prefer_gpu;
            let info = HorizonAcceleratorInfo {
                backend: "rust_rayon_simd".to_string(),
                device_name: "CPU (Rayon 8-way unrolled)".to_string(),
                parity_verified: true,
                cuda_ptx_embedded: true,
                metal_msl_embedded: true,
            };
            Self { info }
        }
    }

    pub fn info(&self) -> &HorizonAcceleratorInfo {
        &self.info
    }

    /// Score Level-1 boxes using verified GPU PTX/Metal when active and box count warrants GPU dispatch,
    /// falling back transparently to CPU SIMD for tiny box sets or CPU-only hosts.
    pub fn score_decode(
        &mut self,
        q: &[f32],
        b_min: &[i8],
        b_max: &[i8],
        b_scale: &[f32],
        b_l2_env: &[f32],
        head_dim: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "windows", target_os = "linux")
        ))]
        {
            // Dispatch to GPU once Level-1 box count >= 256 (amortizing host->device launch latency).
            if b_scale.len() >= 256 {
                if let Some(ref mut cuda) = self.cuda {
                    if let Ok(res) = cuda.score_decode(q, b_min, b_max, b_scale, b_l2_env, head_dim) {
                        return res;
                    }
                }
            }
        }
        #[cfg(target_os = "macos")]
        {
            if b_scale.len() >= 256 {
                if let Some(ref mut metal) = self.metal {
                    if let Ok(res) = metal.score_decode(q, b_min, b_max, b_scale, b_l2_env, head_dim)
                    {
                        return res;
                    }
                }
            }
        }
        score_decode_boxes_cpu(q, b_min, b_max, b_scale, b_l2_env, head_dim, 0, b_scale.len())
    }

    /// Score double-sided prefill QBox `(q_lo, q_hi)` against all Level-1 Key-Boxes.
    #[allow(clippy::too_many_arguments)]
    pub fn score_prefill(
        &mut self,
        q_lo: &[f32],
        q_hi: &[f32],
        b_min: &[i8],
        b_max: &[i8],
        b_scale: &[f32],
        b_l2_env: &[f32],
        head_dim: usize,
    ) -> Vec<f32> {
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "windows", target_os = "linux")
        ))]
        {
            if b_scale.len() >= 256 {
                if let Some(ref mut cuda) = self.cuda {
                    if let Ok(res) =
                        cuda.score_prefill(q_lo, q_hi, b_min, b_max, b_scale, b_l2_env, head_dim)
                    {
                        return res;
                    }
                }
            }
        }
        #[cfg(target_os = "macos")]
        {
            if b_scale.len() >= 256 {
                if let Some(ref mut metal) = self.metal {
                    if let Ok(res) =
                        metal.score_prefill(q_lo, q_hi, b_min, b_max, b_scale, b_l2_env, head_dim)
                    {
                        return res;
                    }
                }
            }
        }
        super::qbox::score_qbox_prefill_cpu(
            q_lo,
            q_hi,
            b_min,
            b_max,
            b_scale,
            b_l2_env,
            head_dim,
            b_scale.len(),
        )
    }

    /// Score packed TurboQuant keys using verified CUDA PTX (`sm_75+`) or Apple Metal 3.x GPU
    /// kernels when `keys.num_keys >= 256`, falling back transparently to Rayon SIMD CPU otherwise.
    pub fn score_turboquant(
        &mut self,
        pq: &TurboQuantPreparedQuery,
        keys: &PackedTurboQuantKeys,
    ) -> (Vec<f32>, &'static str) {
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "windows", target_os = "linux")
        ))]
        {
            if keys.num_keys >= 256 {
                if let Some(ref mut cuda) = self.cuda {
                    if let Ok(scores) = cuda.score_turboquant(pq, keys) {
                        return (scores, "cuda_ptx_sm75");
                    }
                }
            }
        }
        #[cfg(target_os = "macos")]
        {
            if keys.num_keys >= 256 {
                if let Some(ref mut metal) = self.metal {
                    if let Ok(scores) = metal.score_turboquant(pq, keys) {
                        return (scores, "metal_msl_gpu");
                    }
                }
            }
        }
        (keys.score_cpu(pq), "rust_rayon_simd")
    }
}
