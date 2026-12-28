// SPDX-License-Identifier: Apache-2.0
//! CUDA driver boundary. Handles are owned by one worker and used under a mutex.
//! No SDK install, external inference engine or model-provided kernel is loaded.
use libloading::Library;
use std::{
    ffi::{c_void, CString},
    mem::size_of_val,
    ptr::NonNull,
    slice,
};

type Status = i32;
type Pop = unsafe extern "system" fn(*mut usize) -> Status;
type Arg = *mut c_void;
const MAX_EXPERTS: usize = 256;
const CU_STREAM_NON_BLOCKING: u32 = 1;
const CU_EVENT_DEFAULT: u32 = 0;
const STAGE_BYTES_PRIMARY: usize = 16 << 20;
const STAGE_BYTES_FALLBACK: usize = 4 << 20;

pub(super) struct ExpertBatch<'a> {
    pub matrices: &'a [u64],
    pub kind: u32,
    pub table: u64,
    pub cols: usize,
    pub rows: usize,
    pub broadcast: bool,
}

macro_rules! symbols {
    ($($field:ident : $name:literal ($($arg:ty),*)),+ $(,)?) => {
        struct Api {
            $($field: unsafe extern "system" fn($($arg),*) -> Status,)+
            _library: Library,
        }
        impl Api {
            fn load() -> Result<Self,String> {
                // SAFETY: load the OS driver, bind only the documented 64-bit
                // CUDA Driver API signatures, keep it alive while handles exist.
                unsafe {
                    #[cfg(windows)]
                    let library = libloading::os::windows::Library::load_with_flags(
                        "nvcuda.dll", 0x800 // LOAD_LIBRARY_SEARCH_SYSTEM32
                    ).map(Library::from);
                    #[cfg(not(windows))]
                    let library = Library::new("libcuda.so.1")
                        .or_else(|_| Library::new("/usr/lib/wsl/lib/libcuda.so.1"));
                    let library = library.map_err(|e|format!("CUDA driver unavailable: {e}"))?;
                    Ok(Self {
                        $($field: *library.get(concat!($name,"\0").as_bytes())
                            .map_err(|_|concat!("Missing CUDA entry point ",$name))?,)+
                        _library: library,
                    })
                }
            }
        }
    }
}
symbols! {
    init: "cuInit"(u32),
    device_count: "cuDeviceGetCount"(*mut i32),
    get: "cuDeviceGet"(*mut i32,i32),
    name: "cuDeviceGetName"(*mut u8,i32,i32),
    retain: "cuDevicePrimaryCtxRetain"(*mut usize,i32),
    release: "cuDevicePrimaryCtxRelease_v2"(i32),
    push: "cuCtxPushCurrent_v2"(usize),
    pop: "cuCtxPopCurrent_v2"(*mut usize),
    memory: "cuMemGetInfo_v2"(*mut usize,*mut usize),
    load: "cuModuleLoadData"(*mut usize,*const c_void),
    find: "cuModuleGetFunction"(*mut usize,usize,*const u8),
    unload: "cuModuleUnload"(usize),
    alloc: "cuMemAlloc_v2"(*mut u64,usize),
    free: "cuMemFree_v2"(u64),
    host_alloc: "cuMemHostAlloc"(*mut *mut c_void,usize,u32),
    host_free: "cuMemFreeHost"(*mut c_void),
    stream_create: "cuStreamCreate"(*mut usize,u32),
    stream_destroy: "cuStreamDestroy_v2"(usize),
    stream_sync: "cuStreamSynchronize"(usize),
    event_create: "cuEventCreate"(*mut usize,u32),
    event_destroy: "cuEventDestroy_v2"(usize),
    event_record: "cuEventRecord"(usize,usize),
    event_elapsed: "cuEventElapsedTime"(*mut f32,usize,usize),
    upload_async: "cuMemcpyHtoDAsync_v2"(u64,*const c_void,usize,usize),
    download_async: "cuMemcpyDtoHAsync_v2"(*mut c_void,u64,usize,usize),
    launch: "cuLaunchKernel"(usize,u32,u32,u32,u32,u32,u32,u32,usize,*mut Arg,*mut Arg),
}

fn check(code: Status, op: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("CUDA {op} failed with status {code}"))
    }
}

struct Binding(Pop);
impl Drop for Binding {
    fn drop(&mut self) {
        // SAFETY: created only following a successful push on this same thread.
        unsafe {
            (self.0)(&mut 0);
        }
    }
}

/// Page-locked host staging memory allocated via `cuMemHostAlloc`.
/// Exclusively owned by `Driver` behind a mutex; never shared concurrently.
struct PinnedBuffer {
    ptr: Option<NonNull<u8>>,
    len: usize,
}
// SAFETY: `PinnedBuffer` is exclusively owned by `Driver`, which is always
// protected by a `Mutex` and freed only during `Driver::drop` after syncing.
unsafe impl Send for PinnedBuffer {}

impl PinnedBuffer {
    const fn empty() -> Self {
        Self { ptr: None, len: 0 }
    }
    fn alloc(api: &Api, bytes: usize) -> Result<Self, String> {
        if bytes == 0 {
            return Ok(Self::empty());
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: context is bound by caller; `cuMemHostAlloc` writes a valid host pointer.
        check(
            unsafe { (api.host_alloc)(&mut raw, bytes, 0) },
            "pinned host allocation",
        )?;
        let ptr = NonNull::new(raw.cast::<u8>())
            .ok_or_else(|| "CUDA pinned host allocation returned null".to_owned())?;
        Ok(Self {
            ptr: Some(ptr),
            len: bytes,
        })
    }
    fn len(&self) -> usize {
        self.len
    }
    fn as_ptr(&self) -> *const c_void {
        self.ptr
            .map_or(std::ptr::null(), |p| p.as_ptr().cast::<c_void>())
    }
    fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
            .map_or(std::ptr::null_mut(), |p| p.as_ptr().cast::<c_void>())
    }
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        match self.ptr {
            // SAFETY: exclusive `&mut self` and `len` bytes allocated by `cuMemHostAlloc`.
            Some(p) => unsafe { slice::from_raw_parts_mut(p.as_ptr(), self.len) },
            None => &mut [],
        }
    }
    fn write_f32(&mut self, src: &[f32]) -> Result<(), String> {
        let bytes = size_of_val(src);
        if bytes > self.len {
            return Err("Pinned activation buffer overflow".into());
        }
        let dst = &mut self.as_bytes_mut()[..bytes];
        // SAFETY: `src` is valid initialized f32 slice of `bytes` bytes; non-overlapping.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), dst.as_mut_ptr(), bytes);
        }
        Ok(())
    }
    fn read_f32(&self, offset_floats: usize, dst: &mut [f32]) -> Result<(), String> {
        let byte_off = offset_floats
            .checked_mul(4)
            .ok_or("Pinned read offset overflow")?;
        let bytes = size_of_val(dst);
        if byte_off
            .checked_add(bytes)
            .is_none_or(|end| end > self.len)
        {
            return Err("Pinned output buffer read out of range".into());
        }
        if bytes == 0 {
            return Ok(());
        }
        let base = self
            .ptr
            .ok_or("Pinned output buffer not allocated")?
            .as_ptr();
        // SAFETY: range validated above; caller synchronized stream before readback.
        unsafe {
            std::ptr::copy_nonoverlapping(base.add(byte_off), dst.as_mut_ptr().cast::<u8>(), bytes);
        }
        Ok(())
    }
    fn write_u64_at(&mut self, offset_u64: usize, src: &[u64]) -> Result<(), String> {
        let byte_off = offset_u64
            .checked_mul(8)
            .ok_or("Pinned pointer offset overflow")?;
        let bytes = size_of_val(src);
        if byte_off
            .checked_add(bytes)
            .is_none_or(|end| end > self.len)
        {
            return Err("Pinned pointer buffer overflow".into());
        }
        if bytes == 0 {
            return Ok(());
        }
        let dst = self.as_bytes_mut();
        // SAFETY: validated range; non-overlapping.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr().cast::<u8>(),
                dst.as_mut_ptr().add(byte_off),
                bytes,
            );
        }
        Ok(())
    }
    fn free(&mut self, api: &Api) {
        if let Some(p) = self.ptr.take() {
            // SAFETY: allocated by `cuMemHostAlloc` in this driver's context.
            unsafe {
                (api.host_free)(p.as_ptr().cast());
            }
        }
        self.len = 0;
    }
}

struct ExpertKernels {
    q2k: usize,
    q3k: usize,
    iq2xxs: usize,
    iq2xs: usize,
    iq3xxs: usize,
    iq1s: usize,
    iq3s: usize,
    iq2s: usize,
}
impl ExpertKernels {
    const fn zero() -> Self {
        Self {
            q2k: 0,
            q3k: 0,
            iq2xxs: 0,
            iq2xs: 0,
            iq3xxs: 0,
            iq1s: 0,
            iq3s: 0,
            iq2s: 0,
        }
    }
    fn for_kind(&self, kind: u32) -> Result<usize, String> {
        match kind {
            10 => Ok(self.q2k),
            11 => Ok(self.q3k),
            16 => Ok(self.iq2xxs),
            17 => Ok(self.iq2xs),
            18 => Ok(self.iq3xxs),
            19 => Ok(self.iq1s),
            21 => Ok(self.iq3s),
            22 => Ok(self.iq2s),
            _ => Err("Unsupported CUDA expert format".into()),
        }
    }
}

pub(super) struct Driver {
    api: Api,
    device: i32,
    pub device_index: i32,
    ctx: usize,
    stream: usize,
    ev_start: usize,
    ev_uploaded: usize,
    ev_done: usize,
    module: usize,
    kernel: usize,
    swiglu_kernel: usize,
    expert_kernels: ExpertKernels,
    buffers: Vec<(u64, usize)>,
    scratch: u64,
    capacity: usize,
    out_capacity: usize,
    pinned_x: PinnedBuffer,
    pinned_y: PinnedBuffer,
    pinned_ptrs: PinnedBuffer,
    pinned_stage: PinnedBuffer,
    pub name: String,
    pub calls: u64,
    pub verified: usize,
    pub used: usize,
    pub budget_mib: u64,
    limit: usize,
}

impl Driver {
    fn bind(&self) -> Result<Binding, String> {
        // SAFETY: this driver retains the primary context until Drop.
        check(unsafe { (self.api.push)(self.ctx) }, "context push")?;
        Ok(Binding(self.api.pop))
    }

    pub fn open_device(
        budget_mib: u64,
        capacity: usize,
        out_capacity: usize,
        device_index: i32,
    ) -> Result<Self, String> {
        const MIB: usize = 1 << 20;
        const RESERVE: usize = 512 * MIB;
        if device_index < 0 {
            return Err(format!("Invalid negative CUDA device index {device_index}"));
        }
        let budget = (budget_mib as usize)
            .checked_mul(MIB)
            .filter(|v| *v >= 2 * RESERVE)
            .ok_or("Invalid GPU allocation budget")?;
        let out_capacity = out_capacity.max(capacity);
        let api = Api::load()?;
        let mut count = 0i32;
        let mut device = 0;
        let mut ctx = 0;
        let mut name = [0u8; 256];
        // SAFETY: valid writable outputs and validated CUDA device ordinal.
        unsafe {
            check((api.init)(0), "init")?;
            check((api.device_count)(&mut count), "device count")?;
            if count <= 0 || device_index >= count {
                return Err(format!(
                    "CUDA device index {device_index} out of range (found {count} device(s))"
                ));
            }
            check((api.get)(&mut device, device_index), "device")?;
            check(
                (api.name)(name.as_mut_ptr(), name.len() as i32, device),
                "device name",
            )?;
            check((api.retain)(&mut ctx, device), "context retain")?;
        }
        let mut driver = Self {
            api,
            device,
            device_index,
            ctx,
            stream: 0,
            ev_start: 0,
            ev_uploaded: 0,
            ev_done: 0,
            module: 0,
            kernel: 0,
            swiglu_kernel: 0,
            expert_kernels: ExpertKernels::zero(),
            buffers: Vec::new(),
            scratch: 0,
            capacity,
            out_capacity,
            pinned_x: PinnedBuffer::empty(),
            pinned_y: PinnedBuffer::empty(),
            pinned_ptrs: PinnedBuffer::empty(),
            pinned_stage: PinnedBuffer::empty(),
            name: String::from_utf8_lossy(&name)
                .trim_end_matches('\0')
                .to_owned(),
            calls: 0,
            verified: 0,
            used: 0,
            budget_mib,
            limit: 0,
        };
        let _current = driver.bind()?;
        let ptx =
            CString::new([include_str!("matvec.ptx"), include_str!("experts.ptx")].join("\n"))
                .map_err(|_| "Invalid built-in PTX")?;
        let mut free = 0;
        // SAFETY: embedded, terminated PTX and kernel names. No model input
        // participates in code generation. All calls run in the retained context.
        unsafe {
            check(
                (driver.api.load)(&mut driver.module, ptx.as_ptr().cast()),
                "load projection",
            )?;
            let lookup = |sym: &std::ffi::CStr, label: &str| -> Result<usize, String> {
                let mut f = 0usize;
                check(
                    (driver.api.find)(&mut f, driver.module, sym.as_ptr().cast()),
                    label,
                )?;
                Ok(f)
            };
            driver.kernel = lookup(c"project", "find projection")?;
            driver.swiglu_kernel = lookup(c"swiglu_mul", "find swiglu")?;
            driver.expert_kernels = ExpertKernels {
                q2k: lookup(c"expert_q2k", "find expert_q2k")?,
                q3k: lookup(c"expert_q3k", "find expert_q3k")?,
                iq2xxs: lookup(c"expert_iq2xxs", "find expert_iq2xxs")?,
                iq2xs: lookup(c"expert_iq2xs", "find expert_iq2xs")?,
                iq3xxs: lookup(c"expert_iq3xxs", "find expert_iq3xxs")?,
                iq1s: lookup(c"expert_iq1s", "find expert_iq1s")?,
                iq3s: lookup(c"expert_iq3s", "find expert_iq3s")?,
                iq2s: lookup(c"expert_iq2s", "find expert_iq2s")?,
            };
            check(
                (driver.api.stream_create)(&mut driver.stream, CU_STREAM_NON_BLOCKING),
                "stream create",
            )?;
            check(
                (driver.api.event_create)(&mut driver.ev_start, CU_EVENT_DEFAULT),
                "event create start",
            )?;
            check(
                (driver.api.event_create)(&mut driver.ev_uploaded, CU_EVENT_DEFAULT),
                "event create uploaded",
            )?;
            check(
                (driver.api.event_create)(&mut driver.ev_done, CU_EVENT_DEFAULT),
                "event create done",
            )?;
            check((driver.api.memory)(&mut free, &mut 0), "free memory")?;
        }
        driver.limit = budget.min(free).saturating_sub(RESERVE);
        // Device scratch layout:
        //   [0 .. 4*capacity)                         : dev_x (f32)
        //   [4*capacity .. 4*(capacity+out_capacity)) : dev_y (f32)
        //   [.. + 4*capacity)                         : dev_z (f32, fused expert up/out)
        //   [.. + 3*MAX_EXPERTS*8)                    : dev_ptrs (u64, gate/up/down ptr tables)
        let x_bytes = capacity
            .checked_mul(4)
            .filter(|_| capacity > 0)
            .ok_or("Invalid CUDA x scratch capacity")?;
        let y_bytes = out_capacity
            .checked_mul(4)
            .ok_or("Invalid CUDA y scratch capacity")?;
        let ptr_bytes = 3 * MAX_EXPERTS * 8;
        let scratch_bytes = x_bytes
            .checked_add(y_bytes)
            .and_then(|n| n.checked_add(x_bytes))
            .and_then(|n| n.checked_add(ptr_bytes))
            .ok_or("Invalid CUDA scratch capacity")?;
        driver.scratch = driver
            .allocate(scratch_bytes)?
            .ok_or("Insufficient CUDA memory for projection scratch")?;

        driver.pinned_x = PinnedBuffer::alloc(&driver.api, x_bytes)?;
        driver.pinned_y = PinnedBuffer::alloc(&driver.api, y_bytes)?;
        driver.pinned_ptrs = PinnedBuffer::alloc(&driver.api, ptr_bytes)?;
        driver.pinned_stage = PinnedBuffer::alloc(&driver.api, STAGE_BYTES_PRIMARY)
            .or_else(|_| PinnedBuffer::alloc(&driver.api, STAGE_BYTES_FALLBACK))?;
        Ok(driver)
    }

    fn dev_x(&self) -> u64 {
        self.scratch
    }
    fn dev_y(&self) -> u64 {
        self.scratch + (4 * self.capacity) as u64
    }
    fn dev_z(&self) -> u64 {
        self.dev_y() + (4 * self.out_capacity) as u64
    }
    fn dev_ptrs(&self) -> u64 {
        self.dev_z() + (4 * self.capacity) as u64
    }

    pub fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.used)
    }
    pub fn out_capacity(&self) -> usize {
        self.out_capacity
    }

    pub fn allocate(&mut self, bytes: usize) -> Result<Option<u64>, String> {
        if bytes == 0 || bytes > self.remaining() {
            return Ok(None);
        }
        let _current = self.bind()?;
        let mut ptr = 0;
        // SAFETY: valid out pointer. Allocation belongs exclusively to this driver.
        check(unsafe { (self.api.alloc)(&mut ptr, bytes) }, "allocation")?;
        self.used += bytes;
        self.buffers.push((ptr, bytes));
        Ok(Some(ptr))
    }

    fn validate(&self, ptr: u64, bytes: usize) -> Result<(), String> {
        if self.buffers.iter().any(|&(base, n)| {
            ptr.checked_sub(base)
                .and_then(|offset| usize::try_from(offset).ok())
                .is_some_and(|offset| offset <= n && bytes <= n - offset)
        }) {
            Ok(())
        } else {
            Err("Projection exceeds CUDA allocation".into())
        }
    }

    /// Upload a host byte slice through pinned staging memory on the driver's async stream.
    pub fn upload(&mut self, ptr: u64, offset: usize, src: &[u8]) -> Result<(), String> {
        self.validate(
            ptr,
            offset
                .checked_add(src.len())
                .ok_or("CUDA upload overflow")?,
        )?;
        if src.is_empty() {
            return Ok(());
        }
        let _current = self.bind()?;
        let stage_cap = self.pinned_stage.len();
        let mut written = 0usize;
        while written < src.len() {
            let chunk = (src.len() - written).min(stage_cap);
            self.pinned_stage.as_bytes_mut()[..chunk]
                .copy_from_slice(&src[written..written + chunk]);
            // SAFETY: range validated above; pinned staging buffer stays untouched until sync.
            unsafe {
                check(
                    (self.api.upload_async)(
                        ptr + (offset + written) as u64,
                        self.pinned_stage.as_ptr(),
                        chunk,
                        self.stream,
                    ),
                    "weight transfer",
                )?;
                check((self.api.stream_sync)(self.stream), "weight transfer sync")?;
            }
            written += chunk;
        }
        Ok(())
    }

    /// Enqueue a batch of host->device byte transfers onto `self.stream` using
    /// the pinned staging buffer, syncing only if the staging buffer fills up.
    /// Caller must hold a bound context and synchronize the stream before reusing
    /// `self.pinned_stage`.
    fn enqueue_staged_uploads(
        &mut self,
        transfers: &[(u64, usize, &[u8])],
    ) -> Result<(), String> {
        let stage_cap = self.pinned_stage.len();
        let mut cursor = 0usize;
        for &(ptr, offset, src) in transfers {
            let mut pos = 0usize;
            while pos < src.len() {
                if cursor == stage_cap {
                    // SAFETY: context bound by caller; wait for queued DMA before refilling stage.
                    check(
                        unsafe { (self.api.stream_sync)(self.stream) },
                        "staging flush sync",
                    )?;
                    cursor = 0;
                }
                let take = (src.len() - pos).min(stage_cap - cursor);
                let stage_bytes = self.pinned_stage.as_bytes_mut();
                stage_bytes[cursor..cursor + take].copy_from_slice(&src[pos..pos + take]);
                // SAFETY: `ptr + offset + pos .. + take` validated by caller; pinned slice
                // `[cursor..cursor+take]` is not overwritten until a subsequent `stream_sync`.
                unsafe {
                    let src_ptr = self
                        .pinned_stage
                        .ptr
                        .ok_or("Pinned staging buffer unavailable")?
                        .as_ptr()
                        .add(cursor)
                        .cast::<c_void>();
                    check(
                        (self.api.upload_async)(
                            ptr + (offset + pos) as u64,
                            src_ptr,
                            take,
                            self.stream,
                        ),
                        "async weight transfer",
                    )?;
                }
                cursor += take;
                pos += take;
            }
        }
        Ok(())
    }

    pub fn project(&mut self, ptr: u64, input: &[f32], out: &mut [f32]) -> Result<(), String> {
        self.project_batch(input, &mut [(ptr, out)])
    }

    /// Upload `input` ONCE into device scratch and launch all static projections
    /// back-to-back on the non-blocking stream before a single async D2H + sync.
    pub fn project_batch(
        &mut self,
        input: &[f32],
        outputs: &mut [(u64, &mut [f32])],
    ) -> Result<(), String> {
        if outputs.is_empty() {
            return Ok(());
        }
        let cols = input.len();
        if cols == 0 || !cols.is_multiple_of(16) || cols > self.capacity {
            return Err("Invalid CUDA projection input geometry".into());
        }
        let mut groups = (cols / 16) as u32;
        for (ptr, out) in outputs.iter() {
            let rows = out.len();
            if rows == 0
                || !rows.is_multiple_of(16)
                || rows > self.out_capacity
                || rows > u32::MAX as usize / 8
            {
                return Err("Invalid CUDA projection geometry".into());
            }
            let total = (rows as u32)
                .checked_mul(groups)
                .ok_or("Projection too large")?;
            self.validate(*ptr, total as usize * 24)?;
        }
        let _current = self.bind()?;
        self.pinned_x.write_f32(input)?;
        let mut x = self.dev_x();
        // SAFETY: `pinned_x` holds `input`; `dev_x` holds at least `capacity` f32s.
        check(
            unsafe {
                (self.api.upload_async)(x, self.pinned_x.as_ptr(), size_of_val(input), self.stream)
            },
            "input transfer",
        )?;

        let mut start = 0usize;
        while start < outputs.len() {
            let mut end = start;
            let mut total_rows = 0usize;
            while end < outputs.len() {
                let rows = outputs[end].1.len();
                if end > start && total_rows + rows > self.out_capacity {
                    break;
                }
                total_rows += rows;
                end += 1;
            }
            let mut y_offset = 0usize;
            for (ptr_val, out) in outputs[start..end].iter() {
                let rows = out.len();
                let mut ptr = *ptr_val;
                let mut y = self.dev_y() + (y_offset * 4) as u64;
                let mut args = [
                    (&mut ptr as *mut u64).cast::<c_void>(),
                    (&mut x as *mut u64).cast(),
                    (&mut y as *mut u64).cast(),
                    (&mut groups as *mut u32).cast(),
                ];
                // SAFETY: 1 warp (32 lanes) per row, 4 rows per CTA (128 threads).
                // Host validated `rows % 16 == 0`, `cols % 16 == 0`, and buffer bounds.
                check(
                    unsafe {
                        (self.api.launch)(
                            self.kernel,
                            (rows / 4) as u32,
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            self.stream,
                            args.as_mut_ptr(),
                            std::ptr::null_mut(),
                        )
                    },
                    "projection",
                )?;
                y_offset += rows;
            }
            // SAFETY: all kernels in this chunk wrote contiguously into `dev_y[..total_rows]`.
            unsafe {
                check(
                    (self.api.download_async)(
                        self.pinned_y.as_mut_ptr(),
                        self.dev_y(),
                        total_rows * 4,
                        self.stream,
                    ),
                    "result transfer",
                )?;
                check((self.api.stream_sync)(self.stream), "projection sync")?;
            }
            let mut read_off = 0usize;
            for (_, out) in outputs[start..end].iter_mut() {
                self.pinned_y.read_f32(read_off, out)?;
                read_off += out.len();
            }
            start = end;
        }
        Ok(())
    }

    fn validate_expert_batch(&self, batch: &ExpertBatch<'_>) -> Result<usize, String> {
        use super::{grids, quant};
        let count = batch.matrices.len();
        if !(1..=MAX_EXPERTS).contains(&count)
            || batch.cols == 0
            || batch.rows == 0
            || !batch.cols.is_multiple_of(256)
            || !batch.rows.is_multiple_of(16)
            || batch.cols > u32::MAX as usize
            || batch.rows > u32::MAX as usize
        {
            return Err("Invalid CUDA expert geometry".into());
        }
        let kernel = self.expert_kernels.for_kind(batch.kind)?;
        let (table_bytes, alignment) = match batch.kind {
            10 | 11 => (0, 1),
            16 => (size_of_val(&grids::IQ2XXS), 8),
            17 => (size_of_val(&grids::IQ2XS), 8),
            18 => (size_of_val(&grids::IQ3XXS), 4),
            19 => (size_of_val(&grids::IQ1S), 2),
            21 => (size_of_val(&grids::IQ3S), 4),
            22 => (size_of_val(&grids::IQ2S), 8),
            _ => return Err("Unsupported CUDA expert format".into()),
        };
        if table_bytes == 0 {
            if batch.table != 0 {
                return Err("CUDA expert format does not use a codebook".into());
            }
        } else {
            if !batch.table.is_multiple_of(alignment) {
                return Err("Misaligned CUDA expert codebook".into());
            }
            self.validate(batch.table, table_bytes)?;
        }
        let format = quant::Kind::try_from(batch.kind)?;
        let bytes = quant::row_bytes(format, batch.cols)?
            .checked_mul(batch.rows)
            .ok_or("CUDA expert matrix overflow")?;
        for &matrix in batch.matrices {
            if !matrix.is_multiple_of(2) {
                return Err("Misaligned CUDA expert matrix".into());
            }
            self.validate(matrix, bytes)?;
        }
        Ok(kernel)
    }

    /// Launch every selected expert with one pointer-list upload and one specialized kernel.
    pub fn project_experts(
        &mut self,
        batch: ExpertBatch<'_>,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let count = batch.matrices.len();
        let kernel = self.validate_expert_batch(&batch)?;
        let inputs = if batch.broadcast {
            Some(batch.cols)
        } else {
            batch.cols.checked_mul(count)
        }
        .ok_or("CUDA expert input overflow")?;
        let outputs = batch
            .rows
            .checked_mul(count)
            .ok_or("CUDA expert output overflow")?;
        if input.len() != inputs
            || out.len() != outputs
            || inputs > self.capacity
            || outputs > self.out_capacity
        {
            return Err("CUDA expert inputs or outputs exceed scratch capacity".into());
        }

        let _current = self.bind()?;
        self.pinned_ptrs.write_u64_at(0, batch.matrices)?;
        self.pinned_x.write_f32(input)?;
        let mut pointers = self.dev_ptrs();
        let mut x = self.dev_x();
        let mut y = self.dev_y();
        let mut table = batch.table;
        let mut cols = batch.cols as u32;
        let mut rows = batch.rows as u32;
        let mut input_stride = if batch.broadcast { 0 } else { cols };
        let mut args = [
            (&mut pointers as *mut u64).cast::<c_void>(),
            (&mut x as *mut u64).cast(),
            (&mut y as *mut u64).cast(),
            (&mut table as *mut u64).cast(),
            (&mut cols as *mut u32).cast(),
            (&mut rows as *mut u32).cast(),
            (&mut input_stride as *mut u32).cast(),
        ];
        // SAFETY: validated scratch, pinned staging, raw matrix and codebook ranges.
        unsafe {
            check(
                (self.api.upload_async)(
                    pointers,
                    self.pinned_ptrs.as_ptr(),
                    size_of_val(batch.matrices),
                    self.stream,
                ),
                "expert pointer transfer",
            )?;
            check(
                (self.api.upload_async)(x, self.pinned_x.as_ptr(), size_of_val(input), self.stream),
                "expert input transfer",
            )?;
            check(
                (self.api.launch)(
                    kernel,
                    rows / 4,
                    count as u32,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "expert projection",
            )?;
            check(
                (self.api.download_async)(
                    self.pinned_y.as_mut_ptr(),
                    y,
                    size_of_val(out),
                    self.stream,
                ),
                "expert result transfer",
            )?;
            check((self.api.stream_sync)(self.stream), "expert sync")?;
        }
        self.pinned_y.read_f32(0, out)
    }

    /// Fused hot-path expert MLP execution on a single non-blocking CUDA stream:
    ///   1. Async pinned DMA for all missed expert weights (`uploads`)
    ///   2. Single async upload of `input` + all 3 pointer tables (`gate`, `up`, `down`)
    ///   3. `expert_project(gate)` -> `dev_y`
    ///   4. `expert_project(up)`   -> `dev_z` (reusing device-resident `dev_x`)
    ///   5. `swiglu_mul(dev_y, dev_z)` in-place on GPU (zero host round-trip!)
    ///   6. `expert_project(down)` reading `dev_y`, writing `dev_z`
    ///   7. Single async download of `out` + single `cuStreamSynchronize`
    ///
    /// Returns hardware-timed `(upload_us, compute_us)` measured via CUDA events.
    pub fn run_expert_mlp(
        &mut self,
        uploads: &[(u64, usize, &[u8])],
        gate: ExpertBatch<'_>,
        up: ExpertBatch<'_>,
        down: ExpertBatch<'_>,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<(u64, u64), String> {
        let count = gate.matrices.len();
        if count == 0
            || up.matrices.len() != count
            || down.matrices.len() != count
            || !gate.broadcast
            || !up.broadcast
            || down.broadcast
            || gate.cols != up.cols
            || gate.rows != up.rows
            || down.cols != gate.rows
            || down.rows != gate.cols
        {
            return Err("Inconsistent fused CUDA expert MLP geometry".into());
        }
        let dim = gate.cols;
        let hidden = gate.rows;
        let hidden_total = hidden
            .checked_mul(count)
            .ok_or("CUDA expert hidden overflow")?;
        let out_total = dim.checked_mul(count).ok_or("CUDA expert out overflow")?;
        if input.len() != dim
            || out.len() != out_total
            || dim > self.capacity
            || hidden_total > self.capacity
            || hidden_total > self.out_capacity
            || out_total > self.capacity
            || out_total > self.out_capacity
        {
            return Err("CUDA fused expert buffers exceed scratch capacity".into());
        }
        for &(ptr, offset, src) in uploads {
            self.validate(
                ptr,
                offset
                    .checked_add(src.len())
                    .ok_or("CUDA expert upload overflow")?,
            )?;
        }
        let k_gate = self.validate_expert_batch(&gate)?;
        let k_up = self.validate_expert_batch(&up)?;
        let k_down = self.validate_expert_batch(&down)?;

        let _current = self.bind()?;
        let has_uploads = uploads.iter().any(|(_, _, s)| !s.is_empty());

        // SAFETY: context bound; events and stream belong to this driver.
        check(
            unsafe { (self.api.event_record)(self.ev_start, self.stream) },
            "record start event",
        )?;
        if has_uploads {
            self.enqueue_staged_uploads(uploads)?;
        }
        check(
            unsafe { (self.api.event_record)(self.ev_uploaded, self.stream) },
            "record uploaded event",
        )?;

        self.pinned_ptrs.write_u64_at(0, gate.matrices)?;
        self.pinned_ptrs.write_u64_at(count, up.matrices)?;
        self.pinned_ptrs.write_u64_at(2 * count, down.matrices)?;
        self.pinned_x.write_f32(input)?;

        let dev_ptrs_base = self.dev_ptrs();
        let mut p_gate = dev_ptrs_base;
        let mut p_up = dev_ptrs_base + (count * 8) as u64;
        let mut p_down = dev_ptrs_base + (2 * count * 8) as u64;
        let mut x = self.dev_x();
        let mut y = self.dev_y();
        let mut z = self.dev_z();

        let mut t_gate = gate.table;
        let mut t_up = up.table;
        let mut t_down = down.table;
        let mut dim_u32 = dim as u32;
        let mut hidden_u32 = hidden as u32;
        let mut zero_stride = 0u32;
        let mut hidden_total_u32 = hidden_total as u32;

        let mut gate_args = [
            (&mut p_gate as *mut u64).cast::<c_void>(),
            (&mut x as *mut u64).cast(),
            (&mut y as *mut u64).cast(),
            (&mut t_gate as *mut u64).cast(),
            (&mut dim_u32 as *mut u32).cast(),
            (&mut hidden_u32 as *mut u32).cast(),
            (&mut zero_stride as *mut u32).cast(),
        ];
        let mut up_args = [
            (&mut p_up as *mut u64).cast::<c_void>(),
            (&mut x as *mut u64).cast(),
            (&mut z as *mut u64).cast(),
            (&mut t_up as *mut u64).cast(),
            (&mut dim_u32 as *mut u32).cast(),
            (&mut hidden_u32 as *mut u32).cast(),
            (&mut zero_stride as *mut u32).cast(),
        ];
        let mut swiglu_args = [
            (&mut y as *mut u64).cast::<c_void>(),
            (&mut z as *mut u64).cast(),
            (&mut hidden_total_u32 as *mut u32).cast(),
        ];
        let mut down_args = [
            (&mut p_down as *mut u64).cast::<c_void>(),
            (&mut y as *mut u64).cast(),
            (&mut z as *mut u64).cast(),
            (&mut t_down as *mut u64).cast(),
            (&mut hidden_u32 as *mut u32).cast(),
            (&mut dim_u32 as *mut u32).cast(),
            (&mut hidden_u32 as *mut u32).cast(),
        ];

        let mut upload_ms = 0.0f32;
        let mut compute_ms = 0.0f32;
        // SAFETY: all device buffers, pinned buffers, pointer tables, and codebooks
        // are validated above and strictly ordered on `self.stream`.
        unsafe {
            check(
                (self.api.upload_async)(
                    dev_ptrs_base,
                    self.pinned_ptrs.as_ptr(),
                    3 * count * 8,
                    self.stream,
                ),
                "fused expert pointer transfer",
            )?;
            check(
                (self.api.upload_async)(x, self.pinned_x.as_ptr(), dim * 4, self.stream),
                "fused expert input transfer",
            )?;
            check(
                (self.api.launch)(
                    k_gate,
                    hidden_u32 / 4,
                    count as u32,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream,
                    gate_args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "fused expert gate",
            )?;
            check(
                (self.api.launch)(
                    k_up,
                    hidden_u32 / 4,
                    count as u32,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream,
                    up_args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "fused expert up",
            )?;
            check(
                (self.api.launch)(
                    self.swiglu_kernel,
                    hidden_total_u32.div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    swiglu_args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "fused expert swiglu",
            )?;
            check(
                (self.api.launch)(
                    k_down,
                    dim_u32 / 4,
                    count as u32,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.stream,
                    down_args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "fused expert down",
            )?;
            check(
                (self.api.download_async)(
                    self.pinned_y.as_mut_ptr(),
                    z,
                    out_total * 4,
                    self.stream,
                ),
                "fused expert result transfer",
            )?;
            check(
                (self.api.event_record)(self.ev_done, self.stream),
                "record done event",
            )?;
            check((self.api.stream_sync)(self.stream), "fused expert sync")?;
            if has_uploads {
                check(
                    (self.api.event_elapsed)(&mut upload_ms, self.ev_start, self.ev_uploaded),
                    "elapsed upload",
                )?;
            }
            check(
                (self.api.event_elapsed)(&mut compute_ms, self.ev_uploaded, self.ev_done),
                "elapsed compute",
            )?;
        }
        self.pinned_y.read_f32(0, out)?;
        let upload_us = if has_uploads && upload_ms.is_finite() && upload_ms > 0.0 {
            (upload_ms * 1000.0).round() as u64
        } else {
            0
        };
        let compute_us = if compute_ms.is_finite() && compute_ms > 0.0 {
            (compute_ms * 1000.0).round() as u64
        } else {
            0
        };
        Ok((upload_us, compute_us))
    }

    /// Verify the GPU `swiglu_mul` PTX kernel matches CPU FP32 reference before enabling fused MLP.
    pub fn verify_swiglu(&mut self, gate: &[f32], up: &[f32]) -> Result<(), String> {
        let n = gate.len();
        if n == 0 || up.len() != n || n > self.capacity || n > self.out_capacity {
            return Err("Invalid swiglu verification geometry".into());
        }
        let _current = self.bind()?;
        self.pinned_x.write_f32(gate)?;
        self.pinned_y.write_f32(up)?;
        let mut y = self.dev_y();
        let mut z = self.dev_z();
        let mut count_u32 = n as u32;
        let mut args = [
            (&mut y as *mut u64).cast::<c_void>(),
            (&mut z as *mut u64).cast(),
            (&mut count_u32 as *mut u32).cast(),
        ];
        // SAFETY: validated sizes within `dev_y`, `dev_z`, `pinned_x`, `pinned_y`.
        unsafe {
            check(
                (self.api.upload_async)(y, self.pinned_x.as_ptr(), n * 4, self.stream),
                "swiglu gate upload",
            )?;
            check(
                (self.api.upload_async)(z, self.pinned_y.as_ptr(), n * 4, self.stream),
                "swiglu up upload",
            )?;
            check(
                (self.api.launch)(
                    self.swiglu_kernel,
                    count_u32.div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "swiglu verify launch",
            )?;
            check(
                (self.api.download_async)(self.pinned_y.as_mut_ptr(), y, n * 4, self.stream),
                "swiglu download",
            )?;
            check((self.api.stream_sync)(self.stream), "swiglu verify sync")?;
        }
        let mut got = vec![0.0f32; n];
        self.pinned_y.read_f32(0, &mut got)?;
        for (i, ((&g, &u), &actual)) in gate.iter().zip(up).zip(&got).enumerate() {
            let expected = f64::from(g) * f64::from(u) / (1.0 + (-f64::from(g)).exp());
            let diff = (f64::from(actual) - expected).abs();
            if !diff.is_finite() || diff > expected.abs() * 1e-5 + 1e-6 {
                return Err(format!("CUDA SwiGLU parity failed at index {i}"));
            }
        }
        Ok(())
    }
}

impl Drop for Driver {
    fn drop(&mut self) {
        // SAFETY: no outstanding borrowers. Sync stream before releasing pinned/device memory.
        unsafe {
            if let Ok(_current) = self.bind() {
                if self.stream != 0 {
                    let _ = (self.api.stream_sync)(self.stream);
                }
                for ev in [self.ev_done, self.ev_uploaded, self.ev_start] {
                    if ev != 0 {
                        let _ = (self.api.event_destroy)(ev);
                    }
                }
                if self.stream != 0 {
                    let _ = (self.api.stream_destroy)(self.stream);
                }
                self.pinned_stage.free(&self.api);
                self.pinned_ptrs.free(&self.api);
                self.pinned_y.free(&self.api);
                self.pinned_x.free(&self.api);
                for &(ptr, _) in self.buffers.iter().rev() {
                    (self.api.free)(ptr);
                }
                if self.module != 0 {
                    (self.api.unload)(self.module);
                }
            }
            (self.api.release)(self.device);
        }
    }
}
