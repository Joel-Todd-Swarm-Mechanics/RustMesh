// SPDX-License-Identifier: Apache-2.0
//! Cross-OS Direct-IO NVMe `L4` Cold KV Archive & Sub-Second Immutable Cold-Resume Sessions.
//!
//! Zero-page-cache Direct-IO per operating system:
//! - **Windows:** `FILE_FLAG_NO_BUFFERING` (`0x2000_0000`) with 4 KiB sector-aligned pooled RAM
//!   buffers (`AlignedSectorBuf`) and sector-aligned `seek_read`/`seek_write` offsets.
//! - **Linux:** `pread`/`pwrite` (`FileExt::read_at`/`write_at`) paired with `sync_data()` and
//!   4 KiB page-aligned `libc::posix_fadvise(..., POSIX_FADV_DONTNEED)` eviction.
//! - **macOS:** `libc::fcntl(fd, libc::F_NOCACHE, 1)` + `read_at`/`write_at`.
//!
//! On-disk session format (`<dir>/<session_id>/`):
//! - `meta.json`: Atomic metadata manifest (BLAKE3 digest of `.box`, model geometry, token count)
//! - `kv.blk`:    Sector-aligned packed `int8` K/V + `f16` scales (`(2*D + 4)` B/tok per group)
//! - `kv.box`:    Packed Level-1 `DC-Box` envelopes (`bmin`, `bmax`, `bscale_f16`, `b_l2_env`)

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::qbox::{
    expand_neighbor_spans, f16_bits_to_f32, quantize_token_i8, select_top_boxes_hierarchical,
    DecodeBoxScorerFn, PackedKeyBoxes,
};

/// 4 KiB NVMe / OS virtual memory sector alignment boundary.
pub const DIRECT_IO_SECTOR_BYTES: usize = 4096;

/// Fixed `O(1)` 256 KiB sector-aligned write-coalescing staging buffer (`64` x 4 KiB sectors).
/// Batches sequential cold-eviction blocks into large NVMe DMA transfers while keeping RAM `O(1)`.
pub const DIRECT_IO_WRITE_COALESCE_BYTES: usize = 256 * 1024;

/// Active OS-level Direct-IO strategy in use for an `L4` archive file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DirectIoMode {
    WindowsNoBuffering,
    LinuxODirect,
    LinuxFadviseDontNeed,
    MacosFNocache,
    BufferedFallback,
}

impl DirectIoMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WindowsNoBuffering => "windows_file_flag_no_buffering",
            Self::LinuxODirect => "linux_o_direct",
            Self::LinuxFadviseDontNeed => "linux_pread_fadvise_dontneed",
            Self::MacosFNocache => "macos_fcntl_f_nocache",
            Self::BufferedFallback => "buffered_fallback",
        }
    }
}

/// Safe RAII 4 KiB-aligned byte buffer required by Windows `FILE_FLAG_NO_BUFFERING`
/// and optimal for Linux/macOS NVMe DMA transfers.
pub struct AlignedSectorBuf {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
}

// SAFETY: Exclusively owned heap allocation with no interior mutability or thread affinity.
unsafe impl Send for AlignedSectorBuf {}
unsafe impl Sync for AlignedSectorBuf {}

impl AlignedSectorBuf {
    pub fn new_zeroed(min_bytes: usize) -> Result<Self, String> {
        let aligned_len = align_up_sector(min_bytes.max(DIRECT_IO_SECTOR_BYTES));
        let layout = Layout::from_size_align(aligned_len, DIRECT_IO_SECTOR_BYTES)
            .map_err(|e| format!("Aligned sector layout overflow: {e}"))?;
        // SAFETY: `aligned_len >= 4096` and alignment is power-of-two `4096`.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| "Out of memory allocating Direct-IO sector buffer".to_string())?;
        Ok(Self {
            ptr,
            len: aligned_len,
            layout,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` owns `len` initialized bytes for lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: exclusive `&mut self` owns `len` initialized bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedSectorBuf {
    fn drop(&mut self) {
        // SAFETY: `ptr` was allocated with `self.layout` via `alloc_zeroed`.
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

#[inline]
pub fn align_up_sector(n: usize) -> usize {
    let rem = n % DIRECT_IO_SECTOR_BYTES;
    if rem == 0 {
        n
    } else {
        n + (DIRECT_IO_SECTOR_BYTES - rem)
    }
}

#[inline]
pub fn align_down_sector_u64(n: u64) -> u64 {
    let s = DIRECT_IO_SECTOR_BYTES as u64;
    (n / s) * s
}

/// Independent Windows `FILE_FLAG_NO_BUFFERING` read lanes to eliminate NT `FO_SYNCHRONOUS_IO`
/// handle lock contention and achieve true hardware QD8 NVMe random-read parallelism.
#[cfg(target_os = "windows")]
const WINDOWS_DIRECT_READ_LANES: usize = 8;

/// Cross-OS Direct-IO file handle that keeps OS page cache residency at ~0 B.
pub struct DirectIoFile {
    file: File,
    #[cfg(target_os = "windows")]
    read_pool: Vec<File>,
    pub mode: DirectIoMode,
    pub path: PathBuf,
    pub logical_len: u64,
}

impl DirectIoFile {
    pub fn open(path: &Path, direct_io: bool, create: bool) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating HorizonKV directory '{}': {e}", parent.display()))?;
        }

        #[cfg(target_os = "windows")]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
            const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
            let mut opts = OpenOptions::new();
            opts.read(true).write(true).create(create);
            if direct_io {
                opts.custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS);
                if let Ok(file) = opts.open(path) {
                    let logical_len = file.metadata().map(|m| m.len()).unwrap_or(0);
                    let mut read_pool = Vec::with_capacity(WINDOWS_DIRECT_READ_LANES);
                    for _ in 0..WINDOWS_DIRECT_READ_LANES {
                        if let Ok(rh) = OpenOptions::new()
                            .read(true)
                            .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS)
                            .open(path)
                        {
                            read_pool.push(rh);
                        }
                    }
                    return Ok(Self {
                        file,
                        read_pool,
                        mode: DirectIoMode::WindowsNoBuffering,
                        path: path.to_path_buf(),
                        logical_len,
                    });
                }
            }
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(create)
                .open(path)
                .map_err(|e| format!("Failed opening Direct-IO file '{}': {e}", path.display()))?;
            let logical_len = file.metadata().map(|m| m.len()).unwrap_or(0);
            Ok(Self {
                file,
                read_pool: Vec::new(),
                mode: DirectIoMode::BufferedFallback,
                path: path.to_path_buf(),
                logical_len,
            })
        }

        #[cfg(target_os = "macos")]
        {
            use std::os::unix::io::AsRawFd;
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(create)
                .open(path)
                .map_err(|e| format!("Failed opening Direct-IO file '{}': {e}", path.display()))?;
            let mut mode = DirectIoMode::BufferedFallback;
            if direct_io {
                // SAFETY: valid open file descriptor; F_NOCACHE disables UBC page cache on macOS.
                let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
                if rc == 0 {
                    mode = DirectIoMode::MacosFNocache;
                }
            }
            let logical_len = file.metadata().map(|m| m.len()).unwrap_or(0);
            Ok(Self {
                file,
                mode,
                path: path.to_path_buf(),
                logical_len,
            })
        }

        #[cfg(all(unix, not(target_os = "macos")))]
        {
            #[cfg(target_os = "linux")]
            if direct_io {
                use std::os::unix::fs::OpenOptionsExt;
                if let Ok(file) = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(create)
                    .custom_flags(libc::O_DIRECT)
                    .open(path)
                {
                    let logical_len = file.metadata().map(|m| m.len()).unwrap_or(0);
                    return Ok(Self {
                        file,
                        mode: DirectIoMode::LinuxODirect,
                        path: path.to_path_buf(),
                        logical_len,
                    });
                }
            }
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(create)
                .open(path)
                .map_err(|e| format!("Failed opening Direct-IO file '{}': {e}", path.display()))?;
            let mode = if direct_io {
                DirectIoMode::LinuxFadviseDontNeed
            } else {
                DirectIoMode::BufferedFallback
            };
            let logical_len = file.metadata().map(|m| m.len()).unwrap_or(0);
            Ok(Self {
                file,
                mode,
                path: path.to_path_buf(),
                logical_len,
            })
        }
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    fn drop_linux_page_cache(&self, offset: u64, len: usize, sync: bool) {
        if self.mode != DirectIoMode::LinuxFadviseDontNeed {
            return;
        }
        use std::os::unix::io::AsRawFd;
        if sync {
            let _ = self.file.sync_data();
        }
        let aligned_off = align_down_sector_u64(offset) as libc::off_t;
        let end = offset.saturating_add(len as u64);
        let aligned_end = align_up_sector(end as usize) as u64;
        let aligned_len = aligned_end.saturating_sub(aligned_off as u64) as libc::off_t;
        // SAFETY: valid fd and aligned advisory page-cache eviction range.
        unsafe {
            let _ = libc::posix_fadvise(
                self.file.as_raw_fd(),
                aligned_off,
                aligned_len,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }

    /// Flush & evict OS page cache at session commit time (never on every 256 KiB write!).
    pub fn flush_and_evict_cache(&self) {
        #[cfg(all(unix, not(target_os = "macos")))]
        if self.mode == DirectIoMode::LinuxFadviseDontNeed && self.logical_len > 0 {
            self.drop_linux_page_cache(0, self.logical_len as usize, true);
        }
    }

    /// Number of contention-free parallel Direct-IO read lanes supported by this handle.
    pub fn parallel_read_lanes(&self) -> usize {
        #[cfg(target_os = "windows")]
        {
            self.read_pool.len().max(1)
        }
        #[cfg(not(target_os = "windows"))]
        {
            8
        }
    }

    /// Write an already 4 KiB-aligned sector buffer directly to NVMe without extra heap copies.
    pub fn write_aligned_slice(&mut self, offset: u64, aligned_slice: &[u8]) -> Result<usize, String> {
        if aligned_slice.is_empty() {
            return Ok(0);
        }
        if !offset.is_multiple_of(DIRECT_IO_SECTOR_BYTES as u64)
            || !aligned_slice.len().is_multiple_of(DIRECT_IO_SECTOR_BYTES)
        {
            return Err(format!(
                "Unaligned Direct-IO slice write: offset={offset}, len={}",
                aligned_slice.len()
            ));
        }
        let mut written = 0usize;
        while written < aligned_slice.len() {
            let n = self.write_at_raw(offset + written as u64, &aligned_slice[written..])?;
            if n == 0 {
                return Err(format!("Zero-byte Direct-IO write at offset {offset}"));
            }
            written += n;
        }
        // On Linux fallback (when O_DIRECT is unavailable on tmpfs/9p), advise eviction without per-chunk fdatasync barrier.
        #[cfg(all(unix, not(target_os = "macos")))]
        self.drop_linux_page_cache(offset, written, false);

        let end = offset.saturating_add(written as u64);
        if end > self.logical_len {
            self.logical_len = end;
        }
        Ok(written)
    }

    /// Write sector-aligned block payload at sector-aligned `offset` (bytes).
    /// When `self.mode == WindowsNoBuffering`, copies into a 4 KiB-aligned sector buffer automatically.
    pub fn write_aligned_block(&mut self, offset: u64, payload: &[u8]) -> Result<usize, String> {
        if payload.is_empty() {
            return Ok(0);
        }
        if !offset.is_multiple_of(DIRECT_IO_SECTOR_BYTES as u64) {
            return Err(format!(
                "Unaligned Direct-IO write offset {offset} (must be multiple of {DIRECT_IO_SECTOR_BYTES})"
            ));
        }
        let padded_len = align_up_sector(payload.len());
        let mut buf = AlignedSectorBuf::new_zeroed(padded_len)?;
        buf.as_mut_slice()[..payload.len()].copy_from_slice(payload);
        self.write_aligned_slice(offset, &buf.as_slice()[..padded_len])
    }

    /// Read `exact_len` bytes starting at arbitrary byte `offset` using sector-aligned Direct-IO
    /// on a dedicated contention-free `lane` handle.
    pub fn read_range_with_lane(
        &self,
        lane: usize,
        offset: u64,
        exact_len: usize,
    ) -> Result<Vec<u8>, String> {
        if exact_len == 0 {
            return Ok(Vec::new());
        }
        let aligned_off = align_down_sector_u64(offset);
        let lead = (offset - aligned_off) as usize;
        let aligned_len = align_up_sector(lead + exact_len);
        let mut buf = AlignedSectorBuf::new_zeroed(aligned_len)?;
        let dst = &mut buf.as_mut_slice()[..aligned_len];

        let mut got = 0usize;
        while got < aligned_len {
            let n = self.read_at_raw_lane(lane, aligned_off + got as u64, &mut dst[got..])?;
            if n == 0 {
                break;
            }
            got += n;
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        self.drop_linux_page_cache(aligned_off, got, false);

        if got < lead + exact_len {
            return Err(format!(
                "Short Direct-IO read at offset {offset}: wanted {exact_len} bytes, got {}",
                got.saturating_sub(lead)
            ));
        }
        Ok(dst[lead..lead + exact_len].to_vec())
    }

    /// Read `exact_len` bytes starting at arbitrary byte `offset` using sector-aligned Direct-IO.
    pub fn read_range(&self, offset: u64, exact_len: usize) -> Result<Vec<u8>, String> {
        self.read_range_with_lane(0, offset, exact_len)
    }

    #[cfg(target_os = "windows")]
    fn write_at_raw(&self, offset: u64, data: &[u8]) -> Result<usize, String> {
        use std::os::windows::fs::FileExt;
        self.file
            .seek_write(data, offset)
            .map_err(|e| format!("Direct-IO seek_write failed: {e}"))
    }

    #[cfg(target_os = "windows")]
    fn read_at_raw_lane(&self, lane: usize, offset: u64, dst: &mut [u8]) -> Result<usize, String> {
        use std::os::windows::fs::FileExt;
        let handle = if self.read_pool.is_empty() {
            &self.file
        } else {
            &self.read_pool[lane % self.read_pool.len()]
        };
        handle
            .seek_read(dst, offset)
            .map_err(|e| format!("Direct-IO seek_read failed: {e}"))
    }

    #[cfg(unix)]
    fn write_at_raw(&self, offset: u64, data: &[u8]) -> Result<usize, String> {
        use std::os::unix::fs::FileExt;
        self.file
            .write_at(data, offset)
            .map_err(|e| format!("Direct-IO write_at failed: {e}"))
    }

    #[cfg(unix)]
    fn read_at_raw_lane(&self, _lane: usize, offset: u64, dst: &mut [u8]) -> Result<usize, String> {
        use std::os::unix::fs::FileExt;
        self.file
            .read_at(dst, offset)
            .map_err(|e| format!("Direct-IO read_at failed: {e}"))
    }
}

/// On-disk immutable session manifest persisted alongside `kv.blk` and `kv.box`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonSessionManifest {
    pub version: u32,
    pub session_id: String,
    pub model_hint: String,
    pub head_dim: usize,
    pub block_size: usize,
    pub super_block_factor: usize,
    pub total_tokens: usize,
    pub num_boxes: usize,
    pub block_stride_bytes: usize,
    pub blk_bytes: u64,
    pub box_bytes: u64,
    pub box_blake3_hex: String,
    pub direct_io_mode: String,
    pub created_at_utc: String,
}

/// Single retrieved cold KV token decoded from Direct-IO NVMe `L4`.
#[derive(Debug, Clone)]
pub struct RetrievedColdToken {
    pub token_pos: usize,
    pub score: f32,
    pub k_i8: Vec<i8>,
    pub k_scale: f32,
    pub v_i8: Vec<i8>,
    pub v_scale: f32,
}

/// Retrieval metrics recorded for every live `L4` query.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct L4QueryStats {
    pub boxes_scanned: usize,
    pub boxes_read_from_nvme: usize,
    pub nvme_bytes_read: u64,
    pub qbox_score_us: f64,
    pub nvme_read_us: f64,
    pub exact_rerank_us: f64,
    pub tokens_returned: usize,
}

/// Single-group `O(1)`-VRAM / `O(T)`-NVMe Direct-IO Cold KV Archive.
///
/// Layout of every sector-aligned block on disk (`block_stride_bytes = align_up(block_size * (2*D + 4))`):
/// For each token `t` in `0..block_size`:
///   `[k_i8: D bytes | v_i8: D bytes | k_scale_f16: 2 bytes | v_scale_f16: 2 bytes]`
/// Tail staging holds strictly `< block_size` tokens in RAM until flushed as an immutable sector block.
pub struct DirectIoL4Archive {
    pub session_dir: PathBuf,
    pub session_id: String,
    pub model_hint: String,
    pub head_dim: usize,
    pub block_size: usize,
    pub token_record_bytes: usize,
    pub block_stride_bytes: usize,
    pub direct_io_enabled: bool,
    pub blk_file: DirectIoFile,
    pub boxes: PackedKeyBoxes,
    pub total_flushed_tokens: usize,
    /// Staging buffer (`< block_size` tokens) awaiting next sector flush.
    tail_k_i8: Vec<i8>,
    tail_v_i8: Vec<i8>,
    tail_ks_f16: Vec<u16>,
    tail_vs_f16: Vec<u16>,
    /// Fixed `O(1)` 256 KiB sector-aligned write-coalescing DMA buffer for high-speed NVMe ingestion.
    write_buf: AlignedSectorBuf,
    write_buf_base_offset: u64,
    write_buf_len: usize,
    pub total_nvme_bytes_written: u64,
    pub total_nvme_bytes_read: u64,
    pub total_queries: u64,
}

impl DirectIoL4Archive {
    pub fn create(
        session_dir: &Path,
        session_id: &str,
        model_hint: &str,
        head_dim: usize,
        block_size: usize,
        super_block_factor: usize,
        direct_io: bool,
    ) -> Result<Self, String> {
        let d = head_dim.max(8);
        let b = block_size.max(4);
        let token_record_bytes = 2 * d + 4;
        let block_stride_bytes = align_up_sector(b * token_record_bytes);
        std::fs::create_dir_all(session_dir)
            .map_err(|e| format!("Failed creating HorizonKV session dir: {e}"))?;
        let blk_path = session_dir.join("kv.blk");
        if blk_path.exists() {
            let _ = std::fs::remove_file(&blk_path);
        }
        let blk_file = DirectIoFile::open(&blk_path, direct_io, true)?;
        let write_buf = AlignedSectorBuf::new_zeroed(
            DIRECT_IO_WRITE_COALESCE_BYTES.max(block_stride_bytes),
        )?;
        Ok(Self {
            session_dir: session_dir.to_path_buf(),
            session_id: session_id.to_string(),
            model_hint: model_hint.to_string(),
            head_dim: d,
            block_size: b,
            token_record_bytes,
            block_stride_bytes,
            direct_io_enabled: direct_io,
            blk_file,
            boxes: PackedKeyBoxes::new(d, b, super_block_factor),
            total_flushed_tokens: 0,
            tail_k_i8: Vec::with_capacity(b * d),
            tail_v_i8: Vec::with_capacity(b * d),
            tail_ks_f16: Vec::with_capacity(b),
            tail_vs_f16: Vec::with_capacity(b),
            write_buf,
            write_buf_base_offset: 0,
            write_buf_len: 0,
            total_nvme_bytes_written: 0,
            total_nvme_bytes_read: 0,
            total_queries: 0,
        })
    }

    #[inline]
    pub fn total_tokens(&self) -> usize {
        self.total_flushed_tokens + self.tail_ks_f16.len()
    }

    #[inline]
    pub fn direct_io_mode(&self) -> DirectIoMode {
        self.blk_file.mode
    }

    /// Append one evicted `(K, V)` token pair `[head_dim]` each; automatically flushes full
    /// `block_size` blocks into the `O(1)` 256 KiB Direct-IO staging buffer with zero per-token heap allocs.
    pub fn push_token(&mut self, k: &[f32], v: &[f32]) -> Result<(), String> {
        let d = self.head_dim;
        if k.len() != d || v.len() != d {
            return Err("HorizonKV L4 push_token head_dim mismatch".into());
        }
        let old_len = self.tail_k_i8.len();
        self.tail_k_i8.resize(old_len + d, 0);
        self.tail_v_i8.resize(old_len + d, 0);
        let ks = quantize_token_i8(k, &mut self.tail_k_i8[old_len..old_len + d]);
        let vs = quantize_token_i8(v, &mut self.tail_v_i8[old_len..old_len + d]);
        self.tail_ks_f16.push(ks);
        self.tail_vs_f16.push(vs);
        if self.tail_ks_f16.len() >= self.block_size {
            self.flush_tail_block()?;
        }
        Ok(())
    }

    /// Flush any pending coalesced sector-aligned blocks from `write_buf` straight to NVMe Direct-IO.
    pub fn flush_write_buffer(&mut self) -> Result<(), String> {
        if self.write_buf_len == 0 {
            return Ok(());
        }
        let len = self.write_buf_len;
        let offset = self.write_buf_base_offset;
        let written = self
            .blk_file
            .write_aligned_slice(offset, &self.write_buf.as_slice()[..len])?;
        self.total_nvme_bytes_written = self.total_nvme_bytes_written.saturating_add(written as u64);
        self.write_buf_len = 0;
        Ok(())
    }

    /// Bulk-append `n` tokens (`k_flat.len() == n * head_dim`) using Rayon-parallel quantization,
    /// IEEE-754 `DC-Box` envelope extraction, and 256 KiB sector-aligned NVMe DMA streaming.
    pub fn push_tokens_batch(&mut self, k_flat: &[f32], v_flat: &[f32]) -> Result<(), String> {
        let d = self.head_dim;
        if k_flat.len() != v_flat.len() || !k_flat.len().is_multiple_of(d) {
            return Err("Invalid batch KV slice lengths".into());
        }
        let total_toks = k_flat.len() / d;
        if total_toks == 0 {
            return Ok(());
        }
        let mut cursor_tok = 0usize;

        // Finish any partially filled tail block first so remaining tokens align on `block_size`.
        if !self.tail_ks_f16.is_empty() {
            let need = (self.block_size - self.tail_ks_f16.len()).min(total_toks);
            for t in 0..need {
                self.push_token(&k_flat[t * d..(t + 1) * d], &v_flat[t * d..(t + 1) * d])?;
            }
            cursor_tok = need;
        }

        let rem_toks = total_toks - cursor_tok;
        let full_blocks = rem_toks / self.block_size;
        if full_blocks >= 4 {
            let bsz = self.block_size;
            let stride = self.block_stride_bytes;
            let rec_bytes = self.token_record_bytes;
            let base_f = cursor_tok * d;

            let packed: Vec<(Vec<f32>, Vec<f32>, Vec<u8>)> = (0..full_blocks)
                .into_par_iter()
                .map(|blk_i| {
                    let tok_start = blk_i * bsz;
                    let mut xmin = vec![f32::INFINITY; d];
                    let mut xmax = vec![f32::NEG_INFINITY; d];
                    let mut raw = vec![0u8; stride];
                    let mut kq = vec![0i8; d];
                    let mut vq = vec![0i8; d];
                    for t in 0..bsz {
                        let f_off = base_f + (tok_start + t) * d;
                        let ks_bits = quantize_token_i8(&k_flat[f_off..f_off + d], &mut kq);
                        let vs_bits = quantize_token_i8(&v_flat[f_off..f_off + d], &mut vq);
                        let ks = f16_bits_to_f32(ks_bits);
                        for j in 0..d {
                            let x = f32::from(kq[j]) * ks;
                            if x < xmin[j] {
                                xmin[j] = x;
                            }
                            if x > xmax[j] {
                                xmax[j] = x;
                            }
                        }
                        let dst_off = t * rec_bytes;
                        for j in 0..d {
                            raw[dst_off + j] = kq[j] as u8;
                            raw[dst_off + d + j] = vq[j] as u8;
                        }
                        let ks_b = ks_bits.to_le_bytes();
                        let vs_b = vs_bits.to_le_bytes();
                        raw[dst_off + 2 * d] = ks_b[0];
                        raw[dst_off + 2 * d + 1] = ks_b[1];
                        raw[dst_off + 2 * d + 2] = vs_b[0];
                        raw[dst_off + 2 * d + 3] = vs_b[1];
                    }
                    (xmin, xmax, raw)
                })
                .collect();

            for (xmin, xmax, raw_blk) in packed {
                let box_idx = self.boxes.push_box_from_bounds(&xmin, &xmax)?;
                let file_offset = (box_idx as u64) * (stride as u64);
                if self.write_buf_len > 0
                    && (file_offset
                        != self
                            .write_buf_base_offset
                            .saturating_add(self.write_buf_len as u64)
                        || self.write_buf_len + stride > self.write_buf.len())
                {
                    self.flush_write_buffer()?;
                }
                if self.write_buf_len == 0 {
                    self.write_buf_base_offset = file_offset;
                }
                let dst =
                    &mut self.write_buf.as_mut_slice()[self.write_buf_len..self.write_buf_len + stride];
                dst.copy_from_slice(&raw_blk);
                self.write_buf_len += stride;
                self.total_flushed_tokens += bsz;
                if self.write_buf_len + stride > self.write_buf.len() {
                    self.flush_write_buffer()?;
                }
            }
            cursor_tok += full_blocks * bsz;
        }

        for t in cursor_tok..total_toks {
            self.push_token(&k_flat[t * d..(t + 1) * d], &v_flat[t * d..(t + 1) * d])?;
        }
        Ok(())
    }

    /// Flush the current staging tail (`1..=block_size` tokens) into the `O(1)` 256 KiB Direct-IO
    /// coalescing buffer and index its IEEE-754-sound `DC-Box` + Level-2 Super-Box.
    pub fn flush_tail_block(&mut self) -> Result<(), String> {
        let n_toks = self.tail_ks_f16.len();
        if n_toks == 0 {
            return Ok(());
        }
        let d = self.head_dim;
        let box_idx = self.boxes.push_box_from_i8(&self.tail_k_i8, &self.tail_ks_f16)?;
        let file_offset = (box_idx as u64) * (self.block_stride_bytes as u64);

        if self.write_buf_len > 0
            && (file_offset != self.write_buf_base_offset.saturating_add(self.write_buf_len as u64)
                || self.write_buf_len + self.block_stride_bytes > self.write_buf.len())
        {
            self.flush_write_buffer()?;
        }
        if self.write_buf_len == 0 {
            self.write_buf_base_offset = file_offset;
        }

        let dst_start = self.write_buf_len;
        let dst_end = dst_start + self.block_stride_bytes;
        let dst = &mut self.write_buf.as_mut_slice()[dst_start..dst_end];
        let payload_bytes = n_toks * self.token_record_bytes;
        let mut cursor = 0usize;
        for t in 0..n_toks {
            let k_slice = &self.tail_k_i8[t * d..(t + 1) * d];
            let v_slice = &self.tail_v_i8[t * d..(t + 1) * d];
            for &b in k_slice {
                dst[cursor] = b as u8;
                cursor += 1;
            }
            for &b in v_slice {
                dst[cursor] = b as u8;
                cursor += 1;
            }
            let ks_b = self.tail_ks_f16[t].to_le_bytes();
            let vs_b = self.tail_vs_f16[t].to_le_bytes();
            dst[cursor] = ks_b[0];
            dst[cursor + 1] = ks_b[1];
            dst[cursor + 2] = vs_b[0];
            dst[cursor + 3] = vs_b[1];
            cursor += 4;
        }
        if payload_bytes < self.block_stride_bytes {
            dst[payload_bytes..].fill(0);
        }
        self.write_buf_len = dst_end;
        self.total_flushed_tokens += n_toks;

        self.tail_k_i8.clear();
        self.tail_v_i8.clear();
        self.tail_ks_f16.clear();
        self.tail_vs_f16.clear();

        if self.write_buf_len + self.block_stride_bytes > self.write_buf.len() {
            self.flush_write_buffer()?;
        }
        Ok(())
    }

    /// Persist the compact Level-1 `.box` index + BLAKE3-verified `meta.json` atomically so this
    /// multi-100K/1M-token session can be cold-resumed in milliseconds across restarts.
    pub fn save_session(&mut self) -> Result<HorizonSessionManifest, String> {
        if !self.tail_ks_f16.is_empty() {
            self.flush_tail_block()?;
        }
        self.flush_write_buffer()?;
        self.blk_file.flush_and_evict_cache();
        let box_path = self.session_dir.join("kv.box");
        let box_bytes_vec = serialize_boxes_binary(&self.boxes);
        let box_hash = blake3::hash(&box_bytes_vec).to_hex().to_string();

        let box_tmp = self.session_dir.join("kv.box.tmp");
        std::fs::write(&box_tmp, &box_bytes_vec)
            .map_err(|e| format!("Failed writing HorizonKV box index: {e}"))?;
        std::fs::rename(&box_tmp, &box_path)
            .map_err(|e| format!("Failed committing HorizonKV box index: {e}"))?;

        let manifest = HorizonSessionManifest {
            version: 1,
            session_id: self.session_id.clone(),
            model_hint: self.model_hint.clone(),
            head_dim: self.head_dim,
            block_size: self.block_size,
            super_block_factor: self.boxes.super_block_factor,
            total_tokens: self.total_flushed_tokens,
            num_boxes: self.boxes.num_boxes,
            block_stride_bytes: self.block_stride_bytes,
            blk_bytes: self.blk_file.logical_len,
            box_bytes: box_bytes_vec.len() as u64,
            box_blake3_hex: box_hash,
            direct_io_mode: self.blk_file.mode.as_str().to_string(),
            created_at_utc: crate::utc_now(),
        };

        let meta_tmp = self.session_dir.join("meta.json.tmp");
        let meta_path = self.session_dir.join("meta.json");
        let meta_txt = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("Failed serializing HorizonKV manifest: {e}"))?;
        std::fs::write(&meta_tmp, meta_txt)
            .map_err(|e| format!("Failed writing HorizonKV manifest: {e}"))?;
        std::fs::rename(&meta_tmp, &meta_path)
            .map_err(|e| format!("Failed committing HorizonKV manifest: {e}"))?;

        Ok(manifest)
    }

    /// Cold-resume an immutable persisted `L4` session directly from NVMe in milliseconds
    /// (zero re-prefill, BLAKE3 integrity verified on `.box` index).
    pub fn load_session(session_dir: &Path, direct_io: bool) -> Result<(Self, HorizonSessionManifest, f64), String> {
        let t0 = Instant::now();
        let meta_path = session_dir.join("meta.json");
        let meta_raw = std::fs::read_to_string(&meta_path)
            .map_err(|e| format!("Failed reading HorizonKV manifest '{}': {e}", meta_path.display()))?;
        let manifest: HorizonSessionManifest = serde_json::from_str(&meta_raw)
            .map_err(|e| format!("Invalid HorizonKV manifest: {e}"))?;

        let box_path = session_dir.join("kv.box");
        let box_raw = std::fs::read(&box_path)
            .map_err(|e| format!("Failed reading HorizonKV box index: {e}"))?;
        let actual_hash = blake3::hash(&box_raw).to_hex().to_string();
        if actual_hash != manifest.box_blake3_hex {
            return Err("HorizonKV box index BLAKE3 integrity verification failed".into());
        }
        let boxes = deserialize_boxes_binary(
            &box_raw,
            manifest.head_dim,
            manifest.block_size,
            manifest.super_block_factor,
            manifest.num_boxes,
        )?;
        let blk_path = session_dir.join("kv.blk");
        let blk_file = DirectIoFile::open(&blk_path, direct_io, false)?;
        let token_record_bytes = 2 * manifest.head_dim + 4;
        let write_buf = AlignedSectorBuf::new_zeroed(
            DIRECT_IO_WRITE_COALESCE_BYTES.max(manifest.block_stride_bytes),
        )?;

        let archive = Self {
            session_dir: session_dir.to_path_buf(),
            session_id: manifest.session_id.clone(),
            model_hint: manifest.model_hint.clone(),
            head_dim: manifest.head_dim,
            block_size: manifest.block_size,
            token_record_bytes,
            block_stride_bytes: manifest.block_stride_bytes,
            direct_io_enabled: direct_io,
            blk_file,
            boxes,
            total_flushed_tokens: manifest.total_tokens,
            tail_k_i8: Vec::new(),
            tail_v_i8: Vec::new(),
            tail_ks_f16: Vec::new(),
            tail_vs_f16: Vec::new(),
            write_buf,
            write_buf_base_offset: 0,
            write_buf_len: 0,
            total_nvme_bytes_written: manifest.blk_bytes,
            total_nvme_bytes_read: 0,
            total_queries: 0,
        };
        let reload_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        Ok((archive, manifest, reload_ms))
    }

    /// Decode packed `(k_i8, v_i8, k_scale, v_scale)` records for one block slice at `box_idx`.
    fn decode_block_slice(&self, box_idx: usize, raw_block: &[u8]) -> Vec<RetrievedColdToken> {
        let start_tok = box_idx * self.block_size;
        let count = self
            .total_flushed_tokens
            .saturating_sub(start_tok)
            .min(self.block_size);
        let d = self.head_dim;
        let mut out = Vec::with_capacity(count);
        for t in 0..count {
            let base = t * self.token_record_bytes;
            let k_i8: Vec<i8> = raw_block[base..base + d].iter().map(|&b| b as i8).collect();
            let v_i8: Vec<i8> = raw_block[base + d..base + 2 * d]
                .iter()
                .map(|&b| b as i8)
                .collect();
            let ks_bits = u16::from_le_bytes([raw_block[base + 2 * d], raw_block[base + 2 * d + 1]]);
            let vs_bits =
                u16::from_le_bytes([raw_block[base + 2 * d + 2], raw_block[base + 2 * d + 3]]);
            out.push(RetrievedColdToken {
                token_pos: start_tok + t,
                score: 0.0,
                k_i8,
                k_scale: f16_bits_to_f32(ks_bits),
                v_i8,
                v_scale: f16_bits_to_f32(vs_bits),
            });
        }
        out
    }

    /// Read a batch of blocks in ascending LBA order with contiguous-span coalescing and
    /// contention-free multi-lane Direct-IO (QD8 on Windows via dedicated handles, QD-multi
    /// lock-free `O_DIRECT` `pread` on Linux/macOS).
    fn read_blocks_batch(&self, box_indices: &[usize]) -> Result<(Vec<RetrievedColdToken>, u64), String> {
        if box_indices.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let mut sorted: Vec<usize> = box_indices.to_vec();
        sorted.sort_unstable();
        sorted.dedup();

        // Coalesce adjacent block IDs into contiguous multi-block NVMe DMA runs (max 16 blocks/run).
        let mut runs: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
        let mut i = 0usize;
        while i < sorted.len() {
            let start = sorted[i];
            let mut len = 1usize;
            while i + len < sorted.len() && sorted[i + len] == start + len && len < 16 {
                len += 1;
            }
            runs.push((start, len));
            i += len;
        }

        let lanes = self.blk_file.parallel_read_lanes().min(runs.len()).max(1);
        let read_run = |lane: usize, start_box: usize, run_len: usize| -> Result<(Vec<RetrievedColdToken>, u64), String> {
            let total_bytes = run_len * self.block_stride_bytes;
            let file_offset = (start_box as u64) * (self.block_stride_bytes as u64);
            let raw = self.blk_file.read_range_with_lane(lane, file_offset, total_bytes)?;
            let mut toks = Vec::with_capacity(run_len * self.block_size);
            for offset_idx in 0..run_len {
                let blk_slice = &raw[offset_idx * self.block_stride_bytes..(offset_idx + 1) * self.block_stride_bytes];
                toks.append(&mut self.decode_block_slice(start_box + offset_idx, blk_slice));
            }
            Ok((toks, align_up_sector(total_bytes) as u64))
        };

        let mut pool = Vec::with_capacity(sorted.len() * self.block_size);
        let mut total_bytes = 0u64;
        if lanes <= 1 {
            for (start_box, run_len) in runs {
                let (mut toks, bytes) = read_run(0, start_box, run_len)?;
                total_bytes = total_bytes.saturating_add(bytes);
                pool.append(&mut toks);
            }
        } else {
            // 1:1 lane partitioning ensures zero two threads ever touch the same Windows HANDLE!
            let lane_results: Vec<Result<(Vec<RetrievedColdToken>, u64), String>> = (0..lanes)
                .into_par_iter()
                .map(|lane| {
                    let mut lane_toks = Vec::new();
                    let mut lane_bytes = 0u64;
                    let mut idx = lane;
                    while idx < runs.len() {
                        let (sb, rl) = runs[idx];
                        let (mut toks, b) = read_run(lane, sb, rl)?;
                        lane_bytes = lane_bytes.saturating_add(b);
                        lane_toks.append(&mut toks);
                        idx += lanes;
                    }
                    Ok((lane_toks, lane_bytes))
                })
                .collect();
            for res in lane_results {
                let (mut toks, bytes) = res?;
                total_bytes = total_bytes.saturating_add(bytes);
                pool.append(&mut toks);
            }
        }
        Ok((pool, total_bytes))
    }

    /// Query the `L4` NVMe archive using `DC-Box`/`QBox` pruning -> exact NVMe Direct-IO block read
    /// -> exact `int8` dot reranking -> `[-1..+4]` contiguous neighbor span expansion.
    #[allow(clippy::too_many_arguments)]
    pub fn query_top_tokens(
        &mut self,
        q: &[f32],
        top_boxes: usize,
        top_tokens: usize,
        expand_lo: isize,
        expand_hi: isize,
        scorer: Option<DecodeBoxScorerFn<'_>>,
    ) -> Result<(Vec<RetrievedColdToken>, L4QueryStats), String> {
        let d = self.head_dim;
        if q.len() != d {
            return Err("HorizonKV query head_dim mismatch".into());
        }
        let total = self.total_tokens();
        if total == 0 || top_tokens == 0 {
            return Ok((Vec::new(), L4QueryStats::default()));
        }

        // Ensure all coalesced cold blocks are flushed before parallel Direct-IO NVMe reads.
        self.flush_write_buffer()?;

        let t_score = Instant::now();
        let chosen_boxes = select_top_boxes_hierarchical(&self.boxes, q, top_boxes, scorer);
        let qbox_score_us = t_score.elapsed().as_secs_f64() * 1_000_000.0;

        let t_nvme = Instant::now();
        let chosen_ids: Vec<usize> = chosen_boxes.iter().map(|&(b_idx, _, _)| b_idx).collect();
        let (mut pool, mut nvme_bytes) = self.read_blocks_batch(&chosen_ids)?;
        let mut nvme_read_us = t_nvme.elapsed().as_secs_f64() * 1_000_000.0;

        // Always include the tiny `< block_size` in-RAM staging tail so recent evictions are never blind.
        for t in 0..self.tail_ks_f16.len() {
            pool.push(RetrievedColdToken {
                token_pos: self.total_flushed_tokens + t,
                score: 0.0,
                k_i8: self.tail_k_i8[t * d..(t + 1) * d].to_vec(),
                k_scale: f16_bits_to_f32(self.tail_ks_f16[t]),
                v_i8: self.tail_v_i8[t * d..(t + 1) * d].to_vec(),
                v_scale: f16_bits_to_f32(self.tail_vs_f16[t]),
            });
        }

        let t_rerank = Instant::now();
        for tok in &mut pool {
            let dot: f32 = q
                .iter()
                .zip(&tok.k_i8)
                .map(|(&qv, &kv)| qv * f32::from(kv))
                .sum();
            tok.score = dot * tok.k_scale;
        }
        pool.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));

        // Expand top anchors by `[expand_lo..=expand_hi]` and fetch any neighbor blocks not yet loaded.
        let anchor_count = (top_tokens / 3).max(8).min(pool.len());
        let anchor_positions: Vec<usize> = pool.iter().take(anchor_count).map(|t| t.token_pos).collect();
        let expanded_positions = expand_neighbor_spans(&anchor_positions, total, expand_lo, expand_hi, top_tokens);

        let mut by_pos: std::collections::BTreeMap<usize, RetrievedColdToken> =
            pool.into_iter().map(|t| (t.token_pos, t)).collect();
        let mut missing_boxes = std::collections::BTreeSet::new();
        for &pos in &expanded_positions {
            if !by_pos.contains_key(&pos) && pos < self.total_flushed_tokens {
                missing_boxes.insert(pos / self.block_size);
            }
        }
        let rerank_part1_us = t_rerank.elapsed().as_secs_f64() * 1_000_000.0;
        let missing_ids: Vec<usize> = missing_boxes.iter().copied().collect();
        let mut rerank_part2_us = 0.0f64;
        if !missing_ids.is_empty() {
            let t_nvme2 = Instant::now();
            let (toks, bytes) = self.read_blocks_batch(&missing_ids)?;
            nvme_read_us += t_nvme2.elapsed().as_secs_f64() * 1_000_000.0;
            nvme_bytes = nvme_bytes.saturating_add(bytes);
            let t_r2 = Instant::now();
            for mut tok in toks {
                let dot: f32 = q
                    .iter()
                    .zip(&tok.k_i8)
                    .map(|(&qv, &kv)| qv * f32::from(kv))
                    .sum();
                tok.score = dot * tok.k_scale;
                by_pos.entry(tok.token_pos).or_insert(tok);
            }
            rerank_part2_us = t_r2.elapsed().as_secs_f64() * 1_000_000.0;
        }

        let mut final_tokens = Vec::with_capacity(expanded_positions.len());
        for pos in expanded_positions {
            if let Some(tok) = by_pos.remove(&pos) {
                final_tokens.push(tok);
            }
        }
        let exact_rerank_us = rerank_part1_us + rerank_part2_us;

        self.total_nvme_bytes_read = self.total_nvme_bytes_read.saturating_add(nvme_bytes);
        self.total_queries = self.total_queries.saturating_add(1);

        let stats = L4QueryStats {
            boxes_scanned: self.boxes.num_boxes,
            boxes_read_from_nvme: chosen_boxes.len() + missing_boxes.len(),
            nvme_bytes_read: nvme_bytes,
            qbox_score_us,
            nvme_read_us,
            exact_rerank_us,
            tokens_returned: final_tokens.len(),
        };
        Ok((final_tokens, stats))
    }
}

/// Compact binary serialization of Level-1 boxes (`bmin | bmax | scale_f16 | l2_env`).
fn serialize_boxes_binary(boxes: &PackedKeyBoxes) -> Vec<u8> {
    let d = boxes.head_dim;
    let rec_len = 2 * d + 6;
    let mut out = Vec::with_capacity(boxes.num_boxes * rec_len);
    for b in 0..boxes.num_boxes {
        let off = b * d;
        for &v in &boxes.b_min[off..off + d] {
            out.push(v as u8);
        }
        for &v in &boxes.b_max[off..off + d] {
            out.push(v as u8);
        }
        out.extend_from_slice(&boxes.b_scale_f16[b].to_le_bytes());
        out.extend_from_slice(&boxes.b_l2_env[b].to_le_bytes());
    }
    out
}

fn deserialize_boxes_binary(
    raw: &[u8],
    head_dim: usize,
    block_size: usize,
    super_block_factor: usize,
    num_boxes: usize,
) -> Result<PackedKeyBoxes, String> {
    let rec_len = 2 * head_dim + 6;
    if raw.len() != num_boxes * rec_len {
        return Err(format!(
            "Corrupt HorizonKV box file: expected {} bytes, got {}",
            num_boxes * rec_len,
            raw.len()
        ));
    }
    let mut boxes = PackedKeyBoxes::new(head_dim, block_size, super_block_factor);
    boxes.num_boxes = num_boxes;
    boxes.b_min = Vec::with_capacity(num_boxes * head_dim);
    boxes.b_max = Vec::with_capacity(num_boxes * head_dim);
    boxes.b_scale_f16 = Vec::with_capacity(num_boxes);
    boxes.b_scale_f32 = Vec::with_capacity(num_boxes);
    boxes.b_l2_env = Vec::with_capacity(num_boxes);

    for b in 0..num_boxes {
        let base = b * rec_len;
        for &byte in &raw[base..base + head_dim] {
            boxes.b_min.push(byte as i8);
        }
        for &byte in &raw[base + head_dim..base + 2 * head_dim] {
            boxes.b_max.push(byte as i8);
        }
        let s_bits = u16::from_le_bytes([raw[base + 2 * head_dim], raw[base + 2 * head_dim + 1]]);
        let l2 = f32::from_le_bytes([
            raw[base + 2 * head_dim + 2],
            raw[base + 2 * head_dim + 3],
            raw[base + 2 * head_dim + 4],
            raw[base + 2 * head_dim + 5],
        ]);
        boxes.b_scale_f16.push(s_bits);
        boxes.b_scale_f32.push(f16_bits_to_f32(s_bits));
        boxes.b_l2_env.push(l2);
    }
    boxes.rebuild_all_super_boxes();
    Ok(boxes)
}
