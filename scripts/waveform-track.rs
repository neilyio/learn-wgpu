#!/usr/bin/env rust-script
//! ```cargo
//! [dependencies]
//! anyhow = "1.0"
//! winit = "0.30"
//! env_logger = "0.11"
//! log = "0.4"
//! wgpu = "26.0.1"
//! pollster = "0.3"
//! bytemuck = { version = "1.14", features = ["derive"] }
//! hound = "3.5"
//! reqwest = { version = "0.12", features = ["blocking"] }
//! minimp3 = "0.5"
//! memmap2 = "0.9"
//! ```

/*
   Single-file, rust-script runnable port of the SoundWidget waveform renderer.

   - Data model mirrors the original C++: SampleBlock with LUTs, SoundChannel, Sound.
   - Rendering path (GPU-first, WebGL2-safe): upload per-pixel vertical spans (yMinPx,yMaxPx)
     as a per-instance **vertex buffer** (not a storage buffer) and draw instanced quads.
     Overlays (selection, midlines, marker) are tiny rect draws.
   - Interaction & physics: target zoom/offset with damping, selection,
     playback marker smoothing ("m_playbackPos"), and zoom anchoring correction.

   Run:
     $ rust-script sound_widget.rs [optional_path_to_wav]
*/

use std::{
    collections::{HashSet, HashMap, VecDeque},
    env,
    f32::consts::PI,
    time::{Duration, Instant},
    fs::{File, OpenOptions},
    io::{Write, BufWriter, BufReader, Seek, SeekFrom, copy},
    path::{Path},
    sync::Arc,
};

use anyhow::{anyhow, Result};
use bytemuck::{Pod, Zeroable};
use hound::{SampleFormat, WavReader};
use log::*;
use memmap2::MmapOptions;
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::*,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey, ModifiersState},
    window::Window,
};

/// --------------------------- Utility --------------------------------------
#[inline]
fn srgb_u8_to_f32(c: u8) -> f32 { (c as f32) / 255.0 }
#[inline]
fn rgba_u8(r: u8, g: u8, b: u8, a: u8) -> [f32;4] {
    [srgb_u8_to_f32(r), srgb_u8_to_f32(g), srgb_u8_to_f32(b), srgb_u8_to_f32(a)]
}

/// --------------------------- Audio Data Model -----------------------------

const SAMPLE_MAX_V: i16 = i16::MAX;

/// LOD config: base stride and geometric growth.
const LOD_BASE: usize = 64;          // finest LUT chunk size
const LOD_FACTOR: usize = 4;          // 64 -> 256 -> 1024 -> 4096 ...
const LOD_MAX_LEVELS: usize = 8;      // enough to cover very long clips

/// Paging knobs (tune for your I/O pattern)
const PCM_PAGE_SAMPLES: usize = 64 * 1024; // samples per PCM page (~128 KB per page for i16)
const PCM_CACHE_PAGES: usize = 48;         // ~6 MB per channel working set by default

#[derive(Clone, Copy, Debug)]
struct SoundPos {
    block_idx: usize,
    sample_idx: usize,
}

/// --------------------------- Portable paged storage ------------------------
///
/// We avoid relying on OS paging by introducing an explicit paged cache. On
/// native we read from an mmapped source into page-sized Vec<i16> slots. In
/// the browser, swap in a different PageProvider (e.g. fetch/IndexedDB).

trait PageProvider: Send + Sync {
    /// Fill and return a page worth of samples starting at `page_index * page_samples`.
    /// Implementations may return a shorter tail page near EOF.
    fn read_page(&self, page_index: usize, page_samples: usize) -> Vec<i16>;
}

struct MmapPageProvider {
    map: Arc<memmap2::Mmap>,
    byte_offset: usize,
    len: usize, // samples
}
impl PageProvider for MmapPageProvider {
    fn read_page(&self, page_index: usize, page_samples: usize) -> Vec<i16> {
        let start = page_index * page_samples;
        if start >= self.len { return Vec::new(); }
        let end = (start + page_samples).min(self.len);
        let _bytes = (end - start) * std::mem::size_of::<i16>();
        unsafe {
            let ptr = self.map.as_ptr().add(self.byte_offset + start * 2) as *const i16;
            std::slice::from_raw_parts(ptr, end - start).to_vec()
        }
    }
}

struct PagedCacheState {
    pages: HashMap<usize, Vec<i16>>,
    lru: VecDeque<usize>,
    last_page: Option<usize>,
}

struct PagedI16 {
    page_samples: usize,
    capacity_pages: usize,
    len: usize,
    provider: Box<dyn PageProvider>,
    state: std::cell::RefCell<PagedCacheState>,
}
impl PagedI16 {
    fn new(provider: Box<dyn PageProvider>, len: usize, page_samples: usize, capacity_pages: usize) -> Self {
        Self {
            page_samples,
            capacity_pages: capacity_pages.max(1),
            len,
            provider,
            state: std::cell::RefCell::new(PagedCacheState {
                pages: HashMap::new(),
                lru: VecDeque::new(),
                last_page: None,
            }),
        }
    }
    fn page_of(&self, idx: usize) -> usize { idx / self.page_samples }
    fn ensure_page(&self, p: usize) {
        let mut st = self.state.borrow_mut();
        // Fast path: same as last page
        if st.last_page == Some(p) { return; }
        // Hit: keep LRU order (sequential scans don't need reshuffle)
        if st.pages.contains_key(&p) {
            st.last_page = Some(p);
            return;
        }
        // eviction
        if st.pages.len() >= self.capacity_pages {
            if let Some(evict) = st.lru.pop_front() {
                st.pages.remove(&evict);
            }
        }
        let data = self.provider.read_page(p, self.page_samples);
        st.pages.insert(p, data);
        st.lru.push_back(p);
        st.last_page = Some(p);
    }
    fn get(&self, idx: usize) -> i16 {
        if idx >= self.len { return 0; }
        let p = self.page_of(idx);
        self.ensure_page(p);
        let st = self.state.borrow();
        let base = p * self.page_samples;
        st.pages.get(&p).and_then(|v| v.get(idx - base)).copied().unwrap_or(0)
    }
    fn prefetch_range(&self, start: usize, count: usize) {
        if count == 0 { return; }
        let end = (start.saturating_add(count)).min(self.len);
        if end <= start { return; }
        let p0 = self.page_of(start);
        let p1 = self.page_of(end - 1);
        for p in p0..=p1 {
            self.ensure_page(p);
        }
    }
}

/// A small helper that can be either owned RAM, an mmapped slice, or a paged view.
#[derive(Clone)]
enum SliceI16 {
    Owned(Vec<i16>),
    Paged { inner: Arc<PagedI16> },
}
impl SliceI16 {
    fn len(&self) -> usize {
        match self {
            SliceI16::Owned(v) => v.len(),
            SliceI16::Paged { inner } => inner.len,
        }
    }
    fn get(&self, idx: usize) -> i16 {
        match self {
            SliceI16::Owned(v) => *v.get(idx).unwrap_or(&0),
            SliceI16::Paged { inner } => inner.get(idx),
        }
    }
    fn prefetch_range(&self, start: usize, count: usize) {
        if let SliceI16::Paged { inner } = self {
            inner.prefetch_range(start, count);
        }
        // Owned/Mapped: no-op (already resident).
    }
    fn as_slice(&self) -> &[i16] {
        match self {
            SliceI16::Owned(v) => v.as_slice(),
            SliceI16::Paged { .. } => panic!("Paged storage does not expose a full contiguous slice"),
        }
    }
    fn as_mut_slice(&mut self) -> Option<&mut [i16]> {
        match self {
            SliceI16::Owned(v) => Some(v.as_mut_slice()),
            SliceI16::Paged { .. } => None,
        }
    }
    fn set(&mut self, idx: usize, v: i16) {
        if let Some(s) = self.as_mut_slice() {
            s[idx] = v;
        } else {
            panic!("Attempt to mutate read-only slice");
        }
    }
}

#[derive(Clone)]
struct LutLevelSlice {
    stride: usize,           // number of input samples per item
    mins: SliceI16,          // length = ceil(block.len / stride)
    maxs: SliceI16,          // length = ceil(block.len / stride)
}

#[allow(dead_code)]
#[derive(Clone)]
struct SampleBlock {
    samples: SliceI16,       // PCM
    len: usize,
    luts: Vec<LutLevelSlice> // levels[0] is base LOD_BASE, then *4 each level
}
impl SampleBlock {
    const MAX_SAMPLES: usize = 131_072;

    fn new() -> Self {
        Self {
            samples: SliceI16::Owned(vec![0; Self::MAX_SAMPLES]),
            len: 0,
            luts: Vec::new(),
        }
    }
    #[inline] fn sample_set(&mut self, i: usize, v: i16) { self.samples.set(i, v); }

    /// Build a full pyramid in RAM (owned vectors).
    fn recalc_luts(&mut self) {
        self.luts.clear();
        if self.len == 0 { return; }

        // --- Level 0 (base) directly from PCM in LOD_BASE chunks
        let base_stride = LOD_BASE;
        let items0 = (self.len + base_stride - 1) / base_stride;
        let mut mins0 = vec![i16::MAX; items0];
        let mut maxs0 = vec![i16::MIN; items0];
        let s = self.samples.as_slice();
        for (i, chunk) in s[..self.len].chunks(base_stride).enumerate() {
            let mut mn = i16::MAX;
            let mut mx = i16::MIN;
            for &v in chunk {
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
            mins0[i] = mn; maxs0[i] = mx;
        }
        self.luts.push(LutLevelSlice {
            stride: base_stride,
            mins: SliceI16::Owned(mins0),
            maxs: SliceI16::Owned(maxs0),
        });

        // --- Coarser levels by merging previous 4:1
        while self.luts.len() < LOD_MAX_LEVELS {
            let prev = self.luts.last().unwrap();
            let next_stride = prev.stride.saturating_mul(LOD_FACTOR);
            if next_stride > Self::MAX_SAMPLES { break; }
            let prev_items = prev.mins.len();
            if prev_items == 0 { break; }
            let items = (prev_items + LOD_FACTOR - 1) / LOD_FACTOR;
            if items == 1 { // no benefit to coarser-within-block beyond this
                let pmins = prev.mins.as_slice(); let pmaxs = prev.maxs.as_slice();
                let mut mn = i16::MAX; let mut mx = i16::MIN;
                for j in 0..prev_items { let a = pmins[j]; if a < mn { mn = a; } let b = pmaxs[j]; if b > mx { mx = b; } }
                self.luts.push(LutLevelSlice {
                    stride: next_stride,
                    mins: SliceI16::Owned(vec![mn]),
                    maxs: SliceI16::Owned(vec![mx]),
                });
                break;
            }
            let mut mins = vec![i16::MAX; items];
            let mut maxs = vec![i16::MIN; items];
            let pmins = prev.mins.as_slice();
            let pmaxs = prev.maxs.as_slice();
            for i in 0..items {
                let base = i * LOD_FACTOR;
                let end = (base + LOD_FACTOR).min(prev_items);
                let mut mn = i16::MAX;
                let mut mx = i16::MIN;
                for j in base..end {
                    let a = pmins[j]; if a < mn { mn = a; }
                    let b = pmaxs[j]; if b > mx { mx = b; }
                }
                mins[i] = mn; maxs[i] = mx;
            }
            self.luts.push(LutLevelSlice {
                stride: next_stride,
                mins: SliceI16::Owned(mins),
                maxs: SliceI16::Owned(maxs),
            });
        }
    }
}

#[derive(Clone)]
struct SoundChannel {
    blocks: Vec<SampleBlock>,
    total_len: usize, // cached per-channel length in samples
}

/// Incremental scanner for monotonically increasing absolute sample indices.
#[derive(Clone, Copy)]
struct AbsScan { pos: SoundPos, abs: usize }

impl SoundChannel {
    fn get_sound_pos_from_sample_idx(&self, mut sample_idx: i64) -> SoundPos {
        let mut block_idx = 0usize;
        while block_idx < self.blocks.len() {
            let len = self.blocks[block_idx].len as i64;
            if sample_idx < len {
                break;
            }
            sample_idx -= len;
            block_idx += 1;
        }
        SoundPos {
            block_idx,
            sample_idx: sample_idx.max(0) as usize,
        }
    }
    /// Advance position across blocks; returns Some(block) we end on or None if beyond.
    fn increment_sound_pos(&self, pos: &mut SoundPos, mut num_samples: usize) -> Option<&SampleBlock> {
        if pos.block_idx >= self.blocks.len() {
            return None;
        }
        let mut block = &self.blocks[pos.block_idx];
        assert!(pos.sample_idx < block.len);
        while num_samples > 0 {
            if pos.sample_idx + num_samples < block.len {
                pos.sample_idx += num_samples;
                num_samples = 0;
            } else {
                let step = block.len - pos.sample_idx;
                num_samples -= step;
                pos.block_idx += 1;
                if pos.block_idx >= self.blocks.len() {
                    return None;
                }
                block = &self.blocks[pos.block_idx];
                pos.sample_idx = 0;
            }
        }
        Some(block)
    }
    fn get_length(&self) -> usize { self.total_len }

    #[inline]
    fn scan_init(&self, start_abs: usize) -> AbsScan {
        AbsScan {
            pos: self.get_sound_pos_from_sample_idx(start_abs as i64),
            abs: start_abs,
        }
    }

    /// Advance the scanner to `target_abs` (must be >= current abs), amortized O(1).
    #[inline]
    fn scan_advance_to(&self, scan: &mut AbsScan, target_abs: usize) {
        if target_abs > scan.abs {
            let step = target_abs - scan.abs;
            let _ = self.increment_sound_pos(&mut scan.pos, step);
            scan.abs = target_abs;
        }
    }

    /// Read sample at current scanner position (no bounds checks beyond block tail to next block).
    #[inline]
    fn scan_sample_at(&self, scan: &AbsScan) -> i16 {
        if scan.pos.block_idx >= self.blocks.len() { return 0; }
        let b = &self.blocks[scan.pos.block_idx];
        if scan.pos.sample_idx < b.len { b.samples.get(scan.pos.sample_idx) } else { 0 }
    }

    /// Read sample at (current abs + 1).
    #[inline]
    fn scan_peek_next(&self, scan: &AbsScan) -> i16 {
        if scan.pos.block_idx >= self.blocks.len() { return 0; }
        let b = &self.blocks[scan.pos.block_idx];
        if scan.pos.sample_idx + 1 < b.len {
            b.samples.get(scan.pos.sample_idx + 1)
        } else {
            // cross-block
            let mut tmp = scan.clone();
            if self.increment_sound_pos(&mut tmp.pos, 1).is_some() {
                self.scan_sample_at(&tmp)
            } else { self.scan_sample_at(scan) }
        }
    }



    /// Choose an LOD level for the given window (samples in this pixel).
    #[inline]
    fn pick_level_for(&self, samples_this_px: usize, block: &SampleBlock) -> usize {
        // largest stride <= samples_this_px
        let mut best = 0usize;
        for (i, lvl) in block.luts.iter().enumerate() {
            if lvl.stride <= samples_this_px { best = i; } else { break; }
        }
        best
    }

    /// Multi-level LUT gather with recursive refinement at edges for perfect smoothness.
    fn calc_min_max_for_range_lod(
        &self,
        pos: &mut SoundPos,
        num_samples: usize,
        out_min: &mut i16,
        out_max: &mut i16,
    ) {
        if pos.block_idx >= self.blocks.len() {
            *out_min = 0; *out_max = 0; return;
        }
        let block = &self.blocks[pos.block_idx];
        if block.len == 0 { *out_min = 0; *out_max = 0; return; }

        let mut mn = i16::MAX;
        let mut mx = i16::MIN;

        // Helper to merge in results
        #[inline] fn acc(mn: &mut i16, mx: &mut i16, a: i16, b: i16) {
            if a < *mn { *mn = a; }
            if b > *mx { *mx = b; }
        }

        // Small tail handler (raw scan, <= LOD_BASE only)
        #[inline]
        fn scan_raw(block: &SampleBlock, start: usize, count: usize) -> (i16, i16) {
            let mut mn = i16::MAX; let mut mx = i16::MIN;
            let end = (start + count).min(block.len);
            for i in start..end {
                let v = block.samples.get(i);
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
            (mn, mx)
        }

        // Recursive gather using level 'lvl_idx'
        fn gather(
            ch: &SoundChannel,
            mut pos: SoundPos,
            mut remaining: usize,
            lvl_idx: usize,
            mn_out: &mut i16,
            mx_out: &mut i16,
        ) {
            let mut block = &ch.blocks[pos.block_idx];
            let lvl = lvl_idx.min(block.luts.len().saturating_sub(1));
            let stride = block.luts[lvl].stride;
            let finer = lvl.saturating_sub(1);

            // 1) Align to stride boundary using finer level (or raw for base)
            let boundary = ((pos.sample_idx + stride) / stride) * stride;
            let head = boundary.saturating_sub(pos.sample_idx).min(remaining);
            if head > 0 {
                if lvl == 0 {
                    // explicit prefetch of PCM head
                    block.samples.prefetch_range(pos.sample_idx, head);
                    let (a,b) = scan_raw(block, pos.sample_idx, head);
                    acc(mn_out, mx_out, a, b);
                } else {
                    gather(ch, pos, head, finer, mn_out, mx_out);
                }
                if let Some(b) = ch.increment_sound_pos(&mut pos, head) { block = b; } else { return; }
                remaining -= head;
            }
            if remaining == 0 { return; }

            // 2) Full items at this level
            let cur_item = pos.sample_idx / stride;
            let items_in_block = ((block.len + stride - 1) / stride).saturating_sub(cur_item);
            let take_items = (remaining / stride).min(items_in_block);
            if take_items > 0 {
                // prefetch LUT spans deterministically
                block.luts[lvl].mins.prefetch_range(cur_item, take_items);
                block.luts[lvl].maxs.prefetch_range(cur_item, take_items);
                for i in 0..take_items {
                    let idx = cur_item + i;
                    let a = block.luts[lvl].mins.get(idx);
                    let b = block.luts[lvl].maxs.get(idx);
                    acc(mn_out, mx_out, a, b);
                }
                let adv = take_items * stride;
                if let Some(b) = ch.increment_sound_pos(&mut pos, adv) { block = b; } else { return; }
                remaining -= adv;
            }
            if remaining == 0 { return; }

            // 3) Cross-block spill or tail < stride: refine via finer level/raw
            if lvl == 0 {
                // Consume raw tail possibly spanning multiple blocks with explicit prefetch.
                let mut p = pos;
                let mut rem = remaining;
                let mut blk = block;
                while rem > 0 {
                    let avail = blk.len.saturating_sub(p.sample_idx);
                    let take = rem.min(avail);
                    if take == 0 { break; }
                    blk.samples.prefetch_range(p.sample_idx, take);
                    let (a,b) = scan_raw(blk, p.sample_idx, take);
                    acc(mn_out, mx_out, a, b);
                    rem -= take;
                    if rem == 0 { break; }
                    if let Some(nb) = ch.increment_sound_pos(&mut p, take) {
                        blk = nb;
                    } else {
                        break;
                    }
                }
            } else {
                gather(ch, pos, remaining, finer, mn_out, mx_out);
            }
        }

        // Pick best level for the window width at the *start*; refinement handles edges & drift.
        let lvl = self.pick_level_for(num_samples, block);
        gather(self, *pos, num_samples, lvl, &mut mn, &mut mx);
        // Finally advance 'pos' by the full window (for caller who iterates pixels)
        if let Some(b) = self.increment_sound_pos(pos, num_samples) { let _ = b; } // pos is updated
        *out_min = mn; *out_max = mx;
    }

    /// Port of CalcDisplayData with pixel-locked sampling to prevent shimmer
    fn calc_display_data(
        &self,
        start_sample_idx_f: f64,          // fractional offset allowed
        mins: &mut [i16],
        maxes: &mut [i16],
        width_in_pixels: usize,
        samples_per_pixel: f64,
    ) {
        // -------- Pixel-locked sampling (prevents shimmer) --------
        // Lock the center of each pixel's sample window to a grid that moves only
        // when the view crosses a *physical* pixel boundary. Identical in spirit
        // to Mixxx's xVisualFrame/maxSamplingRange rounding.
        let total = self.get_length().saturating_sub(1);
        if total == 0 { mins.fill(0); maxes.fill(0); return; }

        let spp = samples_per_pixel.max(1.0 / 4096.0); // avoid 0
        let half = 0.5 * spp;
        // Seed the first pixel's center on the spp grid.
        let first_center = (start_sample_idx_f / spp).round() * spp;

        // We'll walk a scanner forward monotonically; per-pixel we advance it to
        // the rounded window start and then gather using the LUT pyramid.
        let start0 = ((first_center - half).round()).clamp(0.0, total as f64) as usize;
        let mut scan = self.scan_init(start0);

        for x in 0..width_in_pixels {
            let center = first_center + (x as f64) * spp;
            let s0 = (center - half).round();
            let s1 = (center + half).round();

            // Integer, clamped window [i0, i1)
            let i0 = s0.clamp(0.0, total as f64) as usize;
            let mut i1 = s1.clamp(0.0, total as f64) as usize;
            if i1 <= i0 { i1 = (i0 + 1).min(total); }

            // Advance scanner to window start and gather min/max across the window.
            self.scan_advance_to(&mut scan, i0);
            let mut mn = 0i16;
            let mut mx = 0i16;
            let mut tmp_pos = scan.pos; // don't disturb the scanner; keep amortized O(1)
            self.calc_min_max_for_range_lod(&mut tmp_pos, i1 - i0, &mut mn, &mut mx);

            // Join vlines with previous to avoid gaps (same as before).
            if x > 0 {
                if mn > maxes[x - 1] {
                    mins[x] = maxes[x - 1] + 1;
                    maxes[x] = mx;
                } else if mx < mins[x - 1] {
                    maxes[x] = mins[x - 1] - 1;
                    mins[x] = mn;
                } else {
                    mins[x] = mn;
                    maxes[x] = mx;
                }
            } else {
                mins[x] = mn;
                maxes[x] = mx;
            }
        }
    }
}

#[derive(Clone)]
struct Sound {
    channels: Vec<SoundChannel>,
    num_channels: usize,
    sample_rate: u32,
    cached_len: i64, // length in samples per-channel
    filename: String,
}

/// --------------------------- Streaming Cache Builder ------------------------
/// Writes the .swcache file **without** ever holding the whole PCM in memory.
/// We build per-channel temp sections consisting of consecutive blocks, then
/// assemble the final file as: header → [channel0 blocks] → [channel1 blocks] → ...
struct CacheBuilder {
    nch: usize,
    sample_rate: u32,
    // Per-channel temp files holding: [block0][block1]...
    chans: Vec<ChannelTmp>,
    // Per-channel rolling block state while decoding input
    state: Vec<BlockState>,
}

struct ChannelTmp {
    path: std::path::PathBuf,
    f: BufWriter<File>,
    blocks: u32,
}
struct BlockState {
    pcm: Vec<i16>,          // grows up to SampleBlock::MAX_SAMPLES
    // streaming base (level-0) mins/maxs in chunks of LOD_BASE
    base_mins: Vec<i16>,
    base_maxs: Vec<i16>,
    cur_chunk_min: i16,
    cur_chunk_max: i16,
    cur_in_chunk: usize,    // 0..LOD_BASE
}

impl CacheBuilder {
    fn new(nch: usize, sample_rate: u32) -> anyhow::Result<Self> {
        fn mk_tmp(name: &str, ch: usize) -> anyhow::Result<ChannelTmp> {
            let mut p = std::env::temp_dir();
            // simple unique-ish path: name + pid + time + ch
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap();
            let pid = std::process::id();
            p.push(format!("{}.{}.{}.{}.swcpart", name, pid, t.as_micros(), ch));
            let f = BufWriter::new(File::create(&p)?);
            Ok(ChannelTmp { path: p, f, blocks: 0 })
        }
        Ok(Self {
            nch,
            sample_rate,
            chans: (0..nch).map(|i| mk_tmp("sound_channel", i)).collect::<Result<_,_>>()?,
            state: (0..nch).map(|_| BlockState {
                pcm: Vec::with_capacity(SampleBlock::MAX_SAMPLES),
                base_mins: Vec::new(),
                base_maxs: Vec::new(),
                cur_chunk_min: i16::MAX,
                cur_chunk_max: i16::MIN,
                cur_in_chunk: 0,
            }).collect(),
        })
    }

    #[inline]
    fn push_sample(&mut self, ch: usize, v: i16) -> anyhow::Result<()> {
        let st = &mut self.state[ch];
        st.pcm.push(v);
        // update current base-chunk
        if v < st.cur_chunk_min { st.cur_chunk_min = v; }
        if v > st.cur_chunk_max { st.cur_chunk_max = v; }
        st.cur_in_chunk += 1;
        if st.cur_in_chunk == LOD_BASE {
            st.base_mins.push(st.cur_chunk_min);
            st.base_maxs.push(st.cur_chunk_max);
            st.cur_chunk_min = i16::MAX;
            st.cur_chunk_max = i16::MIN;
            st.cur_in_chunk = 0;
        }

        if st.pcm.len() == SampleBlock::MAX_SAMPLES {
            self.flush_block(ch)?;
        }
        Ok(())
    }

    fn flush_block(&mut self, ch: usize) -> anyhow::Result<()> {
        let st = &mut self.state[ch];
        if st.pcm.is_empty() { return Ok(()); }

        // close tail chunk if partial
        if st.cur_in_chunk > 0 {
            st.base_mins.push(st.cur_chunk_min);
            st.base_maxs.push(st.cur_chunk_max);
            st.cur_chunk_min = i16::MAX;
            st.cur_chunk_max = i16::MIN;
            st.cur_in_chunk = 0;
        }

        // build coarser levels from base
        let mut levels: Vec<(usize, Vec<i16>, Vec<i16>)> = Vec::new();
        let mut stride = LOD_BASE;
        let mut mins = st.base_mins.clone();
        let mut maxs = st.base_maxs.clone();
        if !mins.is_empty() {
            levels.push((stride, mins.clone(), maxs.clone()));
            while levels.len() < LOD_MAX_LEVELS {
                // merge prev 4:1
                let prev_items = mins.len();
                if prev_items == 0 { break; }
                let items = (prev_items + LOD_FACTOR - 1) / LOD_FACTOR;
                stride = stride.saturating_mul(LOD_FACTOR);
                if items == 0 { break; }
                if items == 1 {
                    let mut mn = i16::MAX; let mut mx = i16::MIN;
                    for j in 0..prev_items {
                        let a = mins[j]; if a < mn { mn = a; }
                        let b = maxs[j]; if b > mx { mx = b; }
                    }
                    levels.push((stride, vec![mn], vec![mx]));
                    break;
                }
                let mut nmins = vec![i16::MAX; items];
                let mut nmaxs = vec![i16::MIN; items];
                for i in 0..items {
                    let base = i * LOD_FACTOR;
                    let end = (base + LOD_FACTOR).min(prev_items);
                    let mut mn = i16::MAX; let mut mx = i16::MIN;
                    for j in base..end {
                        let a = mins[j]; if a < mn { mn = a; }
                        let b = maxs[j]; if b > mx { mx = b; }
                    }
                    nmins[i] = mn; nmaxs[i] = mx;
                }
                mins = nmins; maxs = nmaxs;
                levels.push((stride, mins.clone(), maxs.clone()));
            }
        }

        // write block to this channel's temp file:
        let chan = &mut self.chans[ch];
        let len_u32 = st.pcm.len() as u32;
        chan.f.write_all(&len_u32.to_le_bytes())?;
        chan.f.write_all(bytemuck::cast_slice(&st.pcm))?;
        let nlv_u32 = levels.len() as u32;
        chan.f.write_all(&nlv_u32.to_le_bytes())?;
        for (stride, mins, maxs) in levels.into_iter() {
            chan.f.write_all(&(stride as u32).to_le_bytes())?;
            let items_u32 = mins.len() as u32;
            chan.f.write_all(&items_u32.to_le_bytes())?;
            chan.f.write_all(bytemuck::cast_slice(&mins))?;
            chan.f.write_all(bytemuck::cast_slice(&maxs))?;
        }
        chan.blocks += 1;

        // reset block state
        st.pcm.clear();
        st.base_mins.clear();
        st.base_maxs.clear();
        Ok(())
    }

    fn finish(mut self, cache_path: &Path) -> anyhow::Result<()> {
        // flush any tails
        for ch in 0..self.nch {
            self.flush_block(ch)?;
            self.chans[ch].f.flush()?;
        }

        // assemble final file
        let mut out = OpenOptions::new().write(true).create(true).truncate(true).read(true).open(cache_path)?;
        // header
        out.write_all(b"SWC1")?;
        for v in [1u32, self.nch as u32, self.sample_rate, LOD_BASE as u32, LOD_FACTOR as u32] {
            out.write_all(&v.to_le_bytes())?;
        }

        for ch in 0..self.nch {
            // write block count, then stream-copy the channel section
            let mut f = self.reopen_tmp_ro(ch)?;
            let bcount = self.chans[ch].blocks;
            out.write_all(&bcount.to_le_bytes())?;
            // stream without buffering the whole thing in RAM
            f.seek(SeekFrom::Start(0))?;
            copy(&mut f, &mut out)?;
        }

        // clean up temp files
        for ch in 0..self.nch {
            let _ = std::fs::remove_file(&self.chans[ch].path);
        }
        Ok(())
    }

    fn reopen_tmp_ro(&mut self, ch: usize) -> anyhow::Result<BufReader<File>> {
        self.chans[ch].f.flush()?;
        let f = File::open(&self.chans[ch].path)?;
        Ok(BufReader::new(f))
    }
}

impl Sound {
    fn new() -> Self {
        Self {
            channels: vec![],
            num_channels: 0,
            sample_rate: 44100,
            cached_len: -1,
            filename: String::new(),
        }
    }
    fn get_length(&mut self) -> i64 {
        if self.num_channels == 0 {
            return 0;
        }
        if self.cached_len < 0 {
            self.cached_len = self.channels[0].get_length() as i64;
        }
        self.cached_len
    }

    /// Load 16-bit PCM mono/stereo WAV **streaming** into .swcache (no in-RAM SampleBlocks).
    fn load_wav(path: &str) -> Result<Self> {
        let mut r = WavReader::open(path)?;
        let spec = r.spec();
        if spec.sample_format != SampleFormat::Int || spec.bits_per_sample != 16 {
            return Err(anyhow!("Only 16-bit PCM WAV supported"));
        }
        let channels = spec.channels as usize;
        if !(channels == 1 || channels == 2) {
            return Err(anyhow!("Only mono or stereo files supported"));
        }
        // 1) Stream decode → per-channel builder
        let mut builder = CacheBuilder::new(channels, spec.sample_rate)?;
        let mut ch_idx = 0usize;
        for s in r.samples::<i16>() {
            let v = s.unwrap_or(0);
            builder.push_sample(ch_idx, v)?;
            ch_idx = (ch_idx + 1) % channels;
        }
        // 2) Build sidecar cache
        let cache_path = {
            let mut p = std::path::PathBuf::from(path);
            p.set_extension("swcache");
            p
        };
        builder.finish(&cache_path)?;
        // 3) Construct Sound that maps the cache with paged PCM/LUTs
        let mut sound = Sound::new();
        sound.num_channels = channels;
        sound.sample_rate = spec.sample_rate;
        sound.filename = path.to_string();
        sound.channels = (0..channels).map(|_| SoundChannel { blocks: vec![], total_len: 0 }).collect();
        sound.try_map_existing_cache(&cache_path)?;
        sound.debug_assert_no_owned();
        Ok(sound)
    }
    
    /// Load MP3 data and convert to 16-bit PCM WAV-like format (streaming → .swcache)
    fn load_mp3(mp3_data: &[u8]) -> Result<Self> {
        let mut decoder = minimp3::Decoder::new(mp3_data);
        // discover channel count/sample rate on first frame, build builder, then stream
        let mut builder: Option<CacheBuilder> = None;
        let mut out_channels = 0usize;
        let mut sample_rate = 44100u32;
        loop {
            match decoder.next_frame() {
                Ok(minimp3::Frame { data, sample_rate: sr, channels: ch, .. }) => {
                    sample_rate = sr as u32;
                    let src_channels = ch as usize;
                    out_channels = src_channels.min(2);
                    if builder.is_none() {
                        builder = Some(CacheBuilder::new(out_channels, sample_rate)?);
                    }
                    let b = builder.as_mut().unwrap();
                    // data is interleaved i16
                    let frames = data.len() / src_channels;
                    for f in 0..frames {
                        for ch_o in 0..out_channels {
                            let v = data[f * src_channels + ch_o];
                            b.push_sample(ch_o, v)?;
                        }
                    }
                }
                Err(minimp3::Error::Eof) => break,
                Err(e) => return Err(anyhow!("MP3 decode error: {:?}", e)),
            }
        }
        let Some(builder) = builder else { return Err(anyhow!("No audio data found in MP3")); };
        let mut cache_path = std::env::temp_dir();
        cache_path.push("mp3_audio.swcache");
        builder.finish(&cache_path)?;

        let mut sound = Sound::new();
        sound.num_channels = out_channels;
        sound.sample_rate = sample_rate;
        sound.filename = "mp3_audio".to_string();
        sound.channels = (0..out_channels).map(|_| SoundChannel { blocks: vec![], total_len: 0 }).collect();
        sound.try_map_existing_cache(&cache_path)?;
        sound.debug_assert_no_owned();
        Ok(sound)
    }

    /// Write a compact cache (PCM + all LUT levels) and remap blocks to be disk-backed.

    fn try_map_existing_cache(&mut self, cache_path: &Path) -> Result<()> {
        let file = OpenOptions::new().read(true).open(cache_path)?;
        let map = unsafe { MmapOptions::new().map(&file)? };
        let map = Arc::new(map);
        // Parse
        let mut off = 0usize;
        let data = map.as_ref();
        // magic
        if off + 4 > data.len() { return Err(anyhow!("cache too small")); }
        if &data[off..off+4] != b"SWC1" { return Err(anyhow!("bad cache magic")); }
        off += 4;
        if off + 4 > data.len() { return Err(anyhow!("cache truncated")); }
        let v = u32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]);
        off += 4;
        if v != 1 { return Err(anyhow!("bad cache version")); }
        if off + 16 > data.len() { return Err(anyhow!("cache truncated")); }
        let nch = u32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]) as usize;
        off += 4;
        let sr = u32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]);
        off += 4;
        let _base = u32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]) as usize;
        off += 4;
        let _fac = u32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]) as usize;
        off += 4;
        if nch != self.num_channels || sr != self.sample_rate {
            return Err(anyhow!("cache does not match audio (channels/sample_rate)"));
        }
        // For each channel, rebuild blocks as mapped slices
        for ch in 0..nch {
            if off + 4 > data.len() { return Err(anyhow!("cache truncated")); }
            let bcount = u32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]) as usize;
            off += 4;
            let mut mapped_blocks = Vec::with_capacity(bcount);
            for _ in 0..bcount {
                if off + 4 > data.len() { return Err(anyhow!("cache truncated")); }
                let len = u32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]) as usize;
                off += 4;
                let pcm_off = off;
                let pcm_bytes = len * std::mem::size_of::<i16>();
                if off + pcm_bytes > data.len() { return Err(anyhow!("cache truncated")); }
                off += pcm_bytes;

                if off + 4 > data.len() { return Err(anyhow!("cache truncated")); }
                let nlv = u32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]) as usize;
                off += 4;
                let mut luts = Vec::with_capacity(nlv);
                for _ in 0..nlv {
                    if off + 8 > data.len() { return Err(anyhow!("cache truncated")); }
                    let stride = u32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]) as usize;
                    off += 4;
                    let items = u32::from_le_bytes([data[off], data[off+1], data[off+2], data[off+3]]) as usize;
                    off += 4;
                    let mins_off = off;
                    let mins_bytes = items * std::mem::size_of::<i16>();
                    if off + mins_bytes > data.len() { return Err(anyhow!("cache truncated")); }
                    off += mins_bytes;
                    let maxs_off = off;
                    let maxs_bytes = items * std::mem::size_of::<i16>();
                    if off + maxs_bytes > data.len() { return Err(anyhow!("cache truncated")); }
                    off += maxs_bytes;
                    // Build paged views for LUTs (deterministic caching).
                    let lut_page = 4096;      // items per page for LUTs
                    let lut_cap  = 32;        // ~32 pages in cache
                    let mins_paged = SliceI16::Paged {
                        inner: Arc::new(PagedI16::new(
                            Box::new(MmapPageProvider { map: map.clone(), byte_offset: mins_off, len: items }),
                            items, lut_page, lut_cap,
                        ))
                    };
                    let maxs_paged = SliceI16::Paged {
                        inner: Arc::new(PagedI16::new(
                            Box::new(MmapPageProvider { map: map.clone(), byte_offset: maxs_off, len: items }),
                            items, lut_page, lut_cap,
                        ))
                    };
                    luts.push(LutLevelSlice { stride, mins: mins_paged, maxs: maxs_paged });
                }
                // Page PCM as well (not just LUTs) to bound residency deterministically
                let block_pages = (len + PCM_PAGE_SAMPLES - 1) / PCM_PAGE_SAMPLES;
                let pcm_capacity = PCM_CACHE_PAGES.min(block_pages.max(1));
                let pcm_paged = SliceI16::Paged {
                    inner: Arc::new(PagedI16::new(
                        Box::new(MmapPageProvider {
                            map: map.clone(),
                            byte_offset: pcm_off,
                            len,
                        }),
                        len,
                        PCM_PAGE_SAMPLES,
                        pcm_capacity,
                    )),
                };
                mapped_blocks.push(SampleBlock {
                    samples: pcm_paged,
                    len,
                    luts,
                });
            }
            let total_len: usize = mapped_blocks.iter().map(|b| b.len).sum();
            self.channels[ch] = SoundChannel {
                blocks: mapped_blocks,
                total_len,
            };
        }
        Ok(())
    }

    fn debug_assert_no_owned(&self) {
        for (ci, ch) in self.channels.iter().enumerate() {
            for (bi, b) in ch.blocks.iter().enumerate() {
                match &b.samples {
                    SliceI16::Owned(_) => {
                        warn!("Block {}/{} still Owned PCM (should be Paged/Mapped)", ci, bi);
                    }
                    _ => {}
                }
                for (li, lvl) in b.luts.iter().enumerate() {
                    if matches!(lvl.mins, SliceI16::Owned(_)) || matches!(lvl.maxs, SliceI16::Owned(_)) {
                        warn!("LUT {}/{} level {} still Owned (should be Paged)", ci, bi, li);
                    }
                }
            }
        }
    }
}

/// Function to fetch MP3 from CDN
fn fetch_mp3_from_cdn(url: &str) -> Result<Vec<u8>> {
    println!("Fetching MP3 from: {}", url);
    let response = reqwest::blocking::get(url)?;
    if !response.status().is_success() {
        return Err(anyhow!("Failed to fetch MP3: HTTP {}", response.status()));
    }
    let bytes = response.bytes()?;
    println!("Downloaded {} bytes", bytes.len());
    Ok(bytes.to_vec())
}

/// ------------------------ Input State (g_input-like) ----------------------

struct InputState {
    mouse_x: i32,
    mouse_y: i32,
    last_mouse_x: i32,
    last_mouse_y: i32,
    mouse_vel_x: f64,
    mouse_vel_z_steps: i32, // wheel "clicks" accumulated this frame
    lmb: bool,
    lmb_clicked: bool,
    lmb_unclicked: bool,
    mmb: bool,
    mmb_unclicked: bool,
    rmb: bool,
    wheel_pan_x: f64,       // accumulate horizontal wheel/trackpad delta for panning
    keys_down: HashSet<KeyCode>,
    keys_pressed_this_frame: HashSet<KeyCode>,
    // Track modifier state (Command on macOS etc.)
    mods: ModifiersState,
}
impl InputState {
    fn new() -> Self {
        Self {
            mouse_x: 0,
            mouse_y: 0,
            last_mouse_x: 0,
            last_mouse_y: 0,
            mouse_vel_x: 0.0,
            mouse_vel_z_steps: 0,
            lmb: false,
            lmb_clicked: false,
            lmb_unclicked: false,
            mmb: false,
            mmb_unclicked: false,
            rmb: false,
            wheel_pan_x: 0.0,
            keys_down: HashSet::new(),
            keys_pressed_this_frame: HashSet::new(),
            mods: ModifiersState::empty(),
        }
    }
    fn on_modifiers(&mut self, m: winit::event::Modifiers) {
        self.mods = m.state();
    }
    fn begin_frame(&mut self) {
        self.mouse_vel_x = 0.0;
        self.mouse_vel_z_steps = 0;
        self.wheel_pan_x = 0.0;
        self.lmb_clicked = false;
        self.lmb_unclicked = false;
        self.mmb_unclicked = false;
        self.keys_pressed_this_frame.clear();
    }
    fn end_frame(&mut self) {
        self.last_mouse_x = self.mouse_x;
        self.last_mouse_y = self.mouse_y;
    }
    fn on_cursor(&mut self, x: f64, y: f64) {
        self.mouse_x = x.round() as i32;
        self.mouse_y = y.round() as i32;
        self.mouse_vel_x = (self.mouse_x - self.last_mouse_x) as f64;
    }
    fn on_mouse_input(&mut self, button: MouseButton, pressed: bool) {
        match button {
            MouseButton::Left => {
                if pressed && !self.lmb {
                    self.lmb_clicked = true;
                }
                if !pressed && self.lmb {
                    self.lmb_unclicked = true;
                }
                self.lmb = pressed;
            }
            MouseButton::Middle => {
                if !pressed && self.mmb {
                    self.mmb_unclicked = true;
                }
                self.mmb = pressed;
            }
            MouseButton::Right => {
                self.rmb = pressed;
            }
            _ => {}
        }
    }
    fn on_wheel(&mut self, delta: MouseScrollDelta) {
        // On macOS, Command is the "super" modifier.
        let cmd_held = self.mods.super_key();
        match delta {
            // "Line" deltas are wheel-tick-ish; scale to pixels for consistent feel.
            MouseScrollDelta::LineDelta(x, y) => {
                if cmd_held {
                    // Cmd + vertical = zoom. Ignore horizontal while zooming.
                    if y > 0.0 { self.mouse_vel_z_steps += 1; }
                    else if y < 0.0 { self.mouse_vel_z_steps -= 1; }
                } else {
                    // Any scroll (horizontal OR vertical) pans the timeline horizontally.
                    // Map vertical motion into horizontal pan too.
                    self.wheel_pan_x += (x as f64 + y as f64) * 40.0;
                }
            }
            MouseScrollDelta::PixelDelta(p) => {
                if cmd_held {
                    if p.y > 0.0 { self.mouse_vel_z_steps += 1; }
                    else if p.y < 0.0 { self.mouse_vel_z_steps -= 1; }
                } else {
                    // Pixel-precise trackpad pan: combine x and y into horizontal pan.
                    self.wheel_pan_x += p.x + p.y;
                }
            }
        }
    }
    fn on_key(&mut self, code: KeyCode, pressed: bool) {
        if pressed {
            if !self.keys_down.contains(&code) {
                self.keys_pressed_this_frame.insert(code.clone());
            }
            self.keys_down.insert(code);
        } else {
            self.keys_down.remove(&code);
        }
    }
    fn key(&self, kc: KeyCode) -> bool {
        self.keys_down.contains(&kc)
    }
    fn key_down(&self, kc: KeyCode) -> bool {
        self.keys_pressed_this_frame.contains(&kc)
    }
}

/// ----------------------------- SoundWidget -------------------------------

struct SoundWidget {
    // Geometry
    width: i32,
    height: i32,
    left: i32,
    top: i32,

    // State
    target_hzoom_ratio: f64,
    target_hoffset: f64,
    playback_pos: f64,

    selection_start: i64,
    selection_end: i64,
    selecting: bool,

    // Playback
    playback_idx: i64,
    is_playing: bool,

    h_offset: f64,
    h_zoom_ratio: f64,

    display_mins: Vec<i16>,
    display_maxes: Vec<i16>,

    // Dots layer (optional)
    show_sample_dots: bool,
    dots_scratch: Vec<CircleInstance>,
    lines_scratch: Vec<LineInstance>,

    // Data
    sound: Option<Sound>,

    // Misc
    can_sleep_hint: bool,
}
impl SoundWidget {
    // Allow much deeper zoom-in (smaller samples-per-pixel).
    // 1/4096 ≈ 0.000244 => up to ~4096 px per sample at maximum zoom.
    const MIN_SPP: f64 = 1.0 / 4096.0;
    const DOTS_MIN_SPACING_PX: f32 = 0.75; // only draw dots if samples are ≥0.75 px apart
    
    fn is_animating(&self, input: &InputState) -> bool {
        const EPS: f64 = 0.0008;
        // Check if currently dragging/selecting
        input.lmb || input.mmb || input.rmb || self.selecting ||
        // Check if zoom/pan are converging to targets
        (self.h_zoom_ratio - self.target_hzoom_ratio).abs() > EPS ||
        (self.h_offset - self.target_hoffset).abs() > EPS ||
        // Check if mouse has velocity
        input.mouse_vel_x.abs() > EPS ||
        // Check if playback is active
        self.is_playing
    }
    fn new() -> Self {
        Self {
            width: 20,
            height: 20,
            left: 0,
            top: 0,
            target_hzoom_ratio: -1.0,
            target_hoffset: 0.0,
            playback_pos: -1.0,
            selection_start: -1,
            selection_end: -1,
            selecting: false,
            playback_idx: 0,
            is_playing: false,
            h_offset: 0.0,
            h_zoom_ratio: -1.0,
            display_mins: vec![],
            display_maxes: vec![],
            show_sample_dots: true,     // optional layer: on by default; press 'D' to toggle
            dots_scratch: Vec::with_capacity(4096),
            lines_scratch: Vec::with_capacity(4096),
            sound: None,
            can_sleep_hint: false,
        }
    }
    fn set_rect(&mut self, x: i32, y: i32, w: i32, h: i32) {
        self.left = x;
        self.top = y;
        if w != self.width || h != self.height {
            self.width = w;
            self.height = h;
            self.display_mins = vec![0; self.width.max(1) as usize];
            self.display_maxes = vec![0; self.width.max(1) as usize];
        }
    }
    fn open_wav(&mut self, path: &str) -> Result<()> {
        let s = Sound::load_wav(path)?;
        self.sound = Some(s);
        self.h_offset = 0.0;
        self.target_hoffset = 0.0;
        self.h_zoom_ratio = -1.0;
        self.target_hzoom_ratio = -1.0;
        self.playback_pos = -1.0;
        self.selection_start = -1;
        self.selection_end = -1;
        self.playback_idx = 0;
        self.is_playing = false;
        Ok(())
    }
    fn open_mp3_data(&mut self, mp3_data: &[u8]) -> Result<()> {
        let s = Sound::load_mp3(mp3_data)?;
        self.sound = Some(s);
        self.h_offset = 0.0;
        self.target_hoffset = 0.0;
        self.h_zoom_ratio = -1.0;
        self.target_hzoom_ratio = -1.0;
        self.playback_pos = -1.0;
        self.selection_start = -1;
        self.selection_end = -1;
        self.playback_idx = 0;
        self.is_playing = false;
        Ok(())
    }
    
    fn open_synthetic(&mut self) {
        // 2 seconds stereo test tone @ 44100, L=440Hz, R=660Hz
        let sr = 44100u32;
        let frames = (2.0 * sr as f32) as usize;
        let mut sound = Sound::new();
        sound.num_channels = 2;
        sound.sample_rate = sr;
        sound.channels = vec![
            SoundChannel { blocks: vec![], total_len: 0 },
            SoundChannel { blocks: vec![], total_len: 0 },
        ];
        for ch in 0..2 {
            let mut written = 0usize;
            while written < frames {
                let mut b = SampleBlock::new();
                let mut i = 0usize;
                while i < SampleBlock::MAX_SAMPLES && written + i < frames {
                    let t = (written + i) as f32 / sr as f32;
                    let freq = if ch == 0 { 440.0 } else { 660.0 };
                    let val = (t * 2.0 * PI * freq).sin() * 0.6;
                    b.sample_set(i, (val * SAMPLE_MAX_V as f32) as i16);
                    i += 1;
                }
                b.len = i;
                b.recalc_luts();
                sound.channels[ch].blocks.push(b);
                written += i;
            }
            sound.channels[ch].total_len = written;
        }
        self.sound = Some(sound);
        self.h_offset = 0.0;
        self.target_hoffset = 0.0;
        self.h_zoom_ratio = -1.0;
        self.target_hzoom_ratio = -1.0;
        self.playback_pos = -1.0;
        self.selection_start = -1;
        self.selection_end = -1;
        self.playback_idx = 0;
        self.is_playing = false;
    }

    fn nearly_equal(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-5
    }

    fn is_mouse_in_bounds(&self, input: &InputState) -> bool {
        let x = input.mouse_x;
        let y = input.mouse_y;
        x >= self.left
            && x < self.left + self.width
            && y >= self.top
            && y < self.top + self.height
    }

    fn get_sample_index_from_screen_pos(&mut self, screen_x: i32) -> i64 {
        if let Some(snd) = &mut self.sound {
            let mut rv = self.h_offset + (screen_x - self.left) as f64 * self.h_zoom_ratio + 0.5;
            if rv < 0.0 {
                rv = 0.0;
            } else {
                let len = snd.get_length() as f64;
                if rv >= len {
                    rv = len - 1.0;
                }
            }
            rv as i64
        } else {
            0
        }
    }
    fn get_screen_pos_from_sample_index(&self, sample_idx: i64) -> f64 {
        self.left as f64 + ((sample_idx as f64) - self.h_offset) / self.h_zoom_ratio
    }

    fn advance_selection(&mut self, input: &mut InputState) {
        if self.is_mouse_in_bounds(input) && input.lmb_clicked {
            self.selection_start = self.get_sample_index_from_screen_pos(input.mouse_x);
            self.selection_end = -1;
            self.selecting = true;
        }
        if self.selecting {
            if input.lmb {
                self.selection_end = self.get_sample_index_from_screen_pos(input.mouse_x);
                self.can_sleep_hint = false;
            } else {
                self.selecting = false;
            }
        }
    }

    fn apply_phase_locked_zoom(&mut self, spp_new: f64, anchor_px: f64, total_len: i64) {
        // Old zoom (current frame)
        let spp_old = self.h_zoom_ratio.max(Self::MIN_SPP);

        // Pixel-locked centers before zoom
        let first_center_old = (self.h_offset / spp_old).round() * spp_old;

        // Which pixel are we anchoring to?
        let k = anchor_px.clamp(0.0, self.width as f64 - 1.0).floor();

        // Keep the exact same sample-space center under pixel k
        let s_anchor_center = first_center_old + k * spp_old;

        // New first pixel's center to preserve phase at new scale
        let mut first_center_new = s_anchor_center - k * spp_new;

        // In-bounds clamp
        let max_spp = (total_len as f64) / (self.width as f64);
        let spp_new = spp_new.clamp(Self::MIN_SPP, max_spp.max(Self::MIN_SPP));
        let max_left = (total_len as f64 - (self.width as f64) * spp_new).max(0.0);
        first_center_new = first_center_new.clamp(0.0, max_left);

        // Snap immediately (no smoothing while zooming) so phase lock is visible now.
        self.target_hzoom_ratio = spp_new;
        self.h_zoom_ratio       = spp_new;
        self.target_hoffset     = first_center_new;
        self.h_offset           = first_center_new;

        self.can_sleep_hint = false;
    }

    fn advance_playback_pos(&mut self, dt: f32) {
        if self.playback_idx < 0 {
            return;
        }
        let pix_dist =
            ((self.playback_idx as f64) - self.playback_pos).abs() / self.h_zoom_ratio;
        if Self::nearly_equal(pix_dist, 0.0) {
            return;
        }
        self.can_sleep_hint = false;
        if dt > 0.1 {
            self.playback_pos = self.playback_idx as f64;
        } else {
            for _ in 0..10 {
                let damping = (dt as f64) * 4.0;
                self.playback_pos =
                    (self.playback_idx as f64) * damping + self.playback_pos * (1.0 - damping);
            }
        }
    }


    fn advance(&mut self, input: &mut InputState, mut dt: f32) {
        // Pull immutable facts we need without borrowing `self` across calls.
        let (total_len, sample_rate) = if let Some(s) = self.sound.as_ref() {
            let len = if let Some(first) = s.channels.get(0) {
                first.get_length() as i64
            } else {
                0
            };
            (len, s.sample_rate)
        } else {
            // Default values when no sound is loaded
            (44100 * 10, 44100) // 10 seconds of samples at 44100 Hz
        };

        if self.h_zoom_ratio < 0.0 {
            // Initialize zoom ratio to fit entire waveform
            self.h_zoom_ratio = (total_len as f64) / (self.width as f64);
            self.target_hzoom_ratio = self.h_zoom_ratio;
        }

        // Playback advance (simulate audio system) if playing and sound is loaded
        if self.is_playing && self.sound.is_some() {
            self.playback_idx += (sample_rate as f32 * dt) as i64;
            if self.playback_idx >= total_len {
                self.playback_idx = total_len - 1;
                self.is_playing = false;
            }
        }

        self.advance_selection(input);


        // Avoid "first frame after sleep" giant dt; we always run continuously, but clamp
        if self.can_sleep_hint {
            dt = dt.min(0.01);
        }
        self.can_sleep_hint = true; // assume sleep OK unless input flips it

        // Mouse input: wheel zoom steps
        const ZOOM_INCREMENT: f64 = 1.3;
        if input.mouse_vel_z_steps != 0 {
            // Compute the new spp from discrete steps
            let mut spp_new = self.h_zoom_ratio;
            let steps = input.mouse_vel_z_steps.abs() as usize;
            if input.mouse_vel_z_steps > 0 {
                for _ in 0..steps { spp_new /= ZOOM_INCREMENT; } // zoom in
            } else {
                for _ in 0..steps { spp_new *= ZOOM_INCREMENT; } // zoom out
            }

            // Anchor to cursor if inside, otherwise screen center
            let anchor_px = if self.is_mouse_in_bounds(input) {
                (input.mouse_x - self.left) as f64
            } else {
                0.5 * self.width as f64
            };

            self.apply_phase_locked_zoom(spp_new, anchor_px, total_len);
        }

        // Trackpad/mouse horizontal scroll -> pan
        // (two-finger horizontal swipe on macOS/Windows touchpads)
        if input.wheel_pan_x.abs() > 0.0 {
            // Move the view by delta * samples_per_pixel
            self.target_hoffset -= input.wheel_pan_x * self.h_zoom_ratio;
            self.can_sleep_hint = false;
        }

        // Middle or right mouse drag pan
        if input.mmb || input.rmb {
            self.h_offset -= input.mouse_vel_x * self.h_zoom_ratio;
            self.target_hoffset = self.h_offset - input.mouse_vel_x * self.h_zoom_ratio;
            self.can_sleep_hint = false;
        } else if input.mmb_unclicked {
            self.target_hoffset -= input.mouse_vel_x * self.h_zoom_ratio * 50.0;
        }

        // LMB click sets playback index
        if input.lmb_clicked && self.is_mouse_in_bounds(input) {
            self.playback_idx = self.get_sample_index_from_screen_pos(input.mouse_x);
            self.playback_pos = self.playback_idx as f64;
            self.can_sleep_hint = false;
        }

        // Keyboard input
        let key_anchor_px = 0.5 * self.width as f64;
        let kstep = 1.0 + 1.3 * (dt as f64);

        if input.key(KeyCode::ArrowUp) {
            self.apply_phase_locked_zoom(self.h_zoom_ratio / kstep, key_anchor_px, total_len);
        }
        if input.key(KeyCode::ArrowDown) {
            self.apply_phase_locked_zoom(self.h_zoom_ratio * kstep, key_anchor_px, total_len);
        }
        if input.key_down(KeyCode::PageUp) {
            self.apply_phase_locked_zoom(self.h_zoom_ratio / (kstep * 8.0), key_anchor_px, total_len);
        }
        if input.key_down(KeyCode::PageDown) {
            self.apply_phase_locked_zoom(self.h_zoom_ratio * (kstep * 8.0), key_anchor_px, total_len);
        }

        let key_h_scroll_impulse = 1000.0 * self.h_zoom_ratio * (dt as f64);
        if input.key(KeyCode::ArrowLeft) {
            self.target_hoffset -= key_h_scroll_impulse;
            self.can_sleep_hint = false;
        }
        if input.key(KeyCode::ArrowRight) {
            self.target_hoffset += key_h_scroll_impulse;
            self.can_sleep_hint = false;
        }

        if input.key_down(KeyCode::Home) {
            self.target_hoffset = 0.0;
            self.can_sleep_hint = false;
        } else if input.key_down(KeyCode::End) {
            let samples_on_screen = (self.width as f64) * self.h_zoom_ratio;
            self.target_hoffset = total_len as f64 - samples_on_screen;
            self.can_sleep_hint = false;
        }

        if input.key_down(KeyCode::Space) {
            self.is_playing = !self.is_playing;
            self.can_sleep_hint = false;
        }
        if input.key_down(KeyCode::KeyD) {
            self.show_sample_dots = !self.show_sample_dots;
            self.can_sleep_hint = false;
        }

        // Clamp zoom target to [MIN_SPP, max_spp]
        let max_spp = (total_len as f64) / (self.width as f64);
        self.target_hzoom_ratio = self.target_hzoom_ratio.clamp(Self::MIN_SPP, max_spp);

        // Physics smoothing
        let zoom_blend = (dt as f64) * 18.0;
        self.h_zoom_ratio =
            (1.0 - zoom_blend) * self.h_zoom_ratio + zoom_blend * self.target_hzoom_ratio;

        {
            let factor1 = 10.0 * (dt as f64);
            let factor2 = 1.0 - factor1;
            self.h_offset = factor2 * self.h_offset + factor1 * self.target_hoffset;
        }


        // Enforce constraints (again)
        let mut max_hoffset =
            total_len as f64 - (self.width as f64) * self.h_zoom_ratio;
        if max_hoffset < 0.0 {
            max_hoffset = 0.0;
        }
        self.h_offset = self.h_offset.clamp(0.0, max_hoffset);
        self.target_hoffset = self.target_hoffset.clamp(0.0, max_hoffset);
        // Final zoom clamp consistent with target
        if self.h_zoom_ratio < Self::MIN_SPP {
            self.h_zoom_ratio = Self::MIN_SPP;
        }

        if !Self::nearly_equal(self.h_zoom_ratio, self.target_hzoom_ratio)
            || !Self::nearly_equal(self.h_offset, self.target_hoffset)
        {
            self.can_sleep_hint = false;
        }

        self.advance_playback_pos(dt);
    }

}

/// ------------------------------ GPU setup ---------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct ColSpan { y_min: f32, y_max: f32 }

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColUniform {
    viewport: [f32;2],   // (w,h) - 8 bytes
    x_offset: f32,       // 4 bytes  
    _pad: f32,           // 4 bytes
    tint: [f32;4],       // 16 bytes - total = 32 bytes
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CircleInstance { cx: f32, cy: f32 } // 8 bytes

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CircleUniform {
    viewport: [f32;2],   // (w,h)
    sample_spacing_px: f32, // pixels between samples (for smooth fade-in)
    _pad: f32,
    tint: [f32;4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineInstance { x0: f32, y0: f32, x1: f32, y1: f32 } // 16 bytes

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineUniform {
    viewport: [f32;2],   // (w,h)
    thickness_px: f32,   // line thickness in pixels
    _pad: f32,
    tint: [f32;4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RectUniform {
    viewport: [f32;2],   // 8 bytes
    _pad: [f32;2],       // 8 bytes padding
    tint: [f32;4],       // 16 bytes - total = 32 bytes
}

const COLS_WGSL: &str = r#"
struct UB { viewport: vec2<f32>, x_off: f32, _pad: f32, tint: vec4<f32> };
@group(0) @binding(0) var<uniform> U : UB;
struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec4<f32> };

fn px_to_ndc(p: vec2<f32>) -> vec2<f32> {
  let nx = (p.x / U.viewport.x) * 2.0 - 1.0;
  let ny = 1.0 - (p.y / U.viewport.y) * 2.0;
  return vec2<f32>(nx, ny);
}

@vertex
fn vs_cols(@builtin(instance_index) i: u32,
           @builtin(vertex_index) v: u32,
           @location(0) yMin: f32,
           @location(1) yMax: f32) -> VSOut {
  let x0 = U.x_off + f32(i);
  let x1 = x0 + 1.0;
  let y0 = yMin;
  let y1 = yMax;

  var p: vec2<f32>;
  switch v {
    case 0u: { p = vec2<f32>(x0, y0); }
    case 1u: { p = vec2<f32>(x1, y0); }
    case 2u: { p = vec2<f32>(x1, y1); }
    case 3u: { p = vec2<f32>(x0, y0); }
    case 4u: { p = vec2<f32>(x1, y1); }
    default: { p = vec2<f32>(x0, y1); }
  }
  var out: VSOut;
  let ndc = px_to_ndc(p);
  out.pos = vec4<f32>(ndc, 0.0, 1.0);
  out.color = U.tint;
  return out;
}

@fragment
fn fs_cols(in: VSOut) -> @location(0) vec4<f32> { return in.color; }
"#;

const RECT_WGSL: &str = r#"
struct UR { viewport: vec2<f32>, _pad: vec2<f32>, tint: vec4<f32> };
@group(0) @binding(0) var<uniform> U : UR;
struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec4<f32> };
@vertex
fn vs_rect(@location(0) pos_px: vec2<f32>) -> VSOut {
  let nx = (pos_px.x / U.viewport.x) * 2.0 - 1.0;
  let ny = 1.0 - (pos_px.y / U.viewport.y) * 2.0;
  var out: VSOut;
  out.pos = vec4<f32>(nx, ny, 0.0, 1.0);
  out.color = U.tint;
  return out;
}
@fragment
fn fs_rect(in: VSOut) -> @location(0) vec4<f32> { return in.color; }
"#;

const CIRCLE_WGSL: &str = r#"
struct UC { viewport: vec2<f32>, sample_spacing_px: f32, _pad: f32, tint: vec4<f32> };
@group(0) @binding(0) var<uniform> U : UC;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  // Pixel-space offset from the circle center (so derivatives are in pixels)
  @location(0) d_px: vec2<f32>,
}

fn px_to_ndc(p: vec2<f32>) -> vec2<f32> {
  let nx = (p.x / U.viewport.x) * 2.0 - 1.0;
  let ny = 1.0 - (p.y / U.viewport.y) * 2.0;
  return vec2<f32>(nx, ny);
}

@vertex
fn vs_circle(@builtin(vertex_index) v: u32,
             @location(0) cx: f32,
             @location(1) cy: f32) -> VSOut {
  // Two triangles (6 verts) covering a square around the circle center.
  var offs: vec2<f32>;
  switch v {
    case 0u: { offs = vec2<f32>(-1.0, -1.0); }
    case 1u: { offs = vec2<f32>( 1.0, -1.0); }
    case 2u: { offs = vec2<f32>( 1.0,  1.0); }
    case 3u: { offs = vec2<f32>(-1.0, -1.0); }
    case 4u: { offs = vec2<f32>( 1.0,  1.0); }
    default:{ offs = vec2<f32>(-1.0,  1.0); }
  }

  // Radius grows in *lock step* with zoom: r = 0.5 * spacing (capped).
  let max_dot_radius_px = 3.0;               // hard cap (match app preference)
  let r_px = min(0.5 * U.sample_spacing_px, max_dot_radius_px);

  // Pad the billboard so AA edge isn't clipped.
  let extent = r_px + 2.0;                   // 2px margin for AA fringe
  let p = vec2<f32>(cx, cy) + offs * extent;

  var o: VSOut;
  o.pos  = vec4<f32>(px_to_ndc(p), 0.0, 1.0);
  o.d_px = offs * extent;                    // pixel-space delta from center
  return o;
}

@fragment
fn fs_circle(in: VSOut) -> @location(0) vec4<f32> {
  let max_dot_radius_px = 3.0;
  let r_px = min(0.5 * U.sample_spacing_px, max_dot_radius_px);

  // Pixel-space distance + derivative AA → perfectly round at any size.
  let d  = length(in.d_px);
  let fw = fwidth(d);
  let alpha = 1.0 - smoothstep(r_px - fw, r_px + fw, d);
  if (alpha < 0.001) { discard; }

  return vec4<f32>(U.tint.rgb, alpha * U.tint.a);
}
"#;

const LINE_WGSL: &str = r#"
struct UL { viewport: vec2<f32>, thickness_px: f32, _pad: f32, tint: vec4<f32> };
@group(0) @binding(0) var<uniform> U : UL;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) p_px: vec2<f32>,
  @location(1) a_px: vec2<f32>,
  @location(2) b_px: vec2<f32>,
}

fn px_to_ndc(p: vec2<f32>) -> vec2<f32> {
  let nx = (p.x / U.viewport.x) * 2.0 - 1.0;
  let ny = 1.0 - (p.y / U.viewport.y) * 2.0;
  return vec2<f32>(nx, ny);
}

@vertex
fn vs_line(@builtin(vertex_index) v: u32,
           @location(0) x0: f32,
           @location(1) y0: f32,
           @location(2) x1: f32,
           @location(3) y1: f32) -> VSOut {
  let a = vec2<f32>(x0, y0);
  let b = vec2<f32>(x1, y1);
  let margin = U.thickness_px * 0.5 + 2.0; // AA fringe
  let minp = min(a, b) - vec2<f32>(margin, margin);
  let maxp = max(a, b) + vec2<f32>(margin, margin);

  var p: vec2<f32>;
  switch v {
    case 0u: { p = vec2<f32>(minp.x, minp.y); }
    case 1u: { p = vec2<f32>(maxp.x, minp.y); }
    case 2u: { p = vec2<f32>(maxp.x, maxp.y); }
    case 3u: { p = vec2<f32>(minp.x, minp.y); }
    case 4u: { p = vec2<f32>(maxp.x, maxp.y); }
    default:{ p = vec2<f32>(minp.x, maxp.y); }
  }
  var o: VSOut;
  o.pos  = vec4<f32>(px_to_ndc(p), 0.0, 1.0);
  o.p_px = p;
  o.a_px = a;
  o.b_px = b;
  return o;
}

@fragment
fn fs_line(in: VSOut) -> @location(0) vec4<f32> {
  let a = in.a_px;
  let b = in.b_px;
  let p = in.p_px;
  let ba = b - a;
  let pa = p - a;
  let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
  let nearest = a + h * ba;
  let d = length(p - nearest);
  let r = 0.5 * U.thickness_px;
  let fw = fwidth(d);
  let alpha = 1.0 - smoothstep(r - fw, r + fw, d);
  if (alpha < 0.001) { discard; }
  return vec4<f32>(U.tint.rgb, alpha * U.tint.a);
}
"#;

struct Gpu {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    // pipelines
    cols_pipeline: wgpu::RenderPipeline,          // blended
    cols_pipeline_opaque: wgpu::RenderPipeline,   // no blend (alpha==1)
    rect_pipeline: wgpu::RenderPipeline,
    circle_pipeline: wgpu::RenderPipeline,
    // resources for columns
    cols_uniform: wgpu::Buffer,
    cols_bind: wgpu::BindGroup,
    cols_vbuf: wgpu::Buffer,     // per-instance vertex buffer containing ColSpan
    cols_capacity: u32,          // number of ColSpan items the vbuf can hold
    // resources for rects
    rect_uniform: wgpu::Buffer,
    rect_bind: wgpu::BindGroup,
    rect_vbuf: wgpu::Buffer, // dynamic verts for tiny quads
    rect_vcap: u32,          // number of vertices capacity
    // resources for circles
    circle_uniform: wgpu::Buffer,
    circle_bind: wgpu::BindGroup,
    circle_vbuf: wgpu::Buffer,   // per-instance CircleInstance
    circle_capacity: u32,
    // resources for polyline
    line_pipeline: wgpu::RenderPipeline,
    line_uniform: wgpu::Buffer,
    line_bind: wgpu::BindGroup,
    line_vbuf: wgpu::Buffer,     // per-instance LineInstance
    line_capacity: u32,
    size: PhysicalSize<u32>,
}
impl Gpu {
    async fn new(window: std::sync::Arc<Window>) -> Result<Self> {
        let size = window.inner_size();
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone())?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: Some(&surface),
            })
            .await?;
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_webgl2_defaults(),
                    memory_hints: Default::default(),
                    ..Default::default()
                },
            )
            .await?;
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .find(|f| f.is_srgb())
            .copied()
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        // --- Columns pipeline & resources
        let cols_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("columns.wgsl"),
            source: wgpu::ShaderSource::Wgsl(COLS_WGSL.into()),
        });
        let cols_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cols layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let cols_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cols pl"),
            bind_group_layouts: &[&cols_layout],
            push_constant_ranges: &[],
        });
        let cols_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("columns pipeline"),
            layout: Some(&cols_pl_layout),
            vertex: wgpu::VertexState {
                module: &cols_shader,
                entry_point: Some("vs_cols"),
                buffers: &[
                    // slot 0: per-instance ColSpan { y_min, y_max }
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<ColSpan>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32,
                                offset: 0,
                                shader_location: 0,
                            },
                            wgpu::VertexAttribute {
                                format: wgpu::VertexFormat::Float32,
                                offset: 4,
                                shader_location: 1,
                            },
                        ],
                    }
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &cols_shader,
                entry_point: Some("fs_cols"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    // crossfade columns with curve at high zoom
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Opaque variant (no blending) for columns
        let cols_pipeline_opaque = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("columns pipeline (opaque)"),
            layout: Some(&cols_pl_layout),
            vertex: wgpu::VertexState {
                module: &cols_shader,
                entry_point: Some("vs_cols"),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<ColSpan>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 0, shader_location: 0 },
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 4, shader_location: 1 },
                        ],
                    }
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &cols_shader,
                entry_point: Some("fs_cols"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: None, // opaque
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let cols_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cols uniform"),
            size: std::mem::size_of::<ColUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let initial_cols_cap = size.width.max(1);
        let cols_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cols vbuf"),
            size: (initial_cols_cap as u64) * (std::mem::size_of::<ColSpan>() as u64),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cols_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cols bind"),
            layout: &cols_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cols_uniform.as_entire_binding() },
            ],
        });

        // --- Rect pipeline & resources
        let rect_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rect.wgsl"),
            source: wgpu::ShaderSource::Wgsl(RECT_WGSL.into()),
        });
        let rect_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rect layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let rect_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rect pl"),
            bind_group_layouts: &[&rect_layout],
            push_constant_ranges: &[],
        });
        let rect_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rect pipeline"),
            layout: Some(&rect_pl),
            vertex: wgpu::VertexState {
                module: &rect_shader,
                entry_point: Some("vs_rect"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<[f32;2]>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        }
                    ],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &rect_shader,
                entry_point: Some("fs_rect"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let rect_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rect uniform"),
            size: std::mem::size_of::<RectUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rect_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rect bind"),
            layout: &rect_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: rect_uniform.as_entire_binding() }],
        });
        // small dynamic vertex buffer (6 verts per rect). We'll grow on demand.
        let rect_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rect vbuf"),
            size: (6 * std::mem::size_of::<[f32;2]>() as u32) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- Circle pipeline & resources
        let circle_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("circle.wgsl"),
            source: wgpu::ShaderSource::Wgsl(CIRCLE_WGSL.into()),
        });
        let circle_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("circle layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let circle_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("circle pl"),
            bind_group_layouts: &[&circle_layout],
            push_constant_ranges: &[],
        });
        let circle_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("circle pipeline"),
            layout: Some(&circle_pl),
            vertex: wgpu::VertexState {
                module: &circle_shader,
                entry_point: Some("vs_circle"),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<CircleInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 0, shader_location: 0 },
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 4, shader_location: 1 },
                        ],
                    }
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &circle_shader,
                entry_point: Some("fs_circle"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let circle_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("circle uniform"),
            size: std::mem::size_of::<CircleUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let circle_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("circle bind"),
            layout: &circle_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: circle_uniform.as_entire_binding() }],
        });
        let circle_initial_cap = 1024u32; // grows automatically
        let circle_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("circle vbuf"),
            size: (circle_initial_cap as u64) * (std::mem::size_of::<CircleInstance>() as u64),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- Line (polyline) pipeline & resources
        let line_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("line.wgsl"),
            source: wgpu::ShaderSource::Wgsl(LINE_WGSL.into()),
        });
        let line_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("line layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let line_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("line pl"),
            bind_group_layouts: &[&line_layout],
            push_constant_ranges: &[],
        });
        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("line pipeline"),
            layout: Some(&line_pl),
            vertex: wgpu::VertexState {
                module: &line_shader,
                entry_point: Some("vs_line"),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<LineInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &[
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 0,  shader_location: 0 },
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 4,  shader_location: 1 },
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 8,  shader_location: 2 },
                            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32, offset: 12, shader_location: 3 },
                        ],
                    }
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &line_shader,
                entry_point: Some("fs_line"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let line_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("line uniform"),
            size: std::mem::size_of::<LineUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let line_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("line bind"),
            layout: &line_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: line_uniform.as_entire_binding() }],
        });
        let line_initial_cap = 2048u32;
        let line_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("line vbuf"),
            size: (line_initial_cap as u64) * (std::mem::size_of::<LineInstance>() as u64),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            surface,
            device,
            queue,
            config,
            cols_pipeline,
            cols_pipeline_opaque,
            rect_pipeline,
            circle_pipeline,
            cols_uniform,
            cols_bind,
            cols_vbuf,
            cols_capacity: initial_cols_cap,
            rect_uniform,
            rect_bind,
            rect_vbuf,
            rect_vcap: 6,
            circle_uniform,
            circle_bind,
            circle_vbuf,
            circle_capacity: circle_initial_cap,
            line_pipeline,
            line_uniform,
            line_bind,
            line_vbuf,
            line_capacity: line_initial_cap,
            size,
        })
    }

    fn ensure_cols_capacity(&mut self, need: u32) {
        if need <= self.cols_capacity { return; }
        self.cols_capacity = need.next_power_of_two();
        self.cols_vbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cols vbuf (resized)"),
            size: (self.cols_capacity as u64) * (std::mem::size_of::<ColSpan>() as u64),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // bind group unchanged (only uniform)
    }

    fn ensure_rect_vcap(&mut self, verts_needed: u32) {
        if verts_needed <= self.rect_vcap { return; }
        self.rect_vcap = verts_needed.next_power_of_two();
        self.rect_vbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rect vbuf (resized)"),
            size: (self.rect_vcap as u64) * (std::mem::size_of::<[f32;2]>() as u64),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
    }
    fn ensure_circle_capacity(&mut self, need: u32) {
        if need <= self.circle_capacity { return; }
        self.circle_capacity = need.next_power_of_two();
        self.circle_vbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("circle vbuf (resized)"),
            size: (self.circle_capacity as u64) * (std::mem::size_of::<CircleInstance>() as u64),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
    }
    fn ensure_line_capacity(&mut self, need: u32) {
        if need <= self.line_capacity { return; }
        self.line_capacity = need.next_power_of_two();
        self.line_vbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("line vbuf (resized)"),
            size: (self.line_capacity as u64) * (std::mem::size_of::<LineInstance>() as u64),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
    }

    fn resize(&mut self, new_size: PhysicalSize<u32>) -> Result<()> {
        if new_size.width > 0 && new_size.height > 0 {
            // Clamp to maximum texture size (2048)
            let clamped_width = new_size.width.min(2048);
            let clamped_height = new_size.height.min(2048);
            self.size = PhysicalSize::new(clamped_width, clamped_height);
            self.config.width = clamped_width;
            self.config.height = clamped_height;
            self.surface.configure(&self.device, &self.config);
            self.ensure_cols_capacity(clamped_width.max(1));
        }
        Ok(())
    }

    /// Render a frame given:
    /// - one ColSpan slice per channel (all length = width)
    /// - overlay rectangles as pixel-space quads (x0,y0)-(x1,y1) with RGBA
    fn render(
        &mut self,
        channel_spans: &[Vec<ColSpan>],
        rects: &Vec<([f32;2], [f32;2], [f32;4])>,
        dots: &Vec<CircleInstance>,
        dot_color: [f32;4],
        sample_spacing_px: f32,
        lines: &Vec<LineInstance>,
        line_color: [f32;4],
        line_thickness_px: f32,
        columns_alpha: f32,
    ) -> Result<()> {
        let frame = self.surface.get_current_texture().map_err(|e| anyhow!("get_current_texture: {e}"))?;
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("encoder") });

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rpass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 44.0/255.0, g: 51.0/255.0, b: 59.0/255.0, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        let vp = [self.size.width as f32, self.size.height as f32];

        // --- Waveform columns
        let total_instances: u32 = channel_spans.iter().map(|v| v.len() as u32).sum();
        self.ensure_cols_capacity(total_instances);

        // Upload once (merged)
        let mut merged: Vec<ColSpan> = Vec::with_capacity(total_instances as usize);
        for spans in channel_spans.iter() { merged.extend_from_slice(spans); }
        self.queue.write_buffer(&self.cols_vbuf, 0, bytemuck::cast_slice(&merged));

        // Pick pipeline
        let use_blend = columns_alpha < 0.9999;
        if use_blend { rpass.set_pipeline(&self.cols_pipeline); }
        else         { rpass.set_pipeline(&self.cols_pipeline_opaque); }

        let tint = [52.0/255.0, 152.0/255.0, 219.0/255.0, columns_alpha];
        rpass.set_bind_group(0, &self.cols_bind, &[]);

        // Draw each channel with its own VB slice; instance range starts at 0
        let stride_bytes = std::mem::size_of::<ColSpan>() as u64;
        let mut base_items: u64 = 0;
        for spans in channel_spans.iter() {
            let count = spans.len() as u32;
            if count == 0 { continue; }

            let byte_off = base_items * stride_bytes;
            let byte_len = (count as u64) * stride_bytes;
            rpass.set_vertex_buffer(0, self.cols_vbuf.slice(byte_off..byte_off + byte_len));

            // Center columns on pixel centers; no base offset needed
            let cu = ColUniform { viewport: vp, x_offset: 0.5, _pad: 0.0, tint };
            self.queue.write_buffer(&self.cols_uniform, 0, bytemuck::bytes_of(&cu));

            rpass.draw(0..6, 0..count);
            base_items += count as u64;
        }

        // --- Smooth curve (polyline) overlay
        if !lines.is_empty() {
            self.ensure_line_capacity(lines.len() as u32);
            self.queue.write_buffer(&self.line_vbuf, 0, bytemuck::cast_slice(lines));

            let lu = LineUniform { viewport: vp, thickness_px: line_thickness_px, _pad: 0.0, tint: line_color };
            self.queue.write_buffer(&self.line_uniform, 0, bytemuck::bytes_of(&lu));

            rpass.set_pipeline(&self.line_pipeline);
            rpass.set_bind_group(0, &self.line_bind, &[]);
            rpass.set_vertex_buffer(0, self.line_vbuf.slice(..(lines.len() as u64 * std::mem::size_of::<LineInstance>() as u64)));
            rpass.draw(0..6, 0..(lines.len() as u32));
        }

        // --- Sample dots (optional)
        if !dots.is_empty() {
            self.ensure_circle_capacity(dots.len() as u32);
            self.queue.write_buffer(&self.circle_vbuf, 0, bytemuck::cast_slice(dots));

            let cu = CircleUniform { viewport: vp, sample_spacing_px, _pad: 0.0, tint: dot_color };
            self.queue.write_buffer(&self.circle_uniform, 0, bytemuck::bytes_of(&cu));

            rpass.set_pipeline(&self.circle_pipeline);
            rpass.set_bind_group(0, &self.circle_bind, &[]);
            rpass.set_vertex_buffer(0, self.circle_vbuf.slice(..(dots.len() as u64 * std::mem::size_of::<CircleInstance>() as u64)));
            rpass.draw(0..6, 0..(dots.len() as u32));
        }

        // --- Overlays
        rpass.set_pipeline(&self.rect_pipeline);
        let ru = RectUniform { viewport: vp, _pad: [0.0,0.0], tint: [1.0,1.0,1.0,1.0] };
        self.queue.write_buffer(&self.rect_uniform, 0, bytemuck::bytes_of(&ru));
        rpass.set_bind_group(0, &self.rect_bind, &[]);
        for (p0, p1, rgba) in rects.iter() {
            let verts: [[f32;2];6] = [
                [p0[0], p0[1]],[p1[0], p0[1]],[p1[0], p1[1]],
                [p0[0], p0[1]],[p1[0], p1[1]],[p0[0], p1[1]],
            ];
            let ru2 = RectUniform { viewport: vp, _pad: [0.0,0.0], tint: *rgba };
            self.queue.write_buffer(&self.rect_uniform, 0, bytemuck::bytes_of(&ru2));
            self.ensure_rect_vcap(6);
            self.queue.write_buffer(&self.rect_vbuf, 0, bytemuck::cast_slice(&verts));
            rpass.set_vertex_buffer(0, self.rect_vbuf.slice(..(6 * std::mem::size_of::<[f32;2]>() as u64)));
            rpass.draw(0..6, 0..1);
        }

        drop(rpass);
        self.queue.submit(Some(encoder.finish()));
        frame.present();
        Ok(())
    }
}

/// ------------------------------ App State ---------------------------------

struct App {
    window: Option<std::sync::Arc<Window>>,
    gpu: Option<Gpu>,
    widget: SoundWidget,
    input: InputState,
    last_frame: Instant,
}
impl App {
    fn new() -> Self {
        Self {
            window: None,
            gpu: None,
            widget: SoundWidget::new(),
            input: InputState::new(),
            last_frame: Instant::now(),
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        env_logger::init();

        let window = std::sync::Arc::new(event_loop
            .create_window(Window::default_attributes().with_title("Sound Shovel (wgpu)"))
            .expect("create window"));
        let size = window.inner_size();

        self.widget.set_rect(0, 0, size.width as i32, size.height as i32);

        // Try to load from command line argument first
        let wav_path = env::args().nth(1);
        let mut loaded = false;
        
        if let Some(path) = wav_path {
            // Check if it's a URL or a file path
            if path.starts_with("http://") || path.starts_with("https://") {
                println!("Loading MP3 from URL: {}", path);
                match fetch_mp3_from_cdn(&path) {
                    Ok(mp3_data) => {
                        match self.widget.open_mp3_data(&mp3_data) {
                            Ok(_) => {
                                info!("Loaded MP3 from CDN");
                                loaded = true;
                            }
                            Err(e) => {
                                warn!("Failed to decode MP3: {}", e);
                            }
                        }
                    }
                    Err(e) => {
                        warn!("Failed to fetch MP3 from CDN: {}", e);
                    }
                }
            } else {
                // Try to load as WAV file
                match self.widget.open_wav(&path) {
                    Ok(_) => {
                        info!("Loaded WAV: {}", path);
                        loaded = true;
                    }
                    Err(e) => {
                        warn!("Failed to open WAV '{}': {}", path, e);
                    }
                }
            }
        }
        
        // If nothing loaded yet, try the demo MP3
        if !loaded {
            println!("Loading demo MP3 from CDN...");
            let demo_url = "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-1.mp3";
            match fetch_mp3_from_cdn(demo_url) {
                Ok(mp3_data) => {
                    match self.widget.open_mp3_data(&mp3_data) {
                        Ok(_) => {
                            println!("✅ Loaded demo MP3 successfully!");
                            loaded = true;
                        }
                        Err(e) => {
                            warn!("Failed to decode demo MP3: {}", e);
                        }
                    }
                }
                Err(e) => {
                    warn!("Failed to fetch demo MP3: {}", e);
                }
            }
        }
        
        // Final fallback to synthetic tone
        if !loaded {
            println!("Falling back to synthetic test tone.");
            self.widget.open_synthetic();
        }

        // Initialize GPU (async block-on)
        let gpu = pollster::block_on(Gpu::new(window.clone())).expect("gpu init");
        self.window = Some(window);
        self.gpu = Some(gpu);
        self.last_frame = Instant::now();
        if let Some(win) = self.window.as_ref() {
            win.request_redraw();
        }
    }

    fn window_event(&mut self, _: &ActiveEventLoop, _id: winit::window::WindowId, event: WindowEvent) {
        if self.window.is_none() {
            return;
        }
        let window = self.window.as_ref().unwrap();
        match event {
            WindowEvent::CloseRequested => {
                window.request_redraw();
                // Let outer loop exit when redrawn
            }
            WindowEvent::Resized(new_size) => {
                // Clamp to maximum texture size (2048)
                let clamped_width = new_size.width.min(2048).max(1);
                let clamped_height = new_size.height.min(2048).max(1);
                let clamped_size = PhysicalSize::new(clamped_width, clamped_height);
                
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.resize(clamped_size).ok();
                }
                self.widget.set_rect(0, 0, clamped_width as i32, clamped_height as i32);
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let mut dt = now.duration_since(self.last_frame);
                self.last_frame = now;
                // Clamp dt to avoid huge jumps on resume
                if dt > Duration::from_millis(50) {
                    dt = Duration::from_millis(50);
                }
                let dtf = dt.as_secs_f32();

                // Advance
                self.widget.advance(&mut self.input, dtf);
                // Build per-channel ColSpan lists and overlays
                let mut channel_spans: Vec<Vec<ColSpan>> = Vec::new();
                let mut rects: Vec<([f32;2],[f32;2],[f32;4])> = Vec::new(); // (p0(x0,y0), p1(x1,y1), rgba)
                if let Some(sref) = self.widget.sound.as_ref() {
                    let num_channels = sref.num_channels.max(1) as i32;
                    let height = self.widget.height.max(1) as f64;
                    let width = self.widget.width.max(1) as usize;
                    let v_zoom_ratio = height / (65536.0 * (num_channels as f64));
                    for chan_idx in 0..sref.num_channels {
                        let ch = &sref.channels[chan_idx];
                        // ensure mins/maxes buffers sized
                        if self.widget.display_mins.len() != width {
                            self.widget.display_mins = vec![0; width];
                            self.widget.display_maxes = vec![0; width];
                        }
                        ch.calc_display_data(
                            self.widget.h_offset,
                            &mut self.widget.display_mins,
                            &mut self.widget.display_maxes,
                            width,
                            self.widget.h_zoom_ratio,
                        );
                        let channel_height = (self.widget.height / num_channels) as i32;
                        let y_mid = (self.widget.top
                            + channel_height * (chan_idx as i32)
                            + channel_height / 2) as f64;
                        let mut spans = vec![ColSpan::default(); width];
                        for x in 0..(self.widget.width as usize) {
                            let maxv = self.widget.display_maxes[x] as f64;
                            let minv = self.widget.display_mins[x] as f64;
                            let y0 = y_mid - maxv * v_zoom_ratio;
                            let y1 = y_mid - minv * v_zoom_ratio;

                            // Keep within framebuffer bounds, but do NOT round to integers.
                            let y_min = y0.min(y1).max(0.0);
                            let y_max = y0.max(y1).min(self.widget.height as f64);

                            spans[x] = ColSpan { y_min: y_min as f32, y_max: y_max as f32 };
                        }
                        channel_spans.push(spans);
                        // midlines
                        let ml_y = y_mid as f32;
                        rects.push(([0.0, ml_y],[self.widget.width as f32, ml_y+1.0], rgba_u8(255,255,255,60)));
                        let ml2_y = (y_mid + (32767.0 * v_zoom_ratio)) as f32;
                        rects.push(([0.0, ml2_y],[self.widget.width as f32, ml2_y+1.0], rgba_u8(255,255,255,60)));
                    }
                    // selection overlay or marker
                    if self.widget.selection_start >= 0 {
                        let sel_col = rgba_u8(255,40,59,63);
                        if self.widget.selection_end >= 0 {
                            let mut s = self.widget.selection_start;
                            let mut e = self.widget.selection_end;
                            if e < s { std::mem::swap(&mut s, &mut e); }
                            let x1 = self.widget.get_screen_pos_from_sample_index(s) as f32;
                            let x2 = self.widget.get_screen_pos_from_sample_index(e) as f32 + 1.0;
                            rects.push(([x1, self.widget.top as f32],[x2, (self.widget.top + self.widget.height) as f32], sel_col));
                        } else {
                            // vertical marker with gamma-ish two-pixel blend
                            let x = self.widget.get_screen_pos_from_sample_index(self.widget.selection_start) as f32;
                            let xf = x.fract();
                            let a1 = (1.0 - xf).powf(0.75) * (90.0/255.0);
                            let a2 = xf.powf(0.75) * (90.0/255.0);
                            rects.push(([x.floor(), 0.0],[x.floor()+1.0, self.widget.height as f32], [sel_col[0],sel_col[1],sel_col[2],a1]));
                            rects.push(([x.ceil(), 0.0],[x.ceil()+1.0, self.widget.height as f32], [sel_col[0],sel_col[1],sel_col[2],a2]));
                        }
                    }
                    // playback marker
                    if self.widget.playback_idx > 0 {
                        let x = self.widget.get_screen_pos_from_sample_index(self.widget.playback_pos as i64) as f32;
                        let xf = x.fract();
                        let a1 = (1.0 - xf).powf(0.75) * (90.0/255.0);
                        let a2 = xf.powf(0.75) * (90.0/255.0);
                        let white = [1.0,1.0,1.0,0.0];
                        rects.push(([x.floor(), 0.0],[x.floor()+1.0, self.widget.height as f32], [white[0],white[1],white[2],a1]));
                        rects.push(([x.ceil(), 0.0],[x.ceil()+1.0, self.widget.height as f32], [white[0],white[1],white[2],a2]));
                    }
                }

                // Generate dots for visible samples + smooth curve segments
                self.widget.dots_scratch.clear();
                let dots = &mut self.widget.dots_scratch;
                let mut sample_spacing = 1.0f32; // passed to the shader
                self.widget.lines_scratch.clear();
                let line_segments = &mut self.widget.lines_scratch;

                if let Some(sref) = self.widget.sound.as_ref() {
                    let sample_dx_px = (1.0 / self.widget.h_zoom_ratio) as f32; // px between adjacent samples
                    if self.widget.show_sample_dots && sample_dx_px >= SoundWidget::DOTS_MIN_SPACING_PX {
                        let total_len = sref.channels.get(0).map(|c| c.get_length()).unwrap_or(0);
                        if total_len > 0 {
                            // Visible absolute sample range [s0, s1)
                            let s0 = self.widget.h_offset.floor().max(0.0) as usize;
                            let s1 = ((self.widget.h_offset
                                    + (self.widget.width as f64) * self.widget.h_zoom_ratio)
                                    .ceil() as usize + 1).min(total_len);

                            sample_spacing = sample_dx_px;

                            let num_channels = sref.num_channels.max(1) as i32;
                            let height = self.widget.height.max(1) as f64;
                            let v_zoom_ratio = height / (65536.0 * (num_channels as f64));
                            let channel_height = (self.widget.height / num_channels) as i32;

                            for chan_idx in 0..sref.num_channels {
                                let ch = &sref.channels[chan_idx];
                                let mut remaining = s1.saturating_sub(s0);
                                let mut pos = ch.get_sound_pos_from_sample_idx(s0 as i64);
                                let mut abs_idx = s0;
                                let y_mid = (self.widget.top + channel_height * (chan_idx as i32) + channel_height / 2) as f64;

                                // Collect (x,y) points per channel for curve building
                                let mut pts: Vec<[f32;2]> = Vec::with_capacity(remaining.min(8192));
                                while remaining > 0 && pos.block_idx < ch.blocks.len() {
                                    let block = &ch.blocks[pos.block_idx];
                                    let avail = block.len.saturating_sub(pos.sample_idx);
                                    let take = avail.min(remaining);

                                    block.samples.prefetch_range(pos.sample_idx, take);

                                    for j in 0..take {
                                        let s = abs_idx + j;
                                        let x = self.widget.left as f64 + ((s as f64 - self.widget.h_offset) / self.widget.h_zoom_ratio);
                                        let x_min = self.widget.left as f64 - 4.0;
                                        let x_max = (self.widget.left + self.widget.width + 4) as f64;
                                        if x < x_min || x > x_max {
                                            continue;
                                        }
                                        let v = block.samples.get(pos.sample_idx + j) as f64;
                                        let y = y_mid - v * v_zoom_ratio;
                                        dots.push(CircleInstance { cx: x as f32, cy: y as f32 });
                                        pts.push([x as f32, y as f32]);
                                    }

                                    remaining -= take;
                                    abs_idx += take;
                                    if ch.increment_sound_pos(&mut pos, take).is_none() { break; }
                                }

                                // Build Catmull–Rom curve segments if spacing is large enough
                                if sample_dx_px >= 1.0 && pts.len() >= 2 {
                                    // 1) Evaluate y at the exact left and right edges using linear interpolation.
                                    let s_left  = self.widget.h_offset; // fractional allowed
                                    let s_right = self.widget.h_offset + (self.widget.width as f64) * self.widget.h_zoom_ratio;

                                    let x_left  = self.widget.left as f32;
                                    let x_right = (self.widget.left + self.widget.width) as f32;

                                    let mut scan_l = ch.scan_init(s_left.floor().max(0.0) as usize);
                                    let i0 = s_left.floor().max(0.0) as usize;
                                    let t0 = s_left - (i0 as f64);
                                    ch.scan_advance_to(&mut scan_l, i0);
                                    let v0 = ch.scan_sample_at(&scan_l) as f64;
                                    let n0 = ch.scan_peek_next(&scan_l) as f64;
                                    let y_left = y_mid - ((1.0 - t0) * v0 + t0 * n0) * v_zoom_ratio;

                                    let mut scan_r = ch.scan_init(s_right.floor().max(0.0) as usize);
                                    let i1 = s_right.floor().max(0.0) as usize;
                                    let t1 = s_right - (i1 as f64);
                                    ch.scan_advance_to(&mut scan_r, i1);
                                    let v1 = ch.scan_sample_at(&scan_r) as f64;
                                    let n1 = ch.scan_peek_next(&scan_r) as f64;
                                    let y_right = y_mid - ((1.0 - t1) * v1 + t1 * n1) * v_zoom_ratio;

                                    // 2) Prepend/append the edge points so the curve spans the full screen width.
                                    pts.insert(0, [x_left,  y_left  as f32]);
                                    pts.push(         [x_right, y_right as f32]);

                                    // 3) Build curve segments from pts
                                    if pts.len() >= 4 {
                                        // Subdivide so each segment ~≤ 6 px
                                        let seg_px = 6.0_f32;
                                        let steps_per_edge = ((sample_dx_px / seg_px).ceil() as i32).max(1);
                                        let mut prev = pts[0];
                                        for i in 0..(pts.len()-1) {
                                            let p0 = if i == 0 { pts[0] } else { pts[i-1] };
                                            let p1 = pts[i];
                                            let p2 = pts[i+1];
                                            let p3 = if i+2 < pts.len() { pts[i+2] } else { pts[i+1] };
                                            for s in 1..=steps_per_edge {
                                                let t = (s as f32) / (steps_per_edge as f32);
                                                let t2 = t * t;
                                                let t3 = t2 * t;
                                                // Catmull–Rom spline (centripetal α=0.5 approximated by uniform CR here; works nicely for audio)
                                                let x = 0.5 * (2.0*p1[0] + (-p0[0] + p2[0]) * t + (2.0*p0[0] - 5.0*p1[0] + 4.0*p2[0] - p3[0]) * t2 + (-p0[0] + 3.0*p1[0] - 3.0*p2[0] + p3[0]) * t3);
                                                let y = 0.5 * (2.0*p1[1] + (-p0[1] + p2[1]) * t + (2.0*p0[1] - 5.0*p1[1] + 4.0*p2[1] - p3[1]) * t2 + (-p0[1] + 3.0*p1[1] - 3.0*p2[1] + p3[1]) * t3);
                                                line_segments.push(LineInstance { x0: prev[0], y0: prev[1], x1: x, y1: y });
                                                prev = [x, y];
                                            }
                                        }
                                    } else if pts.len() >= 2 {
                                        // Fallback: simple straight line segments for very few points
                                        for i in 0..(pts.len()-1) {
                                            line_segments.push(LineInstance { 
                                                x0: pts[i][0], y0: pts[i][1], 
                                                x1: pts[i+1][0], y1: pts[i+1][1] 
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Present
                if let Some(gpu) = self.gpu.as_mut() {
                    // Match waveform color exactly: same blue as the column lines
                    let dot_color = [52.0/255.0, 152.0/255.0, 219.0/255.0, 1.0];
                    // Crossfade columns → curve as samples spread out (1..4 px per sample)
                    let sdx = (1.0 / self.widget.h_zoom_ratio) as f32;
                    let t = ((sdx - 1.0) / (4.0 - 1.0)).clamp(0.0, 1.0);
                    let smooth = t * t * (3.0 - 2.0 * t); // smoothstep
                    let columns_alpha = 1.0 - smooth;
                    let line_thickness_px = (sdx * 0.18).clamp(1.2, 2.6);
                    let line_color = [52.0/255.0, 152.0/255.0, 219.0/255.0, smooth];
                    let _ = gpu.render(&channel_spans, &rects, &dots, dot_color, sample_spacing, &line_segments, line_color, line_thickness_px, columns_alpha);
                }

                // Input one-shots are already cleared in about_to_wait. Nothing else to do here.
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.input.on_cursor(position.x, position.y);
                if (self.input.mmb || self.input.rmb) && self.window.is_some() {
                    self.window.as_ref().unwrap().request_redraw();
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                self.input.on_mouse_input(button, state.is_pressed());
                if let Some(win) = self.window.as_ref() {
                    win.request_redraw();
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                self.input.on_wheel(delta);
                // make zoom/pan feel immediate even if OS throttles redraws
                if let Some(win) = self.window.as_ref() {
                    win.request_redraw();
                }
            }
            // Keep modifier state in sync (critical for detecting Cmd on macOS).
            WindowEvent::ModifiersChanged(mods) => {
                self.input.on_modifiers(mods);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    self.input.on_key(code, event.state.is_pressed());
                    if code == KeyCode::Escape && event.state.is_pressed() {
                        // Quick exit
                        std::process::exit(0);
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            if self.widget.is_animating(&self.input) {
                window.request_redraw();
            }
        }
        // Clear per-frame one-shots right before sleeping to keep wheel/drag sticky during bursts.
        self.input.end_frame();
        self.input.begin_frame();
    }
}

/// ------------------------------- main() -----------------------------------

fn main() {
    let event_loop = EventLoop::new().unwrap();
    // Only redraw on input/animation; saves bandwidth/power.
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = App::new();
    event_loop.run_app(&mut app).unwrap();
}
