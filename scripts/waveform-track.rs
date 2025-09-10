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
//! ```

/*
   Single-file, rust-script runnable port of the SoundWidget waveform renderer.

   - Data model mirrors the original C++: SampleBlock with LUTs, SoundChannel, Sound.
   - Rendering path: CPU raster into RGBA8 buffer (PutPix/HLine/VLine/RectFill) then upload
     to wgpu texture each frame and draw a fullscreen textured triangle.
   - Interaction & physics: target zoom/offset with damping, selection,
     playback marker smoothing ("m_playbackPos"), and zoom anchoring correction.

   Run:
     $ rust-script sound_widget.rs [optional_path_to_wav]
*/

use std::{
    collections::{HashSet},
    env,
    f32::consts::PI,
    time::{Duration, Instant},
};

use anyhow::{anyhow, Result};
use bytemuck::{Pod, Zeroable};
use hound::{SampleFormat, WavReader};
use log::*;
// use wgpu::util::DeviceExt; // not used
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::*,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::Window,
};

/// --------------------------- Utility / Colour -----------------------------

#[derive(Clone, Copy, Debug, Default)]
struct Colour {
    r: u8,
    g: u8,
    b: u8,
    a: u8,
}
fn colour(r: u8, g: u8, b: u8) -> Colour {
    Colour { r, g, b, a: 255 }
}
fn colour_a(r: u8, g: u8, b: u8, a: u8) -> Colour {
    Colour { r, g, b, a }
}

/// Alpha blend src over dst (premultiplied-style using u8 math)
fn blend(dst: &mut [u8], idx: usize, c: Colour) {
    let sr = c.r as u16;
    let sg = c.g as u16;
    let sb = c.b as u16;
    let sa = c.a as u16;

    let dr = dst[idx] as u16;
    let dg = dst[idx + 1] as u16;
    let db = dst[idx + 2] as u16;
    let da = dst[idx + 3] as u16;

    // Straight alpha over operator: out = s + d*(1-a)
    let inv = 255 - c.a as u16;
    let or = (sr * sa + dr * inv) / 255;
    let og = (sg * sa + dg * inv) / 255;
    let ob = (sb * sa + db * inv) / 255;
    let oa = (sa + da * inv / 255).min(255);

    dst[idx] = or as u8;
    dst[idx + 1] = og as u8;
    dst[idx + 2] = ob as u8;
    dst[idx + 3] = oa as u8;
}

/// --------------------------- CPU Bitmap -----------------------------------

struct Bitmap {
    width: u32,
    height: u32,
    pixels: Vec<u8>, // RGBA8
}
impl Bitmap {
    fn new(w: u32, h: u32) -> Self {
        Self {
            width: w,
            height: h,
            pixels: vec![0; (w * h * 4) as usize],
        }
    }
    fn clear(&mut self, c: Colour) {
        for y in 0..self.height {
            for x in 0..self.width {
                let idx = ((y * self.width + x) * 4) as usize;
                self.pixels[idx] = c.r;
                self.pixels[idx + 1] = c.g;
                self.pixels[idx + 2] = c.b;
                self.pixels[idx + 3] = c.a;
            }
        }
    }
    fn put_pix(&mut self, x: i32, y: i32, c: Colour) {
        if x < 0 || y < 0 {
            return;
        }
        let x = x as u32;
        let y = y as u32;
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = ((y * self.width + x) * 4) as usize;
        blend(&mut self.pixels, idx, c);
    }
    fn hline(&mut self, x: i32, y: i32, len: i32, c: Colour) {
        if y < 0 || y >= self.height as i32 || len <= 0 {
            return;
        }
        let x = x.max(0);
        let end = (x + len).min(self.width as i32);
        for xx in x..end {
            self.put_pix(xx, y, c);
        }
    }
    fn vline(&mut self, x: i32, y: i32, len: i32, c: Colour) {
        if x < 0 || x >= self.width as i32 || len <= 0 {
            return;
        }
        let y = y.max(0);
        let end = (y + len).min(self.height as i32);
        for yy in y..end {
            self.put_pix(x, yy, c);
        }
    }
    fn rect_fill(&mut self, x: f64, y: i32, w: f64, h: i32, c: Colour) {
        let x0 = x.floor() as i32;
        let x1 = (x + w).ceil() as i32;
        let y0 = y;
        let y1 = y + h;
        for yy in y0..y1 {
            self.hline(x0, yy, x1 - x0, c);
        }
    }
}

/// --------------------------- Audio Data Model -----------------------------

const SAMPLE_MAX_V: i16 = i16::MAX;

#[derive(Clone, Copy, Debug)]
struct SoundPos {
    block_idx: usize,
    sample_idx: usize,
}

#[allow(dead_code)]
#[derive(Clone)]
struct SampleBlock {
    samples: Vec<i16>,
    len: usize,
    min_lut: Vec<i16>,
    max_lut: Vec<i16>,
}
impl SampleBlock {
    const MAX_SAMPLES: usize = 131_072;
    const SAMPLES_PER_LUT_ITEM: usize = 256; // power of two
    const LUT_SIZE: usize = Self::MAX_SAMPLES / Self::SAMPLES_PER_LUT_ITEM;

    fn new() -> Self {
        Self {
            samples: vec![0; Self::MAX_SAMPLES],
            len: 0,
            min_lut: vec![0; Self::LUT_SIZE],
            max_lut: vec![0; Self::LUT_SIZE],
        }
    }
    fn recalc_luts(&mut self) {
        let mut cur = 0usize;
        for i in 0..Self::LUT_SIZE {
            let mut mn = i16::MAX;
            let mut mx = i16::MIN;
            for _ in 0..Self::SAMPLES_PER_LUT_ITEM {
                if cur >= self.len {
                    break;
                }
                let s = self.samples[cur];
                if s < mn {
                    mn = s;
                }
                if s > mx {
                    mx = s;
                }
                cur += 1;
            }
            self.min_lut[i] = mn;
            self.max_lut[i] = mx;
        }
    }
}

#[derive(Clone)]
struct SoundChannel {
    blocks: Vec<SampleBlock>,
}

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
    fn get_length(&self) -> usize {
        self.blocks.iter().map(|b| b.len).sum()
    }

    /// Delete inclusive range [startIdx, endIdx].
    fn delete(&mut self, start_idx: i64, end_idx: i64) {
        if end_idx < start_idx {
            return;
        }
        let mut remaining = (end_idx - start_idx + 1).max(0) as usize;
        let mut pos = self.get_sound_pos_from_sample_idx(start_idx);
        while pos.block_idx < self.blocks.len() && remaining > 0 {
            let block = &mut self.blocks[pos.block_idx];
            let left_in_block = block.len.saturating_sub(pos.sample_idx);
            if remaining >= left_in_block {
                // Trim to start
                block.len = pos.sample_idx;
                pos.sample_idx = 0;
                remaining -= left_in_block;
                block.recalc_luts();
                pos.block_idx += 1;
            } else {
                // Delete middle chunk
                let to_copy = block.len - (pos.sample_idx + remaining);
                let src_from = pos.sample_idx + remaining;
                // move trailing samples down
                for i in 0..to_copy {
                    block.samples[pos.sample_idx + i] = block.samples[src_from + i];
                }
                block.len -= remaining;
                block.recalc_luts();
                break;
            }
        }
        // Remove empty blocks
        self.blocks.retain(|b| b.len > 0);
    }

    /// Insert takes ownership of src channel contents
    fn insert(&mut self, dst_idx: i64, mut src: SoundChannel) {
        let dst_pos = self.get_sound_pos_from_sample_idx(dst_idx);
        let after_idx = dst_pos.block_idx + 1;

        // Make space for src blocks + 1 split block
        let to_move = self.blocks.len().saturating_sub(after_idx);
        let extra = src.blocks.len() + 1;
        self.blocks.resize(self.blocks.len() + extra, SampleBlock::new());
        // shift tail
        for i in (0..to_move).rev() {
            let from = after_idx + i;
            let to = from + extra;
            self.blocks[to] = std::mem::replace(&mut self.blocks[from], SampleBlock::new());
        }

        // Insert src blocks
        for (i, mut b) in src.blocks.drain(..).enumerate() {
            b.recalc_luts();
            self.blocks[after_idx + i] = b;
        }

        // Split the block we inserted into
        let split_idx = dst_pos.block_idx;
        let (left_len, right_len) = {
            let blk = &self.blocks[split_idx];
            (dst_pos.sample_idx, blk.len - dst_pos.sample_idx)
        };

        // Right side becomes the block just before tail start (after inserts)
        let right_target = after_idx + src.blocks.len();
        let mut new_block = SampleBlock::new();
        new_block.len = right_len;
        {
            let blk = &self.blocks[split_idx];
            for i in 0..right_len {
                new_block.samples[i] = blk.samples[dst_pos.sample_idx + i];
            }
        }
        new_block.recalc_luts();
        self.blocks[right_target] = new_block;

        // Truncate left block
        {
            let blk = &mut self.blocks[split_idx];
            blk.len = left_len;
            blk.recalc_luts();
        }
    }

    /// Exact port of CalcMinMaxForRange using LUT speedups.
    fn calc_min_max_for_range(&self, pos: &mut SoundPos, mut num_samples: usize, out_min: &mut i16, out_max: &mut i16) {
        if pos.block_idx >= self.blocks.len() {
            *out_min = 0;
            *out_max = 0;
            return;
        }
        let mut block = &self.blocks[pos.block_idx];

        let mut mn = i16::MAX;
        let mut mx = i16::MIN;

        // Slow part at start: align to LUT boundary
        {
            let lut_mask = SampleBlock::SAMPLES_PER_LUT_ITEM - 1;
            let to_boundary = (SampleBlock::SAMPLES_PER_LUT_ITEM - (pos.sample_idx & lut_mask)) & lut_mask;
            let mut slow = to_boundary.min(num_samples);
            slow = slow.min(block.len.saturating_sub(pos.sample_idx));
            let end = pos.sample_idx + slow;
            for i in pos.sample_idx..end {
                let s = block.samples[i];
                if s < mn {
                    mn = s
                }
                if s > mx {
                    mx = s
                }
            }
            num_samples -= slow;
            if let Some(b) = self.increment_sound_pos(pos, slow) {
                block = b;
            } else {
                *out_min = mn;
                *out_max = mx;
                return;
            }
        }

        // Fast part: consume full LUT items
        while num_samples > SampleBlock::SAMPLES_PER_LUT_ITEM {
            let need_items = num_samples / SampleBlock::SAMPLES_PER_LUT_ITEM;
            let cur_item = pos.sample_idx / SampleBlock::SAMPLES_PER_LUT_ITEM;
            let items_in_block = ((block.len - 1) / SampleBlock::SAMPLES_PER_LUT_ITEM) + 1;
            let left_in_block = items_in_block - cur_item;
            let use_items = need_items.min(left_in_block);

            for item in cur_item..(cur_item + use_items) {
                let mn_item = block.min_lut[item];
                let mx_item = block.max_lut[item];
                if mn_item < mn {
                    mn = mn_item
                }
                if mx_item > mx {
                    mx = mx_item
                }
            }

            let before_left = block.len - pos.sample_idx;
            let mut processed = use_items * SampleBlock::SAMPLES_PER_LUT_ITEM;
            if num_samples > before_left {
                processed = before_left;
            }

            num_samples -= processed;
            if let Some(b) = self.increment_sound_pos(pos, processed) {
                block = b;
            } else {
                *out_min = mn;
                *out_max = mx;
                return;
            }
        }

        // Slow tail
        while num_samples > 0 {
            let end = (pos.sample_idx + num_samples).min(block.len);
            let n_this = end - pos.sample_idx;
            for i in pos.sample_idx..end {
                let s = block.samples[i];
                if s < mn {
                    mn = s
                }
                if s > mx {
                    mx = s
                }
            }
            if let Some(b) = self.increment_sound_pos(pos, n_this) {
                block = b;
            } else {
                break;
            }
            num_samples -= n_this;
        }

        *out_min = mn;
        *out_max = mx;
    }

    /// Port of CalcDisplayData
    fn calc_display_data(
        &self,
        start_sample_idx: i64,
        mins: &mut [i16],
        maxes: &mut [i16],
        width_in_pixels: usize,
        samples_per_pixel: f64,
    ) {
        let mut pos = self.get_sound_pos_from_sample_idx(start_sample_idx);
        let width_err_per_px = samples_per_pixel - samples_per_pixel.floor();
        let mut err = 0.0_f64;

        for x in 0..width_in_pixels {
            if pos.block_idx < self.blocks.len() {
                let mut samples_this_px = samples_per_pixel.floor() as usize;
                if err > 1.0 {
                    samples_this_px += 1;
                    err -= 1.0;
                }
                err += width_err_per_px;

                let mut mn = 0i16;
                let mut mx = 0i16;
                self.calc_min_max_for_range(&mut pos, samples_this_px.max(1), &mut mn, &mut mx);

                // Join vlines with previous to avoid gaps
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
            } else {
                mins[x] = 0;
                maxes[x] = 0;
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
    fn delete(&mut self, start_idx: i64, end_idx: i64) {
        for ch in &mut self.channels {
            ch.delete(start_idx, end_idx);
        }
        self.cached_len = -1;
    }
    fn insert(&mut self, start_idx: i64, sound: Sound) -> Result<()> {
        if sound.num_channels != self.num_channels {
            return Err(anyhow!("Wrong number of channels"));
        }
        for i in 0..self.num_channels {
            let src = sound.channels[i].clone();
            self.channels[i].insert(start_idx, src);
        }
        self.cached_len = -1;
        Ok(())
    }
    fn fade_in(&mut self, start_idx: i64, end_idx: i64) {
        self.set_volume_helper(start_idx, end_idx, 0.0, 1.0);
    }
    fn fade_out(&mut self, start_idx: i64, end_idx: i64) {
        self.set_volume_helper(start_idx, end_idx, 1.0, 0.0);
    }
    fn normalize(&mut self, start_idx: i64, end_idx: i64) {
        if end_idx <= start_idx {
            return;
        }
        let len = (end_idx - start_idx + 1) as usize;
        let mut max_abs = 0i64;
        for ch in &self.channels {
            let mut pos = ch.get_sound_pos_from_sample_idx(start_idx);
            let mut block = &ch.blocks[pos.block_idx];
            let mut remaining = len;
            while remaining > 0 {
                let s = block.samples[pos.sample_idx] as i64;
                max_abs = max_abs.max(s.abs());
                if let Some(b) = ch.increment_sound_pos(&mut pos, 1) {
                    block = b;
                } else {
                    break;
                }
                remaining -= 1;
            }
        }
        if max_abs == 0 {
            return;
        }
        let gain = SAMPLE_MAX_V as f64 / max_abs as f64;
        self.set_volume_helper(start_idx, end_idx, gain, gain);
    }
    fn set_volume_helper(&mut self, start_idx: i64, end_idx: i64, start_vol: f64, end_vol: f64) {
        if end_idx <= start_idx {
            return;
        }
        let len = (end_idx - start_idx + 1) as usize;
        let vol_inc = (end_vol - start_vol) / (len as f64);

        for ch in &mut self.channels {
            let mut pos = ch.get_sound_pos_from_sample_idx(start_idx);
            for i in 0..len {
                let vol = start_vol + (i as f64) * vol_inc;
                if pos.block_idx >= ch.blocks.len() {
                    break;
                }
                let s = ch.blocks[pos.block_idx].samples[pos.sample_idx] as f64 * vol;
                let s = s.clamp(i16::MIN as f64, SAMPLE_MAX_V as f64);
                ch.blocks[pos.block_idx].samples[pos.sample_idx] = s as i16;

                let moved = {
                    // manually advance pos by 1, with mutation
                    if pos.sample_idx + 1 < ch.blocks[pos.block_idx].len {
                        pos.sample_idx += 1;
                        false
                    } else {
                        true
                    }
                };
                if moved {
                    // Recalc previous block if we crossed a boundary
                    ch.blocks[pos.block_idx].recalc_luts();
                    pos.block_idx += 1;
                    pos.sample_idx = 0;
                }
            }
            if pos.block_idx < ch.blocks.len() {
                ch.blocks[pos.block_idx].recalc_luts();
            }
        }
    }

    /// Load 16-bit PCM mono/stereo WAV. Blocks are filled per channel, with LUTs.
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

        let interleaved: Vec<i16> = r.samples::<i16>().map(|s| s.unwrap_or(0)).collect();
        // Split into channel vectors
        let frames = interleaved.len() / channels;

        let mut sound = Sound::new();
        sound.num_channels = channels;
        sound.sample_rate = spec.sample_rate;
        sound.filename = path.to_string();
        sound.channels = (0..channels).map(|_| SoundChannel { blocks: vec![] }).collect();

        for ch in 0..channels {
            let mut cursor = 0usize;
            while cursor < frames {
                let mut block = SampleBlock::new();
                let mut count = 0usize;
                while count < SampleBlock::MAX_SAMPLES && cursor + count < frames {
                    let s = interleaved[(cursor + count) * channels + ch];
                    block.samples[count] = s;
                    count += 1;
                }
                block.len = count;
                block.recalc_luts();
                sound.channels[ch].blocks.push(block);
                cursor += count;
            }
        }
        Ok(sound)
    }
    
    /// Load MP3 data and convert to 16-bit PCM WAV-like format
    fn load_mp3(mp3_data: &[u8]) -> Result<Self> {
        let mut decoder = minimp3::Decoder::new(mp3_data);
        let mut all_samples = Vec::new();
        let mut sample_rate = 44100; // Default
        let mut channels = 1;

        // Decode all frames
        loop {
            match decoder.next_frame() {
                Ok(minimp3::Frame { data, sample_rate: sr, channels: ch, .. }) => {
                    sample_rate = sr as u32;
                    channels = ch;
                    all_samples.extend_from_slice(&data);
                }
                Err(minimp3::Error::Eof) => break,
                Err(e) => return Err(anyhow!("MP3 decode error: {:?}", e)),
            }
        }

        if all_samples.is_empty() {
            return Err(anyhow!("No audio data found in MP3"));
        }

        // Convert to Sound structure
        let frames = all_samples.len() / channels;
        let mut sound = Sound::new();
        sound.num_channels = channels.min(2); // Support only mono/stereo
        sound.sample_rate = sample_rate;
        sound.filename = "mp3_audio".to_string();
        sound.channels = (0..sound.num_channels).map(|_| SoundChannel { blocks: vec![] }).collect();

        // If we have more than 2 channels, just take the first 2
        let channels_to_use = channels.min(2);
        
        for ch in 0..channels_to_use {
            let mut cursor = 0usize;
            while cursor < frames {
                let mut block = SampleBlock::new();
                let mut count = 0usize;
                while count < SampleBlock::MAX_SAMPLES && cursor + count < frames {
                    let sample_idx = (cursor + count) * channels + ch;
                    let s = if sample_idx < all_samples.len() {
                        all_samples[sample_idx]
                    } else {
                        0
                    };
                    block.samples[count] = s;
                    count += 1;
                }
                block.len = count;
                block.recalc_luts();
                sound.channels[ch].blocks.push(block);
                cursor += count;
            }
        }

        Ok(sound)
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
        }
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
        match delta {
            // Horizontal wheel deltas => PAN (two-finger swipe left/right)
            MouseScrollDelta::LineDelta(x, y) => {
                // Convert WHEEL "lines" to pixels-ish for smoother pan
                self.wheel_pan_x += x as f64 * 40.0;
                // Vertical wheel => ZOOM. Make it intuitive: scroll up => zoom in
                if y > 0.0 { self.mouse_vel_z_steps += 1; }
                else if y < 0.0 { self.mouse_vel_z_steps -= 1; }
            }
            MouseScrollDelta::PixelDelta(p) => {
                self.wheel_pan_x += p.x as f64;
                // Vertical pixels => accumulate zoom steps coarsely
                if p.y > 0.0 { self.mouse_vel_z_steps += 1; }
                else if p.y < 0.0 { self.mouse_vel_z_steps -= 1; }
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

    // Data
    sound: Option<Sound>,

    // Misc
    can_sleep_hint: bool,
}
impl SoundWidget {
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
            SoundChannel { blocks: vec![] },
            SoundChannel { blocks: vec![] },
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
                    b.samples[i] = (val * SAMPLE_MAX_V as f32) as i16;
                    i += 1;
                }
                b.len = i;
                b.recalc_luts();
                sound.channels[ch].blocks.push(b);
                written += i;
            }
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

    fn render_marker(&self, bmp: &mut Bitmap, sample_idx: i64, col: Colour) {
        let x = self.get_screen_pos_from_sample_index(sample_idx);
        let frac = x - x.floor();
        let gamma = 0.75_f32;

        let mut c = col;
        c.a = ((col.a as f32) * (1.0 - frac as f32).powf(gamma)).min(255.0) as u8;
        bmp.vline(x.floor() as i32, self.top, self.height, c);

        let mut c2 = col;
        c2.a = ((col.a as f32) * (frac as f32).powf(gamma)).min(255.0) as u8;
        bmp.vline(x.ceil() as i32, self.top, self.height, c2);
    }

    fn render_waveform(&mut self, bmp: &mut Bitmap, v_zoom_ratio: f64) {
        let sound_colour = colour(52, 152, 219);
        if self.sound.is_none() {
            return;
        }
        let sref = self.sound.as_ref().unwrap();
        let channel_height = self.height / (sref.num_channels as i32).max(1);

        for chan_idx in 0..sref.num_channels {
            let ch = &sref.channels[chan_idx];
            // Fill mins/maxes for screen
            ch.calc_display_data(
                self.h_offset as i64,
                &mut self.display_mins,
                &mut self.display_maxes,
                self.width as usize,
                self.h_zoom_ratio,
            );

            let y_mid =
                self.top + channel_height * (chan_idx as i32) + channel_height / 2;

            for x in 0..self.width {
                let max = self.display_maxes[x as usize];
                let min = self.display_mins[x as usize];
                let vline_len = ((max as f64 - min as f64) * v_zoom_ratio).ceil() as i32;
                let y = (y_mid as f64 - (max as f64) * v_zoom_ratio).ceil() as i32;
                if vline_len == 0 {
                    bmp.put_pix(self.left + x, y, sound_colour);
                } else {
                    bmp.vline(self.left + x, y, vline_len, sound_colour);
                }
            }

            // Mid-lines for reference
            bmp.hline(
                self.left,
                y_mid,
                self.width,
                colour_a(255, 255, 255, 60),
            );
            bmp.hline(
                self.left,
                y_mid + (32767.0 * v_zoom_ratio) as i32,
                self.width,
                colour_a(255, 255, 255, 60),
            );
        }
    }

    fn render_selection(&self, bmp: &mut Bitmap) {
        let col = colour_a(255, 40, 59, 63);
        if self.selection_start < 0 {
            return;
        }
        if self.selection_end >= 0 {
            let mut s = self.selection_start;
            let mut e = self.selection_end;
            if e < s {
                std::mem::swap(&mut s, &mut e);
            }
            let x1 = self.get_screen_pos_from_sample_index(s);
            let x2 = self.get_screen_pos_from_sample_index(e);
            bmp.rect_fill(x1, self.top, x2 - x1 + 1.0, self.height, col);
        } else {
            self.render_marker(bmp, self.selection_start, col);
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

        let h_zoom_before = self.h_zoom_ratio;
        let max_hoffset =
            total_len as f64 - (self.width as f64) * self.h_zoom_ratio;
        if max_hoffset < 0.0 { /* computed value never read afterward; just keep flow */ }

        // Avoid "first frame after sleep" giant dt; we always run continuously, but clamp
        if self.can_sleep_hint {
            dt = dt.min(0.01);
        }
        self.can_sleep_hint = true; // assume sleep OK unless input flips it

        // Mouse input: wheel zoom steps
        const ZOOM_INCREMENT: f64 = 1.3;
        if input.mouse_vel_z_steps < 0 {
            for _ in 0..(-input.mouse_vel_z_steps) {
                self.target_hzoom_ratio *= ZOOM_INCREMENT;
            }
            self.can_sleep_hint = false;
        } else if input.mouse_vel_z_steps > 0 {
            for _ in 0..input.mouse_vel_z_steps {
                self.target_hzoom_ratio /= ZOOM_INCREMENT;
            }
            self.can_sleep_hint = false;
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
        let key_zoom_increment = 1.0 + 1.3 * (dt as f64);
        if input.key(KeyCode::ArrowUp) {
            self.target_hzoom_ratio /= key_zoom_increment;
            self.can_sleep_hint = false;
        }
        if input.key(KeyCode::ArrowDown) {
            self.target_hzoom_ratio *= key_zoom_increment;
            self.can_sleep_hint = false;
        }
        if input.key_down(KeyCode::PageUp) {
            self.target_hzoom_ratio /= key_zoom_increment * 8.0;
            self.can_sleep_hint = false;
        }
        if input.key_down(KeyCode::PageDown) {
            self.target_hzoom_ratio *= key_zoom_increment * 8.0;
            self.can_sleep_hint = false;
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

        // Constraints
        let max_zoom = total_len as f64 / (self.width as f64);
        if self.target_hzoom_ratio > max_zoom {
            self.target_hzoom_ratio = max_zoom;
        }
        if self.target_hzoom_ratio < 1.0 {
            self.target_hzoom_ratio = 1.0;
        }

        // Physics smoothing
        let zoom_blend = (dt as f64) * 18.0;
        self.h_zoom_ratio =
            (1.0 - zoom_blend) * self.h_zoom_ratio + zoom_blend * self.target_hzoom_ratio;

        {
            let factor1 = 10.0 * (dt as f64);
            let factor2 = 1.0 - factor1;
            self.h_offset = factor2 * self.h_offset + factor1 * self.target_hoffset;
        }

        // Zoom anchoring correction
        {
            let num_visible = (self.width as f64) * h_zoom_before;
            let mut keep_thing = (self.selection_start as f64 - self.h_offset) / num_visible;
            if keep_thing < 0.0 || keep_thing > 1.0 {
                // fallback to middle
                keep_thing = 0.5;
            }
            let delta = h_zoom_before / self.h_zoom_ratio;
            let tmp = if delta < 1.0 {
                let mut t = (delta - 1.0) * num_visible;
                t *= keep_thing / delta;
                t
            } else {
                let mut t = -((1.0 - delta) * num_visible);
                t *= keep_thing / delta;
                t
            };
            self.target_hoffset += tmp;
            self.h_offset += tmp;
        }

        // Enforce constraints (again)
        let mut max_hoffset =
            total_len as f64 - (self.width as f64) * self.h_zoom_ratio;
        if max_hoffset < 0.0 {
            max_hoffset = 0.0;
        }
        self.h_offset = self.h_offset.clamp(0.0, max_hoffset);
        self.target_hoffset = self.target_hoffset.clamp(0.0, max_hoffset);
        if self.h_zoom_ratio < 1.0 {
            self.h_zoom_ratio = 1.0;
        }

        if !Self::nearly_equal(self.h_zoom_ratio, self.target_hzoom_ratio)
            || !Self::nearly_equal(self.h_offset, self.target_hoffset)
        {
            self.can_sleep_hint = false;
        }

        self.advance_playback_pos(dt);
    }

    fn render(&mut self, bmp: &mut Bitmap) {
        if self.sound.is_none() {
            return;
        }
        let (total_len, num_channels) = {
            let s = self.sound.as_ref().unwrap();
            let len = if let Some(first) = s.channels.get(0) {
                first.get_length() as i64
            } else { 0 };
            (len, s.num_channels)
        };
        if self.h_zoom_ratio < 0.0 {
            self.h_zoom_ratio = (total_len as f64) / (self.width as f64);
            self.target_hzoom_ratio = self.h_zoom_ratio;
        }

        let v_zoom_ratio = (self.height as f64) / (65536.0 * (num_channels as f64));
        self.render_waveform(bmp, v_zoom_ratio);
        self.render_selection(bmp);
        if self.playback_idx > 0 {
            self.render_marker(bmp, self.playback_pos as i64, colour_a(255, 255, 255, 90));
        }
    }
}

/// ------------------------------ WGPU setup --------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VsOut {
    pos: [f32; 4],
    uv: [f32; 2],
}

const FS_SHADER: &str = r#"
@group(0) @binding(0) var tex0: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VSOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 3.0,  1.0)
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 2.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(2.0, 0.0)
    );
    var out: VSOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    return textureSample(tex0, samp, in.uv);
}
"#;

struct Gpu {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,

    pipeline: wgpu::RenderPipeline,
    bind_layout: wgpu::BindGroupLayout,

    texture: wgpu::Texture,
    texture_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    bind_group: wgpu::BindGroup,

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

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fs shader"),
            source: wgpu::ShaderSource::Wgsl(FS_SHADER.into()),
        });

        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bind layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pipeline layout"),
                bind_group_layouts: &[&bind_layout],
                push_constant_ranges: &[],
            });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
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

        // Create initial texture matching window size
        let (texture, texture_view, sampler, bind_group) =
            Self::create_texture_bindables(&device, &bind_layout, size.width, size.height)?;

        Ok(Self {
            surface,
            device,
            queue,
            config,
            pipeline,
            bind_layout,
            texture,
            texture_view,
            sampler,
            bind_group,
            size,
        })
    }

    fn create_texture_bindables(
        device: &wgpu::Device,
        bind_layout: &wgpu::BindGroupLayout,
        w: u32,
        h: u32,
    ) -> Result<(wgpu::Texture, wgpu::TextureView, wgpu::Sampler, wgpu::BindGroup)> {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("canvas tex"),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bind group"),
            layout: bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        Ok((texture, texture_view, sampler, bind_group))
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

            let (tex, view, samp, bg) = Self::create_texture_bindables(
                &self.device,
                &self.bind_layout,
                new_size.width,
                new_size.height,
            )?;
            self.texture = tex;
            self.texture_view = view;
            self.sampler = samp;
            self.bind_group = bg;
        }
        Ok(())
    }

    fn upload_bitmap(&self, bmp: &Bitmap) {
        let size = wgpu::Extent3d {
            width: bmp.width.max(1),
            height: bmp.height.max(1),
            depth_or_array_layers: 1,
        };
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bmp.pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * bmp.width),
                rows_per_image: Some(bmp.height),
            },
            size,
        );
    }

    fn render(&self) -> Result<()> {
        let frame = self
            .surface
            .get_current_texture()
            .map_err(|e| anyhow!("get_current_texture: {e}"))?;
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("encoder"),
            });

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rpass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        rpass.set_pipeline(&self.pipeline);
        rpass.set_bind_group(0, &self.bind_group, &[]);
        rpass.draw(0..3, 0..1);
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
    bmp: Bitmap,
    widget: SoundWidget,
    input: InputState,
    last_frame: Instant,
}
impl App {
    fn new() -> Self {
        Self {
            window: None,
            gpu: None,
            bmp: Bitmap::new(1, 1),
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

        self.bmp = Bitmap::new(size.width.max(1), size.height.max(1));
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
                self.bmp = Bitmap::new(clamped_width, clamped_height);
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

                // Advance + Render to CPU bitmap
                self.widget.advance(&mut self.input, dtf);
                self.bmp.clear(colour(44, 51, 59));
                self.widget.render(&mut self.bmp);

                // Upload + present
                if let Some(gpu) = self.gpu.as_ref() {
                    gpu.upload_bitmap(&self.bmp);
                    gpu.render().ok();
                }

                // IMPORTANT: consume one-shot inputs first, then clear them
                self.input.end_frame();   // updates last mouse pos
                // prepare *next* frame: clear wheel/click one-shots *after* using them
                self.input.begin_frame();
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
            window.request_redraw();
        }
    }
}

/// ------------------------------- main() -----------------------------------

fn main() {
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new();
    event_loop.run_app(&mut app).unwrap();
}
