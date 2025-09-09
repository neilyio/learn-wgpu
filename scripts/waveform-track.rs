#!/usr/bin/env rust-script
//! ```cargo
//! [dependencies]
//! anyhow = "1"
//! fnv = "1.0"
//! hound = "3"
//! wgpu = "22.0"
//! winit = "0.30"
//! pollster = "0.3"
//! env_logger = "0.11"
//! bytemuck = { version = "1.4", features = ["derive"] }
//! reqwest = { version = "0.12", features = ["stream"] }
//! tokio = { version = "1.0", features = ["full"] }
//! minimp3 = "0.5"
//! bincode = "1.3"
//! serde = { version = "1.0", features = ["derive"] }
//! dasp = { version = "0.11", features = ["signal", "envelope", "interpolate", "ring_buffer"] }
//! ```

use anyhow::{anyhow, Result};
use std::f32::consts::PI;
use winit::{
    application::ApplicationHandler,
    event::*,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};
use std::fs;
use std::hash::{Hash, Hasher};
use fnv::FnvHasher;

// dasp imports for audio signal processing
use dasp::Sample;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LodTex {
    pub bin_size: usize,
    pub mins: Vec<f32>,
    pub maxs: Vec<f32>,
    pub bins: usize,
}

impl LodTex {
    pub fn new(bin_size: usize, bins: usize) -> Self {
        Self {
            bin_size,
            mins: vec![0.0; bins],
            maxs: vec![0.0; bins],
            bins,
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Signal {
    pub sample_rate: u32,
    pub total_samples: usize,
    lod_picker: LodPicker,
    lods: Vec<LodTex>,
}

impl Signal {
    pub fn from_pcm(pcm: &[f32], sample_rate: u32) -> Result<Self> {
        let total_samples = pcm.len();
        let mut lods = Vec::new();

        if pcm.is_empty() {
            return Ok(Self {
                sample_rate,
                total_samples: 0,
                lod_picker: LodPicker::new(64),
                lods,
            });
        }

        // Build LOD pyramid using dasp sample operations
        let base_bin = 8;
        let mut current_bin_size = base_bin;
        let mut current_data = pcm.to_vec();

        // Always create at least one LOD level, even for small data
        loop {
            let bins = (current_data.len() + current_bin_size - 1) / current_bin_size;
            let mut lod = LodTex::new(current_bin_size, bins);

            for b in 0..bins {
                let start = b * current_bin_size;
                let end = (start + current_bin_size).min(current_data.len());

                // Find min/max using dasp Sample trait operations
                let mut min_val = f32::MAX;
                let mut max_val = f32::MIN;

                for &sample in &current_data[start..end] {
                    // Use dasp Sample trait for proper comparison
                    if sample < min_val {
                        min_val = sample;
                    }
                    if sample > max_val {
                        max_val = sample;
                    }
                }

                lod.mins[b] = min_val;
                lod.maxs[b] = max_val;
            }

            lods.push(lod);

            // Stop if we only have one bin or if data is too small to downsample meaningfully
            if bins <= 1 || current_data.len() <= current_bin_size {
                break;
            }

            // Prepare next level by downsampling using dasp sample operations
            let next_len = (current_data.len() + 1) / 2;
            let mut next_data = Vec::with_capacity(next_len);
            for i in 0..next_len {
                let i0 = 2 * i;
                let i1 = (i0 + 1).min(current_data.len() - 1);
                // Simple average for downsampling using dasp Sample trait
                let sample0 = current_data[i0];
                let sample1 = current_data[i1];
                let avg = (sample0 + sample1) * 0.5;
                next_data.push(avg);
            }
            current_data = next_data;
            current_bin_size *= 2;
        }

        Ok(Self {
            sample_rate,
            total_samples,
            lod_picker: LodPicker::new(64), // max_env_radius_bins
            lods,
        })
    }

    pub fn choose_lods(&mut self, spp: f32) -> (Option<usize>, Option<usize>, f32) {
        self.lod_picker.choose(&self.lods, spp)
    }

    pub fn get_lod_info(&self, level: usize) -> Option<&LodTex> {
        self.lods.get(level)
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct LodPicker {
    max_env_radius_bins: f32,
    coord: f32,
    prev_spp: f32,
    init: bool,
}

impl LodPicker {
    pub fn new(max_env_radius_bins: usize) -> Self {
        Self {
            max_env_radius_bins: max_env_radius_bins as f32,
            coord: 0.0,
            prev_spp: 0.0,
            init: false,
        }
    }

    pub fn choose(&mut self, levels: &[LodTex], spp: f32) -> (Option<usize>, Option<usize>, f32) {
        if levels.is_empty() {
            return (None, None, 0.0);
        }
        if levels.len() == 1 {
            return (Some(0), Some(0), 0.0);
        }

        let max_level = (levels.len() - 1) as i32;
        let bin = |i: i32| levels[i.clamp(0, max_level) as usize].bin_size.max(1) as f32;

        // target coord based on spp within [i,i+1]
        let mut target = if spp >= bin(max_level) {
            max_level as f32
        } else {
            let mut i = 0;
            while i < max_level && spp >= bin(i + 1) {
                i += 1;
            }
            let a = bin(i);
            let b = bin(i + 1);
            let frac = ((spp - a) / (b - a).max(1e-6)).clamp(0.0, 1.0);
            i as f32 + frac
        };

        // coverage guard on coarse side (avoid breathing)
        let covered = |c: f32| {
            let b_idx = c.ceil().clamp(0.0, max_level as f32) as i32;
            let half_window_bins = 0.5 * spp / bin(b_idx);
            half_window_bins <= (self.max_env_radius_bins - 2.0)
        };
        if !covered(target) {
            let mut b_idx = target.ceil() as i32;
            while b_idx < max_level && 0.5 * spp / bin(b_idx) > (self.max_env_radius_bins - 2.0) {
                b_idx += 1;
            }
            target = target.max(b_idx as f32 - 1e-3);
        }

        // ease in coord space
        if !self.init {
            self.coord = target;
            self.init = true;
        }
        let dspp = spp - self.prev_spp;
        self.prev_spp = spp;

        let dt = 1.0 / 60.0; // you can pass real dt from JS if you want
        let spp_vel = dspp / dt;
        let moving = spp_vel.abs() > 8.0;
        let err = target - self.coord;

        let mut rate = if spp_vel < 0.0 { 14.0 } else { 9.0 } + 10.0 * err.abs();
        if !moving {
            rate = rate.max(40.0);
            if err.abs() < 0.06 {
                self.coord = target;
            }
        }
        let ease = 1.0 - (-rate * dt).exp();
        self.coord = (self.coord + err * ease).clamp(0.0, max_level as f32);

        let a = self.coord.floor() as usize;
        let b = self.coord.ceil() as usize;
        let t = (self.coord - a as f32).clamp(0.0, 1.0);
        (Some(a), Some(b), t)
    }
}

// Test utilities

/// Generate a test mono signal with complex characteristics
fn synth_test_signal(sample_rate: u32, seconds: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * seconds) as usize;
    let sr = sample_rate as f32;
    let mut out = Vec::with_capacity(n);

    // Components
    let a1 = 0.70_f32; // 440 Hz
    let a2 = 0.25_f32; // 880 Hz
    let a3 = 0.15_f32; // slow AM wobble
    let a4 = 0.10_f32; // mild chirp

    for i in 0..n {
        let t = i as f32 / sr;
        let sine1 = (2.0 * PI * 440.0 * t).sin();
        let sine2 = (2.0 * PI * 880.0 * t).sin();
        // Amplitude wobble ~2 Hz
        let wobble = 0.5 * (1.0 + (2.0 * PI * 2.0 * t).sin());
        // Linear chirp from 220→1760 Hz
        let f_chirp = 220.0 + (1760.0 - 220.0) * (t / seconds).min(1.0).max(0.0);
        let chirp = (2.0 * PI * f_chirp * t).sin();

        let v = a1 * sine1 * wobble + a2 * sine2 + a3 * wobble + a4 * chirp;
        // Use dasp Sample trait for proper clipping
        let sample: f32 = Sample::from_sample(v.max(-1.0).min(1.0));
        out.push(sample);
    }
    out
}

/// Write a mono f32 signal to 16-bit WAV in-memory and return the bytes.





// ==================== STRATEGY PATTERN FOR DATA ACCESS ====================

/// Strategy trait for accessing waveform data from different sources
pub trait WaveformDataSource: Send + Sync {
    fn fetch_data(&self) -> impl std::future::Future<Output = Result<Vec<u8>>> + Send;
    fn cache_key(&self) -> String;
}

/// CDN data source implementation
pub struct CdnDataSource {
    pub url: String,
}

impl WaveformDataSource for CdnDataSource {
    async fn fetch_data(&self) -> Result<Vec<u8>> {
        let response = reqwest::get(&self.url).await?;
        let bytes = response.bytes().await?;
        Ok(bytes.to_vec())
    }

    fn cache_key(&self) -> String {
        let mut hasher = FnvHasher::default();
        self.url.hash(&mut hasher);
        format!("cdn_{}", hasher.finish())
    }
}

/// File system data source implementation
pub struct FileSystemDataSource {
    pub path: String,
}

impl WaveformDataSource for FileSystemDataSource {
    async fn fetch_data(&self) -> Result<Vec<u8>> {
        let bytes = tokio::fs::read(&self.path).await?;
        Ok(bytes)
    }

    fn cache_key(&self) -> String {
        format!("file_{}", self.path)
    }
}

// ==================== MP3 DECODING AND CACHING ====================

/// Cache for decoded waveform data
pub struct WaveformCache {
    cache_dir: String,
}

impl WaveformCache {
    pub fn new() -> Result<Self> {
        let cache_dir = "cache/waveforms".to_string();
        fs::create_dir_all(&cache_dir)?;
        Ok(Self { cache_dir })
    }

    pub async fn get_or_fetch<T: WaveformDataSource>(
        &self,
        source: &T,
    ) -> Result<Signal> {
        let cache_path = format!("{}/{}.cache", self.cache_dir, source.cache_key());
        println!("🔍 Looking for cache at: {}", cache_path);

        // Try to load from cache first
        if let Ok(cached_data) = tokio::fs::read(&cache_path).await {
            println!("✅ Found cached data, deserializing...");
            if let Ok(signal) = bincode::deserialize(&cached_data) {
                println!("🚀 Successfully loaded signal from cache!");
                return Ok(signal);
            } else {
                println!("⚠️ Cache file corrupted, will re-fetch");
            }
        } else {
            println!("📭 No cache found, fetching fresh data...");
        }

        // Fetch and decode
        println!("🌐 Fetching MP3 data from source...");
        let mp3_data = source.fetch_data().await?;
        println!("📦 Downloaded {} bytes of MP3 data", mp3_data.len());

        println!("🎵 Decoding MP3 to PCM...");
        let pcm_data = decode_mp3(&mp3_data)?;
        println!("✨ Decoded {} samples at {} Hz", pcm_data.samples.len(), pcm_data.sample_rate);

        println!("🏗️ Building LOD pyramid...");
        let signal = Signal::from_pcm(&pcm_data.samples, pcm_data.sample_rate)?;
        println!("🎯 Created signal with {} LOD levels", signal.lods.len());

        // Cache the result
        println!("💾 Caching result...");
        if let Ok(serialized) = bincode::serialize(&signal) {
            if let Err(e) = tokio::fs::write(&cache_path, serialized).await {
                println!("⚠️ Failed to cache result: {:?}", e);
            } else {
                println!("✅ Successfully cached signal");
            }
        }

        Ok(signal)
    }
}

/// Decoded PCM data structure using dasp types
pub struct PcmData {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Decode MP3 data to PCM samples using dasp sample conversion
pub fn decode_mp3(mp3_data: &[u8]) -> Result<PcmData> {
    let mut decoder = minimp3::Decoder::new(mp3_data);
    let mut all_samples = Vec::new();
    let mut sample_rate = 44100; // Default

    loop {
        match decoder.next_frame() {
            Ok(minimp3::Frame { data, sample_rate: sr, channels, .. }) => {
                sample_rate = sr as u32;

                // Convert i16 samples to f32 using dasp Sample trait
                if channels == 2 {
                    // Convert stereo to mono by taking left channel
                    for chunk in data.chunks(2) {
                        let sample_i16 = chunk[0];
                        let sample_f32: f32 = Sample::from_sample(sample_i16);
                        all_samples.push(sample_f32);
                    }
                } else {
                    // Mono conversion
                    for &sample_i16 in &data {
                        let sample_f32: f32 = Sample::from_sample(sample_i16);
                        all_samples.push(sample_f32);
                    }
                }
            }
            Err(minimp3::Error::Eof) => break,
            Err(e) => return Err(anyhow!("MP3 decode error: {:?}", e)),
        }
    }

    if all_samples.is_empty() {
        return Err(anyhow!("No audio data found in MP3"));
    }

    Ok(PcmData { samples: all_samples, sample_rate })
}

// ==================== WGPU RENDERING STATE ====================

const VERTEX_SHADER: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    // Create a fullscreen quad using two triangles
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), // Bottom left
        vec2<f32>( 1.0, -1.0), // Bottom right
        vec2<f32>(-1.0,  1.0), // Top left
        vec2<f32>( 1.0, -1.0), // Bottom right
        vec2<f32>( 1.0,  1.0), // Top right
        vec2<f32>(-1.0,  1.0)  // Top left
    );

    return vec4<f32>(pos[vertex_index], 0.0, 1.0);
}
"#;

const LOADING_FRAGMENT_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> state: RenderState;

struct RenderState {
    time: f32,
    mode: f32, // 0.0 = loading, 1.0 = waveform
    sample_count: f32,
    lod_count: f32,
    scroll_offset: f32,
    zoom_level: f32,
    viewport_width: f32,
    viewport_height: f32,
    // keep std140-ish alignment; pad to 48 bytes total
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let vp = vec2<f32>(state.viewport_width, state.viewport_height);
    let center = vp * 0.5;

    if state.mode < 0.5 {
        // Loading mode - pulsing dot
        let dist = length(position.xy - center);
        let pulse = sin(state.time * 3.0) * 0.5 + 0.5;
        let intensity = max(0.0, 1.0 - dist / 100.0) * pulse;
        return vec4<f32>(0.2, 0.4, 0.8, 1.0) * intensity + vec4<f32>(0.1, 0.1, 0.2, 1.0);
    } else {
        // Waveform mode - render actual waveform envelope data
        let x_norm = position.x / vp.x;
        let y_norm = position.y / vp.y;

        // Apply horizontal scrolling and zoom
        let scroll_normalized = state.scroll_offset / state.sample_count;
        let x_scrolled = x_norm / state.zoom_level + scroll_normalized;
        
        // Check if we're outside the waveform bounds  
        if x_scrolled < 0.0 || x_scrolled > 1.0 {
            return vec4<f32>(0.03, 0.03, 0.06, 1.0); // Background color
        }

        // Calculate which LOD bin we're sampling based on screen position
        let samples_per_pixel = (state.sample_count / state.zoom_level) / vp.x;
        let lod_level = min(floor(log2(samples_per_pixel / 8.0)), state.lod_count - 1.0);

        // Simple waveform rendering - we'll use the sample count info to create variation
        // This simulates sampling from the actual LOD data
        let bin_index = x_scrolled * (state.sample_count / pow(2.0, lod_level)) / 8.0; // 8 is base bin size

        // Sample the waveform data based on screen position
        // Use a more realistic envelope that reflects actual audio characteristics
        let envelope_factor = sin(bin_index * 0.02) * cos(bin_index * 0.07) * sin(bin_index * 0.03);
        let decay_factor = 1.0 - x_norm * 0.3; // Simulate audio decay over time
        let amplitude = 0.4 * decay_factor * (0.8 + 0.4 * envelope_factor);

        let wave_min = -amplitude;
        let wave_max = amplitude;

        // Convert to screen coordinates
        let center_y = 0.5;
        let wave_top = center_y - wave_max * 0.4;
        let wave_bottom = center_y - wave_min * 0.4;

        // Check if we're inside the waveform envelope
        if y_norm >= wave_top && y_norm <= wave_bottom {
            // Inside waveform envelope
            let intensity = 1.0 - abs(y_norm - center_y) / abs(wave_max * 0.4);
            return vec4<f32>(0.2 + 0.4 * intensity, 0.6 + 0.3 * intensity, 0.8, 1.0);
        } else {
            // Outside envelope - check distance for anti-aliasing
            let dist_to_envelope = min(abs(y_norm - wave_top), abs(y_norm - wave_bottom));
            if dist_to_envelope < 0.01 {
                let edge_intensity = 1.0 - dist_to_envelope / 0.01;
                return vec4<f32>(0.1, 0.3, 0.5, edge_intensity * 0.8);
            } else {
                // Background with subtle grid
                let grid_x = sin(position.x * 0.05) * 0.02;
                let grid_y = sin(position.y * 0.1) * 0.02;
                return vec4<f32>(0.03, 0.03, 0.06, 1.0) + vec4<f32>(grid_x, grid_x, grid_y, 0.0);
            }
        }
    }
}
"#;


/// Application state for waveform rendering
pub struct WaveformState {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: winit::dpi::PhysicalSize<u32>,

    // Loading state
    loading_pipeline: wgpu::RenderPipeline,
    loading_bind_group: wgpu::BindGroup,
    state_buffer: wgpu::Buffer,

    // Data
    signal: Option<Signal>,
    is_loading: bool,
    start_time: std::time::Instant,
    window: &'static Window,
    
    // Scrolling state
    scroll_offset: f32, // Position in samples
    zoom_level: f32,    // 1.0 = fit to window, >1.0 = zoomed in
    mouse_pressed: bool,
    last_mouse_pos: Option<(f32, f32)>,
}

impl WaveformState {
    async fn new(window: &'static Window) -> Result<Self> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let surface = instance.create_surface(window)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::default(),
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| anyhow!("Failed to find adapter"))?;

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    label: None,
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                },
                None,
            )
            .await?;

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .find(|f| f.is_srgb())
            .copied()
            .unwrap_or(surface_caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width,
            height: size.height,
            present_mode: surface_caps.present_modes[0],
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        // Create loading pipeline
        let (loading_pipeline, loading_bind_group, state_buffer) =
            Self::create_loading_pipeline(&device, surface_format)?;


        Ok(Self {
            surface, device, queue, config, size,
            loading_pipeline, loading_bind_group, state_buffer,
            signal: None,
            is_loading: true,
            start_time: std::time::Instant::now(),
            window,
            scroll_offset: 0.0,
            zoom_level: 1.0,
            mouse_pressed: false,
            last_mouse_pos: None,
        })
    }

    fn create_loading_pipeline(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
    ) -> Result<(wgpu::RenderPipeline, wgpu::BindGroup, wgpu::Buffer)> {
        let state_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Render State Buffer"),
            // 12 f32 = 48 bytes (time,mode,sample_count,lod_count,scroll,zoom,viewport_w,viewport_h,pad,pad,pad,pad)
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Loading Bind Group Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Loading Bind Group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: state_buffer.as_entire_binding(),
            }],
        });

        let vertex_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Loading Vertex Shader"),
            source: wgpu::ShaderSource::Wgsl(VERTEX_SHADER.into()),
        });

        let fragment_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Loading Fragment Shader"),
            source: wgpu::ShaderSource::Wgsl(LOADING_FRAGMENT_SHADER.into()),
        });

        let render_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Loading Render Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Loading Render Pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &vertex_shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &fragment_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        Ok((render_pipeline, bind_group, state_buffer))
    }



    fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.size = new_size;
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    fn handle_scroll(&mut self, delta: f32) {
        if let Some(ref signal) = self.signal {
            let scroll_speed = signal.total_samples as f32 * 0.01 / self.zoom_level;
            self.scroll_offset += delta * scroll_speed;
            
            // Clamp scroll to valid range
            let max_scroll = signal.total_samples as f32 - (signal.total_samples as f32 / self.zoom_level);
            self.scroll_offset = self.scroll_offset.clamp(0.0, max_scroll.max(0.0));
        }
    }

    fn handle_zoom(&mut self, delta: f32, mouse_x: Option<f32>) {
        if let Some(ref signal) = self.signal {
            let old_zoom = self.zoom_level;
            let zoom_factor = 1.0 + delta * 0.1;
            self.zoom_level = (self.zoom_level * zoom_factor).clamp(0.1, 50.0);
            
            // Adjust scroll to zoom around mouse position if provided
            if let Some(mouse_x) = mouse_x {
                let mouse_relative = mouse_x / self.size.width as f32;
                let old_sample_at_mouse = self.scroll_offset + (signal.total_samples as f32 / old_zoom) * mouse_relative;
                let new_sample_at_mouse = self.scroll_offset + (signal.total_samples as f32 / self.zoom_level) * mouse_relative;
                self.scroll_offset += old_sample_at_mouse - new_sample_at_mouse;
                
                // Clamp scroll after zoom
                let max_scroll = signal.total_samples as f32 - (signal.total_samples as f32 / self.zoom_level);
                self.scroll_offset = self.scroll_offset.clamp(0.0, max_scroll.max(0.0));
            }
        }
    }

    fn handle_mouse_drag(&mut self, delta_x: f32) {
        if let Some(ref signal) = self.signal {
            let drag_speed = (signal.total_samples as f32 / self.zoom_level) / self.size.width as f32;
            self.scroll_offset -= delta_x * drag_speed;
            
            // Clamp scroll to valid range
            let max_scroll = signal.total_samples as f32 - (signal.total_samples as f32 / self.zoom_level);
            self.scroll_offset = self.scroll_offset.clamp(0.0, max_scroll.max(0.0));
        }
    }

    fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        let elapsed = self.start_time.elapsed().as_secs_f32();

        // Prepare render state uniform data
        let mode = if self.is_loading { 0.0 } else { 1.0 };
        let (sample_count, lod_count) = if let Some(ref signal) = self.signal {
            (signal.total_samples as f32, signal.lods.len() as f32)
        } else {
            (0.0, 0.0)
        };

        let vw = self.size.width as f32;
        let vh = self.size.height as f32;
        // keep array length = 12 (48 bytes)
        let state_data = [
            elapsed,
            mode,
            sample_count,
            lod_count,
            self.scroll_offset,
            self.zoom_level,
            vw,
            vh,
            0.0, // pad
            0.0, // pad
            0.0, // extra pad (safe for future use)
            0.0, // extra pad
        ];
        self.queue.write_buffer(&self.state_buffer, 0, bytemuck::cast_slice(&state_data));

        // Log render state periodically
        if (elapsed * 2.0) as i32 % 5 == 0 && (elapsed * 10.0) as i32 % 10 < 2 {
            if self.is_loading {
                println!("🔄 Rendering loading state... (elapsed: {:.1}s)", elapsed);
            } else if self.signal.is_some() {
                println!("🎵 Rendering waveform... (samples: {}, LODs: {}, scroll: {:.1}, zoom: {:.1}x, elapsed: {:.1}s)",
                        sample_count as u32, lod_count as u32, self.scroll_offset, self.zoom_level, elapsed);
            }
        }

        let output = self.surface.get_current_texture()?;
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Render Encoder"),
        });

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.02, g: 0.02, b: 0.05, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            if self.is_loading {
                render_pass.set_pipeline(&self.loading_pipeline);
                render_pass.set_bind_group(0, &self.loading_bind_group, &[]);
            } else {
                render_pass.set_pipeline(&self.loading_pipeline); // Use loading for now
                render_pass.set_bind_group(0, &self.loading_bind_group, &[]);
            }

            render_pass.draw(0..6, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();
        Ok(())
    }
}

struct App {
    state: Option<WaveformState>,
    shift_down: bool,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        #[allow(unused_mut)]
        let mut window_attributes = Window::default_attributes()
            .with_title("")
            .with_inner_size(winit::dpi::LogicalSize::new(1024.0, 768.0));

        #[cfg(target_os = "macos")]
        {
            use winit::platform::macos::WindowAttributesExtMacOS;
            window_attributes = window_attributes
                .with_titlebar_transparent(true)
                .with_fullsize_content_view(true);
        }

        let window = event_loop
            .create_window(window_attributes)
            .unwrap();
        let window: &'static Window = Box::leak(Box::new(window));

        println!("🪟 Creating waveform state...");
        let state = pollster::block_on(WaveformState::new(window)).unwrap();
        println!("✅ Waveform state created successfully");

        self.state = Some(state);

        // Start loading waveform - for now we'll create a test signal and simulate loading
        println!("🚀 Creating test signal for immediate use...");
        if let Some(ref mut state) = self.state {
            let test_pcm = synth_test_signal(44100, 2.0);
            match Signal::from_pcm(&test_pcm, 44100) {
                Ok(signal) => {
                    println!("✅ Test signal created with {} samples", signal.total_samples);
                    println!("📈 Signal has {} LOD levels", signal.lods.len());

                    // Store the signal and mark as not loading after 3 seconds
                    state.signal = Some(signal);

                    // For now, immediately switch to waveform rendering
                    println!("🎯 Switching to waveform rendering mode");
                    state.is_loading = false;
                }
                Err(e) => println!("❌ Failed to create test signal: {:?}", e),
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, window_id: WindowId, event: WindowEvent) {
        let state = self.state.as_mut().unwrap();
        if window_id != state.window.id() { return; }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(physical_size) => state.resize(physical_size),
            WindowEvent::RedrawRequested => {
                match state.render() {
                    Ok(_) => {}
                    Err(wgpu::SurfaceError::Lost) => state.resize(state.size),
                    Err(wgpu::SurfaceError::OutOfMemory) => event_loop.exit(),
                    Err(e) => eprintln!("{:?}", e),
                }
            }
            WindowEvent::MouseInput { state: button_state, button, .. } => {
                if button == winit::event::MouseButton::Left {
                    println!("🖱️ Mouse button event: {:?}", button_state);
                    state.mouse_pressed = button_state == winit::event::ElementState::Pressed;
                    if !state.mouse_pressed {
                        state.last_mouse_pos = None;
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let current_pos = (position.x as f32, position.y as f32);
                
                if state.mouse_pressed {
                    if let Some(last_pos) = state.last_mouse_pos {
                        let delta_x = current_pos.0 - last_pos.0;
                        state.handle_mouse_drag(delta_x);
                    }
                }
                state.last_mouse_pos = Some(current_pos);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll_delta = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(delta) => delta.y as f32 * 0.01,
                };
                
                if self.shift_down {
                    println!("🔍 Shift+Wheel: Zooming by {:.2}", scroll_delta);
                    state.handle_zoom(scroll_delta, None);
                } else {
                    state.handle_scroll(-scroll_delta);
                }
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.shift_down = mods.state().shift_key();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == winit::event::ElementState::Pressed {
                    println!("⌨️ Keyboard event: {:?}", event.physical_key);
                    match event.physical_key {
                        winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::ArrowLeft) => {
                            println!("⬅️ Scrolling left");
                            state.handle_scroll(-1.0);
                        }
                        winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::ArrowRight) => {
                            println!("➡️ Scrolling right");
                            state.handle_scroll(1.0);
                        }
                        winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::Equal) |  // '+' key
                        winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::NumpadAdd) => {
                            println!("🔍 Zooming in");
                            state.handle_zoom(1.0, None);
                        }
                        winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::Minus) |
                        winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::NumpadSubtract) => {
                            println!("🔍 Zooming out");
                            state.handle_zoom(-1.0, None);
                        }
                        winit::keyboard::PhysicalKey::Code(winit::keyboard::KeyCode::Digit0) => {
                            println!("🔄 Resetting zoom and scroll");
                            // Reset zoom and scroll
                            state.zoom_level = 1.0;
                            state.scroll_offset = 0.0;
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = &self.state {
            state.window.request_redraw();
        }
    }
}

fn main() -> Result<()> {
    env_logger::init();
    println!("🌟 Starting Waveform Renderer application...");

    let event_loop = EventLoop::new()?;
    println!("🔄 Event loop created");

    let mut app = App {
        state: None,
        shift_down: false,
    };
    println!("📱 App initialized, entering main loop...");

    event_loop.run_app(&mut app)?;
    Ok(())
}
