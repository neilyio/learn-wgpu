#!/usr/bin/env rust-script
//! ```cargo
//! [dependencies]
//! anyhow = "1.0"
//! winit = { version = "0.30", features = ["android-native-activity"] }
//! env_logger = "0.11"
//! log = "0.4"
//! wgpu = "26.0.1"
//! pollster = "0.3"
//! bytemuck = "1.0"
//! web-time = "1.0"
//! ```

use std::{iter, sync::Arc};
use web_time::Instant;
use winit::{
    application::ApplicationHandler,
    event::*,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::Window,
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

// ---------------------- CPU-side gradient (matches the blog palette) ----------------------
#[derive(Clone, Copy)]
struct Hsl {
    h: f32, // 0..360
    s: f32, // 0..1
    l: f32, // 0..1
}

fn hsl_to_rgb(hsl: Hsl) -> [f32; 3] {
    let Hsl { h, s, l } = hsl;
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let h_ = (h / 60.0) % 6.0;
    let x = c * (1.0 - ((h_ % 2.0) - 1.0).abs());
    let (r1, g1, b1) = match h_ as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = l - c * 0.5;
    [r1 + m, g1 + m, b1 + m]
}

fn default_gradient_stops_hsl() -> Vec<Hsl> {
    vec![
        Hsl { h: 204.0, s: 1.00, l: 0.22 },
        Hsl { h: 199.0, s: 1.00, l: 0.29 },
        Hsl { h: 189.0, s: 1.00, l: 0.32 },
        Hsl { h: 173.0, s: 1.00, l: 0.33 },
        Hsl { h: 154.0, s: 1.00, l: 0.39 },
        Hsl { h:  89.0, s: 0.70, l: 0.56 },
        Hsl { h:  55.0, s: 1.00, l: 0.50 },
    ]
}

fn build_gradient_rgba(width: u32) -> Vec<u8> {
    let stops = default_gradient_stops_hsl();
    let n = stops.len().max(2);
    let mut px = vec![0u8; (width as usize) * 4];
    for x in 0..width {
        let t = (x as f32) / (width as f32 - 1.0);
        let seg_f = t * ((n - 1) as f32);
        let i0 = seg_f.floor().clamp(0.0, (n - 1) as f32 - 0.0001) as usize;
        let i1 = (i0 + 1).min(n - 1);
        let lt = seg_f - (i0 as f32);
        let c0 = hsl_to_rgb(stops[i0]);
        let c1 = hsl_to_rgb(stops[i1]);
        let r = c0[0] * (1.0 - lt) + c1[0] * lt;
        let g = c0[1] * (1.0 - lt) + c1[1] * lt;
        let b = c0[2] * (1.0 - lt) + c1[2] * lt;
        let o = (x as usize) * 4;
        px[o + 0] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
        px[o + 1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
        px[o + 2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
        px[o + 3] = 255;
    }
    px
}

const VERTEX_SHADER: &str = r#"
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;
    
    // Create a fullscreen quad using two triangles
    let vertices = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), // Bottom left
        vec2<f32>( 1.0, -1.0), // Bottom right  
        vec2<f32>(-1.0,  1.0), // Top left
        vec2<f32>( 1.0, -1.0), // Bottom right
        vec2<f32>( 1.0,  1.0), // Top right
        vec2<f32>(-1.0,  1.0)  // Top left
    );
    
    let pos = vertices[vertex_index];
    out.clip_position = vec4<f32>(pos, 0.0, 1.0);
    out.uv = vec2<f32>((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5);
    
    return out;
}
"#;

const FRAGMENT_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> time_data: TimeData;
@group(0) @binding(1) var gradient_tex: texture_2d<f32>;
@group(0) @binding(2) var gradient_samp: sampler;

struct TimeData {
    time: f32,
    screen_width: f32,
    screen_height: f32,
    _padding: f32,
}

// Small blue-noise-ish hash for per-pixel jitter/dither
fn hash21(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

// Simple but effective pseudo-random noise functions
fn hash(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash3(p: vec3<f32>) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn smooth_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    
    let a = hash(i);
    let b = hash(i + vec2<f32>(1.0, 0.0));
    let c = hash(i + vec2<f32>(0.0, 1.0));
    let d = hash(i + vec2<f32>(1.0, 1.0));
    
    let u = f * f * (3.0 - 2.0 * f);
    
    return mix(a, b, u.x) + (c - a) * u.y * (1.0 - u.x) + (d - b) * u.x * u.y;
}

fn smooth_noise_3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    
    let u = f * f * (3.0 - 2.0 * f);
    
    return mix(
        mix(
            mix(hash3(i + vec3<f32>(0.0, 0.0, 0.0)), hash3(i + vec3<f32>(1.0, 0.0, 0.0)), u.x),
            mix(hash3(i + vec3<f32>(0.0, 1.0, 0.0)), hash3(i + vec3<f32>(1.0, 1.0, 0.0)), u.x), 
            u.y
        ),
        mix(
            mix(hash3(i + vec3<f32>(0.0, 0.0, 1.0)), hash3(i + vec3<f32>(1.0, 0.0, 1.0)), u.x),
            mix(hash3(i + vec3<f32>(0.0, 1.0, 1.0)), hash3(i + vec3<f32>(1.0, 1.0, 1.0)), u.x), 
            u.y
        ), 
        u.z
    );
}

fn noise_2d(p: vec2<f32>) -> f32 {
    return smooth_noise_2d(p) * 2.0 - 1.0;
}

fn noise_3d(p: vec3<f32>) -> f32 {
    return smooth_noise_3d(p) * 2.0 - 1.0;
}

// Smooth step function (quintic)
fn smooth_step(t: f32) -> f32 {
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0);
}

// Linear interpolation
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    return a * (1.0 - t) + b * t;
}

// Ease in function
fn ease_in(x: f32) -> f32 {
    return 1.0 - cos((x * 3.14159) * 0.5);
}

// Wave Y noise - matches the original wave_y_noise function
fn wave_y_noise(x: f32, time_offset: f32) -> f32 {
    let L = 0.000845;
    let S = 0.075;
    let F = 0.026;
    
    let time = time_data.time + time_offset;
    let x_coord = x * L;
    let y_coord = time * S;
    let x_shift = time * F;
    
    var sum = 0.0;
    sum += noise_2d(vec2<f32>(x_coord * 1.30 + x_shift, y_coord * 0.54)) * 0.85;
    sum += noise_2d(vec2<f32>(x_coord * 1.00 + x_shift, y_coord * 0.68)) * 1.15;
    sum += noise_2d(vec2<f32>(x_coord * 0.70 + x_shift, y_coord * 0.59)) * 0.60;
    sum += noise_2d(vec2<f32>(x_coord * 0.40 + x_shift, y_coord * 0.48)) * 0.40;
    
    return sum;
}

// Background noise - matches the original background_noise function
fn background_noise(coord: vec2<f32>, time_offset: f32) -> f32 {
    let S = 0.064;
    let L = 0.00085;
    let L1 = 1.5; let L2 = 0.9; let L3 = 0.6;
    let LY1 = 1.00; let LY2 = 0.85; let LY3 = 0.70;
    let F = 0.04;
    let Y_SCALE = 1.0 / 0.27;
    
    let x = (900.0 + coord.x - time_data.screen_width / 2.0) * L;
    let y = coord.y * L * Y_SCALE;
    let time = time_data.time + time_offset;
    let x_shift = time * F;
    
    var sum = 0.5;
    sum += noise_3d(vec3<f32>(x * L1 + x_shift * 1.1, y * L1 * LY1, time * S)) * 0.30;
    sum += noise_3d(vec3<f32>(x * L2 - x_shift * 0.6, y * L2 * LY2, time * S)) * 0.25;
    sum += noise_3d(vec3<f32>(x * L3 + x_shift * 0.8, y * L3 * LY3, time * S)) * 0.20;
    
    return sum;
}

// Calculate blur bias - matches original calc_blur_bias
fn calc_blur_bias() -> f32 {
    let S = 0.261;
    let bias_t = (sin(time_data.time * S) + 1.0) * 0.5;
    return mix(-0.17, -0.04, bias_t);
}

// Calculate blur factor - add Y-dependence to avoid horizontal banding
fn calc_blur(x: f32, time_offset: f32, y: f32) -> f32 {
    let L = 0.0011;
    let S = 0.07;
    let F = 0.03;
    
    let time = time_data.time + time_offset;
    let x_coord = x * L;
    let y_coord = y * (L * 0.75);
    
    var blur_fac = calc_blur_bias();
    blur_fac += noise_3d(vec3<f32>(x_coord * 0.60 + time * F *  1.0, y_coord * 0.80, time * S * 0.7)) * 0.5;
    blur_fac += noise_3d(vec3<f32>(x_coord * 1.30 + time * F * -0.8, y_coord * 0.45, time * S * 1.0)) * 0.4;
    blur_fac = (blur_fac + 1.0) * 0.5;
    blur_fac = clamp(blur_fac, 0.0, 1.0);
    
    return blur_fac;
}

// Wave alpha part calculation — closer to the writeup (no extra ease after pow)
fn wave_alpha_part(dist: f32, blur_fac: f32, t: f32) -> f32 {
    let BLUR_AMOUNT = 120.0;
    let BLUR_EXP_MIN = 2.5;
    let BLUR_EXP_MAX = 4.0;
    
    let exp = mix(BLUR_EXP_MIN, BLUR_EXP_MAX, t);
    var v = pow(blur_fac, exp);
    // Avoid overly sharp steps while keeping long sharp runs
    v = clamp(v, 0.001, 1.0);
    v *= BLUR_AMOUNT;
    
    var alpha = clamp(0.5 + dist / v, 0.0, 1.0);
    alpha = smooth_step(alpha);
    
    return alpha;
}

// Calculate wave alpha with blur quality - matches original wave_alpha
fn wave_alpha(coord: vec2<f32>, wave_y: f32, wave_height: f32, time_offset: f32) -> f32 {
    let x = 900.0 + coord.x - time_data.screen_width / 2.0;
    let y = coord.y;
    
    let final_wave_y = wave_y + wave_y_noise(x, time_offset) * wave_height;
    let dist = final_wave_y - y;
    let blur_fac = calc_blur(x, time_offset, y);
    
    let BLUR_QUALITY = 13.0;
    let PART = 1.0 / BLUR_QUALITY;
    var sum = 0.0;
    
    // Stratified + jittered taps per-pixel to break horizontal shelves
    let base = floor(coord * 0.5);
    for (var i = 0; i < i32(BLUR_QUALITY); i++) {
        let j = hash21(base + vec2<f32>(f32(i) * 13.13, f32(i) * 7.71));
        let t = (f32(i) + j) * PART;
        sum += wave_alpha_part(dist, blur_fac, t) * PART;
    }
    
    return sum;
}

// Map [0,1] -> gradient via texture lookup with tiny dither
fn calc_color(coord: vec2<f32>, lightness: f32) -> vec3<f32> {
    let dither = (hash21(floor(coord)) - 0.5) * (1.0 / 255.0);
    let l = clamp(lightness + dither, 0.0, 1.0);
    let c = textureSampleLevel(gradient_tex, gradient_samp, vec2<f32>(l, 0.5), 0.0);
    return c.rgb;
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<f32>(uv.x * time_data.screen_width, (1.0 - uv.y) * time_data.screen_height);
    
    // Define wave positions and heights - matches original
    let WAVE1_Y = 0.35 * time_data.screen_height;
    let WAVE2_Y = 0.80 * time_data.screen_height;
    let WAVE1_HEIGHT = 0.15 * time_data.screen_height;
    let WAVE2_HEIGHT = 0.12 * time_data.screen_height;
    
    // Calculate background noise for each layer - matches original offsets
    let bg_lightness = background_noise(coord, -192.4);
    let w1_lightness = background_noise(coord, 273.3);
    let w2_lightness = background_noise(coord, 623.1);
    
    // Calculate wave alphas - matches original offsets
    let w1_alpha = wave_alpha(coord, WAVE1_Y, WAVE1_HEIGHT, 112.5 * 48.75);
    let w2_alpha = wave_alpha(coord, WAVE2_Y, WAVE2_HEIGHT, 225.0 * 36.00);
    
    // Blend lightness values - matches original order
    var lightness = bg_lightness;
    lightness = lerp(lightness, w2_lightness, w2_alpha);
    lightness = lerp(lightness, w1_lightness, w1_alpha);
    
    // Map to color gradient
    let color = calc_color(coord, clamp(lightness, 0.0, 1.0));
    
    return vec4<f32>(color, 1.0);
}
"#;

pub struct FlowingWavesState {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    render_pipeline: wgpu::RenderPipeline,
    time_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    bind_group_layout: wgpu::BindGroupLayout,
    // Hold gradient resources so they live as long as the pipeline
    gradient_view: wgpu::TextureView,
    gradient_sampler: wgpu::Sampler,
    is_surface_configured: bool,
    window: Arc<Window>,
    start_time: Instant,
}

impl FlowingWavesState {
    async fn new(window: Arc<Window>) -> anyhow::Result<FlowingWavesState> {
        let size = window.inner_size();

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            #[cfg(not(target_arch = "wasm32"))]
            backends: wgpu::Backends::PRIMARY,
            #[cfg(target_arch = "wasm32")]
            backends: wgpu::Backends::GL,
            ..Default::default()
        });

        let surface = instance.create_surface(window.clone()).unwrap();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::default(),
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::empty(),
                required_limits: if cfg!(target_arch = "wasm32") {
                    wgpu::Limits::downlevel_webgl2_defaults()
                } else {
                    wgpu::Limits::default()
                },
                memory_hints: Default::default(),
                trace: wgpu::Trace::Off,
            })
            .await?;

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width,
            height: size.height,
            present_mode: surface_caps.present_modes[0],
            alpha_mode: surface_caps.alpha_modes[0],
            desired_maximum_frame_latency: 2,
            view_formats: vec![],
        };

        // Create time uniform buffer
        let time_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Time Buffer"),
            size: 16, // 4 floats * 4 bytes each
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // -------- Gradient texture (1x1024) + sampler --------
        let grad_w = 1024u32;
        let grad_h = 1u32;
        let pixels = build_gradient_rgba(grad_w);
        let gradient_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("GradientTex"),
            size: wgpu::Extent3d { width: grad_w, height: grad_h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &gradient_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * grad_w),
                rows_per_image: Some(grad_h),
            },
            wgpu::Extent3d { width: grad_w, height: grad_h, depth_or_array_layers: 1 },
        );
        let gradient_view = gradient_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let gradient_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("GradientSampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        // Create bind group layout (uniform + texture + sampler)
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Main BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Main BG"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: time_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&gradient_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&gradient_sampler) },
            ],
        });

        // Create shaders
        let vertex_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Vertex Shader"),
            source: wgpu::ShaderSource::Wgsl(VERTEX_SHADER.into()),
        });

        let fragment_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fragment Shader"),
            source: wgpu::ShaderSource::Wgsl(FRAGMENT_SHADER.into()),
        });

        // Create render pipeline layout
        let render_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Render Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        // Create render pipeline
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Render Pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &vertex_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &fragment_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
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

        Ok(Self {
            surface,
            device,
            queue,
            config,
            render_pipeline,
            time_buffer,
            bind_group,
            bind_group_layout,
            gradient_view,
            gradient_sampler,
            is_surface_configured: false,
            window,
            start_time: Instant::now(),
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
            self.is_surface_configured = true;
        }
    }

    fn update(&mut self) {
        let elapsed = self.start_time.elapsed().as_secs_f32();
        let time_data = [elapsed, self.config.width as f32, self.config.height as f32, 0.0];
        
        self.queue.write_buffer(&self.time_buffer, 0, bytemuck::cast_slice(&time_data));
    }

    fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        self.window.request_redraw();

        if !self.is_surface_configured {
            return Ok(());
        }

        let output = self.surface.get_current_texture()?;
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Render Encoder"),
            });

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            render_pass.set_pipeline(&self.render_pipeline);
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            render_pass.draw(0..6, 0..1);
        }

        self.queue.submit(iter::once(encoder.finish()));
        output.present();

        Ok(())
    }

    fn handle_key(&mut self, event_loop: &ActiveEventLoop, code: KeyCode, is_pressed: bool) {
        match (code, is_pressed) {
            (KeyCode::Escape, true) => event_loop.exit(),
            _ => {}
        }
    }
}

pub struct FlowingWavesApp {
    #[cfg(target_arch = "wasm32")]
    proxy: Option<winit::event_loop::EventLoopProxy<FlowingWavesState>>,
    state: Option<FlowingWavesState>,
}

impl FlowingWavesApp {
    pub fn new(#[cfg(target_arch = "wasm32")] event_loop: &EventLoop<FlowingWavesState>) -> Self {
        #[cfg(target_arch = "wasm32")]
        let proxy = Some(event_loop.create_proxy());
        Self {
            state: None,
            #[cfg(target_arch = "wasm32")]
            proxy,
        }
    }
}

impl ApplicationHandler<FlowingWavesState> for FlowingWavesApp {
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

        #[cfg(target_arch = "wasm32")]
        {
            use wasm_bindgen::JsCast;
            use winit::platform::web::WindowAttributesExtWebSys;

            const CANVAS_ID: &str = "canvas";

            let window = wgpu::web_sys::window().unwrap_throw();
            let document = window.document().unwrap_throw();
            let canvas = document.get_element_by_id(CANVAS_ID).unwrap_throw();
            let html_canvas_element = canvas.unchecked_into();
            window_attributes = window_attributes.with_canvas(Some(html_canvas_element));
        }

        let window = Arc::new(event_loop.create_window(window_attributes).unwrap());

        #[cfg(not(target_arch = "wasm32"))]
        {
            self.state = Some(pollster::block_on(FlowingWavesState::new(window)).unwrap());
        }

        #[cfg(target_arch = "wasm32")]
        {
            if let Some(proxy) = self.proxy.take() {
                wasm_bindgen_futures::spawn_local(async move {
                    assert!(proxy
                        .send_event(
                            FlowingWavesState::new(window)
                                .await
                                .expect("Unable to create canvas!!!")
                        )
                        .is_ok())
                });
            }
        }
    }

    #[allow(unused_mut)]
    fn user_event(&mut self, _event_loop: &ActiveEventLoop, mut event: FlowingWavesState) {
        #[cfg(target_arch = "wasm32")]
        {
            event.window.request_redraw();
            event.resize(
                event.window.inner_size().width,
                event.window.inner_size().height,
            );
        }
        self.state = Some(event);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        let state = match &mut self.state {
            Some(canvas) => canvas,
            None => return,
        };

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.resize(size.width, size.height),
            WindowEvent::RedrawRequested => {
                state.update();
                match state.render() {
                    Ok(_) => {}
                    Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                        let size = state.window.inner_size();
                        state.resize(size.width, size.height);
                    }
                    Err(e) => {
                        log::error!("Unable to render {}", e);
                    }
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: key_state,
                        ..
                    },
                ..
            } => state.handle_key(event_loop, code, key_state.is_pressed()),
            _ => {}
        }
    }
}

pub fn run() -> anyhow::Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        env_logger::init();
    }
    #[cfg(target_arch = "wasm32")]
    {
        console_log::init_with_level(log::Level::Info).unwrap_throw();
    }

    let event_loop = EventLoop::with_user_event().build()?;
    let mut app = FlowingWavesApp::new(
        #[cfg(target_arch = "wasm32")]
        &event_loop,
    );
    event_loop.run_app(&mut app)?;

    Ok(())
}

fn main() {
    run().unwrap();
}

// WASM export moved to lib.rs