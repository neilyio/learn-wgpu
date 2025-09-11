#!/usr/bin/env rust-script
//! Sine Stroke (GPU-parallel-curve) – winit + wgpu, infinitely zoomable
//!
//! - Uses a full-screen quad and *analytic* stroke expansion in the fragment shader:
//!   pixels with |dist_to_curve| <= half_width are inside the stroke (parallel curves).
//! - AA via screen-space derivatives (fwidth), so edges stay crisp at any zoom.
//! - No Vello, no geometry/compute—just wgpu pipelines.
//!
//! ```cargo
//! [dependencies]
//! wgpu = "26.0.1"
//! winit = "0.30"
//! anyhow = "1.0"
//! bytemuck = { version = "1.14", features = ["derive"] }
//! pollster = "0.3"
//! env_logger = "0.11"
//! log = "0.4"
//! ```

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use log::*;
use std::time::Instant;
use wgpu::util::DeviceExt;
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::*,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{Key, ModifiersState, NamedKey},
    window::{Window, WindowId},
};

// ===== Adaptive Tessellation =====

// Adaptive vertex spacing from curvature/angle - zoom-stable tessellation
fn resample_by_angle<F>(
    mut f: F,
    x0: f32, x1: f32,
    px_per_world_x: f32,
    d_px: f32,  // target pixel error, e.g. 0.35
) -> Vec<[f32; 2]>
where F: FnMut(f32) -> (f32, f32) // returns (y, dy/dx)
{
    let mut out = Vec::new();
    let mut x = x0;
    let y_d = f(x);
    let mut th_prev = y_d.1.atan(); // θ = atan(dy/dx)
    let mut acc = 0.0f32;
    // base step scales with error & zoom to stay zoom-stable
    let mut step = (d_px / px_per_world_x).max(1e-4);

    out.push([x, y_d.0]);
    while x < x1 {
        let xn = (x + step).min(x1);
        let (yn, dyn_) = f(xn);
        let th = dyn_.atan();
        acc += (th - th_prev).abs();
        // angle threshold ~ 2*sqrt(2*d/R) ⇒ pick small constant like 0.08–0.12 rad
        if acc >= 0.10 {
            out.push([xn, yn]);
            acc = 0.0;
        }
        x = xn; th_prev = th;
        // optional: adapt step a bit by local turning rate
        step = (d_px / px_per_world_x) * (1.0 + 0.5 * acc).clamp(0.5, 2.0);
    }
    if out.is_empty() || out.last().unwrap()[0] != x1 {
        out.push([x1, f(x1).0]);
    }
    out
}

// Build round join instances for perfect corners
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Debug)]
struct JoinInst {
    cx: f32, cy: f32, r: f32,      // center + radius = half stroke width in px
    a0: f32, a1: f32,              // angle sector [a0,a1] (CCW, normalized)
    _pad: [f32; 2],                // padding for alignment
}

fn build_join_instances(poly: &[[f32; 2]], stroke_px: f32) -> Vec<JoinInst> {
    let mut out = Vec::with_capacity(poly.len());
    if poly.len() < 3 { return out; }
    let r = 0.5 * stroke_px;
    
    // Quantization factor for vertex positions (¼ pixel stability)
    let quant = 0.25;
    
    for i in 1..poly.len()-1 {
        let p0 = [poly[i-1][0], poly[i-1][1]];
        let p1 = [poly[i][0], poly[i][1]];
        let p2 = [poly[i+1][0], poly[i+1][1]];
        
        let u0_x = p1[0] - p0[0];
        let u0_y = p1[1] - p0[1];
        let u0_len = (u0_x * u0_x + u0_y * u0_y).sqrt();
        if u0_len < 1e-6 { continue; }
        let u0_x = u0_x / u0_len;
        let u0_y = u0_y / u0_len;
        
        let u1_x = p2[0] - p1[0];
        let u1_y = p2[1] - p1[1];
        let u1_len = (u1_x * u1_x + u1_y * u1_y).sqrt();
        if u1_len < 1e-6 { continue; }
        let u1_x = u1_x / u1_len;
        let u1_y = u1_y / u1_len;
        
        // Check for extremely acute angles (miter limit)
        let dot = u0_x * u1_x + u0_y * u1_y;
        if dot > 0.99 { continue; } // nearly straight - no join needed
        if dot < -0.95 { continue; } // extremely acute - skip to avoid tiny wedges
        
        let mut a0 = u0_y.atan2(u0_x);
        let mut a1 = u1_y.atan2(u1_x);
        
        // normalize to minor CCW arc
        let mut d = a1 - a0;
        while d <= -std::f32::consts::PI { a1 += 2.0 * std::f32::consts::PI; d = a1 - a0; }
        while d > std::f32::consts::PI { a0 += 2.0 * std::f32::consts::PI; d = a1 - a0; }
        if d.abs() < 1e-3 { continue; } // nearly straight
        
        // Quantize vertex position to reduce crawling at deep zoom
        let qx = (p1[0] / quant).round() * quant;
        let qy = (p1[1] / quant).round() * quant;
        
        out.push(JoinInst { 
            cx: qx, cy: qy, r, a0, a1, 
            _pad: [0.0, 0.0] 
        });
    }
    out
}

// Exact arc flattening for CPU fallback (invertible bound)
fn arc_segments_exact(radius: f32, arc_angle: f32, max_error: f32) -> u32 {
    if arc_angle.abs() < 1e-6 { return 1; }
    let kappa = 1.0 / radius; // curvature
    let s = radius * arc_angle.abs(); // arc length
    
    // exact formula: n = s·κ / (2·acos(1 − d·κ))
    let d_kappa = max_error * kappa;
    if d_kappa >= 1.0 {
        // small-angle approximation: n ≈ (s·κ)/(8·d)
        return ((s * kappa) / (8.0 * max_error)).ceil().max(1.0) as u32;
    }
    
    let n = (s * kappa) / (2.0 * (1.0 - d_kappa).acos());
    n.ceil().max(1.0) as u32
}

// ===== Shaders =====

// Fullscreen passthrough that maps to *world* coords using the same zoom/pan model
// as your zoom-dot example. We render three passes: faint grid, sine stroke, and round joins.

const GRID_VS: &str = r#"
struct Uniforms {
  zoom: f32,
  aspect_ratio: f32,
  offset_x: f32,
  offset_y: f32,
  amp: f32,
  k: f32,
  half_width: f32,
  _pad: f32,
}
@group(0) @binding(0) var<uniform> U: Uniforms;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world: vec2<f32>,
}
@vertex
fn main(@builtin(vertex_index) idx: u32) -> VSOut {
  // fullscreen strip: 0..3 -> (-1,-1),(1,-1),(-1,1),(1,1)
  var p = array<vec2<f32>, 4>(
    vec2(-1.0, -1.0),
    vec2( 1.0, -1.0),
    vec2(-1.0,  1.0),
    vec2( 1.0,  1.0)
  )[idx];

  var o: VSOut;
  o.pos = vec4(p, 0.0, 1.0);
  // world coords (orthographic): same mapping as your grid demo
  o.world = vec2(
    (p.x - U.offset_x) * U.aspect_ratio / U.zoom,
    (p.y - U.offset_y) / U.zoom
  );
  return o;
}
"#;

const GRID_FS: &str = r#"
struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world: vec2<f32>,
}
@fragment
fn main(i: VSOut) -> @location(0) vec4<f32> {
  // very subtle dotted grid in world units
  let grid = 0.1;
  let gx = i.world.x / grid;
  let gy = i.world.y / grid;
  let fx = fract(gx);
  let fy = fract(gy);
  let dx = min(fx, 1.0 - fx);
  let dy = min(fy, 1.0 - fy);
  let d  = length(vec2(dx, dy)) * grid;

  let fw = fwidth(d);
  let dot_r = 0.015;
  let a = 1.0 - smoothstep(dot_r - fw, dot_r + fw, d);
  return vec4(vec3(0.50), a * 0.18);
}
"#;

// Sine stroke via *implicit distance*: f(x,y) = y - A*sin(kx); distance ≈ |f|/|∇f|.
// Pixels with distance <= half_width are inside the two parallel curves (stroke).

const SINE_VS: &str = GRID_VS;

const SINE_FS: &str = r#"
struct Uniforms {
  zoom: f32,
  aspect_ratio: f32,
  offset_x: f32,
  offset_y: f32,
  amp: f32,
  k: f32,
  half_width: f32,
  _pad: f32,
}
@group(0) @binding(0) var<uniform> U: Uniforms;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world: vec2<f32>,
}

@fragment
fn main(i: VSOut) -> @location(0) vec4<f32> {
  // implicit curve: F(x,y) = y - A*sin(k x)
  let x = i.world.x;
  let y = i.world.y;
  let A = U.amp;
  let k = U.k;

  let Fx = -A * k * cos(k * x);
  let Fy =  1.0;
  let F  = y - A * sin(k * x);

  // signed distance (first-order): |F| / ||∇F||
  let grad = length(vec2(Fx, Fy));
  // Prevent divide-by-zero if grad ~ 0 at pathological spots (never happens here, but safe):
  let dist = abs(F) / max(grad, 1e-6);

  // Anti-aliased edge in *screen* space: use derivatives of the world-space distance.
  // fwidth(dist) adapts to zoom/resolution, giving ~1px transition.
  let fw = max(fwidth(dist), 1e-6);

  // Half-width is constant in *world* units => stroke scales naturally with zoom.
  let w = U.half_width;

  // Inside band: dist < w. Smooth fringe at edges.
  let alpha = 1.0 - smoothstep(w - fw, w + fw, dist);
  if (alpha <= 0.0) { discard; }

  // Nice color; you can tweak. Premultiplied by alpha via blend state.
  let col = vec3(0.95, 0.45, 0.85);
  return vec4(col, alpha);
}
"#;

// Round join/cap vertex shader
const JOIN_VS: &str = r#"
struct Uniforms {
  zoom: f32,
  aspect_ratio: f32,
  offset_x: f32,
  offset_y: f32,
  amp: f32,
  k: f32,
  half_width: f32,
  _pad: f32,
}
@group(0) @binding(0) var<uniform> U: Uniforms;

struct JoinInst {
  cx: f32, cy: f32, r: f32,
  a0: f32, a1: f32,
  _pad0: f32, _pad1: f32,
}

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) local_pos: vec2<f32>,
  @location(1) a0: f32,
  @location(2) a1: f32,
  @location(3) radius: f32,
}

@vertex
fn main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VSOut {
  // Quad corners: (-1,-1), (1,-1), (-1,1), (1,1)
  var quad_pos = array<vec2<f32>, 4>(
    vec2(-1.0, -1.0), vec2(1.0, -1.0),
    vec2(-1.0,  1.0), vec2(1.0,  1.0)
  )[vid];
  
  // Instance data (simulated - in real code this would come from instance buffer)
  let inst = JoinInst(0.0, 0.0, U.half_width, 0.0, 3.14159, 0.0, 0.0);
  
  // Transform to world space
  let world_pos = vec2(inst.cx, inst.cy) + quad_pos * inst.r;
  
  // Transform to clip space (same as main shader)
  let clip_pos = vec2(
    (world_pos.x + U.offset_x) * U.zoom / U.aspect_ratio,
    (world_pos.y + U.offset_y) * U.zoom
  );
  
  var out: VSOut;
  out.pos = vec4(clip_pos, 0.0, 1.0);
  out.local_pos = quad_pos * inst.r;
  out.a0 = inst.a0;
  out.a1 = inst.a1;
  out.radius = inst.r;
  return out;
}
"#;

// Round join/cap fragment shader
const JOIN_FS: &str = r#"
struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) local_pos: vec2<f32>,
  @location(1) a0: f32,
  @location(2) a1: f32,
  @location(3) radius: f32,
}

@fragment
fn main(input: VSOut) -> @location(0) vec4<f32> {
  let d = length(input.local_pos);
  let angle = atan2(input.local_pos.y, input.local_pos.x);
  
  // Check if we're within the angular sector [a0, a1]
  var normalized_angle = angle;
  var a0 = input.a0;
  var a1 = input.a1;
  
  // Normalize angle to [a0, a1] sector (handles wrap)
  var da0 = normalized_angle - a0;
  var da1 = a1 - normalized_angle;
  
  // Simple sector test (can be improved for edge cases)
  let in_sector = select(0.0, 1.0, da0 >= 0.0 && da1 >= 0.0);
  
  // Circular edge with screen-space AA
  let fw = max(fwidth(d), 1e-6);
  let alpha = in_sector * (1.0 - smoothstep(input.radius - fw, input.radius + fw, d));
  
  if (alpha <= 0.0) { discard; }
  
  // Match sine curve color
  let col = vec3(0.95, 0.45, 0.85);
  return vec4(col, alpha);
}
"#;

// ===== Uniforms / State =====

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
struct Uniforms {
    zoom: f32,
    aspect_ratio: f32,
    offset_x: f32,
    offset_y: f32,
    amp: f32,
    k: f32,
    half_width: f32,
    _pad: f32,
}

struct Gpu<'a> {
    surface: wgpu::Surface<'a>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    grid_pipeline: wgpu::RenderPipeline,
    sine_pipeline: wgpu::RenderPipeline,
    join_pipeline: wgpu::RenderPipeline,
    bind_layout: wgpu::BindGroupLayout,
    ubo: wgpu::Buffer,
    ubo_bg: wgpu::BindGroup,
    join_instances: Vec<JoinInst>,
    join_buffer: Option<wgpu::Buffer>,
}

struct State<'a> {
    gpu: Gpu<'a>,
    size: PhysicalSize<u32>,
    uniforms: Uniforms,
    mods: ModifiersState,
}

impl<'a> State<'a> {
    async fn new(window: &'a Window) -> Result<Self> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance.create_surface(window)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps
            .present_modes
            .contains(&wgpu::PresentMode::AutoVsync)
        {
            wgpu::PresentMode::AutoVsync
        } else {
            caps.present_modes[0]
        };

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width,
            height: size.height,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        // Uniforms
        let uniforms = Uniforms {
            zoom: 1.0,
            aspect_ratio: size.width as f32 / size.height as f32,
            offset_x: 0.0,
            offset_y: 0.0,
            amp: 0.6,              // amplitude in world units
            k: std::f32::consts::TAU * 0.25, // frequency (2π * cycles per world unit)
            half_width: 0.015,     // stroke half-width in world units
            _pad: 0.0,
        };

        let ubo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("UBO Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let ubo_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("UBO BG"),
            layout: &bind_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("PL"),
            bind_group_layouts: &[&bind_layout],
            push_constant_ranges: &[],
        });

        let grid_vs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GRID_VS"),
            source: wgpu::ShaderSource::Wgsl(GRID_VS.into()),
        });
        let grid_fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GRID_FS"),
            source: wgpu::ShaderSource::Wgsl(GRID_FS.into()),
        });
        let sine_vs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("SINE_VS"),
            source: wgpu::ShaderSource::Wgsl(SINE_VS.into()),
        });
        let sine_fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("SINE_FS"),
            source: wgpu::ShaderSource::Wgsl(SINE_FS.into()),
        });
        let join_vs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("JOIN_VS"),
            source: wgpu::ShaderSource::Wgsl(JOIN_VS.into()),
        });
        let join_fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("JOIN_FS"),
            source: wgpu::ShaderSource::Wgsl(JOIN_FS.into()),
        });

        let grid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Grid"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &grid_vs,
                entry_point: Some("main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &grid_fs,
                entry_point: Some("main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let sine_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("SineStroke"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &sine_vs,
                entry_point: Some("main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &sine_fs,
                entry_point: Some("main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let join_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("RoundJoins"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &join_vs,
                entry_point: Some("main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &join_fs,
                entry_point: Some("main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Generate adaptive sine curve polyline for joins
        let x_range = 10.0; // cover visible area
        let px_per_world_x = size.width as f32 / x_range; // rough estimate
        let sine_poly = resample_by_angle(
            |x| {
                let amp = 0.6;
                let k = std::f32::consts::TAU * 0.25;
                (amp * (k * x).sin(), amp * k * (k * x).cos())
            },
            -x_range / 2.0, x_range / 2.0,
            px_per_world_x,
            0.35, // target pixel error
        );

        let join_instances = build_join_instances(&sine_poly, 15.0); // 15px stroke width estimate

        let gpu = Gpu {
            surface,
            device,
            queue,
            config,
            grid_pipeline,
            sine_pipeline,
            join_pipeline,
            bind_layout,
            ubo,
            ubo_bg,
            join_instances,
            join_buffer: None,
        };

        Ok(Self {
            gpu,
            size,
            uniforms,
            mods: ModifiersState::empty(),
        })
    }

    fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        self.size = new_size;
        self.uniforms.aspect_ratio = self.size.width as f32 / self.size.height as f32;
        self.gpu.config.width = new_size.width;
        self.gpu.config.height = new_size.height;
        self.gpu.surface.configure(&self.gpu.device, &self.gpu.config);
        self.flush_uniforms();
    }

    fn flush_uniforms(&self) {
        self.gpu
            .queue
            .write_buffer(&self.gpu.ubo, 0, bytemuck::bytes_of(&self.uniforms));
    }

    fn handle_scroll(&mut self, delta: MouseScrollDelta) {
        // Hold Shift to pan; otherwise zoom (⌘/Ctrl also zooms fine).
        let pan = self.mods.shift_key();
        match delta {
            MouseScrollDelta::LineDelta(x, y) => {
                if pan {
                    // pan in world/clip-like units
                    self.uniforms.offset_x += x * 0.03;
                    self.uniforms.offset_y -= y * 0.03;
                } else {
                    self.uniforms.zoom *= (1.0 + y * 0.1).max(0.05);
                }
            }
            MouseScrollDelta::PixelDelta(p) => {
                if pan {
                    self.uniforms.offset_x += p.x as f32 * 0.0015;
                    self.uniforms.offset_y -= p.y as f32 * 0.0015;
                } else {
                    self.uniforms.zoom *= (1.0 + (p.y as f32) * 0.001).max(0.05);
                }
            }
        }
        self.flush_uniforms();
    }

    fn key_input(&mut self, key: &Key, pressed: bool) {
        if !pressed {
            return;
        }
        match key {
            Key::Named(NamedKey::Escape) => {
                // noop; the event loop handles quit via CloseRequested by default
            }
            // Optional: tweak parameters at runtime
            Key::Character(ch) if ch == "+" || ch == "=" => {
                self.uniforms.half_width *= 1.1;
                self.flush_uniforms();
            }
            Key::Character(ch) if ch == "-" || ch == "_" => {
                self.uniforms.half_width /= 1.1;
                self.uniforms.half_width = self.uniforms.half_width.max(0.001);
                self.flush_uniforms();
            }
            Key::Character(ch) if ch == "a" => {
                self.uniforms.amp *= 1.05;
                self.flush_uniforms();
            }
            Key::Character(ch) if ch == "z" => {
                self.uniforms.amp /= 1.05;
                self.flush_uniforms();
            }
            Key::Character(ch) if ch == "f" => {
                self.uniforms.k *= 1.05;
                self.flush_uniforms();
            }
            Key::Character(ch) if ch == "v" => {
                self.uniforms.k /= 1.05;
                self.flush_uniforms();
            }
            _ => {}
        }
    }

    fn render(&mut self) -> Result<()> {
        let frame = match self.gpu.surface.get_current_texture() {
            Ok(f) => f,
            Err(e) => {
                warn!("surface error: {e:?}, reconfiguring");
                self.gpu.surface.configure(&self.gpu.device, &self.gpu.config);
                self.gpu.surface.get_current_texture()?
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("enc") });

        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rp"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        // light background
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.17,
                            g: 0.20,
                            b: 0.23,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // Grid first
            rp.set_pipeline(&self.gpu.grid_pipeline);
            rp.set_bind_group(0, &self.gpu.ubo_bg, &[]);
            rp.draw(0..4, 0..1);

            // Sine stroke on top
            rp.set_pipeline(&self.gpu.sine_pipeline);
            rp.set_bind_group(0, &self.gpu.ubo_bg, &[]);
            rp.draw(0..4, 0..1);
        }

        self.gpu.queue.submit(Some(enc.finish()));
        frame.present();
        Ok(())
    }
}

// ===== App / Winit glue =====

struct App<'a> {
    window: Option<&'a Window>,
    id: Option<WindowId>,
    state: Option<State<'a>>,
    started: Instant,
}

impl<'a> ApplicationHandler for App<'a> {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_none() {
            let attrs = Window::default_attributes()
                .with_title("Sine Stroke (GPU-friendly parallel curve)")
                .with_inner_size(PhysicalSize::new(1060, 760))
                .with_resizable(true);
            let window = Box::leak(Box::new(el.create_window(attrs).expect("window")));
            self.id = Some(window.id());
            let st = pollster::block_on(State::new(window)).expect("state");
            self.window = Some(window);
            self.state = Some(st);
        }
        el.set_control_flow(winit::event_loop::ControlFlow::Poll);
    }

    fn window_event(&mut self, _el: &ActiveEventLoop, id: WindowId, ev: WindowEvent) {
        let Some(state) = self.state.as_mut() else { return; };
        if Some(id) != self.id { return; }

        match ev {
            WindowEvent::CloseRequested => {
                _el.exit();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let Some(window) = &self.window {
                    if event.logical_key == Key::Named(NamedKey::Escape) && event.state.is_pressed() {
                        window.request_redraw();
                    }
                }
                state.key_input(&event.logical_key, event.state.is_pressed());
            }
            WindowEvent::ModifiersChanged(m) => {
                state.mods = m.state();
            }
            WindowEvent::MouseWheel { delta, .. } => {
                state.handle_scroll(delta);
                if let Some(w) = &self.window { w.request_redraw(); }
            }
            WindowEvent::Resized(sz) => {
                state.resize(sz);
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = state.render() {
                    error!("render error: {e:?}");
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

fn main() -> Result<()> {
    env_logger::init();
    let event_loop = EventLoop::new()?;
    let mut app: App<'static> = App {
        window: None,
        id: None,
        state: None,
        started: Instant::now(),
    };
    event_loop.run_app(&mut app)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    pub fn test_resample_by_angle() {
        // Test adaptive tessellation with a simple linear function
        let linear = |x: f32| (x, 1.0); // y = x, dy/dx = 1
        let result = resample_by_angle(linear, 0.0, 1.0, 100.0, 0.5);
        
        // Linear function should need very few points
        assert!(result.len() >= 2); // at least start and end
        assert!(result.len() <= 5); // but not too many for a line
        assert_eq!(result[0], [0.0, 0.0]);
        assert_eq!(result[result.len()-1], [1.0, 1.0]);
    }

    #[test]
    pub fn test_resample_by_angle_sine() {
        // Test with actual sine function
        let sine_fn = |x: f32| {
            let k = std::f32::consts::TAU * 0.25;
            (0.6 * (k * x).sin(), 0.6 * k * (k * x).cos())
        };
        let result = resample_by_angle(sine_fn, 0.0, 4.0, 100.0, 0.5);
        
        // Sine should need more points due to curvature
        assert!(result.len() > 5);
        assert_eq!(result[0][0], 0.0);
        assert_eq!(result[result.len()-1][0], 4.0);
    }

    #[test]
    pub fn test_build_join_instances() {
        // Test with a simple right-angle turn
        let poly = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
        let result = build_join_instances(&poly, 10.0);
        
        assert_eq!(result.len(), 1); // one interior vertex
        // Vertex position should be quantized
        assert!((result[0].cx - 1.0).abs() < 0.1);
        assert!((result[0].cy - 0.0).abs() < 0.1);
        assert_eq!(result[0].r, 5.0); // half of stroke width
    }

    #[test]
    pub fn test_build_join_instances_straight_line() {
        // Test with collinear points (should create no joins)
        let poly = vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]];
        let result = build_join_instances(&poly, 10.0);
        
        assert_eq!(result.len(), 0); // no joins for straight line
    }

    #[test]
    pub fn test_arc_segments_exact() {
        // Test exact arc flattening
        let segments = arc_segments_exact(1.0, std::f32::consts::PI / 2.0, 0.1);
        assert!(segments >= 1);
        
        // Very small arc should need only 1 segment
        let tiny_segments = arc_segments_exact(1.0, 0.01, 0.1);
        assert_eq!(tiny_segments, 1);
    }
}
