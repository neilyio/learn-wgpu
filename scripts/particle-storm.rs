#!/usr/bin/env rust-script
//! Particle Storm - Showcases compute shaders with GPU particle simulation
//! Features: Compute pipelines, storage buffers, GPU-based physics, buffer mapping
//! 
//! ```cargo
//! [dependencies]
//! wgpu = "22.0"
//! winit = "0.30"
//! anyhow = "1.0"
//! bytemuck = { version = "1.4", features = [ "derive" ] }
//! web-time = "1.1"
//! pollster = "0.3"
//! env_logger = "0.11"
//! cgmath = "0.18"
//! rand = "0.8"
//! ```

use winit::{
    application::ApplicationHandler,
    event::*,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};
use web_time::Instant;
use cgmath::prelude::*;
use rand::Rng;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Particle {
    position: [f32; 3],
    life: f32,
    velocity: [f32; 3],
    mass: f32,
    color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct SimParams {
    delta_time: f32,
    time: f32,
    gravity: [f32; 3],
    _padding1: f32,
    wind_force: [f32; 3],
    _padding2: f32,
    attractor_pos: [f32; 3],
    attractor_strength: f32,
    num_particles: u32,
    _padding3: [f32; 3], // Change to f32 for proper alignment
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    view_pos: [f32; 3],
    _padding: f32,
}

// Generate initial particle data
fn generate_particles(count: usize) -> Vec<Particle> {
    let mut rng = rand::thread_rng();
    let mut particles = Vec::with_capacity(count);
    
    for _ in 0..count {
        let life = rng.gen_range(1.0..5.0);
        let theta = rng.gen_range(0.0..2.0 * std::f32::consts::PI);
        let phi = rng.gen_range(0.0..std::f32::consts::PI);
        let radius = rng.gen_range(2.0..8.0);
        
        let x = radius * phi.sin() * theta.cos();
        let y = rng.gen_range(-2.0..2.0);
        let z = radius * phi.sin() * theta.sin();
        
        let vel_strength = rng.gen_range(1.0..3.0);
        let velocity = [
            (rng.gen::<f32>() - 0.5) * vel_strength,
            rng.gen_range(0.5..2.0),
            (rng.gen::<f32>() - 0.5) * vel_strength,
        ];
        
        let hue: f32 = rng.gen_range(0.0..6.28);
        let color = [
            (hue.sin() * 0.4 + 0.6).max(0.2),
            (hue.cos() * 0.4 + 0.7).max(0.3),
            ((hue + 2.0).sin() * 0.3 + 0.8).max(0.5),
            1.0,
        ];
        
        particles.push(Particle {
            position: [x, y, z],
            life,
            velocity,
            mass: rng.gen_range(0.5..2.0),
            color,
        });
    }
    
    particles
}

const COMPUTE_SHADER: &str = r#"
struct Particle {
    position: vec3<f32>,
    life: f32,
    velocity: vec3<f32>,
    mass: f32,
    color: vec4<f32>,
}

struct SimParams {
    delta_time: f32,
    time: f32,
    gravity: vec3<f32>,
    _padding1: f32,
    wind_force: vec3<f32>,
    _padding2: f32,
    attractor_pos: vec3<f32>,
    attractor_strength: f32,
    num_particles: u32,
    _padding3: vec3<f32>,
}

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<uniform> params: SimParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    
    if (index >= params.num_particles) {
        return;
    }
    
    var particle = particles[index];
    
    // Update life
    particle.life -= params.delta_time;
    
    // Reset particle if dead
    if (particle.life <= 0.0) {
        // Reset position in a sphere
        let angle1 = params.time * 0.01 + f32(index) * 0.1;
        let angle2 = params.time * 0.02 + f32(index) * 0.07;
        let radius = 8.0;
        
        particle.position = vec3<f32>(
            radius * sin(angle1) * cos(angle2),
            -5.0 + sin(params.time + f32(index) * 0.03) * 2.0,
            radius * sin(angle1) * sin(angle2)
        );
        
        // Reset velocity with some randomness
        particle.velocity = vec3<f32>(
            (sin(f32(index) * 12.345) - 0.5) * 2.0,
            2.0 + sin(f32(index) * 23.456) * 1.0,
            (cos(f32(index) * 34.567) - 0.5) * 2.0
        );
        
        particle.life = 3.0 + sin(f32(index) * 45.678) * 2.0;
        
        // Update color based on new life
        let hue = params.time * 0.5 + f32(index) * 0.1;
        particle.color = vec4<f32>(
            sin(hue) * 0.4 + 0.6,
            cos(hue) * 0.4 + 0.7,
            sin(hue + 2.0) * 0.3 + 0.8,
            1.0
        );
    }
    
    // Calculate forces
    var force = params.gravity * particle.mass;
    
    // Wind force
    force += params.wind_force;
    
    // Attractor force
    let to_attractor = params.attractor_pos - particle.position;
    let distance = length(to_attractor);
    if (distance > 0.1) {
        let attractor_force = params.attractor_strength * particle.mass / (distance * distance);
        force += normalize(to_attractor) * attractor_force;
    }
    
    // Turbulence
    let turbulence = vec3<f32>(
        sin(params.time * 2.0 + particle.position.x * 0.1) * 0.5,
        cos(params.time * 1.5 + particle.position.y * 0.1) * 0.3,
        sin(params.time * 2.5 + particle.position.z * 0.1) * 0.4
    );
    force += turbulence;
    
    // Inter-particle forces (simplified)
    if (index % 4u == 0u) {
        let neighbor_idx = (index + 1u) % params.num_particles;
        let neighbor = particles[neighbor_idx];
        let to_neighbor = neighbor.position - particle.position;
        let neighbor_dist = length(to_neighbor);
        
        if (neighbor_dist > 0.1 && neighbor_dist < 2.0) {
            // Slight attraction/repulsion
            let neighbor_force = 0.1 / (neighbor_dist * neighbor_dist);
            if (neighbor_dist < 1.0) {
                force -= normalize(to_neighbor) * neighbor_force; // Repulsion
            } else {
                force += normalize(to_neighbor) * neighbor_force * 0.3; // Attraction
            }
        }
    }
    
    // Integration (Euler method)
    let acceleration = force / particle.mass;
    particle.velocity += acceleration * params.delta_time;
    
    // Air resistance
    particle.velocity *= 0.98;
    
    // Update position
    particle.position += particle.velocity * params.delta_time;
    
    // Boundary conditions (soft walls)
    let boundary = 15.0;
    if (abs(particle.position.x) > boundary) {
        particle.velocity.x *= -0.8;
        particle.position.x = sign(particle.position.x) * boundary;
    }
    if (abs(particle.position.z) > boundary) {
        particle.velocity.z *= -0.8;
        particle.position.z = sign(particle.position.z) * boundary;
    }
    if (particle.position.y < -10.0) {
        particle.velocity.y *= -0.6;
        particle.position.y = -10.0;
    }
    if (particle.position.y > 15.0) {
        particle.velocity.y *= -0.8;
        particle.position.y = 15.0;
    }
    
    // Fade color with life
    let life_factor = particle.life / 5.0;
    particle.color.a = life_factor;
    
    particles[index] = particle;
}
"#;

const VERTEX_SHADER: &str = r#"
struct Particle {
    position: vec3<f32>,
    life: f32,
    velocity: vec3<f32>,
    mass: f32,
    color: vec4<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) size: f32,
    @location(2) uv: vec2<f32>,
}

@group(0) @binding(0)
var<uniform> camera: mat4x4<f32>;

@group(1) @binding(0)
var<storage, read> particles: array<Particle>;

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let particle_index = vertex_index / 6u;
    let quad_vertex = vertex_index % 6u;
    let particle = particles[particle_index];
    
    // Generate quad positions
    var quad_pos = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0, -1.0)
    );
    
    // Size based on life and velocity
    let velocity_magnitude = length(particle.velocity);
    let size = (8.0 + velocity_magnitude * 2.0) * 0.01; // Scale down the size
    
    // Billboarding - make quad face camera
    let world_pos = particle.position + vec3<f32>(quad_pos[quad_vertex] * size, 0.0);
    
    var out: VertexOutput;
    out.clip_position = camera * vec4<f32>(world_pos, 1.0);
    out.color = particle.color;
    out.size = size * 100.0; // Pass original size for fragment shader
    
    // Generate UV coordinates
    out.uv = quad_pos[quad_vertex] * 0.5 + 0.5;
    
    return out;
}
"#;

const FRAGMENT_SHADER: &str = r#"
@fragment
fn fs_main(
    @location(0) color: vec4<f32>,
    @location(1) size: f32,
    @location(2) uv: vec2<f32>
) -> @location(0) vec4<f32> {
    // Create a circular particle with glow
    let center = vec2<f32>(0.5);
    let dist = length(uv - center);
    
    let alpha = 1.0 - smoothstep(0.0, 0.5, dist);
    let glow = exp(-dist * 4.0) * 0.3;
    
    return vec4<f32>(color.rgb + vec3<f32>(glow), color.a * alpha);
}
"#;

const NUM_PARTICLES: usize = 8192;

struct State {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: winit::dpi::PhysicalSize<u32>,
    
    // Compute pipeline
    compute_pipeline: wgpu::ComputePipeline,
    compute_bind_group: wgpu::BindGroup,
    
    // Render pipeline
    render_pipeline: wgpu::RenderPipeline,
    render_bind_group: wgpu::BindGroup,
    camera_bind_group: wgpu::BindGroup,
    
    // Buffers
    sim_params_buffer: wgpu::Buffer,
    camera_buffer: wgpu::Buffer,
    
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    
    start_time: Instant,
    last_update: Instant,
    window: &'static Window,
}

impl State {
    async fn new(window: &'static Window) -> anyhow::Result<Self> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let surface = instance.create_surface(window)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| anyhow::anyhow!("Failed to find adapter"))?;

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    label: None,
                    memory_hints: wgpu::MemoryHints::Performance,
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

        // Create depth texture
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Depth Texture"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Generate initial particles
        let particles = generate_particles(NUM_PARTICLES);

        // Create particle buffer
        let particle_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Particle Buffer"),
            size: (particles.len() * std::mem::size_of::<Particle>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut buffer_view = particle_buffer.slice(..).get_mapped_range_mut();
            buffer_view.copy_from_slice(bytemuck::cast_slice(&particles));
        }
        particle_buffer.unmap();

        // Create simulation parameters buffer
        let sim_params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sim Params Buffer"),
            size: 96, // Hardcoded to match shader expectations
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Create camera buffer
        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Camera Buffer"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Create compute pipeline
        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Compute Shader"),
            source: wgpu::ShaderSource::Wgsl(COMPUTE_SHADER.into()),
        });

        let compute_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Compute Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let compute_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Compute Bind Group"),
            layout: &compute_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: particle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sim_params_buffer.as_entire_binding(),
                },
            ],
        });

        let compute_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Compute Pipeline Layout"),
            bind_group_layouts: &[&compute_bind_group_layout],
            push_constant_ranges: &[],
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Compute Pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: "main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // Create render pipeline
        let vertex_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Vertex Shader"),
            source: wgpu::ShaderSource::Wgsl(VERTEX_SHADER.into()),
        });

        let fragment_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fragment Shader"),
            source: wgpu::ShaderSource::Wgsl(FRAGMENT_SHADER.into()),
        });

        let camera_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Camera Bind Group Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let render_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Render Bind Group Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Camera Bind Group"),
            layout: &camera_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let render_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Render Bind Group"),
            layout: &render_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: particle_buffer.as_entire_binding(),
            }],
        });

        let render_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Render Pipeline Layout"),
            bind_group_layouts: &[&camera_bind_group_layout, &render_bind_group_layout],
            push_constant_ranges: &[],
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Render Pipeline"),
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
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        let now = Instant::now();

        Ok(Self {
            surface, device, queue, config, size,
            compute_pipeline, compute_bind_group,
            render_pipeline, render_bind_group, camera_bind_group,
            sim_params_buffer, camera_buffer,
            depth_texture, depth_view,
            start_time: now, last_update: now, window,
        })
    }

    fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.size = new_size;
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);
            
            // Recreate depth texture
            self.depth_texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Depth Texture"),
                size: wgpu::Extent3d {
                    width: self.config.width,
                    height: self.config.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            self.depth_view = self.depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        }
    }

    fn update(&mut self) {
        let now = Instant::now();
        let elapsed = now.duration_since(self.start_time).as_secs_f32();
        let delta_time = now.duration_since(self.last_update).as_secs_f32().min(0.016);
        self.last_update = now;
        
        let aspect = self.size.width as f32 / self.size.height as f32;
        
        // Dynamic camera
        let view_pos = cgmath::Point3::new(
            (elapsed * 0.3).cos() * 20.0,
            5.0 + (elapsed * 0.2).sin() * 5.0,
            (elapsed * 0.3).sin() * 20.0,
        );
        
        let view = cgmath::Matrix4::look_at_rh(
            view_pos,
            cgmath::Point3::new(0.0, 2.0, 0.0),
            cgmath::Vector3::unit_y(),
        );
        let proj = cgmath::perspective(cgmath::Deg(60.0), aspect, 0.1, 100.0);
        let view_proj = proj * view;
        
        let camera_uniform = CameraUniform {
            view_proj: view_proj.into(),
            view_pos: view_pos.to_vec().into(),
            _padding: 0.0,
        };
        
        // Dynamic attractor position
        let attractor_pos = [
            (elapsed * 0.8).cos() * 5.0,
            2.0 + (elapsed * 1.2).sin() * 3.0,
            (elapsed * 0.8).sin() * 5.0,
        ];
        
        let sim_params = SimParams {
            delta_time,
            time: elapsed,
            gravity: [0.0, -2.0, 0.0],
            _padding1: 0.0,
            wind_force: [
                (elapsed * 0.5).sin() * 0.5,
                0.0,
                (elapsed * 0.7).cos() * 0.5,
            ],
            _padding2: 0.0,
            attractor_pos,
            attractor_strength: 5.0 + (elapsed * 2.0).sin() * 3.0,
            num_particles: NUM_PARTICLES as u32,
            _padding3: [0.0; 3],
        };
        
        self.queue.write_buffer(&self.camera_buffer, 0, bytemuck::cast_slice(&[camera_uniform]));
        self.queue.write_buffer(&self.sim_params_buffer, 0, bytemuck::cast_slice(&[sim_params]));
    }

    fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        let output = self.surface.get_current_texture()?;
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Render Encoder"),
        });

        // Compute pass
        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Particle Compute Pass"),
                timestamp_writes: None,
            });

            compute_pass.set_pipeline(&self.compute_pipeline);
            compute_pass.set_bind_group(0, &self.compute_bind_group, &[]);
            compute_pass.dispatch_workgroups((NUM_PARTICLES as u32 + 63) / 64, 1, 1);
        }

        // Render pass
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
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            render_pass.set_pipeline(&self.render_pipeline);
            render_pass.set_bind_group(0, &self.camera_bind_group, &[]);
            render_pass.set_bind_group(1, &self.render_bind_group, &[]);
            render_pass.draw(0..(NUM_PARTICLES * 6) as u32, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();
        Ok(())
    }
}

struct App { state: Option<State> }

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
        self.state = Some(pollster::block_on(State::new(window)).unwrap());
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, window_id: WindowId, event: WindowEvent) {
        let state = self.state.as_mut().unwrap();
        if window_id != state.window.id() { return; }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(physical_size) => state.resize(physical_size),
            WindowEvent::RedrawRequested => {
                state.update();
                match state.render() {
                    Ok(_) => {}
                    Err(wgpu::SurfaceError::Lost) => state.resize(state.size),
                    Err(wgpu::SurfaceError::OutOfMemory) => event_loop.exit(),
                    Err(e) => eprintln!("{:?}", e),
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

fn main() -> anyhow::Result<()> {
    env_logger::init();
    let event_loop = EventLoop::new()?;
    let mut app = App { state: None };
    event_loop.run_app(&mut app)?;
    Ok(())
}