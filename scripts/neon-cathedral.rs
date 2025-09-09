#!/usr/bin/env rust-script
//! Neon Cathedral - Showcases advanced lighting with multiple light sources
//! Features: Phong/Blinn-Phong lighting, multiple light types, light uniforms, specular highlights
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
//! ```

use winit::{
    application::ApplicationHandler,
    event::*,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};
use web_time::Instant;
use cgmath::prelude::*;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

impl Vertex {
    fn desc<'a>() -> wgpu::VertexBufferLayout<'a> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 6]>() as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Light {
    position: [f32; 3],
    light_type: u32, // 0 = point, 1 = directional, 2 = spot
    color: [f32; 3],
    intensity: f32,
    direction: [f32; 3],
    cutoff: f32, // For spotlights
    attenuation: [f32; 3], // constant, linear, quadratic
    _padding: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct LightingUniforms {
    lights: [Light; 8],
    num_lights: u32,
    _padding0: [f32; 3], // padding for 16-byte alignment
    ambient_color: [f32; 3],
    _padding1: f32, // padding for 16-byte alignment
    view_pos: [f32; 3],
    time: f32,
    _padding2: [f32; 3], // additional padding for 16-byte alignment
    _padding3: [f32; 2], // extra padding to match shader expectations
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
}

// Create cathedral geometry with pillars and arches
fn create_cathedral_geometry() -> (Vec<Vertex>, Vec<u16>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    
    // Floor
    create_floor(&mut vertices, &mut indices);
    
    // Pillars
    create_pillars(&mut vertices, &mut indices);
    
    // Arched ceiling
    create_arches(&mut vertices, &mut indices);
    
    // Walls
    create_walls(&mut vertices, &mut indices);
    
    (vertices, indices)
}

fn create_floor(vertices: &mut Vec<Vertex>, indices: &mut Vec<u16>) {
    let size = 20.0;
    let base_idx = vertices.len() as u16;
    
    vertices.extend_from_slice(&[
        Vertex { position: [-size, 0.0, -size], normal: [0.0, 1.0, 0.0], uv: [0.0, 0.0] },
        Vertex { position: [size, 0.0, -size], normal: [0.0, 1.0, 0.0], uv: [10.0, 0.0] },
        Vertex { position: [size, 0.0, size], normal: [0.0, 1.0, 0.0], uv: [10.0, 10.0] },
        Vertex { position: [-size, 0.0, size], normal: [0.0, 1.0, 0.0], uv: [0.0, 10.0] },
    ]);
    
    indices.extend_from_slice(&[
        base_idx, base_idx + 1, base_idx + 2,
        base_idx + 2, base_idx + 3, base_idx,
    ]);
}

fn create_pillars(vertices: &mut Vec<Vertex>, indices: &mut Vec<u16>) {
    let pillar_positions = [
        [-8.0, 0.0, -8.0], [8.0, 0.0, -8.0],
        [-8.0, 0.0, 8.0], [8.0, 0.0, 8.0],
        [-8.0, 0.0, 0.0], [8.0, 0.0, 0.0],
        [0.0, 0.0, -8.0], [0.0, 0.0, 8.0],
    ];
    
    for &pos in &pillar_positions {
        create_pillar(vertices, indices, pos, 0.8, 6.0);
    }
}

fn create_pillar(vertices: &mut Vec<Vertex>, indices: &mut Vec<u16>, position: [f32; 3], radius: f32, height: f32) {
    let base_idx = vertices.len() as u16;
    let segments = 8;
    
    // Bottom center
    vertices.push(Vertex {
        position: [position[0], position[1], position[2]],
        normal: [0.0, -1.0, 0.0],
        uv: [0.5, 0.5],
    });
    
    // Top center
    vertices.push(Vertex {
        position: [position[0], position[1] + height, position[2]],
        normal: [0.0, 1.0, 0.0],
        uv: [0.5, 0.5],
    });
    
    // Side vertices
    for i in 0..segments {
        let angle = 2.0 * std::f32::consts::PI * i as f32 / segments as f32;
        let x = position[0] + radius * angle.cos();
        let z = position[2] + radius * angle.sin();
        let normal = [(x - position[0]) / radius, 0.0, (z - position[2]) / radius];
        
        // Bottom vertex
        vertices.push(Vertex {
            position: [x, position[1], z],
            normal,
            uv: [i as f32 / segments as f32, 0.0],
        });
        
        // Top vertex
        vertices.push(Vertex {
            position: [x, position[1] + height, z],
            normal,
            uv: [i as f32 / segments as f32, 1.0],
        });
        
        let next_i = (i + 1) % segments;
        let bottom_curr = base_idx + 2 + i * 2;
        let top_curr = base_idx + 3 + i * 2;
        let bottom_next = base_idx + 2 + next_i * 2;
        let top_next = base_idx + 3 + next_i * 2;
        
        // Side face
        indices.extend_from_slice(&[
            bottom_curr, top_curr, top_next,
            top_next, bottom_next, bottom_curr,
        ]);
        
        // Bottom face
        indices.extend_from_slice(&[base_idx, bottom_next, bottom_curr]);
        
        // Top face
        indices.extend_from_slice(&[base_idx + 1, top_curr, top_next]);
    }
}

fn create_arches(vertices: &mut Vec<Vertex>, indices: &mut Vec<u16>) {
    let arch_configs = [
        ([-8.0, 4.0, 0.0], [8.0, 4.0, 0.0]),   // Central arch
        ([0.0, 4.0, -8.0], [0.0, 4.0, 8.0]),   // Transverse arch
    ];
    
    for &(start, end) in &arch_configs {
        create_arch(vertices, indices, start, end, 2.0);
    }
}

fn create_arch(vertices: &mut Vec<Vertex>, indices: &mut Vec<u16>, start: [f32; 3], end: [f32; 3], height: f32) {
    let base_idx = vertices.len() as u16;
    let segments = 16;
    
    let mid_point = [
        (start[0] + end[0]) * 0.5,
        (start[1] + end[1]) * 0.5 + height,
        (start[2] + end[2]) * 0.5,
    ];
    
    // Create arch curve
    for i in 0..=segments {
        let t = i as f32 / segments as f32;
        let s = 1.0 - t;
        
        // Quadratic Bezier curve
        let pos = [
            s * s * start[0] + 2.0 * s * t * mid_point[0] + t * t * end[0],
            s * s * start[1] + 2.0 * s * t * mid_point[1] + t * t * end[1],
            s * s * start[2] + 2.0 * s * t * mid_point[2] + t * t * end[2],
        ];
        
        // Simple upward normal
        let normal = [0.0, 1.0, 0.0];
        
        vertices.push(Vertex {
            position: pos,
            normal,
            uv: [t, 0.0],
        });
        
        // Create arch thickness
        vertices.push(Vertex {
            position: [pos[0], pos[1] - 0.3, pos[2]],
            normal: [0.0, -1.0, 0.0],
            uv: [t, 1.0],
        });
        
        if i < segments {
            let i0 = base_idx + i * 2;
            let i1 = base_idx + i * 2 + 1;
            let i2 = base_idx + (i + 1) * 2;
            let i3 = base_idx + (i + 1) * 2 + 1;
            
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
}

fn create_walls(vertices: &mut Vec<Vertex>, indices: &mut Vec<u16>) {
    let wall_height = 8.0;
    let wall_configs = [
        ([-20.0, 0.0, -20.0], [-20.0, wall_height, -20.0], [20.0, wall_height, -20.0], [20.0, 0.0, -20.0]), // Back
        ([20.0, 0.0, -20.0], [20.0, wall_height, -20.0], [20.0, wall_height, 20.0], [20.0, 0.0, 20.0]),    // Right
        ([20.0, 0.0, 20.0], [20.0, wall_height, 20.0], [-20.0, wall_height, 20.0], [-20.0, 0.0, 20.0]),   // Front
        ([-20.0, 0.0, 20.0], [-20.0, wall_height, 20.0], [-20.0, wall_height, -20.0], [-20.0, 0.0, -20.0]), // Left
    ];
    
    for &(p1, p2, p3, p4) in &wall_configs {
        let base_idx = vertices.len() as u16;
        
        // Calculate normal (outward facing)
        let v1 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
        let v2 = [p4[0] - p1[0], p4[1] - p1[1], p4[2] - p1[2]];
        let normal = [
            v1[1] * v2[2] - v1[2] * v2[1],
            v1[2] * v2[0] - v1[0] * v2[2],
            v1[0] * v2[1] - v1[1] * v2[0],
        ];
        let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2] as f32).sqrt();
        let normal = [normal[0] / len, normal[1] / len, normal[2] / len];
        
        vertices.extend_from_slice(&[
            Vertex { position: p1, normal, uv: [0.0, 0.0] },
            Vertex { position: p2, normal, uv: [0.0, 1.0] },
            Vertex { position: p3, normal, uv: [1.0, 1.0] },
            Vertex { position: p4, normal, uv: [1.0, 0.0] },
        ]);
        
        indices.extend_from_slice(&[
            base_idx, base_idx + 1, base_idx + 2,
            base_idx + 2, base_idx + 3, base_idx,
        ]);
    }
}

const VERTEX_SHADER: &str = r#"
struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
}

@group(0) @binding(0)
var<uniform> camera: mat4x4<f32>;

@vertex
fn vs_main(model: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    
    out.clip_position = camera * vec4<f32>(model.position, 1.0);
    out.world_pos = model.position;
    out.normal = model.normal;
    out.uv = model.uv;
    
    return out;
}
"#;

const FRAGMENT_SHADER: &str = r#"
struct Light {
    position: vec3<f32>,
    light_type: u32,
    color: vec3<f32>,
    intensity: f32,
    direction: vec3<f32>,
    cutoff: f32,
    attenuation: vec3<f32>,
    padding: f32,
}

struct LightingUniforms {
    lights: array<Light, 8>,
    num_lights: u32,
    _padding0: vec3<f32>,
    ambient_color: vec3<f32>,
    _padding1: f32,
    view_pos: vec3<f32>,
    time: f32,
    _padding2: vec3<f32>,
    _padding3: vec2<f32>,
}

@group(0) @binding(1)
var<uniform> lighting: LightingUniforms;

fn calculate_point_light(light: Light, world_pos: vec3<f32>, normal: vec3<f32>, view_dir: vec3<f32>) -> vec3<f32> {
    let light_dir = normalize(light.position - world_pos);
    let distance = length(light.position - world_pos);
    
    // Attenuation
    let attenuation = 1.0 / (light.attenuation.x + light.attenuation.y * distance + light.attenuation.z * distance * distance);
    
    // Diffuse
    let ndotl = max(dot(normal, light_dir), 0.0);
    let diffuse = light.color * light.intensity * ndotl;
    
    // Specular (Blinn-Phong)
    let half_dir = normalize(light_dir + view_dir);
    let spec = pow(max(dot(normal, half_dir), 0.0), 64.0);
    let specular = light.color * light.intensity * spec * 0.8;
    
    return (diffuse + specular) * attenuation;
}

fn calculate_directional_light(light: Light, normal: vec3<f32>, view_dir: vec3<f32>) -> vec3<f32> {
    let light_dir = normalize(-light.direction);
    
    // Diffuse
    let ndotl = max(dot(normal, light_dir), 0.0);
    let diffuse = light.color * light.intensity * ndotl;
    
    // Specular
    let half_dir = normalize(light_dir + view_dir);
    let spec = pow(max(dot(normal, half_dir), 0.0), 64.0);
    let specular = light.color * light.intensity * spec * 0.5;
    
    return diffuse + specular;
}

fn calculate_spot_light(light: Light, world_pos: vec3<f32>, normal: vec3<f32>, view_dir: vec3<f32>) -> vec3<f32> {
    let light_dir = normalize(light.position - world_pos);
    let distance = length(light.position - world_pos);
    
    // Spotlight cone
    let theta = dot(light_dir, normalize(-light.direction));
    let epsilon = light.cutoff - (light.cutoff * 0.8);
    let intensity_spot = clamp((theta - (light.cutoff * 0.8)) / epsilon, 0.0, 1.0);
    
    if theta < (light.cutoff * 0.8) {
        return vec3<f32>(0.0);
    }
    
    // Attenuation
    let attenuation = 1.0 / (light.attenuation.x + light.attenuation.y * distance + light.attenuation.z * distance * distance);
    
    // Diffuse
    let ndotl = max(dot(normal, light_dir), 0.0);
    let diffuse = light.color * light.intensity * ndotl;
    
    // Specular
    let half_dir = normalize(light_dir + view_dir);
    let spec = pow(max(dot(normal, half_dir), 0.0), 32.0);
    let specular = light.color * light.intensity * spec * 0.6;
    
    return (diffuse + specular) * attenuation * intensity_spot;
}

@fragment
fn fs_main(
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>
) -> @location(0) vec4<f32> {
    let norm = normalize(normal);
    let view_dir = normalize(lighting.view_pos - world_pos);
    
    // Material properties
    let base_color = vec3<f32>(0.8, 0.7, 0.9); // Light purple stone
    let material_specular = 0.3;
    
    // Add procedural texture variation
    let texture_variation = sin(uv.x * 10.0) * sin(uv.y * 8.0) * 0.1 + 1.0;
    let final_base_color = base_color * texture_variation;
    
    // Ambient lighting
    var result = lighting.ambient_color * final_base_color;
    
    // Calculate lighting from all light sources
    for (var i: u32 = 0u; i < lighting.num_lights; i++) {
        let light = lighting.lights[i];
        var light_contribution = vec3<f32>(0.0);
        
        if light.light_type == 0u {
            // Point light
            light_contribution = calculate_point_light(light, world_pos, norm, view_dir);
        } else if light.light_type == 1u {
            // Directional light
            light_contribution = calculate_directional_light(light, norm, view_dir);
        } else if light.light_type == 2u {
            // Spot light
            light_contribution = calculate_spot_light(light, world_pos, norm, view_dir);
        }
        
        result += final_base_color * light_contribution;
    }
    
    // Add atmospheric perspective
    let distance_to_camera = length(lighting.view_pos - world_pos);
    let fog_factor = 1.0 - exp(-distance_to_camera * 0.02);
    let fog_color = vec3<f32>(0.1, 0.05, 0.2);
    
    result = mix(result, fog_color, fog_factor);
    
    return vec4<f32>(result, 1.0);
}
"#;

struct State {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: winit::dpi::PhysicalSize<u32>,
    render_pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    camera_buffer: wgpu::Buffer,
    lighting_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    num_indices: u32,
    start_time: Instant,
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
                power_preference: wgpu::PowerPreference::default(),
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
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Create geometry
        let (vertices, indices) = create_cathedral_geometry();
        let num_indices = indices.len() as u32;

        // Create buffers
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Vertex Buffer"),
            size: (vertices.len() * std::mem::size_of::<Vertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut buffer_view = vertex_buffer.slice(..).get_mapped_range_mut();
            buffer_view.copy_from_slice(bytemuck::cast_slice(&vertices));
        }
        vertex_buffer.unmap();

        let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Index Buffer"),
            size: (indices.len() * std::mem::size_of::<u16>()) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut buffer_view = index_buffer.slice(..).get_mapped_range_mut();
            buffer_view.copy_from_slice(bytemuck::cast_slice(&indices));
        }
        index_buffer.unmap();

        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Camera Buffer"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let lighting_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Lighting Buffer"),
            size: 608, // Hardcoded to match shader expectations
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Bind Group Layout"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Bind Group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lighting_buffer.as_entire_binding(),
                },
            ],
        });

        let vertex_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Vertex Shader"),
            source: wgpu::ShaderSource::Wgsl(VERTEX_SHADER.into()),
        });

        let fragment_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fragment Shader"),
            source: wgpu::ShaderSource::Wgsl(FRAGMENT_SHADER.into()),
        });

        let render_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Render Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Render Pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &vertex_shader,
                entry_point: "vs_main",
                buffers: &[Vertex::desc()],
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
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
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

        Ok(Self {
            surface, device, queue, config, size,
            render_pipeline, vertex_buffer, index_buffer,
            camera_buffer, lighting_buffer, bind_group,
            depth_texture, depth_view, num_indices,
            start_time: Instant::now(), window,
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
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            self.depth_view = self.depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        }
    }

    fn update(&mut self) {
        let elapsed = self.start_time.elapsed().as_secs_f32();
        let aspect = self.size.width as f32 / self.size.height as f32;
        
        // Camera orbiting around the cathedral
        let view_pos = cgmath::Point3::new(
            (elapsed * 0.2).cos() * 25.0,
            12.0 + (elapsed * 0.1).sin() * 3.0,
            (elapsed * 0.2).sin() * 25.0,
        );
        
        let view = cgmath::Matrix4::look_at_rh(
            view_pos,
            cgmath::Point3::new(0.0, 4.0, 0.0),
            cgmath::Vector3::unit_y(),
        );
        let proj = cgmath::perspective(cgmath::Deg(45.0), aspect, 0.1, 100.0);
        let view_proj = proj * view;
        
        let camera_uniform = CameraUniform {
            view_proj: view_proj.into(),
        };
        
        // Create dynamic lights
        let mut lights = [Light {
            position: [0.0, 0.0, 0.0],
            light_type: 0,
            color: [0.0, 0.0, 0.0],
            intensity: 0.0,
            direction: [0.0, 0.0, 0.0],
            cutoff: 0.0,
            attenuation: [1.0, 0.0, 0.0],
            _padding: 0.0,
        }; 8];
        
        // Central altar light (warm white)
        lights[0] = Light {
            position: [0.0, 8.0, 0.0],
            light_type: 0, // Point light
            color: [1.0, 0.9, 0.7],
            intensity: 15.0,
            direction: [0.0, 0.0, 0.0],
            cutoff: 0.0,
            attenuation: [1.0, 0.09, 0.032],
            _padding: 0.0,
        };
        
        // Colored neon lights on pillars (animated)
        let pillar_lights = [
            ([8.0, 3.0, 8.0], [1.0, 0.2, 0.8]),   // Magenta
            ([-8.0, 3.0, 8.0], [0.2, 1.0, 0.8]),  // Cyan
            ([8.0, 3.0, -8.0], [0.8, 1.0, 0.2]),  // Yellow-green
            ([-8.0, 3.0, -8.0], [0.8, 0.2, 1.0]), // Purple
        ];
        
        for (i, &(pos, color)) in pillar_lights.iter().enumerate() {
            let time_offset = elapsed + i as f32 * 1.57;
            let intensity = 8.0 + (time_offset * 2.0).sin() * 4.0;
            
            lights[i + 1] = Light {
                position: pos,
                light_type: 0, // Point light
                color,
                intensity,
                direction: [0.0, 0.0, 0.0],
                cutoff: 0.0,
                attenuation: [1.0, 0.14, 0.07],
                _padding: 0.0,
            };
        }
        
        // Spotlights from ceiling
        lights[5] = Light {
            position: [0.0, 10.0, -10.0],
            light_type: 2, // Spot light
            color: [0.4, 0.6, 1.0],
            intensity: 12.0,
            direction: [0.0, -1.0, 1.0],
            cutoff: 0.5, // ~60 degrees
            attenuation: [1.0, 0.045, 0.0075],
            _padding: 0.0,
        };
        
        lights[6] = Light {
            position: [0.0, 10.0, 10.0],
            light_type: 2, // Spot light
            color: [1.0, 0.4, 0.6],
            intensity: 12.0,
            direction: [0.0, -1.0, -1.0],
            cutoff: 0.5, // ~60 degrees
            attenuation: [1.0, 0.045, 0.0075],
            _padding: 0.0,
        };
        
        // Directional moonlight
        lights[7] = Light {
            position: [0.0, 0.0, 0.0],
            light_type: 1, // Directional light
            color: [0.3, 0.3, 0.6],
            intensity: 2.0,
            direction: [0.2, -1.0, 0.3],
            cutoff: 0.0,
            attenuation: [1.0, 0.0, 0.0],
            _padding: 0.0,
        };
        
        let lighting_uniform = LightingUniforms {
            lights,
            num_lights: 8,
            _padding0: [0.0; 3],
            ambient_color: [0.1, 0.05, 0.2],
            _padding1: 0.0,
            view_pos: view_pos.to_vec().into(),
            time: elapsed,
            _padding2: [0.0; 3],
            _padding3: [0.0; 2],
        };
        
        self.queue.write_buffer(&self.camera_buffer, 0, bytemuck::cast_slice(&[camera_uniform]));
        self.queue.write_buffer(&self.lighting_buffer, 0, bytemuck::cast_slice(&[lighting_uniform]));
    }

    fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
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
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            render_pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            render_pass.draw_indexed(0..self.num_indices, 0, 0..1);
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