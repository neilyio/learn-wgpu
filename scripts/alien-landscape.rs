#!/usr/bin/env rust-script
//! Alien Landscape - Showcases HDR rendering, normal mapping, and advanced materials
//! Features: HDR textures, tone mapping, normal mapping, tangent space, multi-pass rendering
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

// Convert OpenGL clip space (cgmath's perspective) to WGPU clip space (0..1 depth).
const OPENGL_TO_WGPU_MATRIX: cgmath::Matrix4<f32> = cgmath::Matrix4::new(
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 0.5, 0.0,
    0.0, 0.0, 0.5, 1.0,
);

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    tangent: [f32; 3],
    bitangent: [f32; 3],
    uv: [f32; 2],
}

impl Vertex {
    fn desc<'a>() -> wgpu::VertexBufferLayout<'a> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 12, shader_location: 1, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 24, shader_location: 2, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 36, shader_location: 3, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: 48, shader_location: 4, format: wgpu::VertexFormat::Float32x2 },
            ],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct HDRUniforms {
    exposure: f32,
    gamma: f32,
    time: f32,
    _padding: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    view_pos: [f32; 3],
    _padding: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct LightUniform {
    position: [f32; 3],
    _padding1: f32,
    color: [f32; 3],
    intensity: f32,
    direction: [f32; 3],
    _padding2: f32,
}

// Generate terrain with proper tangent space
fn generate_alien_terrain() -> (Vec<Vertex>, Vec<u16>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    
    let size = 64;
    let scale = 20.0;
    let height_scale = 5.0;
    
    // Generate heightfield
    for z in 0..size {
        for x in 0..size {
            let fx = x as f32 / (size - 1) as f32;
            let fz = z as f32 / (size - 1) as f32;
            
            let world_x = (fx - 0.5) * scale;
            let world_z = (fz - 0.5) * scale;
            
            // Multiple octaves of noise
            let height = (world_x * 0.1).sin() * (world_z * 0.1).cos() * 2.0 +
                        (world_x * 0.3).sin() * (world_z * 0.3).sin() * 1.0 +
                        (world_x * 0.7).cos() * (world_z * 0.7).sin() * 0.5 +
                        (world_x * 1.5).sin() * (world_z * 1.5).cos() * 0.25;
            
            let world_y = height * height_scale;
            
            // Calculate normal using finite differences
            let dx = 0.1;
            let dz = 0.1;
            
            let height_left = ((world_x - dx) * 0.1).sin() * ((world_z) * 0.1).cos() * 2.0 +
                             ((world_x - dx) * 0.3).sin() * ((world_z) * 0.3).sin() * 1.0 +
                             ((world_x - dx) * 0.7).cos() * ((world_z) * 0.7).sin() * 0.5 +
                             ((world_x - dx) * 1.5).sin() * ((world_z) * 1.5).cos() * 0.25;
            
            let height_right = ((world_x + dx) * 0.1).sin() * ((world_z) * 0.1).cos() * 2.0 +
                              ((world_x + dx) * 0.3).sin() * ((world_z) * 0.3).sin() * 1.0 +
                              ((world_x + dx) * 0.7).cos() * ((world_z) * 0.7).sin() * 0.5 +
                              ((world_x + dx) * 1.5).sin() * ((world_z) * 1.5).cos() * 0.25;
            
            let height_back = ((world_x) * 0.1).sin() * ((world_z - dz) * 0.1).cos() * 2.0 +
                             ((world_x) * 0.3).sin() * ((world_z - dz) * 0.3).sin() * 1.0 +
                             ((world_x) * 0.7).cos() * ((world_z - dz) * 0.7).sin() * 0.5 +
                             ((world_x) * 1.5).sin() * ((world_z - dz) * 1.5).cos() * 0.25;
            
            let height_front = ((world_x) * 0.1).sin() * ((world_z + dz) * 0.1).cos() * 2.0 +
                              ((world_x) * 0.3).sin() * ((world_z + dz) * 0.3).sin() * 1.0 +
                              ((world_x) * 0.7).cos() * ((world_z + dz) * 0.7).sin() * 0.5 +
                              ((world_x) * 1.5).sin() * ((world_z + dz) * 1.5).cos() * 0.25;
            
            let normal = cgmath::Vector3::new(
                (height_left - height_right) * height_scale,
                2.0 * dx,
                (height_back - height_front) * height_scale,
            ).normalize();
            
            // Calculate tangent and bitangent
            let tangent = cgmath::Vector3::new(1.0, 0.0, 0.0);
            let bitangent = normal.cross(tangent).normalize();
            let tangent = bitangent.cross(normal).normalize();
            
            vertices.push(Vertex {
                position: [world_x, world_y, world_z],
                normal: normal.into(),
                tangent: tangent.into(),
                bitangent: bitangent.into(),
                uv: [fx * 8.0, fz * 8.0], // Tiled UVs
            });
        }
    }
    
    // Generate indices
    for z in 0..size - 1 {
        for x in 0..size - 1 {
            let i00 = (z * size + x) as u16;
            let i10 = (z * size + x + 1) as u16;
            let i01 = ((z + 1) * size + x) as u16;
            let i11 = ((z + 1) * size + x + 1) as u16;
            
            indices.extend_from_slice(&[i00, i10, i11, i11, i01, i00]);
        }
    }
    
    (vertices, indices)
}

// Generate procedural normal map data
fn generate_alien_normal_map(width: u32, height: u32) -> Vec<u8> {
    let mut data = Vec::with_capacity((width * height * 4) as usize);
    
    for y in 0..height {
        for x in 0..width {
            let fx = x as f32 / width as f32;
            let fy = y as f32 / height as f32;
            
            // Generate height using multiple noise octaves
            let height = (fx * 32.0).sin() * (fy * 32.0).cos() * 0.5 +
                        (fx * 64.0 + 0.5).cos() * (fy * 64.0 + 0.3).sin() * 0.25 +
                        (fx * 128.0 + 1.0).sin() * (fy * 128.0 + 0.7).sin() * 0.125;
            
            // Calculate normal using sobel operator
            let dx = 1.0 / width as f32;
            let dy = 1.0 / height as f32;
            
            let height_right = ((fx + dx) * 32.0).sin() * (fy * 32.0).cos() * 0.5 +
                              ((fx + dx) * 64.0 + 0.5).cos() * (fy * 64.0 + 0.3).sin() * 0.25 +
                              ((fx + dx) * 128.0 + 1.0).sin() * (fy * 128.0 + 0.7).sin() * 0.125;
            
            let height_up = (fx * 32.0).sin() * ((fy + dy) * 32.0).cos() * 0.5 +
                           (fx * 64.0 + 0.5).cos() * ((fy + dy) * 64.0 + 0.3).sin() * 0.25 +
                           (fx * 128.0 + 1.0).sin() * ((fy + dy) * 128.0 + 0.7).sin() * 0.125;
            
            let normal_x = height - height_right;
            let normal_y = height - height_up;
            let normal_z = 0.1; // Adjust for normal strength
            
            let length = (normal_x * normal_x + normal_y * normal_y + normal_z * normal_z).sqrt();
            let normal_x = normal_x / length;
            let normal_y = normal_y / length;
            let normal_z = normal_z / length;
            
            // Convert to 0-255 range (normal maps store normals as RGB)
            let r = ((normal_x * 0.5 + 0.5) * 255.0) as u8;
            let g = ((normal_y * 0.5 + 0.5) * 255.0) as u8;
            let b = ((normal_z * 0.5 + 0.5) * 255.0) as u8;
            let a = 255u8;
            
            data.extend_from_slice(&[r, g, b, a]);
        }
    }
    
    data
}

const VERTEX_SHADER: &str = r#"
struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_pos: vec3<f32>,
    padding: f32,
}

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec3<f32>,
    @location(3) bitangent: vec3<f32>,
    @location(4) uv: vec2<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec3<f32>,
    @location(3) bitangent: vec3<f32>,
    @location(4) uv: vec2<f32>,
}

@group(0) @binding(0)
var<uniform> camera_data: CameraUniform;

@vertex
fn vs_main(model: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    
    out.clip_position = camera_data.view_proj * vec4<f32>(model.position, 1.0);
    out.world_pos = model.position;
    out.normal = model.normal;
    out.tangent = model.tangent;
    out.bitangent = model.bitangent;
    out.uv = model.uv;
    
    return out;
}
"#;

const FRAGMENT_SHADER: &str = r#"
struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_pos: vec3<f32>,
    padding: f32,
}

struct LightUniform {
    position: vec3<f32>,
    padding1: f32,
    color: vec3<f32>,
    intensity: f32,
    direction: vec3<f32>,
    padding2: f32,
}

@group(0) @binding(1)
var<uniform> camera_data: CameraUniform;

@group(0) @binding(2)
var<uniform> light: LightUniform;

@group(1) @binding(0)
var normal_texture: texture_2d<f32>;

@group(1) @binding(1)
var normal_sampler: sampler;

fn sample_normal_map(uv: vec2<f32>, tangent: vec3<f32>, bitangent: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    // Sample normal map
    let normal_sample = textureSample(normal_texture, normal_sampler, uv);
    
    // Convert from [0,1] to [-1,1]
    let tangent_normal = normal_sample.xyz * 2.0 - 1.0;
    
    // Transform from tangent space to world space
    let world_normal = tangent_normal.x * tangent + 
                      tangent_normal.y * bitangent + 
                      tangent_normal.z * normal;
    
    return normalize(world_normal);
}

fn calculate_pbr_lighting(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32
) -> vec3<f32> {
    let light_dir = normalize(light.position - world_pos);
    let half_dir = normalize(light_dir + view_dir);
    
    let distance = length(light.position - world_pos);
    let attenuation = 1.0 / (distance * distance);
    let radiance = light.color * light.intensity * attenuation;
    
    // PBR calculations (simplified)
    let ndotl = max(dot(normal, light_dir), 0.0);
    let ndotv = max(dot(normal, view_dir), 0.0);
    let ndoth = max(dot(normal, half_dir), 0.0);
    let vdoth = max(dot(view_dir, half_dir), 0.0);
    
    // Fresnel (Schlick approximation)
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let fresnel = f0 + (1.0 - f0) * pow(clamp(1.0 - vdoth, 0.0, 1.0), 5.0);
    
    // Distribution (GGX/Trowbridge-Reitz)
    let alpha = roughness * roughness;
    let alpha2 = alpha * alpha;
    let denom = ndoth * ndoth * (alpha2 - 1.0) + 1.0;
    let distribution = alpha2 / (3.14159 * denom * denom);
    
    // Geometry (Smith model)
    let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    let g1_l = ndotl / (ndotl * (1.0 - k) + k);
    let g1_v = ndotv / (ndotv * (1.0 - k) + k);
    let geometry = g1_l * g1_v;
    
    // BRDF
    let numerator = distribution * geometry * fresnel;
    let denominator = 4.0 * ndotv * ndotl + 0.0001;
    let specular = numerator / denominator;
    
    // Energy conservation
    let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    
    let diffuse = kd * albedo / 3.14159;
    
    return (diffuse + specular) * radiance * ndotl;
}

@fragment
fn fs_main(
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec3<f32>,
    @location(3) bitangent: vec3<f32>,
    @location(4) uv: vec2<f32>
) -> @location(0) vec4<f32> {
    // Sample normal map
    let mapped_normal = sample_normal_map(uv, normalize(tangent), normalize(bitangent), normalize(normal));
    
    let view_dir = normalize(camera_data.view_pos - world_pos);
    
    // Alien landscape material properties
    let base_color = vec3<f32>(0.6, 0.3, 0.8); // Purple alien soil
    
    // Vary material properties based on position
    let height_factor = (world_pos.y + 5.0) / 10.0;
    let metallic = clamp(height_factor * 0.3, 0.0, 0.9);
    let roughness = clamp(0.1 + (1.0 - height_factor) * 0.8, 0.1, 0.9);
    
    // Add some color variation
    let color_variation = vec3<f32>(
        sin(uv.x * 3.14159 * 4.0) * 0.2,
        cos(uv.y * 3.14159 * 3.0) * 0.1,
        sin((uv.x + uv.y) * 3.14159 * 2.0) * 0.15
    );
    let albedo = base_color + color_variation;
    
    // Calculate PBR lighting
    let lit_color = calculate_pbr_lighting(world_pos, mapped_normal, view_dir, albedo, metallic, roughness);
    
    // Add ambient
    let ambient = albedo * vec3<f32>(0.25, 0.15, 0.2); // Subtle ambient light
    
    // Atmospheric scattering
    let distance_to_camera = length(camera_data.view_pos - world_pos);
    let fog_factor = 1.0 - exp(-distance_to_camera * 0.01);
    let fog_color = vec3<f32>(0.3, 0.1, 0.5);
    
    let final_color = mix(lit_color + ambient, fog_color, fog_factor);
    
    // Output HDR color
    return vec4<f32>(final_color, 1.0);
}
"#;

// HDR tone mapping shader
const FULLSCREEN_VERTEX_SHADER: &str = r#"
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;
    
    var pos: vec2<f32>;
    var uv: vec2<f32>;
    switch vertex_index {
        case 0u: {
            pos = vec2<f32>(-1.0, -1.0);
            uv = vec2<f32>(0.0, 0.0);
        }
        case 1u: {
            pos = vec2<f32>( 3.0, -1.0);
            uv = vec2<f32>(2.0, 0.0);
        }
        case 2u: {
            pos = vec2<f32>(-1.0,  3.0);
            uv = vec2<f32>(0.0, 2.0);
        }
        default: {
            pos = vec2<f32>(-1.0, -1.0);
            uv = vec2<f32>(0.0, 0.0);
        }
    }
    
    out.clip_position = vec4<f32>(pos, 0.0, 1.0);
    out.uv = uv;
    
    return out;
}
"#;

const TONEMAP_FRAGMENT_SHADER: &str = r#"
struct HDRUniforms {
    exposure: f32,
    gamma: f32,
    time: f32,
    padding: f32,
}

@group(0) @binding(0)
var hdr_texture: texture_2d<f32>;

@group(0) @binding(1)
var hdr_sampler: sampler;

@group(0) @binding(2)
var<uniform> hdr_uniforms: HDRUniforms;

// ACES tone mapping
fn aces_tonemap(color: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((color * (a * color + b)) / (color * (c * color + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    // Sample the HDR texture
    var hdr_color = textureSample(hdr_texture, hdr_sampler, uv).rgb;
    
    // Apply exposure in linear space
    hdr_color *= hdr_uniforms.exposure;
    
    // ACES tonemap (expects linear input)
    // Surface format is sRGB, so hardware handles sRGB encoding - no manual gamma needed
    let mapped = aces_tonemap(hdr_color);
    
    return vec4<f32>(mapped, 1.0);
}
"#;

struct State {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: winit::dpi::PhysicalSize<u32>,
    
    // HDR rendering
    hdr_texture: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    
    // First pass (HDR)
    hdr_pipeline: wgpu::RenderPipeline,
    hdr_bind_group: wgpu::BindGroup,
    hdr_bind_group1: wgpu::BindGroup,
    
    // Second pass (tone mapping)
    tonemap_pipeline: wgpu::RenderPipeline,
    tonemap_bind_group: wgpu::BindGroup,
    tonemap_bind_group_layout: wgpu::BindGroupLayout,
    tonemap_sampler: wgpu::Sampler,
    
    // Buffers and resources
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    camera_buffer: wgpu::Buffer,
    light_buffer: wgpu::Buffer,
    hdr_uniform_buffer: wgpu::Buffer,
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

        // Create HDR texture for first pass
        let hdr_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("HDR Texture"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float, // HDR format
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hdr_view = hdr_texture.create_view(&wgpu::TextureViewDescriptor::default());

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

        // Generate terrain
        let (vertices, indices) = generate_alien_terrain();
        let num_indices = indices.len() as u32;

        // Create vertex and index buffers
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

        // Create normal map texture
        let normal_map_data = generate_alien_normal_map(512, 512);
        let normal_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Normal Texture"),
            size: wgpu::Extent3d { width: 512, height: 512, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm, // Linear format for normal maps
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &normal_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &normal_map_data,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4 * 512),
                rows_per_image: Some(512),
            },
            wgpu::Extent3d { width: 512, height: 512, depth_or_array_layers: 1 },
        );

        let normal_view = normal_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let normal_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Create uniform buffers
        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Camera Buffer"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let light_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Light Buffer"),
            size: std::mem::size_of::<LightUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let hdr_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("HDR Uniform Buffer"),
            size: std::mem::size_of::<HDRUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Create HDR render pipeline (first pass)
        let hdr_vertex_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("HDR Vertex Shader"),
            source: wgpu::ShaderSource::Wgsl(VERTEX_SHADER.into()),
        });

        let hdr_fragment_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("HDR Fragment Shader"),
            source: wgpu::ShaderSource::Wgsl(FRAGMENT_SHADER.into()),
        });

        let hdr_bind_group_layout0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HDR Bind Group Layout 0"),
            entries: &[
                // Camera
                wgpu::BindGroupLayoutEntry {
                    binding: 0, visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                // Camera data
                wgpu::BindGroupLayoutEntry {
                    binding: 1, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                // Light
                wgpu::BindGroupLayoutEntry {
                    binding: 2, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });

        let hdr_bind_group_layout1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HDR Bind Group Layout 1"),
            entries: &[
                // Normal texture
                wgpu::BindGroupLayoutEntry {
                    binding: 0, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { multisampled: false, view_dimension: wgpu::TextureViewDimension::D2, sample_type: wgpu::TextureSampleType::Float { filterable: true } },
                    count: None,
                },
                // Normal sampler
                wgpu::BindGroupLayoutEntry {
                    binding: 1, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let hdr_bind_group0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("HDR Bind Group 0"),
            layout: &hdr_bind_group_layout0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: camera_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: camera_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: light_buffer.as_entire_binding() },
            ],
        });

        let hdr_bind_group1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("HDR Bind Group 1"),
            layout: &hdr_bind_group_layout1,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&normal_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&normal_sampler) },
            ],
        });

        let hdr_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("HDR Pipeline Layout"),
            bind_group_layouts: &[&hdr_bind_group_layout0, &hdr_bind_group_layout1],
            push_constant_ranges: &[],
        });

        let hdr_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("HDR Pipeline"),
            layout: Some(&hdr_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &hdr_vertex_shader,
                entry_point: "vs_main",
                buffers: &[Vertex::desc()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &hdr_fragment_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                // Disable culling so terrain renders regardless of winding
                cull_mode: None,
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
            multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
            multiview: None,
            cache: None,
        });

        // Create tone mapping pipeline (second pass)
        let tonemap_vertex_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tonemap Vertex Shader"),
            source: wgpu::ShaderSource::Wgsl(FULLSCREEN_VERTEX_SHADER.into()),
        });

        let tonemap_fragment_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tonemap Fragment Shader"),
            source: wgpu::ShaderSource::Wgsl(TONEMAP_FRAGMENT_SHADER.into()),
        });

        let hdr_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let tonemap_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tonemap Bind Group Layout"),
            entries: &[
                // HDR texture
                wgpu::BindGroupLayoutEntry {
                    binding: 0, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { multisampled: false, view_dimension: wgpu::TextureViewDimension::D2, sample_type: wgpu::TextureSampleType::Float { filterable: true } },
                    count: None,
                },
                // HDR sampler
                wgpu::BindGroupLayoutEntry {
                    binding: 1, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // HDR uniforms
                wgpu::BindGroupLayoutEntry {
                    binding: 2, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });

        let tonemap_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Tonemap Bind Group"),
            layout: &tonemap_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&hdr_sampler) },
                wgpu::BindGroupEntry { binding: 2, resource: hdr_uniform_buffer.as_entire_binding() },
            ],
        });

        let tonemap_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Tonemap Pipeline Layout"),
            bind_group_layouts: &[&tonemap_bind_group_layout],
            push_constant_ranges: &[],
        });

        let tonemap_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Tonemap Pipeline"),
            layout: Some(&tonemap_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &tonemap_vertex_shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &tonemap_fragment_shader,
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
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
            multiview: None,
            cache: None,
        });

        Ok(Self {
            surface, device, queue, config, size,
            hdr_texture, hdr_view,
            hdr_pipeline, hdr_bind_group: hdr_bind_group0, hdr_bind_group1,
            tonemap_pipeline, tonemap_bind_group,
            tonemap_bind_group_layout,
            tonemap_sampler: hdr_sampler,
            vertex_buffer, index_buffer, camera_buffer, light_buffer, hdr_uniform_buffer,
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
            
            // Recreate HDR and depth textures
            self.hdr_texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("HDR Texture"),
                size: wgpu::Extent3d { width: self.config.width, height: self.config.height, depth_or_array_layers: 1 },
                mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            self.hdr_view = self.hdr_texture.create_view(&wgpu::TextureViewDescriptor::default());

            // CRITICAL: Recreate tonemap bind group to point at the new HDR view
            // Without this, the tonemap pass will still reference the old (now invalid) hdr_view
            // from before the resize, causing a black screen as it samples from a dead texture
            self.tonemap_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Tonemap Bind Group (resized)"),
                layout: &self.tonemap_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&self.hdr_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.tonemap_sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: self.hdr_uniform_buffer.as_entire_binding() },
                ],
            });
            
            self.depth_texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Depth Texture"),
                size: wgpu::Extent3d { width: self.config.width, height: self.config.height, depth_or_array_layers: 1 },
                mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
            });
            self.depth_view = self.depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        }
    }

    fn update(&mut self) {
        let elapsed = self.start_time.elapsed().as_secs_f32();
        let aspect = self.size.width as f32 / self.size.height as f32;
        
        // Dynamic camera
        let view_pos = cgmath::Point3::new(
            (elapsed * 0.15).cos() * 30.0,
            15.0 + (elapsed * 0.1).sin() * 5.0,
            (elapsed * 0.15).sin() * 30.0,
        );
        
        let view = cgmath::Matrix4::look_at_rh(view_pos, cgmath::Point3::new(0.0, 0.0, 0.0), cgmath::Vector3::unit_y());
        let proj = cgmath::perspective(cgmath::Deg(50.0), aspect, 0.1, 100.0);
        let view_proj = OPENGL_TO_WGPU_MATRIX * proj * view;
        
        let camera_uniform = CameraUniform {
            view_proj: view_proj.into(),
            view_pos: view_pos.to_vec().into(),
            _padding: 0.0,
        };
        
        // Dynamic alien sun
        let light_uniform = LightUniform {
            position: [
                (elapsed * 0.2).cos() * 20.0,
                15.0 + (elapsed * 0.3).sin() * 10.0,
                (elapsed * 0.2).sin() * 20.0,
            ],
            _padding1: 0.0,
            color: [1.2, 0.8, 1.5], // Alien sun color
            intensity: 50.0, // Reasonable light intensity
            direction: [0.0, -1.0, 0.0],
            _padding2: 0.0,
        };
        
        let hdr_uniforms = HDRUniforms {
            exposure: 1.0 + (elapsed * 0.5).sin() * 0.1, // Subtle exposure variation
            gamma: 2.2,
            time: elapsed,
            _padding: 0.0,
        };
        
        self.queue.write_buffer(&self.camera_buffer, 0, bytemuck::cast_slice(&[camera_uniform]));
        self.queue.write_buffer(&self.light_buffer, 0, bytemuck::cast_slice(&[light_uniform]));
        self.queue.write_buffer(&self.hdr_uniform_buffer, 0, bytemuck::cast_slice(&[hdr_uniforms]));
    }

    fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        let output = self.surface.get_current_texture()?;
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Render Encoder"),
        });

        // First pass: Render to HDR texture
        {
            let mut hdr_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("HDR Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.01, g: 0.005, b: 0.02, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            hdr_pass.set_pipeline(&self.hdr_pipeline);
            hdr_pass.set_bind_group(0, &self.hdr_bind_group, &[]);
            hdr_pass.set_bind_group(1, &self.hdr_bind_group1, &[]);
            hdr_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            hdr_pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            hdr_pass.draw_indexed(0..self.num_indices, 0, 0..1);
        }

        // Second pass: Tone mapping to screen
        {
            let mut tonemap_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Tonemap Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            tonemap_pass.set_pipeline(&self.tonemap_pipeline);
            tonemap_pass.set_bind_group(0, &self.tonemap_bind_group, &[]);
            tonemap_pass.draw(0..3, 0..1); // Fullscreen triangle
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
