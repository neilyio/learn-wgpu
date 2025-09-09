#!/usr/bin/env rust-script
//! Ocean Depths - Showcases depth testing, depth buffers, and layered rendering
//! Features: Depth testing, depth buffer creation, z-sorting, underwater effects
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
    color: [f32; 3],
    depth_factor: f32,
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
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 9]>() as wgpu::BufferAddress,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        }
    }
}

// Create multiple layers of ocean geometry
fn create_ocean_layers() -> (Vec<Vertex>, Vec<u16>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    
    let layers = 8;
    let grid_size = 16;
    
    for layer in 0..layers {
        let depth = layer as f32 * -2.0;
        let layer_color = [
            0.1 + layer as f32 * 0.05, // Red increases with depth
            0.3 + layer as f32 * 0.02, // Green increases slightly
            0.8 - layer as f32 * 0.05, // Blue decreases with depth
        ];
        
        let base_vertex_index = vertices.len() as u16;
        
        // Create a wavy grid for each layer
        for z in 0..grid_size {
            for x in 0..grid_size {
                let fx = (x as f32 / (grid_size - 1) as f32 - 0.5) * 10.0;
                let fz = (z as f32 / (grid_size - 1) as f32 - 0.5) * 10.0;
                
                // Different wave patterns for each layer
                let wave_offset = layer as f32 * 0.5;
                let fy = depth + 
                    (fx * 0.3 + wave_offset).sin() * 0.3 +
                    (fz * 0.4 + wave_offset).cos() * 0.2;
                
                // Normal calculation (simplified)
                let normal = [0.0, 1.0, 0.0]; // Will be calculated properly in shader
                
                vertices.push(Vertex {
                    position: [fx, fy, fz],
                    normal,
                    color: layer_color,
                    depth_factor: layer as f32,
                });
                
                // Create triangles
                if x < grid_size - 1 && z < grid_size - 1 {
                    let i00 = base_vertex_index + z * grid_size + x;
                    let i10 = base_vertex_index + z * grid_size + (x + 1);
                    let i01 = base_vertex_index + (z + 1) * grid_size + x;
                    let i11 = base_vertex_index + (z + 1) * grid_size + (x + 1);
                    
                    // Two triangles per quad
                    indices.extend_from_slice(&[i00, i10, i11, i11, i01, i00]);
                }
            }
        }
    }
    
    // Add some floating objects at different depths
    add_floating_objects(&mut vertices, &mut indices);
    
    (vertices, indices)
}

fn add_floating_objects(vertices: &mut Vec<Vertex>, indices: &mut Vec<u16>) {
    let objects = [
        // Floating spheres/bubbles at different depths
        ([0.0, -1.0, 2.0], 0.3, [0.8, 0.9, 1.0]), // Near surface
        ([2.0, -3.0, -1.0], 0.4, [0.6, 0.8, 0.9]),
        ([-1.5, -5.0, 1.5], 0.5, [0.4, 0.7, 0.8]),
        ([1.0, -7.0, -2.0], 0.6, [0.3, 0.6, 0.7]),
        ([-2.0, -9.0, 0.5], 0.4, [0.2, 0.5, 0.6]),
        ([0.5, -11.0, -1.5], 0.7, [0.1, 0.4, 0.5]),
    ];
    
    for (position, radius, color) in &objects {
        let base_idx = vertices.len() as u16;
        create_sphere(vertices, indices, *position, *radius, *color, base_idx);
    }
}

fn create_sphere(
    vertices: &mut Vec<Vertex>, 
    indices: &mut Vec<u16>, 
    center: [f32; 3], 
    radius: f32, 
    color: [f32; 3],
    base_idx: u16
) {
    let rings = 8;
    let sectors = 12;
    
    for ring in 0..=rings {
        let theta = std::f32::consts::PI * ring as f32 / rings as f32;
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();
        
        for sector in 0..=sectors {
            let phi = 2.0 * std::f32::consts::PI * sector as f32 / sectors as f32;
            let sin_phi = phi.sin();
            let cos_phi = phi.cos();
            
            let x = sin_theta * cos_phi;
            let y = cos_theta;
            let z = sin_theta * sin_phi;
            
            vertices.push(Vertex {
                position: [
                    center[0] + radius * x,
                    center[1] + radius * y,
                    center[2] + radius * z,
                ],
                normal: [x, y, z],
                color: color,
                depth_factor: (-center[1] / 2.0).max(0.0), // Depth factor based on y position
            });
        }
    }
    
    // Generate indices for sphere
    for ring in 0..rings {
        for sector in 0..sectors {
            let current_row = base_idx + ring * (sectors + 1);
            let next_row = base_idx + (ring + 1) * (sectors + 1);
            
            let i0 = current_row + sector;
            let i1 = next_row + sector;
            let i2 = next_row + (sector + 1);
            let i3 = current_row + (sector + 1);
            
            indices.extend_from_slice(&[i0, i1, i2, i2, i3, i0]);
        }
    }
}

const VERTEX_SHADER: &str = r#"
struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) depth_factor: f32,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) depth_factor: f32,
    @location(4) view_depth: f32,
}

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_pos: vec3<f32>,
    time: f32,
}

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@vertex
fn vs_main(model: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    
    let time = camera.time;
    var world_pos = model.position;
    
    // Add wave animation based on depth
    let wave_intensity = 1.0 - model.depth_factor * 0.1;
    world_pos.y += sin(time * 2.0 + world_pos.x * 0.5) * 0.2 * wave_intensity;
    world_pos.y += cos(time * 1.5 + world_pos.z * 0.3) * 0.15 * wave_intensity;
    
    // Add current effects for floating objects
    if model.depth_factor > 7.0 {
        world_pos.x += sin(time * 0.8 + model.depth_factor) * 0.3;
        world_pos.z += cos(time * 0.6 + model.depth_factor) * 0.2;
    }
    
    out.clip_position = camera.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.color = model.color;
    out.normal = model.normal;
    out.depth_factor = model.depth_factor;
    
    // Calculate view-space depth for underwater effects
    let view_pos = (camera.view_proj * vec4<f32>(world_pos, 1.0)).z;
    out.view_depth = view_pos;
    
    return out;
}
"#;

const FRAGMENT_SHADER: &str = r#"
struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_pos: vec3<f32>,
    time: f32,
}

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@fragment
fn fs_main(
    @location(0) color: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) depth_factor: f32,
    @location(4) view_depth: f32
) -> @location(0) vec4<f32> {
    // Underwater lighting
    let light_dir = normalize(vec3<f32>(0.3, 1.0, 0.2));
    let view_dir = normalize(camera.view_pos - world_pos);
    
    // Depth-based attenuation
    let depth_atten = exp(-abs(world_pos.y) * 0.1);
    
    // Caustic patterns (animated light patterns on the ocean floor)
    let caustic_uv = world_pos.xz * 0.5 + camera.time * 0.1;
    let caustics = sin(caustic_uv.x * 8.0) * sin(caustic_uv.y * 6.0) * 
                   sin((caustic_uv.x + caustic_uv.y) * 4.0 + camera.time * 2.0);
    let caustic_intensity = max(caustics, 0.0) * depth_atten * 0.3;
    
    // Underwater color shift (more blue with depth)
    let depth_blue_shift = vec3<f32>(
        1.0 - depth_factor * 0.08,
        1.0 - depth_factor * 0.04,
        1.0 + depth_factor * 0.02
    );
    
    // Basic lighting
    let ndotl = max(dot(normal, light_dir), 0.0);
    let ambient = vec3<f32>(0.2, 0.3, 0.6) * depth_atten;
    let diffuse = vec3<f32>(0.4, 0.6, 0.8) * ndotl * depth_atten;
    
    // Add volumetric scattering effect
    let scatter = pow(max(dot(view_dir, light_dir), 0.0), 4.0) * depth_atten * 0.2;
    
    // Underwater particle effects
    let particle_noise = sin(world_pos.x * 20.0 + camera.time * 3.0) * 
                        sin(world_pos.y * 15.0 + camera.time * 2.0) *
                        sin(world_pos.z * 25.0 + camera.time * 4.0);
    let particles = max(particle_noise * particle_noise * particle_noise, 0.0) * 0.1;
    
    let final_color = color * depth_blue_shift * (ambient + diffuse) + 
                     vec3<f32>(caustic_intensity) +
                     vec3<f32>(scatter) +
                     vec3<f32>(particles);
    
    // Depth fog for underwater effect
    let fog_factor = 1.0 - exp(-abs(view_depth) * 0.02);
    let fog_color = vec3<f32>(0.1, 0.2, 0.4);
    let final_with_fog = mix(final_color, fog_color, fog_factor);
    
    // Alpha based on depth and object type
    var alpha = 0.8;
    if depth_factor < 1.0 {
        alpha = 0.6; // Water layers are more transparent
    }
    alpha *= depth_atten;
    
    return vec4<f32>(final_with_fog, alpha);
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    view_pos: [f32; 3],
    time: f32,
}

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
    camera_bind_group: wgpu::BindGroup,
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
        let (vertices, indices) = create_ocean_layers();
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

        let camera_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Camera Bind Group Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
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
            bind_group_layouts: &[&camera_bind_group_layout],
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
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None, // Allow both sides for water layers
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
            camera_buffer, camera_bind_group,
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
        
        // Camera moves in a circular pattern, diving and surfacing
        let view_pos = cgmath::Point3::new(
            (elapsed * 0.3).cos() * 8.0,
            (elapsed * 0.2).sin() * 3.0 - 2.0, // Dives underwater
            (elapsed * 0.3).sin() * 8.0,
        );
        
        let target = cgmath::Point3::new(0.0, -5.0, 0.0); // Look towards the depths
        
        let view = cgmath::Matrix4::look_at_rh(
            view_pos,
            target,
            cgmath::Vector3::unit_y(),
        );
        let proj = cgmath::perspective(cgmath::Deg(60.0), aspect, 0.1, 50.0);
        let view_proj = proj * view;
        
        let camera_uniform = CameraUniform {
            view_proj: view_proj.into(),
            view_pos: view_pos.to_vec().into(),
            time: elapsed,
        };
        
        self.queue.write_buffer(&self.camera_buffer, 0, bytemuck::cast_slice(&[camera_uniform]));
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
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.02, g: 0.1, b: 0.3, a: 1.0 }),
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