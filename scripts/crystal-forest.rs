#!/usr/bin/env rust-script
//! Crystal Forest - Showcases instanced rendering with thousands of unique objects
//! Features: Instance buffers, per-instance data, efficient rendering, transformations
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
            ],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    model_matrix_0: [f32; 4],
    model_matrix_1: [f32; 4],
    model_matrix_2: [f32; 4],
    model_matrix_3: [f32; 4],
    color: [f32; 3],
    scale: f32,
}

impl Instance {
    fn desc<'a>() -> wgpu::VertexBufferLayout<'a> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Instance>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                // Matrix (takes 4 slots)
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 4]>() as wgpu::BufferAddress,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 8]>() as wgpu::BufferAddress,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 12]>() as wgpu::BufferAddress,
                    shader_location: 6,
                    format: wgpu::VertexFormat::Float32x4,
                },
                // Color
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 16]>() as wgpu::BufferAddress,
                    shader_location: 7,
                    format: wgpu::VertexFormat::Float32x3,
                },
                // Scale
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 19]>() as wgpu::BufferAddress,
                    shader_location: 8,
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        }
    }
    
    fn from_transform_and_color(
        position: cgmath::Vector3<f32>,
        rotation: cgmath::Quaternion<f32>,
        scale: f32,
        color: [f32; 3],
    ) -> Self {
        let transform = cgmath::Matrix4::from_translation(position)
            * cgmath::Matrix4::from(rotation)
            * cgmath::Matrix4::from_scale(scale);
        
        Self {
            model_matrix_0: transform.x.into(),
            model_matrix_1: transform.y.into(),
            model_matrix_2: transform.z.into(),
            model_matrix_3: transform.w.into(),
            color,
            scale,
        }
    }
}

// Create a crystal shape (elongated octahedron)
fn create_crystal_geometry() -> (Vec<Vertex>, Vec<u16>) {
    let vertices = vec![
        // Top point
        Vertex { position: [0.0, 1.0, 0.0], normal: [0.0, 1.0, 0.0], color: [1.0, 1.0, 1.0] },
        // Middle ring
        Vertex { position: [0.5, 0.0, 0.0], normal: [1.0, 0.0, 0.0], color: [0.8, 0.9, 1.0] },
        Vertex { position: [0.0, 0.0, 0.5], normal: [0.0, 0.0, 1.0], color: [0.8, 0.9, 1.0] },
        Vertex { position: [-0.5, 0.0, 0.0], normal: [-1.0, 0.0, 0.0], color: [0.8, 0.9, 1.0] },
        Vertex { position: [0.0, 0.0, -0.5], normal: [0.0, 0.0, -1.0], color: [0.8, 0.9, 1.0] },
        // Bottom point
        Vertex { position: [0.0, -1.0, 0.0], normal: [0.0, -1.0, 0.0], color: [0.6, 0.7, 0.9] },
    ];
    
    #[rustfmt::skip]
    let indices = vec![
        // Top pyramid
        0, 1, 2,  0, 2, 3,  0, 3, 4,  0, 4, 1,
        // Bottom pyramid
        5, 2, 1,  5, 3, 2,  5, 4, 3,  5, 1, 4,
    ];
    
    (vertices, indices)
}

// Generate instances for the crystal forest
fn create_instances(num_instances: u32) -> Vec<Instance> {
    let mut instances = Vec::new();
    let grid_size = (num_instances as f32).sqrt() as u32;
    
    for i in 0..num_instances {
        let x_idx = i % grid_size;
        let z_idx = i / grid_size;
        
        // Create a more natural distribution
        let x = (x_idx as f32 - grid_size as f32 * 0.5) * 4.0;
        let z = (z_idx as f32 - grid_size as f32 * 0.5) * 4.0;
        
        // Add some randomness (using simple pseudo-random based on indices)
        let noise_x = ((i * 12345) % 1000) as f32 / 1000.0 - 0.5;
        let noise_z = ((i * 67890) % 1000) as f32 / 1000.0 - 0.5;
        let noise_y = ((i * 11111) % 1000) as f32 / 1000.0 - 0.5;
        
        let position = cgmath::Vector3::new(
            x + noise_x * 2.0,
            noise_y * 0.5,
            z + noise_z * 2.0,
        );
        
        // Random rotation
        let rotation = cgmath::Quaternion::from_axis_angle(
            cgmath::Vector3::unit_y(),
            cgmath::Deg(((i * 54321) % 360) as f32),
        );
        
        // Varied scales
        let scale = 0.3 + ((i * 98765) % 1000) as f32 / 1000.0 * 1.2;
        
        // Crystal colors
        let hue = (i as f32 / num_instances as f32) * 6.28;
        let color = [
            (hue.sin() * 0.3 + 0.7).max(0.3),
            (hue.cos() * 0.3 + 0.8).max(0.5),
            ((hue + 2.0).sin() * 0.2 + 0.9).max(0.7),
        ];
        
        instances.push(Instance::from_transform_and_color(
            position, rotation, scale, color
        ));
    }
    
    instances
}

const VERTEX_SHADER: &str = r#"
struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
}

struct InstanceInput {
    @location(3) model_matrix_0: vec4<f32>,
    @location(4) model_matrix_1: vec4<f32>,
    @location(5) model_matrix_2: vec4<f32>,
    @location(6) model_matrix_3: vec4<f32>,
    @location(7) instance_color: vec3<f32>,
    @location(8) scale: f32,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
}

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_pos: vec3<f32>,
    time: f32,
}

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

@vertex
fn vs_main(model: VertexInput, instance: InstanceInput) -> VertexOutput {
    let model_matrix = mat4x4<f32>(
        instance.model_matrix_0,
        instance.model_matrix_1,
        instance.model_matrix_2,
        instance.model_matrix_3,
    );
    
    // Add time-based animation
    let time_offset = camera.time + length(instance.model_matrix_3.xyz) * 0.1;
    let bob = sin(time_offset * 2.0) * 0.1 * instance.scale;
    let rotation_y = sin(time_offset * 0.8) * 0.2;
    
    // Create animation transform
    let rotation_matrix = mat3x3<f32>(
        vec3<f32>(cos(rotation_y), 0.0, sin(rotation_y)),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(-sin(rotation_y), 0.0, cos(rotation_y))
    );
    
    var animated_pos = model.position;
    animated_pos = rotation_matrix * animated_pos;
    animated_pos.y += bob;
    
    let world_pos = model_matrix * vec4<f32>(animated_pos, 1.0);
    
    var out: VertexOutput;
    out.clip_position = camera.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    
    // Mix vertex color with instance color
    out.color = mix(model.color, instance.instance_color, 0.7);
    
    // Transform normal to world space
    let normal_matrix = mat3x3<f32>(
        model_matrix[0].xyz,
        model_matrix[1].xyz,
        model_matrix[2].xyz
    );
    out.normal = normalize(rotation_matrix * normal_matrix * model.normal);
    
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
    @location(2) world_pos: vec3<f32>
) -> @location(0) vec4<f32> {
    // Simple lighting
    let light_dir = normalize(vec3<f32>(1.0, 2.0, 1.0));
    let light_color = vec3<f32>(1.0, 0.95, 0.8);
    let ambient = vec3<f32>(0.3, 0.4, 0.6);
    
    // Diffuse lighting
    let ndotl = max(dot(normal, light_dir), 0.0);
    let diffuse = light_color * ndotl;
    
    // Crystal refraction effect
    let view_dir = normalize(camera.view_pos - world_pos);
    let fresnel = 1.0 - max(dot(normal, view_dir), 0.0);
    
    // Add sparkle based on time and position
    let sparkle = sin(camera.time * 4.0 + world_pos.x * 10.0) * 
                  sin(camera.time * 3.0 + world_pos.z * 8.0) * 
                  fresnel * 0.3;
    
    let final_color = color * (ambient + diffuse) + vec3<f32>(sparkle + fresnel * 0.2);
    
    // Add transparency based on fresnel
    let alpha = 0.8 + fresnel * 0.2;
    
    return vec4<f32>(final_color, alpha);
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
    instance_buffer: wgpu::Buffer,
    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    num_indices: u32,
    num_instances: u32,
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

        // Create geometry
        let (vertices, indices) = create_crystal_geometry();
        let num_indices = indices.len() as u32;
        
        // Create instances
        let instances = create_instances(1000);
        let num_instances = instances.len() as u32;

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

        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Instance Buffer"),
            size: (instances.len() * std::mem::size_of::<Instance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        {
            let mut buffer_view = instance_buffer.slice(..).get_mapped_range_mut();
            buffer_view.copy_from_slice(bytemuck::cast_slice(&instances));
        }
        instance_buffer.unmap();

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
                buffers: &[Vertex::desc(), Instance::desc()],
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
            surface, device, queue, config, size,
            render_pipeline, vertex_buffer, index_buffer, instance_buffer,
            camera_buffer, camera_bind_group, num_indices, num_instances,
            start_time: Instant::now(), window,
        })
    }

    fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.size = new_size;
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    fn update(&mut self) {
        let elapsed = self.start_time.elapsed().as_secs_f32();
        let aspect = self.size.width as f32 / self.size.height as f32;
        
        // Create camera matrices
        let view_pos = cgmath::Point3::new(
            (elapsed * 0.5).cos() * 15.0,
            8.0,
            (elapsed * 0.5).sin() * 15.0,
        );
        let view = cgmath::Matrix4::look_at_rh(
            view_pos,
            cgmath::Point3::new(0.0, 0.0, 0.0),
            cgmath::Vector3::unit_y(),
        );
        let proj = cgmath::perspective(cgmath::Deg(45.0), aspect, 0.1, 100.0);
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
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.1, g: 0.1, b: 0.2, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            render_pass.set_pipeline(&self.render_pipeline);
            render_pass.set_bind_group(0, &self.camera_bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            render_pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
            render_pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            render_pass.draw_indexed(0..self.num_indices, 0, 0..self.num_instances);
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