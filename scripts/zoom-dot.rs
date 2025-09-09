#!/usr/bin/env rust-script
//! Zoom Dot - Demonstrates scroll-to-zoom functionality on a dot
//! Features: Mouse scroll handling, uniform buffer for zoom level, dynamic dot scaling
//!
//! ```cargo
//! [dependencies]
//! wgpu = "22.0"
//! winit = "0.30"
//! anyhow = "1.0"
//! bytemuck = { version = "1.4", features = [ "derive" ] }
//! pollster = "0.3"
//! env_logger = "0.11"
//! ```

use winit::{
    application::ApplicationHandler,
    event::*,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{Key, NamedKey, ModifiersState},
    window::{Window, WindowId},
};

// Background grid shaders
const GRID_VERTEX_SHADER: &str = r#"
struct Uniforms {
    zoom: f32,
    aspect_ratio: f32,
    offset_x: f32,
    offset_y: f32,
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_pos: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    // Full screen quad
    var positions = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0,  1.0)
    );

    let pos = positions[vertex_index];

    var output: VertexOutput;
    output.position = vec4<f32>(pos, 0.0, 1.0);
    // Pass world coordinates adjusted for pan offset
    output.world_pos = vec2<f32>(
        (pos.x - uniforms.offset_x) * uniforms.aspect_ratio / uniforms.zoom,
        (pos.y - uniforms.offset_y) / uniforms.zoom
    );
    return output;
}
"#;

const GRID_FRAGMENT_SHADER: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_pos: vec2<f32>,
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // Grid spacing in world units
    let grid_size = 0.1;

    // Calculate grid coordinates
    let grid_x = input.world_pos.x / grid_size;
    let grid_y = input.world_pos.y / grid_size;

    // Get fractional parts for distance to nearest grid point
    let fx = fract(grid_x);
    let fy = fract(grid_y);

    // Distance to nearest grid point (0 at grid intersections, 0.5 at cell centers)
    let dist_x = min(fx, 1.0 - fx);
    let dist_y = min(fy, 1.0 - fy);
    let dist = min(dist_x, dist_y);

    // Create dots at grid intersections
    let dot_radius = 0.015; // Radius of dots in grid units
    let dot_dist = length(vec2<f32>(dist_x, dist_y)) * grid_size;

    // Anti-aliased dots
    let fw = fwidth(dot_dist);
    let alpha = 1.0 - smoothstep(dot_radius - fw, dot_radius + fw, dot_dist);

    // Faint gray dots
    let color = vec3<f32>(0.5, 0.5, 0.5);
    return vec4<f32>(color, alpha * 0.2); // Very faint
}
"#;

// Circle shaders
const VERTEX_SHADER: &str = r#"
struct Uniforms {
    zoom: f32,
    aspect_ratio: f32,
    offset_x: f32,
    offset_y: f32,
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    // Create a quad that covers the circle area
    // UV coordinates from -1 to 1
    var positions = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0,  1.0)
    );

    let pos = positions[vertex_index];

    // Scale the quad to match our desired circle size
    let base_radius = 0.1;
    let radius = base_radius * uniforms.zoom;

    var clip_pos = vec2<f32>(
        pos.x * radius / uniforms.aspect_ratio + uniforms.offset_x,
        pos.y * radius + uniforms.offset_y
    );

    var output: VertexOutput;
    output.clip_position = vec4<f32>(clip_pos, 0.0, 1.0);
    output.uv = pos; // Pass UV coordinates for circle calculation in fragment shader
    return output;
}
"#;

const FRAGMENT_SHADER: &str = r#"
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // Calculate distance from center (UV coords are -1 to 1)
    // At the center, dist = 0. At the corners, dist = sqrt(2) ≈ 1.414
    let dist = length(input.uv);

    // ANTI-ALIASING MAGIC:
    // fwidth(dist) calculates how fast 'dist' changes between adjacent pixels
    // This is the screen-space derivative: |dFdx(dist)| + |dFdy(dist)|
    //
    // Near the circle edge:
    // - If the circle edge crosses through a pixel, fwidth ≈ 1 pixel width
    // - This automatically adapts to any zoom level or screen resolution
    //
    // For a zoomed-out tiny circle: fwidth is large (edge changes quickly)
    // For a zoomed-in huge circle: fwidth is small (edge changes slowly)
    let fw = fwidth(dist);

    // SMOOTHSTEP creates the smooth transition:
    // - When dist < (1.0 - fw): fully inside circle, alpha = 1
    // - When dist > (1.0 + fw): fully outside circle, alpha = 0
    // - When (1.0 - fw) < dist < (1.0 + fw): smooth gradient, alpha = 0 to 1
    //
    // The transition zone is exactly 2*fw wide (typically ~1-2 pixels)
    // This creates a perfect anti-aliased edge at any zoom level
    let alpha = 1.0 - smoothstep(1.0 - fw, 1.0 + fw, dist);

    // Discard fully transparent pixels for performance
    // GPU can skip further processing for these fragments
    if (alpha < 0.001) {
        discard;
    }

    // Circle color with alpha for smooth edges
    let color = vec3<f32>(0.9, 0.3, 0.6);
    return vec4<f32>(color, alpha);
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    zoom: f32,
    aspect_ratio: f32,
    offset_x: f32,
    offset_y: f32,
}

struct State {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: winit::dpi::PhysicalSize<u32>,
    render_pipeline: wgpu::RenderPipeline,
    grid_pipeline: wgpu::RenderPipeline,
    window: &'static Window,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    zoom_level: f32,
    zoom_velocity: f32,
    // Pan state
    pan_offset: (f32, f32),
    pan_velocity: (f32, f32),
    is_dragging: bool,
    drag_start: Option<(f32, f32)>,
    drag_start_offset: (f32, f32),
    // Modifier state
    modifiers: ModifiersState,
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

        // Grid shaders
        let grid_vertex_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Grid Vertex Shader"),
            source: wgpu::ShaderSource::Wgsl(GRID_VERTEX_SHADER.into()),
        });

        let grid_fragment_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Grid Fragment Shader"),
            source: wgpu::ShaderSource::Wgsl(GRID_FRAGMENT_SHADER.into()),
        });

        // Circle shaders
        let vertex_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Vertex Shader"),
            source: wgpu::ShaderSource::Wgsl(VERTEX_SHADER.into()),
        });

        let fragment_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fragment Shader"),
            source: wgpu::ShaderSource::Wgsl(FRAGMENT_SHADER.into()),
        });

        let zoom_level = 1.0;
        let aspect_ratio = size.width as f32 / size.height as f32;
        let uniforms = Uniforms {
            zoom: zoom_level,
            aspect_ratio,
            offset_x: 0.0,
            offset_y: 0.0,
        };

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Uniform Buffer"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        queue.write_buffer(&uniform_buffer, 0, bytemuck::cast_slice(&[uniforms]));

        let uniform_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Uniform Bind Group Layout"),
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

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Uniform Bind Group"),
            layout: &uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Pipeline Layout"),
            bind_group_layouts: &[&uniform_bind_group_layout],
            push_constant_ranges: &[],
        });

        // Grid pipeline
        let grid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Grid Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &grid_vertex_shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &grid_fragment_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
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
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        // Circle pipeline
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Render Pipeline"),
            layout: Some(&pipeline_layout),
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
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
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
            size,
            render_pipeline,
            grid_pipeline,
            window,
            uniform_buffer,
            uniform_bind_group,
            zoom_level,
            zoom_velocity: 0.0,
            pan_offset: (0.0, 0.0),
            pan_velocity: (0.0, 0.0),
            is_dragging: false,
            drag_start: None,
            drag_start_offset: (0.0, 0.0),
            modifiers: ModifiersState::empty(),
        })
    }

    fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.size = new_size;
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);
            self.update_uniforms();
        }
    }

    fn update_uniforms(&self) {
        let aspect_ratio = self.size.width as f32 / self.size.height as f32;
        let uniforms = Uniforms {
            zoom: self.zoom_level,
            aspect_ratio,
            offset_x: self.pan_offset.0,
            offset_y: self.pan_offset.1,
        };
        self.queue.write_buffer(&self.uniform_buffer, 0, bytemuck::cast_slice(&[uniforms]));
    }

    fn handle_scroll(&mut self, delta: MouseScrollDelta) {
        // Check if we should pan instead of zoom (when Shift is held)
        if self.modifiers.shift_key() {
            // Pan mode
            const PAN_SENSITIVITY: f32 = 0.005;

            let (dx, dy) = match delta {
                MouseScrollDelta::LineDelta(x, y) => (x * 0.1, y * 0.1),
                MouseScrollDelta::PixelDelta(pos) => {
                    (pos.x as f32 * PAN_SENSITIVITY, -pos.y as f32 * PAN_SENSITIVITY)
                }
            };

            self.pan_offset.0 += dx;
            self.pan_offset.1 += dy;

            // Clear any elastic velocity when manually panning
            self.pan_velocity = (0.0, 0.0);

            self.update_uniforms();
        } else {
            // Zoom mode (default)
            const TRACKPAD_SENSITIVITY: f32 = 0.002;
            const WHEEL_SENSITIVITY: f32 = 0.02;

            let scroll_input = match delta {
                MouseScrollDelta::LineDelta(_, y) => {
                    self.zoom_velocity = 0.0;
                    y * WHEEL_SENSITIVITY
                },
                MouseScrollDelta::PixelDelta(pos) => {
                    let normalized_delta = (pos.y as f32) * TRACKPAD_SENSITIVITY;
                    self.zoom_velocity += normalized_delta * 0.3;
                    normalized_delta
                }
            };

            let zoom_factor = (2.0_f32).powf(scroll_input);
            self.zoom_level *= zoom_factor;
            self.zoom_level = self.zoom_level.clamp(0.1, 100.0);

            self.update_uniforms();
        }
    }

    fn handle_mouse_input(&mut self, state: ElementState, button: MouseButton) {
        if button == MouseButton::Left {
            match state {
                ElementState::Pressed => {
                    self.is_dragging = true;
                    self.drag_start_offset = self.pan_offset;
                },
                ElementState::Released => {
                    self.is_dragging = false;
                    self.drag_start = None;

                    // When released, add minimal initial velocity for smooth transition
                    // The spring force will handle the return
                    self.pan_velocity.0 = -self.pan_offset.0 * 0.5;
                    self.pan_velocity.1 = -self.pan_offset.1 * 0.5;
                },
            }
        }
    }

    fn handle_mouse_motion(&mut self, position: winit::dpi::PhysicalPosition<f64>) {
        let norm_x = (position.x as f32 / self.size.width as f32) * 2.0 - 1.0;
        let norm_y = -((position.y as f32 / self.size.height as f32) * 2.0 - 1.0);

        if self.is_dragging {
            if let Some((start_x, start_y)) = self.drag_start {
                // Calculate drag delta in normalized coordinates
                let delta_x = norm_x - start_x;
                let delta_y = norm_y - start_y;

                self.pan_offset.0 = self.drag_start_offset.0 + delta_x;
                self.pan_offset.1 = self.drag_start_offset.1 + delta_y;

                // Clear velocity while dragging
                self.pan_velocity = (0.0, 0.0);

                self.update_uniforms();
            } else {
                self.drag_start = Some((norm_x, norm_y));
            }
        }
    }

    fn update_physics(&mut self) {
        const MIN_VELOCITY: f32 = 0.001;
        const ZOOM_FRICTION: f32 = 0.92;
        const SPRING_STRENGTH: f32 = 0.05;  // Gentler pull back to center
        const PAN_FRICTION: f32 = 0.75;     // More damping to reduce oscillation

        // Apply zoom inertia
        if self.zoom_velocity.abs() > MIN_VELOCITY {
            let zoom_factor = (2.0_f32).powf(self.zoom_velocity);
            self.zoom_level *= zoom_factor;
            self.zoom_level = self.zoom_level.clamp(0.1, 100.0);

            self.zoom_velocity *= ZOOM_FRICTION;

            if self.zoom_velocity.abs() <= MIN_VELOCITY {
                self.zoom_velocity = 0.0;
            }
        }

        // Apply elastic recentering when not dragging
        if !self.is_dragging {
            // Spring force pulls back to center
            let spring_force_x = -self.pan_offset.0 * SPRING_STRENGTH;
            let spring_force_y = -self.pan_offset.1 * SPRING_STRENGTH;

            // Update velocity with spring force
            self.pan_velocity.0 += spring_force_x;
            self.pan_velocity.1 += spring_force_y;

            // Apply friction to velocity
            self.pan_velocity.0 *= PAN_FRICTION;
            self.pan_velocity.1 *= PAN_FRICTION;

            // Update position based on velocity
            self.pan_offset.0 += self.pan_velocity.0;
            self.pan_offset.1 += self.pan_velocity.1;

            // Stop when close enough to center and velocity is low
            let distance = (self.pan_offset.0.powi(2) + self.pan_offset.1.powi(2)).sqrt();
            let velocity = (self.pan_velocity.0.powi(2) + self.pan_velocity.1.powi(2)).sqrt();

            if distance < 0.001 && velocity < MIN_VELOCITY {
                self.pan_offset = (0.0, 0.0);
                self.pan_velocity = (0.0, 0.0);
            }
        }

        self.update_uniforms();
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
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.05, g: 0.05, b: 0.1, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            // Draw grid first (background layer)
            render_pass.set_pipeline(&self.grid_pipeline);
            render_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
            render_pass.draw(0..4, 0..1);

            // Draw circle on top
            render_pass.set_pipeline(&self.render_pipeline);
            render_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
            render_pass.draw(0..4, 0..1);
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
            .with_inner_size(winit::dpi::LogicalSize::new(800.0, 600.0));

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
            WindowEvent::ModifiersChanged(new_modifiers) => {
                state.modifiers = new_modifiers.state();
            }
            WindowEvent::CloseRequested | WindowEvent::KeyboardInput {
                event: KeyEvent {
                    logical_key: Key::Named(NamedKey::Escape),
                    state: ElementState::Pressed,
                    ..
                },
                ..
            } => event_loop.exit(),
            WindowEvent::Resized(physical_size) => state.resize(physical_size),
            WindowEvent::MouseInput { state: button_state, button, .. } => {
                state.handle_mouse_input(button_state, button);
                state.window.request_redraw();
            }
            WindowEvent::CursorMoved { position, .. } => {
                state.handle_mouse_motion(position);
                if state.is_dragging {
                    state.window.request_redraw();
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                state.handle_scroll(delta);
                state.window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                state.update_physics();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    pub fn test_uniforms_size() {
        assert_eq!(std::mem::size_of::<Uniforms>(), 16);
        assert_eq!(std::mem::size_of::<Uniforms>() % 16, 0);
    }

    #[test]
    pub fn test_zoom_clamping() {
        let mut zoom = 1.0f32;

        // Test zoom in
        zoom *= 1.5;
        zoom = zoom.clamp(0.1, 10.0);
        assert!(zoom > 1.0 && zoom <= 10.0);

        // Test zoom out
        zoom = 0.05;
        zoom = zoom.clamp(0.1, 10.0);
        assert_eq!(zoom, 0.1);

        // Test max zoom
        zoom = 15.0;
        zoom = zoom.clamp(0.1, 10.0);
        assert_eq!(zoom, 10.0);
    }

    #[test]
    pub fn test_aspect_ratio_calculation() {
        let width = 1920.0f32;
        let height = 1080.0f32;
        let aspect = width / height;
        assert!((aspect - 1.777).abs() < 0.01);
    }
}
