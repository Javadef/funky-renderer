mod gltf_loader;
mod gltf_renderer;
mod multithreading;
mod renderer;
mod shadow_pass;
mod depth_prepass;

use glam;
use renderer::{FrameConstants, PushConstants, VulkanRenderer, MAX_FRAMES_IN_FLIGHT};
use gltf_renderer::GltfRenderer;
use multithreading::MultiThreadedRenderer;
use shadow_pass::CASCADE_COUNT;

use ash::vk;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

// ---------------------------------------------------------------------------
// Free-fly camera
// ---------------------------------------------------------------------------

struct Camera {
    position: glam::Vec3,
    yaw: f32,
    pitch: f32,
    speed: f32,
    sensitivity: f32,
}

impl Camera {
    fn new(position: glam::Vec3, yaw: f32, pitch: f32) -> Self {
        Self {
            position,
            yaw,
            pitch,
            speed: 3.0,
            sensitivity: 0.003,
        }
    }

    fn front(&self) -> glam::Vec3 {
        glam::Vec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.sin() * self.pitch.cos(),
        )
        .normalize()
    }

    fn right(&self) -> glam::Vec3 {
        self.front().cross(glam::Vec3::Y).normalize()
    }

    fn view_matrix(&self) -> glam::Mat4 {
        glam::Mat4::look_at_rh(self.position, self.position + self.front(), glam::Vec3::Y)
    }

    fn update(&mut self, input: &InputState, dt: f32) {
        let speed = if input.sprint { self.speed * 3.0 } else { self.speed };
        let front = self.front();
        let right = self.right();
        if input.forward { self.position += front * speed * dt; }
        if input.backward { self.position -= front * speed * dt; }
        if input.right_key { self.position += right * speed * dt; }
        if input.left { self.position -= right * speed * dt; }
        if input.up { self.position.y += speed * dt; }
        if input.down { self.position.y -= speed * dt; }
    }

    fn process_mouse(&mut self, dx: f64, dy: f64) {
        self.yaw += dx as f32 * self.sensitivity;
        self.pitch -= dy as f32 * self.sensitivity;
        self.pitch = self.pitch.clamp(-89.0_f32.to_radians(), 89.0_f32.to_radians());
    }
}

// ---------------------------------------------------------------------------
// Input state
// ---------------------------------------------------------------------------

#[derive(Default)]
struct InputState {
    forward: bool,
    backward: bool,
    left: bool,
    right_key: bool,
    up: bool,
    down: bool,
    sprint: bool,
    mouse_look: bool,
}

// ---------------------------------------------------------------------------
// Cascade shadow map helpers
// ---------------------------------------------------------------------------

/// Cascade split distances (view-space depth) using practical split scheme.
fn cascade_splits(near: f32, far: f32, lambda: f32) -> [f32; CASCADE_COUNT] {
    let mut splits = [0.0f32; CASCADE_COUNT];
    for i in 0..CASCADE_COUNT {
        let p = (i + 1) as f32 / CASCADE_COUNT as f32;
        let log = near * (far / near).powf(p);
        let uniform = near + (far - near) * p;
        splits[i] = lambda * log + (1.0 - lambda) * uniform;
    }
    splits
}

/// Build a stabilized orthographic light-view-projection matrix for one cascade.
///
/// Key stabilization techniques to eliminate shadow shimmer:
/// 1. **Sphere-based bounds**: Use bounding sphere of the sub-frustum instead of
///    tight AABB. This keeps the ortho box the same size regardless of camera
///    rotation, preventing the cascade from resizing frame-to-frame.
/// 2. **Texel snapping**: Snap the light-space origin to the texel grid so the
///    shadow map doesn't shift by sub-texel amounts when the camera translates.
fn cascade_light_vp(
    inv_view_proj: glam::Mat4,
    light_dir: glam::Vec3,
    ndc_near: f32,
    ndc_far: f32,
) -> glam::Mat4 {
    // 8 corners of the sub-frustum in NDC → world
    let ndc_corners: [(f32, f32); 4] = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let mut world_corners = [glam::Vec3::ZERO; 8];
    for (i, &(x, y)) in ndc_corners.iter().enumerate() {
        let near_h = inv_view_proj * glam::Vec4::new(x, y, ndc_near, 1.0);
        let far_h = inv_view_proj * glam::Vec4::new(x, y, ndc_far, 1.0);
        world_corners[i] = near_h.truncate() / near_h.w;
        world_corners[i + 4] = far_h.truncate() / far_h.w;
    }

    // Frustum center
    let center = world_corners.iter().copied().sum::<glam::Vec3>() / 8.0;

    // ---- Stabilization (1): Bounding sphere for rotation-invariant cascade size ----
    // Instead of a tight AABB (which changes size as the camera rotates), use the
    // radius of the bounding sphere of the sub-frustum. This guarantees the ortho
    // box is always the same size.
    let radius = world_corners
        .iter()
        .map(|c| (*c - center).length())
        .fold(0.0_f32, f32::max);

    // Light view — the eye position doesn't matter for ortho, but we place it
    // far enough back along -light_dir to encompass casters.
    let z_margin = 20.0_f32;
    let light_view = glam::Mat4::look_at_rh(
        center - light_dir * (radius + z_margin),
        center,
        glam::Vec3::Y,
    );

    // ---- Stabilization (2): Texel-snap the light-space origin ----
    // The ortho box is always 2*radius wide/tall.  Compute texel size from that.
    let world_units_per_texel = (radius * 2.0) / shadow_pass::SHADOW_MAP_SIZE as f32;

    // Project center into light view and snap X/Y to the texel grid.
    let center_ls = (light_view * center.extend(1.0)).truncate();
    let snapped_x = (center_ls.x / world_units_per_texel).floor() * world_units_per_texel;
    let snapped_y = (center_ls.y / world_units_per_texel).floor() * world_units_per_texel;

    // Offset = how far the center shifted after snapping
    let snap_offset_x = snapped_x - center_ls.x;
    let snap_offset_y = snapped_y - center_ls.y;

    // Build the ortho projection using the sphere radius (rotation-invariant)
    // Tight depth range maximizes D32 precision for the scene.
    let z_range = radius + z_margin;
    let mut light_proj = glam::Mat4::orthographic_rh(
        -radius, radius, -radius, radius, 0.01, z_range * 2.0,
    );

    // Apply the texel-snap offset to the projection matrix.
    // This shifts the entire projection by the sub-texel delta.
    light_proj.w_axis.x += snap_offset_x * light_proj.x_axis.x;
    light_proj.w_axis.y += snap_offset_y * light_proj.y_axis.y;

    light_proj * light_view
}

/// Convert a linear depth split to NDC z (reverse-depth perspective_rh).
fn depth_to_ndc_rh(depth: f32, near: f32, far: f32) -> f32 {
    // perspective_rh maps z ∈ [near, far] → ndc ∈ [0, 1] (reversed)
    // ndc = (near * far) / (far - depth * (far - near)) / depth ... simplified:
    // For standard (non-reversed) perspective_rh: ndc = (far * (depth - near)) / (depth * (far - near))
    let ndc = (far * (depth - near)) / (depth * (far - near));
    ndc
}

struct App {
    window: Option<Window>,
    renderer: Option<VulkanRenderer>,
    gltf_renderer: Option<GltfRenderer>,
    mt_renderer: Option<MultiThreadedRenderer>,
    camera: Camera,
    input: InputState,
    model_matrix: glam::Mat4,
    has_texture: bool,
    last_frame_time: std::time::Instant,
    frame_count: u64,
    last_fps_time: std::time::Instant,
    total_elapsed_time: f32,
    model_center: glam::Vec3,
    model_scale: f32,
    prev_view_proj: glam::Mat4,
}

impl App {
    fn new() -> Self {
        Self {
            window: None,
            renderer: None,
            gltf_renderer: None,
            mt_renderer: None,
            camera: Camera::new(
                glam::Vec3::new(0.0, 0.5, 3.0),
                -std::f32::consts::FRAC_PI_2,
                -0.15,
            ),
            input: InputState::default(),
            model_matrix: glam::Mat4::IDENTITY,
            has_texture: false,
            last_frame_time: std::time::Instant::now(),
            frame_count: 0,
            last_fps_time: std::time::Instant::now(),
            total_elapsed_time: 0.0,
            model_center: glam::Vec3::ZERO,
            model_scale: 1.0,
            prev_view_proj: glam::Mat4::IDENTITY,
        }
    }

    fn render_frame(&mut self) {
        let renderer = match self.renderer.as_mut() {
            Some(r) => r,
            None => return,
        };
        let gltf = match self.gltf_renderer.as_ref() {
            Some(g) => g,
            None => return,
        };
        let mt = match self.mt_renderer.as_ref() {
            Some(m) => m,
            None => return,
        };

        unsafe {
            let frame = renderer.current_frame;
            let device = &renderer.device;

            // Wait for this frame slot's fence before reusing its semaphores
            device
                .wait_for_fences(&[renderer.in_flight_fences[frame]], true, u64::MAX)
                .unwrap();

            // Acquire swapchain image
            let result = renderer.swapchain_fn.acquire_next_image(
                renderer.swapchain,
                u64::MAX,
                renderer.image_available_semaphores[frame],
                vk::Fence::null(),
            );

            let image_index = match result {
                Ok((index, _)) => index,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    if let Some(win) = &self.window {
                        let size = win.inner_size();
                        let _ = renderer.recreate_swapchain(size.width, size.height);
                        if let Some(gltf) = &mut self.gltf_renderer {
                            let _ = gltf.handle_resize(renderer);
                        }
                    }
                    return;
                }
                Err(e) => panic!("Failed to acquire swapchain image: {:?}", e),
            };

            // If another frame-in-flight is still using this swapchain image, wait for it too
            let image_fence = renderer.images_in_flight[image_index as usize];
            if image_fence != vk::Fence::null() && image_fence != renderer.in_flight_fences[frame] {
                device
                    .wait_for_fences(&[image_fence], true, u64::MAX)
                    .unwrap();
            }
            renderer.images_in_flight[image_index as usize] = renderer.in_flight_fences[frame];

            device
                .reset_fences(&[renderer.in_flight_fences[frame]])
                .unwrap();

            // Update camera and animation
            let now_time = std::time::Instant::now();
            let dt = now_time.duration_since(self.last_frame_time).as_secs_f32().min(0.1);
            self.last_frame_time = now_time;
            self.total_elapsed_time += dt;
            self.camera.update(&self.input, dt);
            
            // Rotate duck around Y axis
            let rotation_speed = 1.0; // radians per second
            let rotation_angle = self.total_elapsed_time * rotation_speed;
            let rotation = glam::Mat4::from_rotation_y(rotation_angle);
            
            // Recompute model matrix with rotation: scale * rotation * translate(-center)
            self.model_matrix = glam::Mat4::from_scale(glam::Vec3::splat(self.model_scale))
                * rotation
                * glam::Mat4::from_translation(-self.model_center);

            let aspect = renderer.swapchain_extent.width as f32
                / renderer.swapchain_extent.height.max(1) as f32;

            let view = self.camera.view_matrix();
            let mut proj = glam::Mat4::perspective_rh(
                45.0_f32.to_radians(),
                aspect,
                0.1,
                100.0,
            );
            proj.y_axis.y *= -1.0;

            let light_dir = glam::Vec3::new(-0.3, -0.8, -0.5).normalize();

            // ---- Compute cascade shadow map matrices ----
            let cam_near = 0.1_f32;
            let cam_far = 100.0_f32;
            let splits = cascade_splits(cam_near, cam_far, 0.75);

            // We need a non-flipped proj for frustum corner computation
            let proj_unflipped = glam::Mat4::perspective_rh(
                45.0_f32.to_radians(), aspect, cam_near, cam_far,
            );
            let vp = proj_unflipped * view;
            let inv_vp = vp.inverse();

            let mut light_view_proj = [glam::Mat4::IDENTITY; CASCADE_COUNT];
            let mut prev_split = cam_near;
            for i in 0..CASCADE_COUNT {
                let near_ndc = depth_to_ndc_rh(prev_split, cam_near, cam_far);
                let far_ndc = depth_to_ndc_rh(splits[i], cam_near, cam_far);
                light_view_proj[i] = cascade_light_vp(inv_vp, light_dir, near_ndc, far_ndc);
                prev_split = splits[i];
            }

            let ubo = FrameConstants {
                view,
                proj,
                camera_pos: self.camera.position.extend(1.0),
                light_dir: (-light_dir).extend(0.0), // negate: shader expects surface-to-light
                light_view_proj,
                cascade_splits: glam::Vec4::new(splits[0], splits[1], splits[2], splits[3]),
                shadow_map_size: glam::vec4(
                    shadow_pass::SHADOW_MAP_SIZE as f32,
                    shadow_pass::SHADOW_MAP_SIZE as f32,
                    1.0 / shadow_pass::SHADOW_MAP_SIZE as f32,
                    1.0 / shadow_pass::SHADOW_MAP_SIZE as f32,
                ),
                shadow_bias: glam::vec4(2.0, 0.002, 0.0, 0.0),
                // x=debug cascades, y=PCSS, z=shadow TAA, w=frame index
                debug_flags: glam::vec4(
                    0.0,                           // debug cascade vis off
                    1.0,                           // PCSS enabled
                    1.0,                           // shadow TAA enabled
                    self.frame_count as f32,       // frame index for temporal jitter
                ),
                prev_view_proj: self.prev_view_proj,
                // x=enabled, y=max distance, z=thickness, w=steps
                // Tiny Glade approach: contact shadows via screen-space ray march
                // handle edge/silhouette detail that shadow maps intentionally skip.
                // Dual linear+point sampling (in raymarch.hlsl) eliminates acne.
                contact_shadow_params: glam::vec4(1.0, 1.0, 0.15, 16.0),
            };

            // Store current VP for next frame's temporal reprojection
            self.prev_view_proj = proj * view;
            gltf.update_ubo(frame, &ubo);

            // Update shadow history ping-pong descriptors for TAA
            gltf.update_shadow_history_descriptors(
                renderer.descriptor_sets[frame],
                gltf.ground_descriptor_sets[frame],
                self.frame_count,
            );

            let push = PushConstants {
                model: self.model_matrix,
                use_texture: if self.has_texture { 1 } else { 0 },
                _pad: [0; 3],
            };

            // Record command buffer
            let cmd = renderer.command_buffers[frame];
            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .unwrap();
            device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();

            // ---- Shadow pass: render depth into cascade layers ----
            if let Some(ref shadow) = gltf.shadow_pass {
                let draw_params = gltf.draw_params();

                // Transition shadow map: READ_ONLY → ATTACHMENT_OPTIMAL for writing
                let barrier_to_write = vk::ImageMemoryBarrier::default()
                    .image(gltf.shadow_image())
                    .old_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                    .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .src_access_mask(vk::AccessFlags::SHADER_READ)
                    .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: CASCADE_COUNT as u32,
                    });
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                    vk::DependencyFlags::empty(),
                    &[], &[], &[barrier_to_write],
                );

                shadow.record(
                    device,
                    cmd,
                    renderer.descriptor_sets[frame],
                    draw_params.vertex_buffer,
                    draw_params.index_buffer,
                    draw_params.indirect_buffer,
                    draw_params.draw_count,
                    self.model_matrix,
                );

                // Transition shadow map: ATTACHMENT_OPTIMAL → READ_ONLY for sampling in main pass
                let barrier_to_read = vk::ImageMemoryBarrier::default()
                    .image(gltf.shadow_image())
                    .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                    .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: CASCADE_COUNT as u32,
                    });
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[], &[], &[barrier_to_read],
                );
            }

            // ---- Depth prepass: full-resolution reciprocal view-depth ----
            if let Some(ref prepass) = gltf.depth_prepass {
                let draw_params = gltf.draw_params();
                prepass.record(
                    device,
                    cmd,
                    renderer.descriptor_sets[frame],
                    draw_params.vertex_buffer,
                    draw_params.index_buffer,
                    draw_params.indirect_buffer,
                    draw_params.draw_count,
                    self.model_matrix,
                );
            }

            // ---- Main render pass ----

            let clear_values = [
                vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.53, 0.68, 0.84, 1.0], // soft sky blue
                    },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                },
            ];

            let rp_info = vk::RenderPassBeginInfo::default()
                .render_pass(renderer.render_pass)
                .framebuffer(renderer.framebuffers[image_index as usize])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: renderer.swapchain_extent,
                })
                .clear_values(&clear_values);

            // Set viewport and scissor
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: renderer.swapchain_extent.width as f32,
                height: renderer.swapchain_extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let scissor = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: renderer.swapchain_extent,
            };

            // Begin render pass and record draws
            let draw_params = gltf.draw_params();

            if draw_params.draw_count < 64 {
                // INLINE path — record directly into primary CB, avoids secondary CB overhead
                device.cmd_begin_render_pass(cmd, &rp_info, vk::SubpassContents::INLINE);

                device.cmd_set_viewport(cmd, 0, &[viewport]);
                device.cmd_set_scissor(cmd, 0, &[scissor]);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, renderer.graphics_pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    renderer.pipeline_layout,
                    0,
                    &[renderer.descriptor_sets[frame]],
                    &[],
                );

                let push_bytes = std::slice::from_raw_parts(
                    &push as *const PushConstants as *const u8,
                    std::mem::size_of::<PushConstants>(),
                );
                device.cmd_push_constants(
                    cmd,
                    renderer.pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    push_bytes,
                );

                device.cmd_bind_vertex_buffers(cmd, 0, &[draw_params.vertex_buffer], &[0]);
                device.cmd_bind_index_buffer(
                    cmd,
                    draw_params.index_buffer,
                    0,
                    vk::IndexType::UINT32,
                );

                let stride = std::mem::size_of::<gltf_renderer::DrawIndexedIndirectCommand>() as u32;

                // Draw model meshes (all except ground)
                device.cmd_draw_indexed_indirect(
                    cmd,
                    draw_params.indirect_buffer,
                    0,
                    gltf.model_draw_count,
                    stride,
                );

                // Draw ground plane with asphalt texture
                if draw_params.draw_count > gltf.model_draw_count {
                    let ground_push = PushConstants {
                        model: self.model_matrix,
                        use_texture: 1,
                        _pad: [0; 3],
                    };
                    let ground_push_bytes = std::slice::from_raw_parts(
                        &ground_push as *const PushConstants as *const u8,
                        std::mem::size_of::<PushConstants>(),
                    );
                    device.cmd_push_constants(
                        cmd,
                        renderer.pipeline_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        ground_push_bytes,
                    );
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        renderer.pipeline_layout,
                        0,
                        &[gltf.ground_descriptor_sets[frame]],
                        &[],
                    );
                    let ground_count = draw_params.draw_count - gltf.model_draw_count;
                    let ground_offset = (gltf.model_draw_count as u64) * (stride as u64);
                    device.cmd_draw_indexed_indirect(
                        cmd,
                        draw_params.indirect_buffer,
                        ground_offset,
                        ground_count,
                        stride,
                    );
                }
            } else {
                // PARALLEL path — secondary command buffers across rayon threads
                device.cmd_begin_render_pass(cmd, &rp_info, vk::SubpassContents::SECONDARY_COMMAND_BUFFERS);

                let secondary_cmds = mt.record_draws(
                    &draw_params,
                    frame,
                    renderer.graphics_pipeline,
                    renderer.pipeline_layout,
                    renderer.render_pass,
                    renderer.framebuffers[image_index as usize],
                    renderer.descriptor_sets[frame],
                    &push,
                    viewport,
                    scissor,
                );

                if !secondary_cmds.is_empty() {
                    device.cmd_execute_commands(cmd, &secondary_cmds);
                }
            }

            device.cmd_end_render_pass(cmd);
            device.end_command_buffer(cmd).unwrap();

            // Submit — signal render_finished indexed by swapchain image (not frame slot)
            let wait_semaphores = [renderer.image_available_semaphores[frame]];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let signal_semaphores = [renderer.render_finished_semaphores[image_index as usize]];

            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&wait_semaphores)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(std::slice::from_ref(&cmd))
                .signal_semaphores(&signal_semaphores);

            device
                .queue_submit(
                    renderer.graphics_queue,
                    &[submit],
                    renderer.in_flight_fences[frame],
                )
                .unwrap();

            // Present
            let swapchains = [renderer.swapchain];
            let image_indices = [image_index];
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&signal_semaphores)
                .swapchains(&swapchains)
                .image_indices(&image_indices);

            let present_result = renderer
                .swapchain_fn
                .queue_present(renderer.present_queue, &present_info);

            if matches!(
                present_result,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Ok(true)
            ) || renderer.framebuffer_resized
            {
                if let Some(win) = &self.window {
                    let size = win.inner_size();
                    let _ = renderer.recreate_swapchain(size.width, size.height);
                    if let Some(gltf) = &mut self.gltf_renderer {
                        let _ = gltf.handle_resize(renderer);
                    }
                }
            }

            renderer.current_frame = (frame + 1) % MAX_FRAMES_IN_FLIGHT;
        }

        // FPS counter
        self.frame_count += 1;
        let now = std::time::Instant::now();
        let dt = now.duration_since(self.last_fps_time).as_secs_f64();
        if dt >= 1.0 {
            let fps = self.frame_count as f64 / dt;
            if let Some(win) = &self.window {
                win.set_title(&format!("Funky Renderer — {:.0} FPS", fps));
            }
            self.frame_count = 0;
            self.last_fps_time = now;
        }
    }

    /// Build a GltfRenderer from a model, adding ground plane.
    /// Returns (renderer, center, scale).
    fn build_renderer(
        vk_renderer: &VulkanRenderer,
        mut model: gltf_loader::GltfModel,
    ) -> (GltfRenderer, glam::Vec3, f32) {
        // Add a ground plane mesh so shadows have a receiver surface
        {
            let y = model.bounds.min[1] - 0.01;
            let half = 500.0;
            let meters_per_tile = 20.0;
            let tile = half * 2.0 / meters_per_tile;
            let ground_verts = vec![
                gltf_loader::Vertex { pos: [-half, y, -half], color: [1.0, 1.0, 1.0], normal: [0.0, 1.0, 0.0], tex_coord: [0.0,  0.0 ] },
                gltf_loader::Vertex { pos: [ half, y, -half], color: [1.0, 1.0, 1.0], normal: [0.0, 1.0, 0.0], tex_coord: [tile, 0.0 ] },
                gltf_loader::Vertex { pos: [ half, y,  half], color: [1.0, 1.0, 1.0], normal: [0.0, 1.0, 0.0], tex_coord: [tile, tile] },
                gltf_loader::Vertex { pos: [-half, y,  half], color: [1.0, 1.0, 1.0], normal: [0.0, 1.0, 0.0], tex_coord: [0.0,  tile] },
            ];
            let ground_indices = vec![0, 2, 1, 0, 3, 2];
            model.meshes.push(gltf_loader::Mesh { vertices: ground_verts, indices: ground_indices });
        }

        // Load asphalt ground texture
        let ground_tex = {
            let asphalt_path = "models/asphalt/textures/asphalt_02_diff_4k.jpg";
            println!("Loading ground texture: {}", asphalt_path);
            let img = image::open(asphalt_path)
                .expect("Failed to load asphalt texture")
                .to_rgba8();
            let (w, h) = img.dimensions();
            println!("  Ground texture: {}x{}", w, h);
            gltf_loader::ImageData {
                pixels: img.into_raw(),
                width: w,
                height: h,
            }
        };

        let gltf = unsafe {
            GltfRenderer::new(vk_renderer, &model.meshes, model.images.first(), Some(&ground_tex))
                .expect("Failed to create GltfRenderer")
        };

        let center = glam::Vec3::new(
            (model.bounds.min[0] + model.bounds.max[0]) * 0.5,
            (model.bounds.min[1] + model.bounds.max[1]) * 0.5,
            (model.bounds.min[2] + model.bounds.max[2]) * 0.5,
        );
        let extent = glam::Vec3::new(
            model.bounds.max[0] - model.bounds.min[0],
            model.bounds.max[1] - model.bounds.min[1],
            model.bounds.max[2] - model.bounds.min[2],
        );
        let max_dim = extent.x.max(extent.y).max(extent.z).max(0.001);
        let fit_scale = 2.0 / max_dim;

        (gltf, center, fit_scale)
    }

    /// Switch the scene to a new model. Waits for GPU idle, drops old renderer, builds new one.
    fn switch_model(&mut self, model: gltf_loader::GltfModel) {
        let renderer = match self.renderer.as_ref() {
            Some(r) => r,
            None => return,
        };
        unsafe { renderer.device.device_wait_idle().unwrap(); }

        // Drop old GltfRenderer (its Drop impl cleans up Vulkan resources)
        self.gltf_renderer = None;

        let (gltf, center, fit_scale) = Self::build_renderer(renderer, model);
        self.has_texture = gltf.has_texture;
        self.model_center = center;
        self.model_scale = fit_scale;
        self.model_matrix = glam::Mat4::from_scale(glam::Vec3::splat(fit_scale))
            * glam::Mat4::from_translation(-center);
        self.gltf_renderer = Some(gltf);
        self.frame_count = 0;
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attrs = Window::default_attributes()
            .with_title("Funky Renderer")
            .with_inner_size(PhysicalSize::new(1280, 720));
        let window = event_loop.create_window(attrs).unwrap();

        println!("Initializing Vulkan...");
        let vk_renderer = unsafe { VulkanRenderer::new(&window).expect("Failed to create VulkanRenderer") };

        // Load glTF model
        let model_path = "models/Duck.gltf";
        println!("Loading model: {}", model_path);
        let model = gltf_loader::GltfModel::load(model_path).expect("Failed to load model");

        let (gltf, center, fit_scale) = Self::build_renderer(&vk_renderer, model);
        self.has_texture = gltf.has_texture;
        self.model_center = center;
        self.model_scale = fit_scale;
        self.model_matrix = glam::Mat4::from_scale(glam::Vec3::splat(fit_scale))
            * glam::Mat4::from_translation(-center);

        // Position camera to see the normalized model + ground plane
        let cam_pos = glam::Vec3::new(0.0, 1.2, 4.0);
        let look_dir = (glam::Vec3::ZERO - cam_pos).normalize();
        self.camera = Camera::new(
            cam_pos,
            look_dir.z.atan2(look_dir.x),
            look_dir.y.asin(),
        );

        let mt = MultiThreadedRenderer::new(
            &vk_renderer.device,
            vk_renderer.graphics_queue_family_index,
        );

        self.renderer = Some(vk_renderer);
        self.gltf_renderer = Some(gltf);
        self.mt_renderer = Some(mt);
        self.window = Some(window);

        println!("Ready! (RMB + WASD to fly, Scroll = speed, 1=Duck 2=Cube 3=Sphere)");
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                // Clean up in correct order: GPU resources before renderer
                unsafe {
                    if let Some(r) = &self.renderer {
                        r.device.device_wait_idle().unwrap();
                    }
                }
                self.mt_renderer = None;
                self.gltf_renderer = None;
                self.renderer = None;
                println!("\nExited application!");
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(r) = &mut self.renderer {
                    r.framebuffer_resized = true;
                    unsafe {
                        let _ = r.recreate_swapchain(size.width, size.height);
                        // Recreate screen-resolution shadow resources at new size
                        if let Some(gltf) = &mut self.gltf_renderer {
                            let _ = gltf.handle_resize(r);
                        }
                    }
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(key),
                        state,
                        ..
                    },
                ..
            } => {
                let pressed = state == ElementState::Pressed;
                match key {
                    KeyCode::Escape if pressed => {
                        unsafe {
                            if let Some(r) = &self.renderer {
                                r.device.device_wait_idle().unwrap();
                            }
                        }
                        self.mt_renderer = None;
                        self.gltf_renderer = None;
                        self.renderer = None;
                        println!("\nExited application!");
                        event_loop.exit();
                    }
                    KeyCode::F11 if pressed => {
                        if let Some(win) = &self.window {
                            if win.fullscreen().is_some() {
                                win.set_fullscreen(None);
                            } else {
                                win.set_fullscreen(Some(Fullscreen::Borderless(None)));
                            }
                        }
                    }
                    KeyCode::Digit1 if pressed => {
                        println!("Switching to Duck...");
                        let model = gltf_loader::GltfModel::load("models/Duck.gltf")
                            .expect("Failed to load Duck");
                        self.switch_model(model);
                        println!("Switched to Duck");
                    }
                    KeyCode::Digit2 if pressed => {
                        println!("Switching to Cube...");
                        let model = gltf_loader::generate_cube();
                        self.switch_model(model);
                        println!("Switched to Cube");
                    }
                    KeyCode::Digit3 if pressed => {
                        println!("Switching to Sphere...");
                        let model = gltf_loader::generate_sphere(32, 64);
                        self.switch_model(model);
                        println!("Switched to Sphere");
                    }
                    KeyCode::KeyW => self.input.forward = pressed,
                    KeyCode::KeyA => self.input.left = pressed,
                    KeyCode::KeyS => self.input.backward = pressed,
                    KeyCode::KeyD => self.input.right_key = pressed,
                    KeyCode::Space => self.input.up = pressed,
                    KeyCode::ControlLeft => self.input.down = pressed,
                    KeyCode::ShiftLeft => self.input.sprint = pressed,
                    _ => {}
                }
            },
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Right {
                    let pressed = state == ElementState::Pressed;
                    self.input.mouse_look = pressed;
                    if let Some(win) = &self.window {
                        if pressed {
                            let _ = win.set_cursor_grab(CursorGrabMode::Confined)
                                .or_else(|_| win.set_cursor_grab(CursorGrabMode::Locked));
                            win.set_cursor_visible(false);
                        } else {
                            let _ = win.set_cursor_grab(CursorGrabMode::None);
                            win.set_cursor_visible(true);
                        }
                    }
                }
            },
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(pos) => pos.y as f32 * 0.01,
                };
                self.camera.speed = (self.camera.speed * (1.0 + scroll * 0.15)).clamp(0.1, 100.0);
            },
            WindowEvent::Focused(false) => {
                self.input = InputState::default();
            },
            WindowEvent::RedrawRequested => {
                self.render_frame();
                if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _device_id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event {
            if self.input.mouse_look {
                self.camera.process_mouse(delta.0, delta.1);
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // Rendering is driven by RedrawRequested + ControlFlow::Poll
        // No extra request_redraw needed here
    }
}

fn main() {
    println!("=== Funky Renderer ===");
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new();
    event_loop.run_app(&mut app).unwrap();
}
