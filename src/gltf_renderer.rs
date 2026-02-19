use ash::vk;
use ash::Device;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};
use gpu_allocator::MemoryLocation;
use parking_lot::Mutex;
use std::sync::Arc;

use crate::gltf_loader::{ImageData, Mesh, Vertex};
use crate::renderer::{FrameConstants, VulkanRenderer, MAX_FRAMES_IN_FLIGHT};

// ---------------------------------------------------------------------------
// Indirect draw support
// ---------------------------------------------------------------------------

/// Matches VkDrawIndexedIndirectCommand layout exactly.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DrawIndexedIndirectCommand {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

/// Draw parameters exposed to the multi-threaded renderer.
pub struct DrawParams {
    pub vertex_buffer: vk::Buffer,
    pub index_buffer: vk::Buffer,
    pub indirect_buffer: vk::Buffer,
    pub draw_count: u32,
    pub total_index_count: u32,
}

// ---------------------------------------------------------------------------
// Internal types
// ---------------------------------------------------------------------------

/// Per-frame uniform buffer (CPU-to-GPU mapped).
struct PerFrameUbo {
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
}

/// Placeholder textures/samplers for unused shader bindings.
struct PlaceholderResources {
    albedo_image: vk::Image,
    albedo_view: vk::ImageView,
    albedo_allocation: Option<Allocation>,
    albedo_sampler: vk::Sampler,

    ground_image: vk::Image,
    ground_view: vk::ImageView,
    ground_allocation: Option<Allocation>,

    shadow_image: vk::Image,
    shadow_view: vk::ImageView,
    shadow_allocation: Option<Allocation>,
    shadow_cmp_sampler: vk::Sampler,
    shadow_depth_sampler: vk::Sampler,

    depth_rcp_image: vk::Image,
    depth_rcp_view: vk::ImageView,
    depth_rcp_allocation: Option<Allocation>,
    depth_linear_sampler: vk::Sampler,
    depth_nearest_sampler: vk::Sampler,

    // Shadow TAA ping-pong history (RG16_SFLOAT: shadow + depth)
    shadow_history_images: [vk::Image; 2],
    shadow_history_views: [vk::ImageView; 2],
    shadow_history_allocations: [Option<Allocation>; 2],
    shadow_history_sampler: vk::Sampler,
}

/// Staging buffer to be freed after a batch transfer completes.
struct StagingBuffer {
    buffer: vk::Buffer,
    allocation: Allocation,
}

// ---------------------------------------------------------------------------
// GltfRenderer
// ---------------------------------------------------------------------------

pub struct GltfRenderer {
    device: Arc<Device>,
    allocator: Arc<Mutex<Allocator>>,
    // Merged geometry
    vertex_buffer: vk::Buffer,
    vertex_allocation: Option<Allocation>,
    index_buffer: vk::Buffer,
    index_allocation: Option<Allocation>,
    // Indirect draw buffer
    indirect_buffer: vk::Buffer,
    indirect_allocation: Option<Allocation>,
    draw_count: u32,
    total_index_count: u32,
    // Per-frame
    ubos: Vec<PerFrameUbo>,
    placeholders: PlaceholderResources,
    command_pool: vk::CommandPool,
    pub has_texture: bool,
    // Shadow pass
    pub shadow_pass: Option<crate::shadow_pass::ShadowPass>,
    // Depth prepass — writes reciprocal view-depth for contact shadow ray marching
    pub depth_prepass: Option<crate::depth_prepass::DepthPrepass>,
    // Ground plane: separate descriptor sets so it can use a different texture
    pub ground_descriptor_sets: Vec<vk::DescriptorSet>,
    ground_descriptor_pool: vk::DescriptorPool,
    pub model_draw_count: u32,  // draws for the model (all except last)
}

impl GltfRenderer {
    /// Create a renderer from a list of meshes.
    ///
    /// Merges all meshes into a single vertex/index buffer and builds an
    /// indirect draw buffer. All staging transfers are batched into a single
    /// command buffer submission — only **one** `queue_wait_idle` call.
    pub unsafe fn new(
        renderer: &VulkanRenderer,
        meshes: &[Mesh],
        texture: Option<&ImageData>,
        ground_texture: Option<&ImageData>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let device = renderer.device.clone();
        let allocator = renderer.allocator.clone();
        let queue_family = renderer.graphics_queue_family_index;
        let queue = renderer.graphics_queue;

        // Transient command pool for staging transfers
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let command_pool = device.create_command_pool(&pool_info, None)?;

        // ----- Merge all meshes into single arrays + indirect commands -----
        let mut all_vertices: Vec<Vertex> = Vec::new();
        let mut all_indices: Vec<u32> = Vec::new();
        let mut indirect_commands: Vec<DrawIndexedIndirectCommand> = Vec::new();

        for mesh in meshes {
            let vertex_offset = all_vertices.len() as i32;
            let first_index = all_indices.len() as u32;

            all_vertices.extend_from_slice(&mesh.vertices);
            all_indices.extend_from_slice(&mesh.indices);

            indirect_commands.push(DrawIndexedIndirectCommand {
                index_count: mesh.indices.len() as u32,
                instance_count: 1,
                first_index,
                vertex_offset,
                first_instance: 0,
            });
        }

        let draw_count = indirect_commands.len() as u32;
        let total_index_count = all_indices.len() as u32;
        println!(
            "  Merged: {} vertices, {} indices, {} draws",
            all_vertices.len(),
            all_indices.len(),
            draw_count
        );

        // =====================================================================
        // BEGIN BATCH TRANSFER — single command buffer for all staging copies
        // =====================================================================
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let transfer_cmd = device.allocate_command_buffers(&alloc_info)?[0];
        device.begin_command_buffer(
            transfer_cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;

        let mut staging_buffers: Vec<StagingBuffer> = Vec::new();

        // --- Merged vertex buffer ---
        let vertex_data = std::slice::from_raw_parts(
            all_vertices.as_ptr() as *const u8,
            std::mem::size_of_val(all_vertices.as_slice()),
        );
        let (vertex_buffer, vertex_alloc) = Self::create_gpu_buffer_batched(
            &device,
            &allocator,
            transfer_cmd,
            &mut staging_buffers,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            vertex_data,
        )?;

        // --- Merged index buffer ---
        let index_data = std::slice::from_raw_parts(
            all_indices.as_ptr() as *const u8,
            std::mem::size_of_val(all_indices.as_slice()),
        );
        let (index_buffer, index_alloc) = Self::create_gpu_buffer_batched(
            &device,
            &allocator,
            transfer_cmd,
            &mut staging_buffers,
            vk::BufferUsageFlags::INDEX_BUFFER,
            index_data,
        )?;

        // --- Indirect draw buffer ---
        let indirect_data = std::slice::from_raw_parts(
            indirect_commands.as_ptr() as *const u8,
            std::mem::size_of_val(indirect_commands.as_slice()),
        );
        let (indirect_buffer, indirect_alloc) = Self::create_gpu_buffer_batched(
            &device,
            &allocator,
            transfer_cmd,
            &mut staging_buffers,
            vk::BufferUsageFlags::INDIRECT_BUFFER,
            indirect_data,
        )?;

        // --- Placeholder images (also batched) ---
        let mut placeholders = Self::create_placeholders_batched(
            &device,
            &allocator,
            transfer_cmd,
            &mut staging_buffers,
            texture,
            ground_texture,
        )?;

        // =====================================================================
        // SUBMIT — one wait for all transfers
        // =====================================================================
        device.end_command_buffer(transfer_cmd)?;
        let submit = vk::SubmitInfo::default()
            .command_buffers(std::slice::from_ref(&transfer_cmd));
        device.queue_submit(queue, &[submit], vk::Fence::null())?;
        device.queue_wait_idle(queue)?;
        device.free_command_buffers(command_pool, &[transfer_cmd]);

        // Free all staging buffers at once
        for s in staging_buffers {
            device.destroy_buffer(s.buffer, None);
            allocator.lock().free(s.allocation)?;
        }

        // ----- Per-frame UBOs (CPU-to-GPU mapped, no staging needed) -----
        let mut ubos = Vec::new();
        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            let size = std::mem::size_of::<FrameConstants>() as u64;
            let buf_info = vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::UNIFORM_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = device.create_buffer(&buf_info, None)?;
            let requirements = device.get_buffer_memory_requirements(buffer);
            let allocation = allocator.lock().allocate(&AllocationCreateDesc {
                name: "UBO",
                requirements,
                location: MemoryLocation::CpuToGpu,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })?;
            device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())?;
            ubos.push(PerFrameUbo {
                buffer,
                allocation: Some(allocation),
            });
        }

        // Write descriptor sets for each frame
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            Self::write_descriptor_set(
                &device,
                renderer.descriptor_sets[i],
                &ubos[i],
                &placeholders,
            );
        }

        // --- Instantiate shadow pass (per-layer views + pipeline + framebuffers) ---
        let shadow_pass = crate::shadow_pass::ShadowPass::new(
            &device,
            placeholders.shadow_image,
            renderer.descriptor_set_layout,
        )?;

        // --- Ground descriptor pool + sets (same layout, different albedo texture) ---
        let ground_pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: MAX_FRAMES_IN_FLIGHT as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: MAX_FRAMES_IN_FLIGHT as u32 * 4,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: MAX_FRAMES_IN_FLIGHT as u32 * 6,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: MAX_FRAMES_IN_FLIGHT as u32,
            },
        ];
        let ground_pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(MAX_FRAMES_IN_FLIGHT as u32)
            .pool_sizes(&ground_pool_sizes);
        let ground_descriptor_pool = device.create_descriptor_pool(&ground_pool_info, None)?;

        let ground_layouts = vec![renderer.descriptor_set_layout; MAX_FRAMES_IN_FLIGHT];
        let ground_alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(ground_descriptor_pool)
            .set_layouts(&ground_layouts);
        let ground_descriptor_sets = device.allocate_descriptor_sets(&ground_alloc_info)?;

        for i in 0..MAX_FRAMES_IN_FLIGHT {
            Self::write_ground_descriptor_set(
                &device,
                ground_descriptor_sets[i],
                &ubos[i],
                &placeholders,
            );
        }

        let model_draw_count = if draw_count > 1 { draw_count - 1 } else { draw_count };

        // --- Depth prepass (full-resolution reciprocal depth for contact shadows) ---
        let depth_prepass = crate::depth_prepass::DepthPrepass::new(
            &device,
            &allocator,
            renderer.swapchain_extent,
            renderer.descriptor_set_layout,
        )?;

        // Update all descriptor sets to point binding 6 at the real depth_rcp image
        let real_depth_rcp_img = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: depth_prepass.depth_rcp_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let write = vk::WriteDescriptorSet::default()
                .dst_set(renderer.descriptor_sets[i])
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&real_depth_rcp_img));
            device.update_descriptor_sets(&[write], &[]);

            let ground_write = vk::WriteDescriptorSet::default()
                .dst_set(ground_descriptor_sets[i])
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&real_depth_rcp_img));
            device.update_descriptor_sets(&[ground_write], &[]);
        }
        println!("  Depth prepass: {}x{} R32_SFLOAT reciprocal depth",
            renderer.swapchain_extent.width, renderer.swapchain_extent.height);

        // --- Shadow TAA: full-resolution RG16_SFLOAT ping-pong history textures ---
        {
            let w = renderer.swapchain_extent.width;
            let h = renderer.swapchain_extent.height;
            let fmt = vk::Format::R32G32_SFLOAT;

            for idx in 0..2usize {
                // Destroy the 1×1 placeholders
                device.destroy_image_view(placeholders.shadow_history_views[idx], None);
                device.destroy_image(placeholders.shadow_history_images[idx], None);
                if let Some(alloc) = placeholders.shadow_history_allocations[idx].take() {
                    let _ = allocator.lock().free(alloc);
                }

                // Create full-resolution image with SAMPLED + STORAGE usage
                let img_info = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(fmt)
                    .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .initial_layout(vk::ImageLayout::UNDEFINED);

                let image = device.create_image(&img_info, None)?;
                let reqs = device.get_image_memory_requirements(image);
                let alloc = allocator.lock().allocate(&AllocationCreateDesc {
                    name: "Shadow History",
                    requirements: reqs,
                    location: MemoryLocation::GpuOnly,
                    linear: false,
                    allocation_scheme: AllocationScheme::GpuAllocatorManaged,
                })?;
                device.bind_image_memory(image, alloc.memory(), alloc.offset())?;

                let view_info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(fmt)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                let view = device.create_image_view(&view_info, None)?;

                placeholders.shadow_history_images[idx] = image;
                placeholders.shadow_history_views[idx] = view;
                placeholders.shadow_history_allocations[idx] = Some(alloc);
            }

            // Transition both to GENERAL (valid for both sampling and storage writes)
            // Done via a one-shot command buffer
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let init_cmd = device.allocate_command_buffers(&alloc_info)?[0];
            device.begin_command_buffer(
                init_cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;

            for idx in 0..2 {
                let barrier = vk::ImageMemoryBarrier::default()
                    .image(placeholders.shadow_history_images[idx])
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                device.cmd_pipeline_barrier(
                    init_cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[], &[], &[barrier],
                );
            }

            device.end_command_buffer(init_cmd)?;
            let submit = vk::SubmitInfo::default()
                .command_buffers(std::slice::from_ref(&init_cmd));
            device.queue_submit(renderer.graphics_queue, &[submit], vk::Fence::null())?;
            device.queue_wait_idle(renderer.graphics_queue)?;
            device.free_command_buffers(command_pool, &[init_cmd]);

            println!("  Shadow TAA: {}x{} RG32_SFLOAT ping-pong history", w, h);
        }

        // Write initial shadow history descriptors (frame 0: read=A, write=B)
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let read_idx = i % 2;
            let write_idx = 1 - read_idx;
            let history_read_img = vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: placeholders.shadow_history_views[read_idx],
                image_layout: vk::ImageLayout::GENERAL,
            };
            let history_sampler_info = vk::DescriptorImageInfo {
                sampler: placeholders.shadow_history_sampler,
                image_view: vk::ImageView::null(),
                image_layout: vk::ImageLayout::UNDEFINED,
            };
            let history_write_img = vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: placeholders.shadow_history_views[write_idx],
                image_layout: vk::ImageLayout::GENERAL,
            };
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(renderer.descriptor_sets[i])
                    .dst_binding(9)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&history_read_img)),
                vk::WriteDescriptorSet::default()
                    .dst_set(renderer.descriptor_sets[i])
                    .dst_binding(10)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(std::slice::from_ref(&history_sampler_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(renderer.descriptor_sets[i])
                    .dst_binding(11)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(std::slice::from_ref(&history_write_img)),
                // Ground descriptor sets
                vk::WriteDescriptorSet::default()
                    .dst_set(ground_descriptor_sets[i])
                    .dst_binding(9)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&history_read_img)),
                vk::WriteDescriptorSet::default()
                    .dst_set(ground_descriptor_sets[i])
                    .dst_binding(10)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(std::slice::from_ref(&history_sampler_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(ground_descriptor_sets[i])
                    .dst_binding(11)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(std::slice::from_ref(&history_write_img)),
            ];
            device.update_descriptor_sets(&writes, &[]);
        }

        Ok(Self {
            device,
            allocator,
            vertex_buffer,
            vertex_allocation: Some(vertex_alloc),
            index_buffer,
            index_allocation: Some(index_alloc),
            indirect_buffer,
            indirect_allocation: Some(indirect_alloc),
            draw_count,
            total_index_count,
            ubos,
            placeholders,
            command_pool,
            has_texture: texture.is_some(),
            shadow_pass: Some(shadow_pass),
            depth_prepass: Some(depth_prepass),
            ground_descriptor_sets,
            ground_descriptor_pool,
            model_draw_count,
        })
    }

    /// Get draw parameters for the multi-threaded renderer.
    pub fn draw_params(&self) -> DrawParams {
        DrawParams {
            vertex_buffer: self.vertex_buffer,
            index_buffer: self.index_buffer,
            indirect_buffer: self.indirect_buffer,
            draw_count: self.draw_count,
            total_index_count: self.total_index_count,
        }
    }

    /// Get the underlying shadow map image handle for layout transitions.
    pub fn shadow_image(&self) -> vk::Image {
        self.placeholders.shadow_image
    }

    /// Upload UBO data for the current frame.
    pub unsafe fn update_ubo(&self, frame_index: usize, data: &FrameConstants) {
        let ubo = &self.ubos[frame_index];
        if let Some(ref alloc) = ubo.allocation {
            let ptr = alloc.mapped_ptr().unwrap().as_ptr() as *mut FrameConstants;
            ptr.copy_from_nonoverlapping(data, 1);
        }
    }

    /// Recreate screen-resolution resources (shadow TAA history + depth prepass)
    /// when the swapchain is resized. Call after `renderer.recreate_swapchain()`.
    pub unsafe fn handle_resize(
        &mut self,
        renderer: &crate::renderer::VulkanRenderer,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let device = &self.device;
        let allocator = &self.allocator;
        let w = renderer.swapchain_extent.width;
        let h = renderer.swapchain_extent.height;

        if w == 0 || h == 0 {
            return Ok(());
        }

        device.device_wait_idle()?;

        // --- Recreate depth prepass at new resolution ---
        if let Some(old_prepass) = self.depth_prepass.take() {
            // DepthPrepass implements Drop, so old resources are freed automatically
            drop(old_prepass);
        }
        let new_prepass = crate::depth_prepass::DepthPrepass::new(
            device,
            allocator,
            renderer.swapchain_extent,
            renderer.descriptor_set_layout,
        )?;

        // Update binding 6 (depth_rcp) in all descriptor sets
        let depth_rcp_img = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: new_prepass.depth_rcp_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        for i in 0..crate::renderer::MAX_FRAMES_IN_FLIGHT {
            let write = vk::WriteDescriptorSet::default()
                .dst_set(renderer.descriptor_sets[i])
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&depth_rcp_img));
            device.update_descriptor_sets(&[write], &[]);

            let ground_write = vk::WriteDescriptorSet::default()
                .dst_set(self.ground_descriptor_sets[i])
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&depth_rcp_img));
            device.update_descriptor_sets(&[ground_write], &[]);
        }
        self.depth_prepass = Some(new_prepass);

        // --- Recreate shadow TAA history at new resolution ---
        let fmt = vk::Format::R32G32_SFLOAT;
        let ph = &mut self.placeholders;

        for idx in 0..2usize {
            device.destroy_image_view(ph.shadow_history_views[idx], None);
            device.destroy_image(ph.shadow_history_images[idx], None);
            if let Some(alloc) = ph.shadow_history_allocations[idx].take() {
                let _ = allocator.lock().free(alloc);
            }

            let img_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(fmt)
                .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);

            let image = device.create_image(&img_info, None)?;
            let reqs = device.get_image_memory_requirements(image);
            let alloc = allocator.lock().allocate(&AllocationCreateDesc {
                name: "Shadow History (resized)",
                requirements: reqs,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })?;
            device.bind_image_memory(image, alloc.memory(), alloc.offset())?;

            let view_info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(fmt)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            let view = device.create_image_view(&view_info, None)?;

            ph.shadow_history_images[idx] = image;
            ph.shadow_history_views[idx] = view;
            ph.shadow_history_allocations[idx] = Some(alloc);
        }

        // Transition both to GENERAL
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let init_cmd = device.allocate_command_buffers(&alloc_info)?[0];
        device.begin_command_buffer(
            init_cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        for idx in 0..2 {
            let barrier = vk::ImageMemoryBarrier::default()
                .image(ph.shadow_history_images[idx])
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            device.cmd_pipeline_barrier(
                init_cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[], &[], &[barrier],
            );
        }
        device.end_command_buffer(init_cmd)?;
        let submit = vk::SubmitInfo::default()
            .command_buffers(std::slice::from_ref(&init_cmd));
        device.queue_submit(renderer.graphics_queue, &[submit], vk::Fence::null())?;
        device.queue_wait_idle(renderer.graphics_queue)?;
        device.free_command_buffers(self.command_pool, &[init_cmd]);

        println!("  Resized shadow TAA history + depth prepass to {}x{}", w, h);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Batched transfer helpers
    // -----------------------------------------------------------------------

    /// Create a GPU-local buffer and record the staging copy into `transfer_cmd`.
    /// The staging buffer is appended to `staging` for deferred cleanup.
    unsafe fn create_gpu_buffer_batched(
        device: &Arc<Device>,
        allocator: &Arc<Mutex<Allocator>>,
        transfer_cmd: vk::CommandBuffer,
        staging: &mut Vec<StagingBuffer>,
        usage: vk::BufferUsageFlags,
        data: &[u8],
    ) -> Result<(vk::Buffer, Allocation), Box<dyn std::error::Error>> {
        let size = data.len() as u64;

        // Staging buffer (CPU visible)
        let staging_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let staging_buf = device.create_buffer(&staging_info, None)?;
        let staging_reqs = device.get_buffer_memory_requirements(staging_buf);
        let staging_alloc = allocator.lock().allocate(&AllocationCreateDesc {
            name: "Staging",
            requirements: staging_reqs,
            location: MemoryLocation::CpuToGpu,
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;
        device.bind_buffer_memory(staging_buf, staging_alloc.memory(), staging_alloc.offset())?;

        // Copy data to staging
        let ptr = staging_alloc.mapped_ptr().unwrap().as_ptr() as *mut u8;
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());

        // GPU-local buffer
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = device.create_buffer(&buf_info, None)?;
        let reqs = device.get_buffer_memory_requirements(buffer);
        let alloc = allocator.lock().allocate(&AllocationCreateDesc {
            name: "GPU Buffer",
            requirements: reqs,
            location: MemoryLocation::GpuOnly,
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;
        device.bind_buffer_memory(buffer, alloc.memory(), alloc.offset())?;

        // Record copy (no submit — batched)
        device.cmd_copy_buffer(
            transfer_cmd,
            staging_buf,
            buffer,
            &[vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size,
            }],
        );

        // Defer staging cleanup
        staging.push(StagingBuffer {
            buffer: staging_buf,
            allocation: staging_alloc,
        });

        Ok((buffer, alloc))
    }

    /// Create a placeholder image, record staging copy + layout transitions
    /// into `transfer_cmd`. Staging is deferred.
    unsafe fn create_placeholder_image_batched(
        device: &Arc<Device>,
        allocator: &Arc<Mutex<Allocator>>,
        transfer_cmd: vk::CommandBuffer,
        staging: &mut Vec<StagingBuffer>,
        width: u32,
        height: u32,
        layers: u32,
        format: vk::Format,
        view_type: vk::ImageViewType,
        aspect: vk::ImageAspectFlags,
        data: &[u8],
    ) -> Result<(vk::Image, vk::ImageView, Allocation), Box<dyn std::error::Error>> {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = device.create_image(&image_info, None)?;
        let reqs = device.get_image_memory_requirements(image);
        let alloc = allocator.lock().allocate(&AllocationCreateDesc {
            name: "Placeholder Image",
            requirements: reqs,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;
        device.bind_image_memory(image, alloc.memory(), alloc.offset())?;

        // Staging buffer
        let staging_info = vk::BufferCreateInfo::default()
            .size(data.len() as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC);
        let staging_buf = device.create_buffer(&staging_info, None)?;
        let staging_reqs = device.get_buffer_memory_requirements(staging_buf);
        let staging_alloc = allocator.lock().allocate(&AllocationCreateDesc {
            name: "Placeholder Staging",
            requirements: staging_reqs,
            location: MemoryLocation::CpuToGpu,
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;
        device.bind_buffer_memory(staging_buf, staging_alloc.memory(), staging_alloc.offset())?;
        let ptr = staging_alloc.mapped_ptr().unwrap().as_ptr() as *mut u8;
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());

        // Barrier: UNDEFINED → TRANSFER_DST
        let barrier = vk::ImageMemoryBarrier::default()
            .image(image)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: layers,
            });
        device.cmd_pipeline_barrier(
            transfer_cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );

        // Copy buffer → image
        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: layers,
            },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
        };
        device.cmd_copy_buffer_to_image(
            transfer_cmd,
            staging_buf,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );

        // Barrier: TRANSFER_DST → SHADER_READ_ONLY
        let barrier2 = vk::ImageMemoryBarrier::default()
            .image(image)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: layers,
            });
        device.cmd_pipeline_barrier(
            transfer_cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier2],
        );

        // Defer staging cleanup
        staging.push(StagingBuffer {
            buffer: staging_buf,
            allocation: staging_alloc,
        });

        // Image view
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: layers,
            });
        let view = device.create_image_view(&view_info, None)?;

        Ok((image, view, alloc))
    }

    /// Create a mipmapped image with full mipchain generated via blit.
    unsafe fn create_mipmapped_image_batched(
        device: &Arc<Device>,
        allocator: &Arc<Mutex<Allocator>>,
        transfer_cmd: vk::CommandBuffer,
        staging: &mut Vec<StagingBuffer>,
        width: u32,
        height: u32,
        format: vk::Format,
        data: &[u8],
    ) -> Result<(vk::Image, vk::ImageView, Allocation), Box<dyn std::error::Error>> {
        let mip_levels = (width.max(height) as f32).log2().floor() as u32 + 1;

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(mip_levels)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = device.create_image(&image_info, None)?;
        let reqs = device.get_image_memory_requirements(image);
        let alloc = allocator.lock().allocate(&AllocationCreateDesc {
            name: "Mipmapped Image",
            requirements: reqs,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;
        device.bind_image_memory(image, alloc.memory(), alloc.offset())?;

        // Staging buffer for mip 0
        let staging_info = vk::BufferCreateInfo::default()
            .size(data.len() as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC);
        let staging_buf = device.create_buffer(&staging_info, None)?;
        let staging_reqs = device.get_buffer_memory_requirements(staging_buf);
        let staging_alloc = allocator.lock().allocate(&AllocationCreateDesc {
            name: "Mipmap Staging",
            requirements: staging_reqs,
            location: MemoryLocation::CpuToGpu,
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;
        device.bind_buffer_memory(staging_buf, staging_alloc.memory(), staging_alloc.offset())?;
        let ptr = staging_alloc.mapped_ptr().unwrap().as_ptr() as *mut u8;
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());

        // Transition ALL mip levels to TRANSFER_DST
        let barrier_all = vk::ImageMemoryBarrier::default()
            .image(image)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: 1,
            });
        device.cmd_pipeline_barrier(
            transfer_cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[], &[], &[barrier_all],
        );

        // Copy buffer -> mip 0
        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D::default(),
            image_extent: vk::Extent3D { width, height, depth: 1 },
        };
        device.cmd_copy_buffer_to_image(
            transfer_cmd, staging_buf, image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region],
        );

        // Generate mip chain via vkCmdBlitImage
        let mut mip_w = width as i32;
        let mut mip_h = height as i32;

        for level in 1..mip_levels {
            // Transition level-1 from TRANSFER_DST -> TRANSFER_SRC
            let barrier_src = vk::ImageMemoryBarrier::default()
                .image(image)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: level - 1,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            device.cmd_pipeline_barrier(
                transfer_cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[], &[], &[barrier_src],
            );

            let next_w = (mip_w / 2).max(1);
            let next_h = (mip_h / 2).max(1);

            let blit = vk::ImageBlit {
                src_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: level - 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                src_offsets: [
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D { x: mip_w, y: mip_h, z: 1 },
                ],
                dst_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: level,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                dst_offsets: [
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D { x: next_w, y: next_h, z: 1 },
                ],
            };
            device.cmd_blit_image(
                transfer_cmd,
                image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit], vk::Filter::LINEAR,
            );

            // Transition level-1 from TRANSFER_SRC -> SHADER_READ_ONLY
            let barrier_read = vk::ImageMemoryBarrier::default()
                .image(image)
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: level - 1,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            device.cmd_pipeline_barrier(
                transfer_cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[], &[], &[barrier_read],
            );

            mip_w = next_w;
            mip_h = next_h;
        }

        // Transition last mip level from TRANSFER_DST -> SHADER_READ_ONLY
        let barrier_last = vk::ImageMemoryBarrier::default()
            .image(image)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: mip_levels - 1,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        device.cmd_pipeline_barrier(
            transfer_cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[], &[], &[barrier_last],
        );

        staging.push(StagingBuffer {
            buffer: staging_buf,
            allocation: staging_alloc,
        });

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = device.create_image_view(&view_info, None)?;

        Ok((image, view, alloc))
    }

    /// Depth-format placeholder (D32_SFLOAT). No data upload, just layout transition.
    unsafe fn create_depth_placeholder_batched(
        device: &Arc<Device>,
        allocator: &Arc<Mutex<Allocator>>,
        transfer_cmd: vk::CommandBuffer,
        width: u32,
        height: u32,
        layers: u32,
    ) -> Result<(vk::Image, vk::ImageView, Allocation), Box<dyn std::error::Error>> {
        let format = vk::Format::D32_SFLOAT;

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = device.create_image(&image_info, None)?;
        let reqs = device.get_image_memory_requirements(image);
        let alloc = allocator.lock().allocate(&AllocationCreateDesc {
            name: "Shadow Placeholder",
            requirements: reqs,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;
        device.bind_image_memory(image, alloc.memory(), alloc.offset())?;

        // Barrier: UNDEFINED → DEPTH_STENCIL_READ_ONLY
        let barrier = vk::ImageMemoryBarrier::default()
            .image(image)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: layers,
            });
        device.cmd_pipeline_barrier(
            transfer_cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: layers,
            });
        let view = device.create_image_view(&view_info, None)?;

        Ok((image, view, alloc))
    }

    /// Create all placeholder resources, batching transfers into `transfer_cmd`.
    unsafe fn create_placeholders_batched(
        device: &Arc<Device>,
        allocator: &Arc<Mutex<Allocator>>,
        transfer_cmd: vk::CommandBuffer,
        staging: &mut Vec<StagingBuffer>,
        texture: Option<&ImageData>,
        ground_texture: Option<&ImageData>,
    ) -> Result<PlaceholderResources, Box<dyn std::error::Error>> {
        // --- Albedo: real texture if provided, otherwise 1x1 white placeholder ---
        let (albedo_image, albedo_view, albedo_allocation) = if let Some(tex) = texture {
            Self::create_placeholder_image_batched(
                device,
                allocator,
                transfer_cmd,
                staging,
                tex.width,
                tex.height,
                1,
                vk::Format::R8G8B8A8_SRGB,
                vk::ImageViewType::TYPE_2D,
                vk::ImageAspectFlags::COLOR,
                &tex.pixels,
            )?
        } else {
            Self::create_placeholder_image_batched(
                device,
                allocator,
                transfer_cmd,
                staging,
                1,
                1,
                1,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageViewType::TYPE_2D,
                vk::ImageAspectFlags::COLOR,
                &[255u8, 255, 255, 255],
            )?
        };

        let albedo_sampler = {
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR) // trilinear
                .min_lod(0.0)
                .max_lod(vk::LOD_CLAMP_NONE)
                .anisotropy_enable(true)
                .max_anisotropy(16.0)
                .address_mode_u(vk::SamplerAddressMode::REPEAT)
                .address_mode_v(vk::SamplerAddressMode::REPEAT);
            device.create_sampler(&info, None)?
        };

        // --- Ground albedo texture (with mipmaps for clean distant sampling) ---
        let (ground_image, ground_view, ground_allocation) = if let Some(tex) = ground_texture {
            Self::create_mipmapped_image_batched(
                device,
                allocator,
                transfer_cmd,
                staging,
                tex.width,
                tex.height,
                vk::Format::R8G8B8A8_SRGB,
                &tex.pixels,
            )?
        } else {
            Self::create_placeholder_image_batched(
                device,
                allocator,
                transfer_cmd,
                staging,
                1,
                1,
                1,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageViewType::TYPE_2D,
                vk::ImageAspectFlags::COLOR,
                &[128u8, 128, 128, 255],
            )?
        };

        // --- 2048×2048×4 D32_SFLOAT shadow map array (4 cascades) ---
        let (shadow_image, shadow_view, shadow_allocation) =
            Self::create_depth_placeholder_batched(device, allocator, transfer_cmd, 2048, 2048, 4)?;

        let shadow_cmp_sampler = {
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .compare_enable(true)
                .compare_op(vk::CompareOp::LESS_OR_EQUAL)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            device.create_sampler(&info, None)?
        };

        let shadow_depth_sampler = {
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            device.create_sampler(&info, None)?
        };

        // --- 1x1 R32_SFLOAT scene depth reciprocal ---
        let (depth_rcp_image, depth_rcp_view, depth_rcp_allocation) =
            Self::create_placeholder_image_batched(
                device,
                allocator,
                transfer_cmd,
                staging,
                1,
                1,
                1,
                vk::Format::R32_SFLOAT,
                vk::ImageViewType::TYPE_2D,
                vk::ImageAspectFlags::COLOR,
                &[0x00, 0x00, 0x00, 0x00],
            )?;

        let depth_linear_sampler = {
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            device.create_sampler(&info, None)?
        };

        let depth_nearest_sampler = {
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            device.create_sampler(&info, None)?
        };

        // --- Shadow TAA ping-pong history textures (RG16_SFLOAT) ---
        // We create them at 1x1 here; they'll be recreated at screen resolution later.
        // Actually, we don't know screen size here, so create 1x1 placeholders.
        // They will be replaced by real images when the depth prepass is created.
        let mut shadow_history_images = [vk::Image::null(); 2];
        let mut shadow_history_views = [vk::ImageView::null(); 2];
        let mut shadow_history_allocs: Vec<Allocation> = Vec::new();

        for idx in 0..2 {
            let (img, view, alloc) = Self::create_placeholder_image_batched(
                device,
                allocator,
                transfer_cmd,
                staging,
                1, 1, 1,
                vk::Format::R32G32_SFLOAT,
                vk::ImageViewType::TYPE_2D,
                vk::ImageAspectFlags::COLOR,
                &[0u8; 8], // 2 x f32(0.0)
            )?;
            shadow_history_images[idx] = img;
            shadow_history_views[idx] = view;
            shadow_history_allocs.push(alloc);
        }

        let shadow_history_sampler = {
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            device.create_sampler(&info, None)?
        };

        Ok(PlaceholderResources {
            albedo_image,
            albedo_view,
            albedo_allocation: Some(albedo_allocation),
            albedo_sampler,
            ground_image,
            ground_view,
            ground_allocation: Some(ground_allocation),
            shadow_image,
            shadow_view,
            shadow_allocation: Some(shadow_allocation),
            shadow_cmp_sampler,
            shadow_depth_sampler,
            depth_rcp_image,
            depth_rcp_view,
            depth_rcp_allocation: Some(depth_rcp_allocation),
            depth_linear_sampler,
            depth_nearest_sampler,
            shadow_history_images,
            shadow_history_views,
            shadow_history_allocations: [
                Some(shadow_history_allocs.remove(0)),
                Some(shadow_history_allocs.remove(0)),
            ],
            shadow_history_sampler,
        })
    }

    // -----------------------------------------------------------------------
    // Descriptor set writing (unchanged logic)
    // -----------------------------------------------------------------------

    unsafe fn write_descriptor_set(
        device: &Device,
        set: vk::DescriptorSet,
        ubo: &PerFrameUbo,
        ph: &PlaceholderResources,
    ) {
        let ubo_info = vk::DescriptorBufferInfo {
            buffer: ubo.buffer,
            offset: 0,
            range: std::mem::size_of::<FrameConstants>() as u64,
        };

        let albedo_img = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: ph.albedo_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let shadow_img = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: ph.shadow_view,
            image_layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        };
        let depth_rcp_img = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: ph.depth_rcp_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };

        let albedo_samp = vk::DescriptorImageInfo {
            sampler: ph.albedo_sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        };
        let shadow_cmp_samp = vk::DescriptorImageInfo {
            sampler: ph.shadow_cmp_sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        };
        let shadow_depth_samp = vk::DescriptorImageInfo {
            sampler: ph.shadow_depth_sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        };
        let depth_lin_samp = vk::DescriptorImageInfo {
            sampler: ph.depth_linear_sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        };
        let depth_near_samp = vk::DescriptorImageInfo {
            sampler: ph.depth_nearest_sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        };

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(std::slice::from_ref(&ubo_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&albedo_img)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&albedo_samp)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&shadow_img)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&shadow_cmp_samp)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&shadow_depth_samp)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&depth_rcp_img)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(7)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&depth_lin_samp)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(8)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&depth_near_samp)),
        ];

        device.update_descriptor_sets(&writes, &[]);
    }

    /// Write ground-specific descriptor set (same as main but uses ground texture).
    unsafe fn write_ground_descriptor_set(
        device: &Device,
        set: vk::DescriptorSet,
        ubo: &PerFrameUbo,
        ph: &PlaceholderResources,
    ) {
        let ubo_info = vk::DescriptorBufferInfo {
            buffer: ubo.buffer,
            offset: 0,
            range: std::mem::size_of::<FrameConstants>() as u64,
        };

        // Use ground texture instead of albedo
        let ground_img = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: ph.ground_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let shadow_img = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: ph.shadow_view,
            image_layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        };
        let depth_rcp_img = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: ph.depth_rcp_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };

        let albedo_samp = vk::DescriptorImageInfo {
            sampler: ph.albedo_sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        };
        let shadow_cmp_samp = vk::DescriptorImageInfo {
            sampler: ph.shadow_cmp_sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        };
        let shadow_depth_samp = vk::DescriptorImageInfo {
            sampler: ph.shadow_depth_sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        };
        let depth_lin_samp = vk::DescriptorImageInfo {
            sampler: ph.depth_linear_sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        };
        let depth_near_samp = vk::DescriptorImageInfo {
            sampler: ph.depth_nearest_sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        };

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(std::slice::from_ref(&ubo_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&ground_img)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&albedo_samp)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&shadow_img)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&shadow_cmp_samp)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&shadow_depth_samp)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&depth_rcp_img)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(7)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&depth_lin_samp)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(8)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&depth_near_samp)),
        ];

        device.update_descriptor_sets(&writes, &[]);
    }
}

impl GltfRenderer {
    /// Update shadow history read/write descriptor bindings based on frame_count ping-pong.
    /// Call this every frame before recording the main render pass.
    pub unsafe fn update_shadow_history_descriptors(
        &self,
        model_set: vk::DescriptorSet,
        ground_set: vk::DescriptorSet,
        frame_count: u64,
    ) {
        let read_idx = (frame_count % 2) as usize;
        let write_idx = 1 - read_idx;
        let ph = &self.placeholders;

        let history_read_img = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: ph.shadow_history_views[read_idx],
            image_layout: vk::ImageLayout::GENERAL,
        };
        let history_write_img = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: ph.shadow_history_views[write_idx],
            image_layout: vk::ImageLayout::GENERAL,
        };

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(model_set)
                .dst_binding(9)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&history_read_img)),
            vk::WriteDescriptorSet::default()
                .dst_set(model_set)
                .dst_binding(11)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&history_write_img)),
            vk::WriteDescriptorSet::default()
                .dst_set(ground_set)
                .dst_binding(9)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&history_read_img)),
            vk::WriteDescriptorSet::default()
                .dst_set(ground_set)
                .dst_binding(11)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&history_write_img)),
        ];
        self.device.update_descriptor_sets(&writes, &[]);
    }
}

impl Drop for GltfRenderer {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().unwrap();

            // Merged geometry
            self.device.destroy_buffer(self.vertex_buffer, None);
            if let Some(alloc) = self.vertex_allocation.take() {
                let _ = self.allocator.lock().free(alloc);
            }
            self.device.destroy_buffer(self.index_buffer, None);
            if let Some(alloc) = self.index_allocation.take() {
                let _ = self.allocator.lock().free(alloc);
            }
            self.device.destroy_buffer(self.indirect_buffer, None);
            if let Some(alloc) = self.indirect_allocation.take() {
                let _ = self.allocator.lock().free(alloc);
            }

            // UBOs
            for ubo in &mut self.ubos {
                self.device.destroy_buffer(ubo.buffer, None);
                if let Some(alloc) = ubo.allocation.take() {
                    let _ = self.allocator.lock().free(alloc);
                }
            }

            // Placeholders
            let ph = &mut self.placeholders;
            self.device.destroy_image_view(ph.albedo_view, None);
            self.device.destroy_image(ph.albedo_image, None);
            if let Some(alloc) = ph.albedo_allocation.take() {
                let _ = self.allocator.lock().free(alloc);
            }
            self.device.destroy_sampler(ph.albedo_sampler, None);

            self.device.destroy_image_view(ph.ground_view, None);
            self.device.destroy_image(ph.ground_image, None);
            if let Some(alloc) = ph.ground_allocation.take() {
                let _ = self.allocator.lock().free(alloc);
            }

            self.device.destroy_image_view(ph.shadow_view, None);
            self.device.destroy_image(ph.shadow_image, None);
            if let Some(alloc) = ph.shadow_allocation.take() {
                let _ = self.allocator.lock().free(alloc);
            }
            self.device.destroy_sampler(ph.shadow_cmp_sampler, None);
            self.device.destroy_sampler(ph.shadow_depth_sampler, None);

            self.device.destroy_image_view(ph.depth_rcp_view, None);
            self.device.destroy_image(ph.depth_rcp_image, None);
            if let Some(alloc) = ph.depth_rcp_allocation.take() {
                let _ = self.allocator.lock().free(alloc);
            }
            self.device.destroy_sampler(ph.depth_linear_sampler, None);
            self.device.destroy_sampler(ph.depth_nearest_sampler, None);

            // Shadow history
            for idx in 0..2 {
                self.device.destroy_image_view(ph.shadow_history_views[idx], None);
                self.device.destroy_image(ph.shadow_history_images[idx], None);
                if let Some(alloc) = ph.shadow_history_allocations[idx].take() {
                    let _ = self.allocator.lock().free(alloc);
                }
            }
            self.device.destroy_sampler(ph.shadow_history_sampler, None);

            // Depth prepass resources
            if let Some(ref mut prepass) = self.depth_prepass {
                self.device.destroy_framebuffer(prepass.framebuffer, None);
                self.device.destroy_pipeline(prepass.pipeline, None);
                self.device.destroy_pipeline_layout(prepass.pipeline_layout, None);
                self.device.destroy_render_pass(prepass.render_pass, None);
                self.device.destroy_image_view(prepass.depth_rcp_view, None);
                self.device.destroy_image(prepass.depth_rcp_image, None);
                if let Some(alloc) = prepass.depth_rcp_allocation.take() {
                    let _ = self.allocator.lock().free(alloc);
                }
                self.device.destroy_image_view(prepass.depth_view, None);
                self.device.destroy_image(prepass.depth_image, None);
                if let Some(alloc) = prepass.depth_allocation.take() {
                    let _ = self.allocator.lock().free(alloc);
                }
            }

            self.device.destroy_descriptor_pool(self.ground_descriptor_pool, None);

            self.device.destroy_command_pool(self.command_pool, None);
        }
    }
}
