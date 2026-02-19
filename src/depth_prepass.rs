use ash::vk;
use ash::Device;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};
use gpu_allocator::MemoryLocation;
use parking_lot::Mutex;
use std::sync::Arc;

/// Depth prepass: renders all scene geometry into a full-resolution R32_SFLOAT
/// color target storing reciprocal view-depth (1 / view_z).
///
/// This image is then sampled by the main fragment shader for screen-space
/// contact shadow ray marching (Tiny Glade Pillar 2).
///
/// Uses the same vertex shader (`main.vert.hlsl`) but a minimal fragment
/// shader (`depth_prepass.frag.hlsl`) that writes `1.0 / view_depth`.
pub struct DepthPrepass {
    pub render_pass: vk::RenderPass,
    pub pipeline: vk::Pipeline,
    pub pipeline_layout: vk::PipelineLayout,
    pub framebuffer: vk::Framebuffer,
    // R32_SFLOAT color target for reciprocal view-depth
    pub depth_rcp_image: vk::Image,
    pub depth_rcp_view: vk::ImageView,
    pub depth_rcp_allocation: Option<Allocation>,
    // D32_SFLOAT depth attachment (for proper depth testing during prepass)
    pub depth_image: vk::Image,
    pub depth_view: vk::ImageView,
    pub depth_allocation: Option<Allocation>,
    pub extent: vk::Extent2D,
}

/// Push constants for the depth prepass — must match main.vert.hlsl PushConstants
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PrepassPushConstants {
    pub model: glam::Mat4,
    pub use_texture: i32,
    pub _pad: [i32; 3],
}

impl DepthPrepass {
    /// Create the depth prepass.
    ///
    /// * `extent` — swapchain extent (full resolution)
    /// * `descriptor_set_layout` — the main descriptor set layout (binding 0 = UBO)
    pub unsafe fn new(
        device: &Arc<Device>,
        allocator: &Arc<Mutex<Allocator>>,
        extent: vk::Extent2D,
        descriptor_set_layout: vk::DescriptorSetLayout,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // --- Create R32_SFLOAT color image for reciprocal depth ---
        let (depth_rcp_image, depth_rcp_view, depth_rcp_allocation) =
            Self::create_color_image(device, allocator, extent)?;

        // --- Create D32_SFLOAT depth attachment ---
        let (depth_image, depth_view, depth_allocation) =
            Self::create_depth_image(device, allocator, extent)?;

        // --- Render pass ---
        let attachments = [
            // Attachment 0: R32_SFLOAT color (reciprocal depth output)
            vk::AttachmentDescription::default()
                .format(vk::Format::R32_SFLOAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            // Attachment 1: D32_SFLOAT depth (for correct Z-testing)
            vk::AttachmentDescription::default()
                .format(vk::Format::D32_SFLOAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];

        let color_ref = vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        };
        let depth_ref = vk::AttachmentReference {
            attachment: 1,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };

        let subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(std::slice::from_ref(&color_ref))
            .depth_stencil_attachment(&depth_ref);

        let dependency = vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags::SHADER_READ)
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            );

        let render_pass_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(std::slice::from_ref(&subpass))
            .dependencies(std::slice::from_ref(&dependency));

        let render_pass = device.create_render_pass(&render_pass_info, None)?;

        // --- Framebuffer ---
        let fb_attachments = [depth_rcp_view, depth_view];
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&fb_attachments)
            .width(extent.width)
            .height(extent.height)
            .layers(1);
        let framebuffer = device.create_framebuffer(&fb_info, None)?;

        // --- Pipeline ---
        let vert_spv = include_bytes!("../shaders/hlsl/main.vert.spv");
        let frag_spv = include_bytes!("../shaders/hlsl/depth_prepass.frag.spv");

        let vert_module = Self::create_shader_module(device, vert_spv)?;
        let frag_module = Self::create_shader_module(device, frag_spv)?;

        let main_name = std::ffi::CString::new("main")?;
        let shader_stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert_module)
                .name(&main_name),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_module)
                .name(&main_name),
        ];

        // Vertex layout — same as main pipeline
        let binding_desc = vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<crate::gltf_loader::Vertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX);

        let attr_descs = [
            vk::VertexInputAttributeDescription {
                binding: 0,
                location: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0, // position
            },
            vk::VertexInputAttributeDescription {
                binding: 0,
                location: 1,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 12, // color
            },
            vk::VertexInputAttributeDescription {
                binding: 0,
                location: 2,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 24, // normal
            },
            vk::VertexInputAttributeDescription {
                binding: 0,
                location: 3,
                format: vk::Format::R32G32_SFLOAT,
                offset: 36, // tex_coord
            },
        ];

        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(std::slice::from_ref(&binding_desc))
            .vertex_attribute_descriptions(&attr_descs);

        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);

        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);

        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .line_width(1.0)
            .cull_mode(vk::CullModeFlags::BACK)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .depth_bias_enable(false);

        let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);

        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS)
            .depth_bounds_test_enable(false);

        // Single R32_SFLOAT color blend (no blending, just write)
        let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::R) // Only R channel
            .blend_enable(false);

        let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(std::slice::from_ref(&color_blend_attachment));

        // Push constants: model mat4 + use_texture + padding (same as main pipeline)
        let push_constant_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: std::mem::size_of::<PrepassPushConstants>() as u32,
        };

        let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&descriptor_set_layout))
            .push_constant_ranges(std::slice::from_ref(&push_constant_range));
        let pipeline_layout = device.create_pipeline_layout(&pipeline_layout_info, None)?;

        let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&shader_stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blending)
            .dynamic_state(&dynamic_state)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0);

        let pipeline = device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
            .map_err(|(_, e)| e)?[0];

        device.destroy_shader_module(vert_module, None);
        device.destroy_shader_module(frag_module, None);

        Ok(Self {
            render_pass,
            pipeline,
            pipeline_layout,
            framebuffer,
            depth_rcp_image,
            depth_rcp_view,
            depth_rcp_allocation: Some(depth_rcp_allocation),
            depth_image,
            depth_view,
            depth_allocation: Some(depth_allocation),
            extent,
        })
    }

    /// Record the depth prepass for all scene geometry.
    pub unsafe fn record(
        &self,
        device: &Device,
        cmd: vk::CommandBuffer,
        descriptor_set: vk::DescriptorSet,
        vertex_buffer: vk::Buffer,
        index_buffer: vk::Buffer,
        indirect_buffer: vk::Buffer,
        draw_count: u32,
        model: glam::Mat4,
    ) {
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.extent.width as f32,
            height: self.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: self.extent,
        };

        let clear_values = [
            // R32_SFLOAT color: clear to 0 (= infinite distance)
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                },
            },
            // D32_SFLOAT depth: clear to 1.0
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
        ];

        let rp_info = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(self.framebuffer)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: self.extent,
            })
            .clear_values(&clear_values);

        device.cmd_begin_render_pass(cmd, &rp_info, vk::SubpassContents::INLINE);

        device.cmd_set_viewport(cmd, 0, &[viewport]);
        device.cmd_set_scissor(cmd, 0, &[scissor]);
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            self.pipeline_layout,
            0,
            &[descriptor_set],
            &[],
        );

        let push = PrepassPushConstants {
            model,
            use_texture: 0,
            _pad: [0; 3],
        };
        let push_bytes = std::slice::from_raw_parts(
            &push as *const PrepassPushConstants as *const u8,
            std::mem::size_of::<PrepassPushConstants>(),
        );
        device.cmd_push_constants(
            cmd,
            self.pipeline_layout,
            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            0,
            push_bytes,
        );

        device.cmd_bind_vertex_buffers(cmd, 0, &[vertex_buffer], &[0]);
        device.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32);

        let stride =
            std::mem::size_of::<crate::gltf_renderer::DrawIndexedIndirectCommand>() as u32;
        device.cmd_draw_indexed_indirect(cmd, indirect_buffer, 0, draw_count, stride);

        device.cmd_end_render_pass(cmd);
    }

    // --- Image creation helpers ---

    unsafe fn create_color_image(
        device: &Arc<Device>,
        allocator: &Arc<Mutex<Allocator>>,
        extent: vk::Extent2D,
    ) -> Result<(vk::Image, vk::ImageView, Allocation), Box<dyn std::error::Error>> {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R32_SFLOAT)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = device.create_image(&image_info, None)?;
        let reqs = device.get_image_memory_requirements(image);
        let alloc = allocator.lock().allocate(&AllocationCreateDesc {
            name: "Depth Prepass RCP Color",
            requirements: reqs,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;
        device.bind_image_memory(image, alloc.memory(), alloc.offset())?;

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R32_SFLOAT)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = device.create_image_view(&view_info, None)?;

        Ok((image, view, alloc))
    }

    unsafe fn create_depth_image(
        device: &Arc<Device>,
        allocator: &Arc<Mutex<Allocator>>,
        extent: vk::Extent2D,
    ) -> Result<(vk::Image, vk::ImageView, Allocation), Box<dyn std::error::Error>> {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::D32_SFLOAT)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = device.create_image(&image_info, None)?;
        let reqs = device.get_image_memory_requirements(image);
        let alloc = allocator.lock().allocate(&AllocationCreateDesc {
            name: "Depth Prepass Depth",
            requirements: reqs,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;
        device.bind_image_memory(image, alloc.memory(), alloc.offset())?;

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::D32_SFLOAT)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = device.create_image_view(&view_info, None)?;

        Ok((image, view, alloc))
    }

    unsafe fn create_shader_module(
        device: &Device,
        code: &[u8],
    ) -> Result<vk::ShaderModule, vk::Result> {
        let code_u32: Vec<u32> = code
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let info = vk::ShaderModuleCreateInfo::default().code(&code_u32);
        device.create_shader_module(&info, None)
    }
}

impl Drop for DepthPrepass {
    fn drop(&mut self) {
        // Note: cleanup is handled by the parent GltfRenderer which owns the device
        // This is intentional — the device Arc is not stored here to avoid cycles.
        // The GltfRenderer must call device.destroy_* on our resources before dropping.
    }
}
