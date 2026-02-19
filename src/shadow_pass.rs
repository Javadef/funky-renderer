use ash::vk;
use ash::Device;
use std::sync::Arc;

pub const CASCADE_COUNT: usize = 4;
pub const SHADOW_MAP_SIZE: u32 = 2048;

/// Push constants matching shadow.vert.hlsl ShadowPushConstants
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ShadowPushConstants {
    pub model: glam::Mat4,
    pub cascade_index: i32,
    pub _pad: [i32; 3],
}

/// Shadow pass rendering context – owns render pass, pipeline, per-layer views & framebuffers.
pub struct ShadowPass {
    pub render_pass: vk::RenderPass,
    pub pipeline: vk::Pipeline,
    pub pipeline_layout: vk::PipelineLayout,
    pub layer_views: Vec<vk::ImageView>,      // one 2D view per cascade layer
    pub framebuffers: Vec<vk::Framebuffer>,    // one per cascade layer
    pub extent: vk::Extent2D,
}

impl ShadowPass {
    /// Create the shadow pass.
    ///
    /// * `shadow_image` – the 2D-array depth image (D32_SFLOAT, 4 layers)
    /// * `descriptor_set_layout` – the main descriptor set layout (binding 0 = UBO with light_view_proj)
    pub unsafe fn new(
        device: &Arc<Device>,
        shadow_image: vk::Image,
        descriptor_set_layout: vk::DescriptorSetLayout,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let extent = vk::Extent2D {
            width: SHADOW_MAP_SIZE,
            height: SHADOW_MAP_SIZE,
        };

        // --- Render pass (depth-only, stores result) ---
        let depth_attachment = vk::AttachmentDescription::default()
            .format(vk::Format::D32_SFLOAT)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

        let depth_ref = vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };

        let subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .depth_stencil_attachment(&depth_ref);

        let dependency = vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags::SHADER_READ)
            .dst_stage_mask(
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            )
            .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE);

        let render_pass_info = vk::RenderPassCreateInfo::default()
            .attachments(std::slice::from_ref(&depth_attachment))
            .subpasses(std::slice::from_ref(&subpass))
            .dependencies(std::slice::from_ref(&dependency));

        let render_pass = device.create_render_pass(&render_pass_info, None)?;

        // --- Per-layer 2D image views (one per cascade) ---
        let mut layer_views = Vec::with_capacity(CASCADE_COUNT);
        for layer in 0..CASCADE_COUNT as u32 {
            let view_info = vk::ImageViewCreateInfo::default()
                .image(shadow_image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::D32_SFLOAT)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: layer,
                    layer_count: 1,
                });
            layer_views.push(device.create_image_view(&view_info, None)?);
        }

        // --- Framebuffers (one per cascade, each using a single-layer view) ---
        let mut framebuffers = Vec::with_capacity(CASCADE_COUNT);
        for layer in 0..CASCADE_COUNT {
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(std::slice::from_ref(&layer_views[layer]))
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            framebuffers.push(device.create_framebuffer(&info, None)?);
        }

        // --- Pipeline (shadow.vert.spv + shadow.frag.spv) ---
        let vert_spv = include_bytes!("../shaders/hlsl/shadow.vert.spv");
        let frag_spv = include_bytes!("../shaders/hlsl/shadow.frag.spv");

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

        // Vertex layout (same as main pipeline)
        let binding_desc = vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<crate::gltf_loader::Vertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX);

        let attr_descs = [
            vk::VertexInputAttributeDescription {
                binding: 0,
                location: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                binding: 0,
                location: 1,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 12,
            },
            vk::VertexInputAttributeDescription {
                binding: 0,
                location: 2,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 24,
            },
            vk::VertexInputAttributeDescription {
                binding: 0,
                location: 3,
                format: vk::Format::R32G32_SFLOAT,
                offset: 36,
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
            .cull_mode(vk::CullModeFlags::BACK)   // standard back-face culling
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .depth_bias_enable(true)
            .depth_bias_constant_factor(2.0)  // moderate — shader normal offset handles the rest
            .depth_bias_slope_factor(2.0);     // contact ray march recovers edge detail

        let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);

        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS)
            .depth_bounds_test_enable(false);

        // Pipeline layout: same descriptor set layout (for UBO with light_view_proj)
        // + shadow push constants (model mat4 + cascade_index)
        let push_constant_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: std::mem::size_of::<ShadowPushConstants>() as u32,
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
            layer_views,
            framebuffers,
            extent,
        })
    }

    /// Record shadow pass commands for all cascades into `cmd`.
    /// The shadow map must already be in DEPTH_STENCIL_ATTACHMENT_OPTIMAL or UNDEFINED layout.
    /// After this call the shadow map layers are in DEPTH_STENCIL_ATTACHMENT_OPTIMAL.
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

        let clear_depth = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 1.0,
                stencil: 0,
            },
        };

        let stride = std::mem::size_of::<crate::gltf_renderer::DrawIndexedIndirectCommand>() as u32;

        for cascade in 0..CASCADE_COUNT {
            let rp_info = vk::RenderPassBeginInfo::default()
                .render_pass(self.render_pass)
                .framebuffer(self.framebuffers[cascade])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: self.extent,
                })
                .clear_values(std::slice::from_ref(&clear_depth));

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

            let push = ShadowPushConstants {
                model,
                cascade_index: cascade as i32,
                _pad: [0; 3],
            };
            let push_bytes = std::slice::from_raw_parts(
                &push as *const ShadowPushConstants as *const u8,
                std::mem::size_of::<ShadowPushConstants>(),
            );
            device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                push_bytes,
            );

            device.cmd_bind_vertex_buffers(cmd, 0, &[vertex_buffer], &[0]);
            device.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32);
            device.cmd_draw_indexed_indirect(cmd, indirect_buffer, 0, draw_count, stride);

            device.cmd_end_render_pass(cmd);
        }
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
