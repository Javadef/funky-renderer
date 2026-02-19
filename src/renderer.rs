use ash::vk;
use ash::{Device, Entry, Instance};
use gpu_allocator::vulkan::{Allocation, Allocator, AllocatorCreateDesc, AllocationCreateDesc, AllocationScheme};
use gpu_allocator::{AllocationSizes, MemoryLocation};
use parking_lot::Mutex;
use std::ffi::CString;
use std::sync::Arc;
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use crate::gltf_loader::Vertex;

pub struct VulkanRenderer {
    pub entry: Entry,
    pub instance: Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: Arc<Device>,
    pub graphics_queue: vk::Queue,
    pub present_queue: vk::Queue,
    pub surface_fn: ash::khr::surface::Instance,
    pub surface: vk::SurfaceKHR,
    pub swapchain_fn: ash::khr::swapchain::Device,
    pub swapchain: vk::SwapchainKHR,
    pub swapchain_images: Vec<vk::Image>,
    pub swapchain_image_views: Vec<vk::ImageView>,
    pub swapchain_format: vk::Format,
    pub swapchain_extent: vk::Extent2D,
    pub render_pass: vk::RenderPass,
    pub framebuffers: Vec<vk::Framebuffer>,
    pub pipeline_layout: vk::PipelineLayout,
    pub graphics_pipeline: vk::Pipeline,
    pub command_pool: vk::CommandPool,
    pub command_buffers: Vec<vk::CommandBuffer>,
    pub image_available_semaphores: Vec<vk::Semaphore>,
    pub render_finished_semaphores: Vec<vk::Semaphore>,
    pub in_flight_fences: Vec<vk::Fence>,
    pub images_in_flight: Vec<vk::Fence>, // per-swapchain-image fence tracking
    pub current_frame: usize,
    pub allocator: Arc<Mutex<Allocator>>,
    pub descriptor_set_layout: vk::DescriptorSetLayout,
    pub descriptor_pool: vk::DescriptorPool,
    pub descriptor_sets: Vec<vk::DescriptorSet>,
    pub graphics_queue_family_index: u32,
    pub framebuffer_resized: bool,
    // Depth buffer
    pub depth_image: vk::Image,
    pub depth_image_view: vk::ImageView,
    pub depth_allocation: Option<Allocation>,
    pub depth_format: vk::Format,
    pub pipeline_cache: vk::PipelineCache,
}

pub const MAX_FRAMES_IN_FLIGHT: usize = 2;

/// Matches HLSL FrameConstants in inc/frame_constants.hlsl exactly.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FrameConstants {
    pub view: glam::Mat4,
    pub proj: glam::Mat4,
    pub camera_pos: glam::Vec4,
    pub light_dir: glam::Vec4,
    pub light_view_proj: [glam::Mat4; 4], // CASCADE_COUNT
    pub cascade_splits: glam::Vec4,
    pub shadow_map_size: glam::Vec4,
    pub debug_flags: glam::Vec4,
    pub shadow_bias: glam::Vec4,
    pub prev_view_proj: glam::Mat4,
    pub contact_shadow_params: glam::Vec4,
}

impl Default for FrameConstants {
    fn default() -> Self {
        Self {
            view: glam::Mat4::IDENTITY,
            proj: glam::Mat4::IDENTITY,
            camera_pos: glam::Vec4::ZERO,
            light_dir: glam::vec4(0.0, -1.0, 0.0, 0.0),
            light_view_proj: [glam::Mat4::IDENTITY; 4],
            cascade_splits: glam::vec4(10.0, 25.0, 50.0, 100.0),
            shadow_map_size: glam::vec4(2048.0, 2048.0, 1.0 / 2048.0, 1.0 / 2048.0),
            debug_flags: glam::Vec4::ZERO,
            shadow_bias: glam::vec4(1.0, 0.001, 0.0, 0.0),
            prev_view_proj: glam::Mat4::IDENTITY,
            contact_shadow_params: glam::Vec4::ZERO,
        }
    }
}

/// Push constants matching HLSL PushConstants.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PushConstants {
    pub model: glam::Mat4,
    pub use_texture: i32,
    pub _pad: [i32; 3],
}

impl Default for PushConstants {
    fn default() -> Self {
        Self {
            model: glam::Mat4::IDENTITY,
            use_texture: 0,
            _pad: [0; 3],
        }
    }
}

impl VulkanRenderer {
    pub unsafe fn new(window: &winit::window::Window) -> Result<Self, Box<dyn std::error::Error>> {
        let entry = Entry::linked();

        // --- Instance with validation layers ---
        let app_name = CString::new("Funky Renderer")?;
        let engine_name = CString::new("No Engine")?;

        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 1, 0, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 1, 0, 0))
            .api_version(vk::API_VERSION_1_2);

        let mut extension_names = ash_window::enumerate_required_extensions(
            window.display_handle()?.as_raw(),
        )?
        .to_vec();

        // Add debug utils extension if validation layers are available
        let validation_layer_name = CString::new("VK_LAYER_KHRONOS_validation")?;
        let available_layers = entry.enumerate_instance_layer_properties()?;
        let has_validation = available_layers.iter().any(|layer| {
            let name = unsafe { std::ffi::CStr::from_ptr(layer.layer_name.as_ptr()) };
            name == validation_layer_name.as_c_str()
        });

        let mut layer_names_raw = Vec::new();
        if has_validation {
            extension_names.push(ash::ext::debug_utils::NAME.as_ptr());
            layer_names_raw.push(validation_layer_name.as_ptr());
            println!("  Validation layers: enabled");
        } else {
            println!("  Validation layers: not available");
        }

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&extension_names)
            .enabled_layer_names(&layer_names_raw);

        let instance = entry.create_instance(&create_info, None)?;

        // --- Surface ---
        let surface = ash_window::create_surface(
            &entry,
            &instance,
            window.display_handle()?.as_raw(),
            window.window_handle()?.as_raw(),
            None,
        )?;
        let surface_fn = ash::khr::surface::Instance::new(&entry, &instance);

        // --- Physical device ---
        let physical_devices = instance.enumerate_physical_devices()?;
        let physical_device = {
            let mut best = physical_devices[0];
            let mut best_score = 0u32;
            for &pd in &physical_devices {
                let props = instance.get_physical_device_properties(pd);
                let score = match props.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 100,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 50,
                    vk::PhysicalDeviceType::CPU => 10,
                    _ => 1,
                };
                if score > best_score {
                    best = pd;
                    best_score = score;
                }
            }
            best
        };

        let props = instance.get_physical_device_properties(physical_device);
        let device_name =
            std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
        println!("  GPU: {}", device_name);

        // --- Queue families ---
        let queue_families =
            instance.get_physical_device_queue_family_properties(physical_device);
        let graphics_queue_family_index = queue_families
            .iter()
            .enumerate()
            .find(|(i, qf)| {
                qf.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                    && surface_fn
                        .get_physical_device_surface_support(physical_device, *i as u32, surface)
                        .unwrap_or(false)
            })
            .map(|(i, _)| i as u32)
            .ok_or("No suitable queue family")?;

        // --- Logical device ---
        let queue_priorities = [1.0];
        let queue_create_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(graphics_queue_family_index)
            .queue_priorities(&queue_priorities);

        let device_extensions = [ash::khr::swapchain::NAME.as_ptr()];
        let features = vk::PhysicalDeviceFeatures::default()
            .multi_draw_indirect(true)
            .sampler_anisotropy(true)
            .fragment_stores_and_atomics(true);

        let device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_create_info))
            .enabled_extension_names(&device_extensions)
            .enabled_features(&features);

        let device =
            Arc::new(instance.create_device(physical_device, &device_create_info, None)?);
        let graphics_queue = device.get_device_queue(graphics_queue_family_index, 0);
        let present_queue = graphics_queue;

        // --- Allocator ---
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: (*device).clone(),
            physical_device,
            debug_settings: Default::default(),
            buffer_device_address: false,
            allocation_sizes: AllocationSizes::default(),
        })?;
        let allocator = Arc::new(Mutex::new(allocator));

        // --- Swapchain ---
        let surface_capabilities =
            surface_fn.get_physical_device_surface_capabilities(physical_device, surface)?;
        let surface_formats =
            surface_fn.get_physical_device_surface_formats(physical_device, surface)?;
        let present_modes =
            surface_fn.get_physical_device_surface_present_modes(physical_device, surface)?;
        let surface_format = surface_formats[0];

        // Pick present mode with MAILBOX fallback
        let present_mode = if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else {
            vk::PresentModeKHR::FIFO // guaranteed available
        };

        let swapchain_extent = surface_capabilities.current_extent;
        let max_images = if surface_capabilities.max_image_count == 0 {
            u32::MAX
        } else {
            surface_capabilities.max_image_count
        };
        let image_count = (surface_capabilities.min_image_count + 1).min(max_images);

        let swapchain_create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(surface_format.format)
            .image_color_space(surface_format.color_space)
            .image_extent(swapchain_extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(surface_capabilities.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode);

        let swapchain_fn = ash::khr::swapchain::Device::new(&instance, &device);
        let swapchain = swapchain_fn.create_swapchain(&swapchain_create_info, None)?;
        let swapchain_images = swapchain_fn.get_swapchain_images(swapchain)?;

        let swapchain_image_views: Vec<vk::ImageView> = swapchain_images
            .iter()
            .map(|&image| {
                let info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(surface_format.format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                device.create_image_view(&info, None)
            })
            .collect::<Result<Vec<_>, _>>()?;

        // --- Depth buffer ---
        let depth_format = vk::Format::D32_SFLOAT;
        let (depth_image, depth_image_view, depth_allocation) =
            Self::create_depth_resources(&device, &allocator, swapchain_extent, depth_format)?;

        // --- Render pass (color + depth) ---
        let attachments = [
            // Color attachment
            vk::AttachmentDescription::default()
                .format(surface_format.format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::PRESENT_SRC_KHR),
            // Depth attachment
            vk::AttachmentDescription::default()
                .format(depth_format)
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
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .src_access_mask(vk::AccessFlags::empty())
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

        // --- Descriptor set layout (9 bindings matching HLSL) ---
        let bindings = [
            // binding 0: FrameConstants UBO
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            // binding 1: albedo texture (SAMPLED_IMAGE)
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // binding 2: albedo sampler
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // binding 3: shadow map array (SAMPLED_IMAGE)
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // binding 4: shadow comparison sampler
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // binding 5: shadow depth sampler
            vk::DescriptorSetLayoutBinding::default()
                .binding(5)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // binding 6: scene depth reciprocal (SAMPLED_IMAGE)
            vk::DescriptorSetLayoutBinding::default()
                .binding(6)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // binding 7: depth linear sampler
            vk::DescriptorSetLayoutBinding::default()
                .binding(7)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // binding 8: depth nearest sampler
            vk::DescriptorSetLayoutBinding::default()
                .binding(8)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // binding 9: shadow history read (SAMPLED_IMAGE, RG16_SFLOAT)
            vk::DescriptorSetLayoutBinding::default()
                .binding(9)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // binding 10: shadow history sampler
            vk::DescriptorSetLayoutBinding::default()
                .binding(10)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // binding 11: shadow history write (STORAGE_IMAGE, RG16_SFLOAT)
            vk::DescriptorSetLayoutBinding::default()
                .binding(11)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];

        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&bindings);
        let descriptor_set_layout =
            device.create_descriptor_set_layout(&layout_info, None)?;

        // --- Pipeline layout (descriptor set + push constants) ---
        let push_constant_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: std::mem::size_of::<PushConstants>() as u32,
        };
        let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&descriptor_set_layout))
            .push_constant_ranges(std::slice::from_ref(&push_constant_range));
        let pipeline_layout =
            device.create_pipeline_layout(&pipeline_layout_info, None)?;

        // --- Graphics pipeline (HLSL shaders, 4-attribute vertex) ---
        let vert_spv = include_bytes!("../shaders/hlsl/main.vert.spv");
        let frag_spv = include_bytes!("../shaders/hlsl/main.frag.spv");

        // Pipeline cache — load from disk if available
        let pipeline_cache = {
            let cache_data = std::fs::read("pipeline.cache").unwrap_or_default();
            let cache_info = if cache_data.is_empty() {
                vk::PipelineCacheCreateInfo::default()
            } else {
                vk::PipelineCacheCreateInfo::default()
                    .initial_data(&cache_data)
            };
            device.create_pipeline_cache(&cache_info, None)
                .unwrap_or_else(|_| device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None).unwrap())
        };

        let vert_module = Self::create_shader_module(&device, vert_spv)?;
        let frag_module = Self::create_shader_module(&device, frag_spv)?;

        let main_name = CString::new("main")?;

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

        // Vertex layout: pos(3) + color(3) + normal(3) + texcoord(2)
        let binding_desc = vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<Vertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX);

        let attr_descs = [
            vk::VertexInputAttributeDescription {
                binding: 0,
                location: 0,
                format: vk::Format::R32G32B32_SFLOAT,
                offset: 0, // pos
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
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE);

        let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);

        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS)
            .depth_bounds_test_enable(false)
            .stencil_test_enable(false);

        let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false);

        let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(std::slice::from_ref(&color_blend_attachment));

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

        let graphics_pipeline = device
            .create_graphics_pipelines(pipeline_cache, &[pipeline_info], None)
            .map_err(|(_, e)| e)?[0];

        device.destroy_shader_module(vert_module, None);
        device.destroy_shader_module(frag_module, None);

        // --- Framebuffers (color + depth) ---
        let framebuffers: Vec<vk::Framebuffer> = swapchain_image_views
            .iter()
            .map(|&color_view| {
                let attachments = [color_view, depth_image_view];
                let info = vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&attachments)
                    .width(swapchain_extent.width)
                    .height(swapchain_extent.height)
                    .layers(1);
                device.create_framebuffer(&info, None)
            })
            .collect::<Result<Vec<_>, _>>()?;

        // --- Command pool & buffers ---
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(graphics_queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = device.create_command_pool(&pool_info, None)?;

        let cb_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
        let command_buffers = device.allocate_command_buffers(&cb_alloc)?;

        // --- Descriptor pool & sets (sized for all 9 bindings per frame) ---
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: MAX_FRAMES_IN_FLIGHT as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 4 * MAX_FRAMES_IN_FLIGHT as u32, // albedo, shadow, depth, shadow_history_read
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 6 * MAX_FRAMES_IN_FLIGHT as u32, // albedo, shadow cmp, shadow depth, linear, nearest, shadow_history
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: MAX_FRAMES_IN_FLIGHT as u32, // shadow_history_write
            },
        ];
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&pool_sizes)
            .max_sets(MAX_FRAMES_IN_FLIGHT as u32);
        let descriptor_pool = device.create_descriptor_pool(&dp_info, None)?;

        let layouts = vec![descriptor_set_layout; MAX_FRAMES_IN_FLIGHT];
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&layouts);
        let descriptor_sets = device.allocate_descriptor_sets(&ds_alloc)?;

        // --- Sync objects ---
        let sem_info = vk::SemaphoreCreateInfo::default();
        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);

        let mut image_available_semaphores = Vec::new();
        let mut in_flight_fences = Vec::new();

        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            image_available_semaphores.push(device.create_semaphore(&sem_info, None)?);
            in_flight_fences.push(device.create_fence(&fence_info, None)?);
        }

        // One render_finished semaphore per swapchain image (indexed by image_index)
        let mut render_finished_semaphores = Vec::new();
        for _ in 0..swapchain_images.len() {
            render_finished_semaphores.push(device.create_semaphore(&sem_info, None)?);
        }

        let images_in_flight = vec![vk::Fence::null(); swapchain_images.len()];

        Ok(Self {
            entry,
            instance,
            physical_device,
            device,
            graphics_queue,
            present_queue,
            surface_fn,
            surface,
            swapchain_fn,
            swapchain,
            swapchain_images,
            swapchain_image_views,
            swapchain_format: surface_format.format,
            swapchain_extent,
            render_pass,
            framebuffers,
            pipeline_layout,
            graphics_pipeline,
            command_pool,
            command_buffers,
            image_available_semaphores,
            render_finished_semaphores,
            in_flight_fences,
            images_in_flight,
            current_frame: 0,
            allocator,
            descriptor_set_layout,
            descriptor_pool,
            descriptor_sets,
            graphics_queue_family_index,
            framebuffer_resized: false,
            depth_image,
            depth_image_view,
            depth_allocation: Some(depth_allocation),
            depth_format,
            pipeline_cache,
        })
    }

    // --- Depth buffer helpers ---

    unsafe fn create_depth_resources(
        device: &Arc<Device>,
        allocator: &Arc<Mutex<Allocator>>,
        extent: vk::Extent2D,
        format: vk::Format,
    ) -> Result<(vk::Image, vk::ImageView, Allocation), Box<dyn std::error::Error>> {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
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
        let requirements = device.get_image_memory_requirements(image);

        let allocation = allocator.lock().allocate(&AllocationCreateDesc {
            name: "Depth Buffer",
            requirements,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        })?;

        device.bind_image_memory(image, allocation.memory(), allocation.offset())?;

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = device.create_image_view(&view_info, None)?;

        Ok((image, view, allocation))
    }

    // --- Swapchain recreation ---

    pub unsafe fn recreate_swapchain(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<(), vk::Result> {
        if width == 0 || height == 0 {
            return Ok(());
        }

        self.device.device_wait_idle()?;

        // Destroy old framebuffers and image views
        for &fb in &self.framebuffers {
            self.device.destroy_framebuffer(fb, None);
        }
        for &iv in &self.swapchain_image_views {
            self.device.destroy_image_view(iv, None);
        }

        // Destroy old depth buffer
        self.device.destroy_image_view(self.depth_image_view, None);
        self.device.destroy_image(self.depth_image, None);
        if let Some(alloc) = self.depth_allocation.take() {
            let _ = self.allocator.lock().free(alloc);
        }

        let old_swapchain = self.swapchain;

        let surface_capabilities = self
            .surface_fn
            .get_physical_device_surface_capabilities(self.physical_device, self.surface)?;

        let new_extent = if surface_capabilities.current_extent.width != u32::MAX {
            surface_capabilities.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(
                    surface_capabilities.min_image_extent.width,
                    surface_capabilities.max_image_extent.width,
                ),
                height: height.clamp(
                    surface_capabilities.min_image_extent.height,
                    surface_capabilities.max_image_extent.height,
                ),
            }
        };

        let max_images = if surface_capabilities.max_image_count == 0 {
            u32::MAX
        } else {
            surface_capabilities.max_image_count
        };
        let image_count = (surface_capabilities.min_image_count + 1).min(max_images);

        let present_modes = self
            .surface_fn
            .get_physical_device_surface_present_modes(self.physical_device, self.surface)?;
        let present_mode = if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else {
            vk::PresentModeKHR::FIFO
        };

        let sc_info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(image_count)
            .image_format(self.swapchain_format)
            .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
            .image_extent(new_extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(surface_capabilities.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .old_swapchain(old_swapchain);

        self.swapchain = self.swapchain_fn.create_swapchain(&sc_info, None)?;
        self.swapchain_fn.destroy_swapchain(old_swapchain, None);

        self.swapchain_images = self.swapchain_fn.get_swapchain_images(self.swapchain)?;
        self.swapchain_extent = new_extent;

        self.swapchain_image_views = self
            .swapchain_images
            .iter()
            .map(|&image| {
                let info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(self.swapchain_format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                self.device.create_image_view(&info, None)
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Recreate depth buffer at new size
        let (di, div, da) = Self::create_depth_resources(
            &self.device,
            &self.allocator,
            new_extent,
            self.depth_format,
        )
        .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
        self.depth_image = di;
        self.depth_image_view = div;
        self.depth_allocation = Some(da);

        // Recreate framebuffers
        self.framebuffers = self
            .swapchain_image_views
            .iter()
            .map(|&color_view| {
                let attachments = [color_view, self.depth_image_view];
                let info = vk::FramebufferCreateInfo::default()
                    .render_pass(self.render_pass)
                    .attachments(&attachments)
                    .width(new_extent.width)
                    .height(new_extent.height)
                    .layers(1);
                self.device.create_framebuffer(&info, None)
            })
            .collect::<Result<Vec<_>, _>>()?;

        self.images_in_flight = vec![vk::Fence::null(); self.swapchain_images.len()];

        // Resize render_finished_semaphores to match new swapchain image count
        let sem_info = vk::SemaphoreCreateInfo::default();
        // Destroy old
        for &s in &self.render_finished_semaphores {
            self.device.destroy_semaphore(s, None);
        }
        self.render_finished_semaphores.clear();
        for _ in 0..self.swapchain_images.len() {
            self.render_finished_semaphores.push(
                self.device.create_semaphore(&sem_info, None)?
            );
        }

        self.framebuffer_resized = false;
        Ok(())
    }

    // --- Helpers ---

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

impl Drop for VulkanRenderer {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().unwrap();

            // Sync objects
            for &s in &self.image_available_semaphores {
                self.device.destroy_semaphore(s, None);
            }
            for &s in &self.render_finished_semaphores {
                self.device.destroy_semaphore(s, None);
            }
            for &f in &self.in_flight_fences {
                self.device.destroy_fence(f, None);
            }

            self.device.destroy_command_pool(self.command_pool, None);

            for &fb in &self.framebuffers {
                self.device.destroy_framebuffer(fb, None);
            }

            // Depth buffer
            self.device.destroy_image_view(self.depth_image_view, None);
            self.device.destroy_image(self.depth_image, None);
            if let Some(alloc) = self.depth_allocation.take() {
                let _ = self.allocator.lock().free(alloc);
            }

            self.device
                .destroy_pipeline(self.graphics_pipeline, None);

            // Save pipeline cache to disk
            if let Ok(data) = self.device.get_pipeline_cache_data(self.pipeline_cache) {
                let _ = std::fs::write("pipeline.cache", &data);
            }
            self.device.destroy_pipeline_cache(self.pipeline_cache, None);

            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device.destroy_render_pass(self.render_pass, None);

            for &iv in &self.swapchain_image_views {
                self.device.destroy_image_view(iv, None);
            }
            self.swapchain_fn
                .destroy_swapchain(self.swapchain, None);

            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);

            // Drop allocator before device
            // (Arc will drop when last reference goes away)

            self.surface_fn.destroy_surface(self.surface, None);
        }
    }
}
