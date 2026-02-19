use ash::vk;
use ash::Device;
use rayon::prelude::*;
use std::sync::Arc;

use crate::gltf_renderer::{DrawIndexedIndirectCommand, DrawParams};
use crate::renderer::{PushConstants, MAX_FRAMES_IN_FLIGHT};

/// Minimum draw count to justify spinning up rayon threads.
/// Below this, a single thread records all commands — avoids rayon scheduling overhead.
const PARALLEL_DRAW_THRESHOLD: u32 = 64;

/// Per-thread, per-frame resources for parallel secondary command buffer recording.
struct ThreadResources {
    command_pool: vk::CommandPool,
    /// One secondary command buffer per frame-in-flight so we never reset
    /// a buffer that's still being consumed by the GPU.
    command_buffers: [vk::CommandBuffer; MAX_FRAMES_IN_FLIGHT],
}

pub struct MultiThreadedRenderer {
    device: Arc<Device>,
    threads: Vec<ThreadResources>,
}

impl MultiThreadedRenderer {
    pub fn new(device: &Arc<Device>, queue_family_index: u32) -> Self {
        let thread_count = rayon::current_num_threads().max(1);
        println!("  Parallel rendering: {} threads", thread_count);

        let mut threads = Vec::with_capacity(thread_count);

        for _ in 0..thread_count {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family_index)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let pool = unsafe { device.create_command_pool(&pool_info, None).unwrap() };

            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::SECONDARY)
                .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
            let cmds = unsafe { device.allocate_command_buffers(&alloc_info).unwrap() };

            let mut command_buffers = [vk::CommandBuffer::null(); MAX_FRAMES_IN_FLIGHT];
            for (i, &c) in cmds.iter().enumerate() {
                command_buffers[i] = c;
            }

            threads.push(ThreadResources {
                command_pool: pool,
                command_buffers,
            });
        }

        Self {
            device: device.clone(),
            threads,
        }
    }

    /// Number of worker threads available.
    pub fn thread_count(&self) -> usize {
        self.threads.len()
    }

    /// Record draw commands using indirect draws.
    ///
    /// When `draw_count < PARALLEL_DRAW_THRESHOLD`, uses a single thread to
    /// avoid rayon scheduling overhead. Above the threshold, splits the
    /// indirect draw buffer across rayon threads — each thread issues one
    /// `cmd_draw_indexed_indirect` covering its slice of draw commands.
    pub unsafe fn record_draws(
        &self,
        draw_params: &DrawParams,
        frame_index: usize,
        pipeline: vk::Pipeline,
        pipeline_layout: vk::PipelineLayout,
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        descriptor_set: vk::DescriptorSet,
        push: &PushConstants,
        viewport: vk::Viewport,
        scissor: vk::Rect2D,
    ) -> Vec<vk::CommandBuffer> {
        if draw_params.draw_count == 0 {
            return Vec::new();
        }

        let device = &self.device;
        let stride = std::mem::size_of::<DrawIndexedIndirectCommand>() as u32;

        // ---- Threshold guard: single-thread for small draw counts ----
        if draw_params.draw_count < PARALLEL_DRAW_THRESHOLD {
            let tr = &self.threads[0];
            let cmd = tr.command_buffers[frame_index];

            device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .unwrap();

            let inheritance = vk::CommandBufferInheritanceInfo::default()
                .render_pass(render_pass)
                .subpass(0)
                .framebuffer(framebuffer);

            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(
                    vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
                        | vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE,
                )
                .inheritance_info(&inheritance);

            device.begin_command_buffer(cmd, &begin_info).unwrap();
            device.cmd_set_viewport(cmd, 0, &[viewport]);
            device.cmd_set_scissor(cmd, 0, &[scissor]);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_layout,
                0,
                &[descriptor_set],
                &[],
            );

            let push_bytes = std::slice::from_raw_parts(
                push as *const PushConstants as *const u8,
                std::mem::size_of::<PushConstants>(),
            );
            device.cmd_push_constants(
                cmd,
                pipeline_layout,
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
            device.cmd_draw_indexed_indirect(
                cmd,
                draw_params.indirect_buffer,
                0,
                draw_params.draw_count,
                stride,
            );

            device.end_command_buffer(cmd).unwrap();
            return vec![cmd];
        }

        // ---- Parallel path: split indirect draws across threads ----
        let thread_count = self.threads.len();
        let chunks = Self::split_work(draw_params.draw_count as usize, thread_count);

        let secondary_cmds: Vec<vk::CommandBuffer> = chunks
            .into_par_iter()
            .map(|(thread_idx, start, end)| {
                let tr = &self.threads[thread_idx];
                let cmd = tr.command_buffers[frame_index];
                let draw_count = (end - start) as u32;
                let offset = (start as u64) * (stride as u64);

                device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .unwrap();

                let inheritance = vk::CommandBufferInheritanceInfo::default()
                    .render_pass(render_pass)
                    .subpass(0)
                    .framebuffer(framebuffer);

                let begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(
                        vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
                            | vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE,
                    )
                    .inheritance_info(&inheritance);

                device.begin_command_buffer(cmd, &begin_info).unwrap();
                device.cmd_set_viewport(cmd, 0, &[viewport]);
                device.cmd_set_scissor(cmd, 0, &[scissor]);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipeline_layout,
                    0,
                    &[descriptor_set],
                    &[],
                );

                let push_bytes = std::slice::from_raw_parts(
                    push as *const PushConstants as *const u8,
                    std::mem::size_of::<PushConstants>(),
                );
                device.cmd_push_constants(
                    cmd,
                    pipeline_layout,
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
                device.cmd_draw_indexed_indirect(
                    cmd,
                    draw_params.indirect_buffer,
                    offset,
                    draw_count,
                    stride,
                );

                device.end_command_buffer(cmd).unwrap();
                cmd
            })
            .collect();

        secondary_cmds
    }

    fn split_work(count: usize, threads: usize) -> Vec<(usize, usize, usize)> {
        let per_thread = count / threads;
        let remainder = count % threads;
        let mut result = Vec::new();
        let mut offset = 0;

        for t in 0..threads {
            let n = per_thread + if t < remainder { 1 } else { 0 };
            if n > 0 {
                result.push((t, offset, offset + n));
                offset += n;
            }
        }
        result
    }
}

impl Drop for MultiThreadedRenderer {
    fn drop(&mut self) {
        unsafe {
            for tr in &self.threads {
                self.device.destroy_command_pool(tr.command_pool, None);
            }
        }
    }
}
