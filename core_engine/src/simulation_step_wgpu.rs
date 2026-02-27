use std::sync::OnceLock;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct StepParams {
    total: u32,
    survive_mask: u32,
    birth_mask: u32,
    base_offset: u32,
    chunk_cells: u32,
}

const SIM_STEP_SHADER: &str = include_str!("shaders/simulation_step.wgsl");

struct GpuStepContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

static GPU_STEP_CTX: OnceLock<GpuStepContext> = OnceLock::new();

fn gpu_step_ctx() -> &'static GpuStepContext {
    GPU_STEP_CTX.get_or_init(|| {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .expect("Failed to find an appropriate adapter");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
            },
            None,
        ))
        .expect("Failed to create device");

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Simulation Step Shader"),
            source: wgpu::ShaderSource::Wgsl(SIM_STEP_SHADER.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sim Step Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Sim Step Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Sim Step Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "step",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        GpuStepContext {
            device,
            queue,
            bind_group_layout,
            pipeline,
        }
    })
}

fn compute_chunk_size(total: u32, size: usize, gpu_chunk_height: Option<u32>) -> u32 {
    if total == 0 {
        return 1;
    }

    let workgroup_size = 256u32;
    let max_workgroups = 65535u32;
    let max_chunk = workgroup_size * max_workgroups;
    let stripe_height = gpu_chunk_height.unwrap_or(256).max(1);

    let candidate = if size > 0 {
        let stripe_cells = (stripe_height as u64) * (size as u64);
        stripe_cells.min(max_chunk as u64)
    } else {
        (gpu_chunk_height.unwrap_or(1_048_576) as u64).min(max_chunk as u64)
    };

    let chunk = candidate.max(1).min(total as u64);
    chunk as u32
}

fn readback_u8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &wgpu::Buffer,
    elems: usize,
) -> Vec<u8> {
    let bytes_len = (elems * std::mem::size_of::<u32>()) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("State Out Staging"),
        size: bytes_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Readback Encoder"),
    });
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, bytes_len);
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (sender, receiver) = futures::channel::oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        sender.send(r).unwrap();
    });
    device.poll(wgpu::Maintain::Wait);
    pollster::block_on(async { receiver.await.unwrap().unwrap() });

    let data = slice.get_mapped_range();
    let out_u32: &[u32] = bytemuck::cast_slice(&data);
    let out: Vec<u8> = out_u32.iter().map(|&v| v as u8).collect();

    drop(data);
    staging.unmap();
    out
}

#[allow(clippy::too_many_arguments)]
pub fn simulation_step_wgpu(
    read_buffer: &[u8],
    offsets: &[u32],
    neighbors: &[u32],
    size: usize,
    survive_mask: u16,
    birth_mask: u16,
    gpu_chunk_height: Option<u32>,
    verbose: bool,
) -> Vec<u8> {
    simulation_steps_wgpu(
        read_buffer,
        offsets,
        neighbors,
        size,
        survive_mask,
        birth_mask,
        1,
        gpu_chunk_height,
        verbose,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulation_steps_wgpu(
    read_buffer: &[u8],
    offsets: &[u32],
    neighbors: &[u32],
    size: usize,
    survive_mask: u16,
    birth_mask: u16,
    steps: usize,
    gpu_chunk_height: Option<u32>,
    verbose: bool,
) -> Vec<u8> {
    if steps == 0 {
        return read_buffer.to_vec();
    }

    let ctx = gpu_step_ctx();
    let device = &ctx.device;
    let queue = &ctx.queue;

    let total = read_buffer.len() as u32;
    if total == 0 {
        return Vec::new();
    }
    let read_u32: Vec<u32> = read_buffer.iter().map(|&v| v as u32).collect();

    let state_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("State A"),
        contents: bytemuck::cast_slice(&read_u32),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });

    let state_b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("State B"),
        size: (read_u32.len() * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let offsets_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Offsets Buffer"),
        contents: bytemuck::cast_slice(offsets),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let neighbors_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Neighbors Buffer"),
        contents: bytemuck::cast_slice(neighbors),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let workgroup_size = 256u32;
    let chunk_size = compute_chunk_size(total, size, gpu_chunk_height);
    let total_chunks = total.div_ceil(chunk_size) as usize;
    let chunk_progress_step = if total_chunks <= 100 {
        1
    } else {
        (total_chunks / 100).max(1)
    };
    let step_progress_step = if steps <= 100 {
        1
    } else {
        (steps / 100).max(1)
    };

    // Build immutable chunk descriptors (params + bind groups) once.
    // This avoids write-after-write hazards on one uniform buffer when many chunks are encoded.
    let mut groups_per_chunk: Vec<u32> = Vec::with_capacity(total_chunks);
    let mut bind_groups_ab: Vec<wgpu::BindGroup> = Vec::with_capacity(total_chunks);
    let mut bind_groups_ba: Vec<wgpu::BindGroup> = Vec::with_capacity(total_chunks);
    let mut _params_buffers: Vec<wgpu::Buffer> = Vec::with_capacity(total_chunks);

    let mut base: u32 = 0;
    while base < total {
        let remaining = total - base;
        let chunk = remaining.min(chunk_size);
        let groups = chunk.div_ceil(workgroup_size);

        let params = StepParams {
            total,
            survive_mask: survive_mask as u32,
            birth_mask: birth_mask as u32,
            base_offset: base,
            chunk_cells: chunk,
        };
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Step Params"),
            contents: bytemuck::cast_slice(&[params]),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bind_group_ab = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Sim Step Bind Group A->B"),
            layout: &ctx.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: state_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: state_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: offsets_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: neighbors_buffer.as_entire_binding(),
                },
            ],
        });

        let bind_group_ba = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Sim Step Bind Group B->A"),
            layout: &ctx.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: state_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: state_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: offsets_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: neighbors_buffer.as_entire_binding(),
                },
            ],
        });

        groups_per_chunk.push(groups);
        bind_groups_ab.push(bind_group_ab);
        bind_groups_ba.push(bind_group_ba);
        _params_buffers.push(params_buffer);

        base += chunk;
    }

    for step_idx in 0..steps {
        let bind_groups = if step_idx.is_multiple_of(2) {
            &bind_groups_ab
        } else {
            &bind_groups_ba
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Sim Step Encoder"),
        });

        for (chunk_idx, bind_group) in bind_groups.iter().enumerate() {
            let groups = groups_per_chunk[chunk_idx];
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Sim Step Pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&ctx.pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }

            if verbose
                && (((chunk_idx + 1) % chunk_progress_step == 0) || (chunk_idx + 1) == total_chunks)
            {
                println!(
                    "GPU chunks step {}/{}: {}/{}",
                    step_idx + 1,
                    steps,
                    chunk_idx + 1,
                    total_chunks
                );
            }
        }

        queue.submit(Some(encoder.finish()));

        if verbose && ((step_idx + 1).is_multiple_of(step_progress_step) || (step_idx + 1) == steps)
        {
            println!("GPU steps progress: {}/{}", step_idx + 1, steps);
        }
    }

    let final_buffer = if steps.is_multiple_of(2) {
        &state_a
    } else {
        &state_b
    };
    readback_u8(device, queue, final_buffer, read_u32.len())
}
