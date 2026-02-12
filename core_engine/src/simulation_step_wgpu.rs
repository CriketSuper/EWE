use std::sync::OnceLock;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
// Параметры шага для GPU
struct StepParams {
    total: u32,
    survive_mask: u32,
    birth_mask: u32,
    base_offset: u32,
    tile_cells: u32,
}

const SIM_STEP_SHADER: &str = include_str!("shaders/simulation_step.wgsl");

// Контекст WGPU для шага симуляции
struct GpuStepContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

static GPU_STEP_CTX: OnceLock<GpuStepContext> = OnceLock::new();

// Создаём WGPU контекст один раз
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
    let ctx = gpu_step_ctx();
    let device = &ctx.device;
    let queue = &ctx.queue;

    let total = read_buffer.len() as u32;
    // Конвертируем состояние в u32 для GPU
    let read_u32: Vec<u32> = read_buffer.iter().map(|&v| v as u32).collect();

    let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Step Params"),
        size: std::mem::size_of::<StepParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    // Буфер входного состояния
    let state_in = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("State In"),
        contents: bytemuck::cast_slice(&read_u32),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });

    // Буфер выходного состояния
    let state_out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("State Out"),
        size: (read_u32.len() * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    // Размеры чанков по клеткам
    let workgroup_size = 256u32;
    let max_workgroups = 65535u32;
    let max_chunk = workgroup_size * max_workgroups;
    let stripe_height = gpu_chunk_height.unwrap_or(256).max(1);
    let chunk_size = if size > 0 {
        let stripe_cells = (stripe_height as u64) * (size as u64);
        let mut cs = stripe_cells.min(max_chunk as u64);
        if cs == 0 {
            cs = 1;
        }
        cs as u32
    } else {
        let mut cs = (gpu_chunk_height.unwrap_or(1_048_576) as u64).min(max_chunk as u64);
        if cs == 0 {
            cs = 1;
        }
        cs as u32
    };

    // Кодировщик команд
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Sim Step Encoder"),
    });

    let mut base: u32 = 0;
    let mut chunk_idx: u32 = 0;
    let total_chunks = total.div_ceil(chunk_size);
    let progress_step = if total_chunks <= 100 {
        1
    } else {
        (total_chunks / 100).max(1)
    };
    while base < total {
        let remaining = total - base;
        let chunk = remaining.min(chunk_size);
        let groups = chunk.div_ceil(workgroup_size);

        let start = base as usize;
        let end = (base + chunk) as usize;

        // Собираем CSR тайла для текущего чанка
        let mut tile_offsets: Vec<u32> = Vec::with_capacity((chunk as usize) + 1);
        let mut tile_neighbors: Vec<u32> = Vec::new();
        tile_offsets.push(0);
        for i in start..end {
            let s = offsets[i] as usize;
            let e = offsets[i + 1] as usize;
            tile_neighbors.extend_from_slice(&neighbors[s..e]);
            tile_offsets.push(tile_neighbors.len() as u32);
        }

        let offsets_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Offsets Tile"),
            contents: bytemuck::cast_slice(&tile_offsets),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let neighbors_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Neighbors Tile"),
            contents: bytemuck::cast_slice(&tile_neighbors),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Sim Step Bind Group"),
            layout: &ctx.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: state_in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: state_out.as_entire_binding(),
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

        let params = StepParams {
            total,
            survive_mask: survive_mask as u32,
            birth_mask: birth_mask as u32,
            base_offset: base,
            tile_cells: chunk,
        };
        queue.write_buffer(&params_buffer, 0, bytemuck::cast_slice(&[params]));

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Sim Step Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&ctx.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }

        if verbose
            && ((chunk_idx + 1).is_multiple_of(progress_step) || (chunk_idx + 1) == total_chunks)
        {
            println!("GPU прогресс: {}/{}", chunk_idx + 1, total_chunks);
        }

        base += chunk;
        chunk_idx += 1;
    }

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("State Out Staging"),
        size: (read_u32.len() * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    encoder.copy_buffer_to_buffer(
        &state_out,
        0,
        &staging,
        0,
        (read_u32.len() * std::mem::size_of::<u32>()) as u64,
    );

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
