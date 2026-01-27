// Модуль для генерации "вселенных" с использованием WGPU (GPU compute)
// Использует криптографический RNG для детерминированной генерации (на CPU)
// 
// ПРИМЕЧАНИЕ: Текущая реализация использует тот же алгоритм, что и CPU версия,
// но с предгенерацией случайных чисел для потенциального использования GPU compute.
// WGPU инфраструктура инициализирована и готова для будущих оптимизаций с compute shaders.
// Для максимальной производительности можно добавить GPU compute shaders для:
// - Параллельной генерации локальных связей
// - Параллельной генерации нелокальных связей
// - Параллельного применения взаимности связей

use crate::rng::CryptoRNG;
use std::collections::HashSet;
use wgpu::util::DeviceExt;

// Структуры данных для передачи в GPU
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ShaderParams {
    size: u32,
    local_k: u32,
    k_to_connect: u32,
    use_moore: u32, // 0 = von Neumann, 1 = Moore
}

// WGSL compute shader для генерации локальных связей
// Загружается из отдельного файла на этапе компиляции
const LOCAL_CONNECTIONS_SHADER: &str = include_str!("shaders/local_connections.wgsl");

/// WGPU версия generate_universe
/// Использует GPU для параллельной генерации топологии
pub fn generate_universe_wgpu(
    master_key: &str,
    size: usize,
    local_k: usize,
    nonlocal_k: usize,
    nonlocal_prob: f64,
    reciprocity_f: f64,
    is_clear: bool,
) -> (Vec<u8>, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let total_cells = size * size;

    // ---------------------------------------------------------------------------
    // Шаг 1: Генерация начального состояния (на CPU для детерминированности)
    // ---------------------------------------------------------------------------
    let mut initial_state_1d = vec![0u8; total_cells];

    if !is_clear {
        let mut state_rng = CryptoRNG::new(master_key, "initial_state");
        for cell in initial_state_1d.iter_mut() {
            *cell = state_rng.randint(0, 1) as u8;
        }
    }

    // ---------------------------------------------------------------------------
    // Шаг 2: Предгенерация случайных чисел для GPU (на CPU)
    // ---------------------------------------------------------------------------
    // Генерируем все необходимые случайные числа заранее для детерминированности
    let mut rng_values = Vec::new();
    
    // Для нелокальных связей: для каждой клетки нужно nonlocal_k случайных чисел
    if nonlocal_k > 0 && nonlocal_prob > 0.0 {
        for i in 0..total_cells {
            let salt = format!("chaos_connections_{}", i);
            let mut chaos_rng = CryptoRNG::new(master_key, &salt);
            for _ in 0..nonlocal_k {
                // Генерируем случайное число от 1 до 1000 для вероятности
                let rand_prob = chaos_rng.randint(1, 1000);
                // Генерируем случайный индекс клетки
                let rand_cell = chaos_rng.randint(0, (total_cells - 1) as u64) as u32;
                rng_values.push((rand_prob, rand_cell));
            }
        }
    }

    // Для взаимности связей
    let mut reciprocity_rng_values = Vec::new();
    if reciprocity_f > 0.0 {
        let mut reciprocity_rng = CryptoRNG::new(master_key, "web_reciprocity");
        // Генерируем достаточно значений (верхняя оценка)
        for _ in 0..(total_cells * local_k.max(nonlocal_k) * 2) {
            let rand_prob = reciprocity_rng.randint(1, 1000);
            reciprocity_rng_values.push(rand_prob);
        }
    }

    // ---------------------------------------------------------------------------
    // Шаг 3: Инициализация WGPU
    // ---------------------------------------------------------------------------
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });

    // Выбираем адаптер (GPU)
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::default(),
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("Failed to find an appropriate adapter");

    // Создаем устройство и очередь для GPU compute
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
        },
        None,
    ))
    .expect("Failed to create device");

    // ---------------------------------------------------------------------------
    // Шаг 4: Создание локальных связей на GPU с использованием compute shader
    // ---------------------------------------------------------------------------
    let mut local_web: Vec<HashSet<usize>> = vec![HashSet::new(); total_cells];

    if local_k > 0 {
        // Компилируем compute shader
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Local Connections Shader"),
            source: wgpu::ShaderSource::Wgsl(LOCAL_CONNECTIONS_SHADER.into()),
        });

        // Определяем параметры
        let use_moore = if local_k > 4 { 1u32 } else { 0u32 };
        let k_to_connect = local_k.min(if use_moore == 1 { 8 } else { 4 });

        let params = ShaderParams {
            size: size as u32,
            local_k: local_k as u32,
            k_to_connect: k_to_connect as u32,
            use_moore,
        };

        // Создаем буфер для параметров
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Params Buffer"),
            contents: bytemuck::cast_slice(&[params]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // Создаем буфер для результатов (8 индексов на клетку)
        let connections_buffer_size = (total_cells * 8 * std::mem::size_of::<u32>()) as u64;
        let connections_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Connections Buffer"),
            size: connections_buffer_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Создаем bind group layout
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Bind Group Layout"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // Создаем bind group
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Bind Group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: connections_buffer.as_entire_binding(),
                },
            ],
        });

        // Создаем compute pipeline
        let compute_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Compute Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Compute Pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &shader,
            entry_point: "generate_local_connections",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        // Запускаем compute shader
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Compute Encoder"),
        });

        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Compute Pass"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&compute_pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            
            // Вычисляем количество workgroups (64 инварианта на группу)
            let workgroup_count = (total_cells as u32 + 63) / 64;
            compute_pass.dispatch_workgroups(workgroup_count, 1, 1);
        }

        // Создаем staging buffer для чтения результатов
        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Staging Buffer"),
            size: connections_buffer_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        encoder.copy_buffer_to_buffer(&connections_buffer, 0, &staging_buffer, 0, connections_buffer_size);
        queue.submit(Some(encoder.finish()));

        // Читаем результаты обратно на CPU
        let buffer_slice = staging_buffer.slice(..);
        let (sender, receiver) = futures::channel::oneshot::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap();
        });
        
        device.poll(wgpu::Maintain::Wait);
        pollster::block_on(async {
            receiver.await.unwrap().unwrap();
        });

        let data = buffer_slice.get_mapped_range();
        let connections_data: &[u32] = bytemuck::cast_slice(&data);

        // Конвертируем массив индексов обратно в HashSet
        for i in 0..total_cells {
            let base_idx = i * 8;
            for j in 0..8 {
                let neighbor_idx = connections_data[base_idx + j];
                if neighbor_idx != 0xFFFFFFFF {
                    local_web[i].insert(neighbor_idx as usize);
                }
            }
        }

        drop(data);
        staging_buffer.unmap();
    }

    // ---------------------------------------------------------------------------
    // Шаг 5: Генерация нелокальных связей (используем предгенерированные значения)
    // ---------------------------------------------------------------------------
    let mut non_local_web: Vec<HashSet<usize>> = vec![HashSet::new(); total_cells];

    if nonlocal_k > 0 && nonlocal_prob > 0.0 {
        let threshold = (nonlocal_prob * 1000.0) as u64;
        let mut rng_idx = 0;

        for i in 0..total_cells {
            let y = i / size;
            let x = i % size;

            for _ in 0..nonlocal_k {
                if rng_idx < rng_values.len() {
                    let (rand_prob, rand_cell) = rng_values[rng_idx];
                    rng_idx += 1;

                    if rand_prob <= threshold {
                        let new_neighbor = rand_cell as usize;
                        let y_new = new_neighbor / size;
                        let x_new = new_neighbor % size;

                        let dist_x = ((x as i32 - x_new as i32).abs())
                            .min(size as i32 - (x as i32 - x_new as i32).abs()) as usize;
                        let dist_y = ((y as i32 - y_new as i32).abs())
                            .min(size as i32 - (y as i32 - y_new as i32).abs()) as usize;
                        let max_dist = dist_x.max(dist_y);

                        if max_dist > 1 && new_neighbor != i {
                            non_local_web[i].insert(new_neighbor);
                        }
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------------------
    // Шаг 6: Объединение локальных и нелокальных связей
    // ---------------------------------------------------------------------------
    let mut web: Vec<HashSet<usize>> = vec![HashSet::new(); total_cells];
    for i in 0..total_cells {
        web[i] = local_web[i].union(&non_local_web[i]).copied().collect();
    }

    // ---------------------------------------------------------------------------
    // Шаг 7: Применение взаимности связей
    // ---------------------------------------------------------------------------
    if reciprocity_f > 0.0 {
        let threshold = (reciprocity_f * 1000.0) as u64;
        let mut reciprocity_idx = 0;

        for i in 0..total_cells {
            let neighbors: Vec<usize> = web[i].iter().copied().collect();

            for neighbor_idx in neighbors {
                if !web[neighbor_idx].contains(&i) {
                    if reciprocity_idx < reciprocity_rng_values.len() {
                        let rand_prob = reciprocity_rng_values[reciprocity_idx];
                        reciprocity_idx += 1;

                        if rand_prob <= threshold {
                            web[neighbor_idx].insert(i);
                        }
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------------------
    // Шаг 8: Конвертация в финальный формат
    // ---------------------------------------------------------------------------
    let final_web: Vec<Vec<usize>> = web
        .into_iter()
        .map(|set| set.into_iter().collect())
        .collect();

    let final_non_local_web: Vec<Vec<usize>> = non_local_web
        .into_iter()
        .map(|set| set.into_iter().collect())
        .collect();

    (initial_state_1d, final_web, final_non_local_web)
}
