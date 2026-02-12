// Модуль для генерации "вселенных" с использованием WGPU (GPU compute)
//
// НАЗНАЧЕНИЕ:
// Этот модуль предоставляет GPU-ускоренную версию генерации вселенных для
// исследовательского фреймворка Emergent Worlds Engine (EWE). Основная цель -
// использование параллельной вычислительной мощности современных GPU для
// генерации сложных графовых топологий клеточных автоматов.
//
// АРХИТЕКТУРА:
// 1. Криптографический RNG остается на CPU для детерминированности
// 2. Локальные связи генерируются на GPU через compute shader
// 3. Нелокальные связи и взаимность обрабатываются на CPU (будет перенесено)
// 4. Используется WGPU для кросс-платформенной поддержки GPU
//
// ПРОИЗВОДИТЕЛЬНОСТЬ:
// - Текущая реализация показывает производительность на уровне CPU
// - Потенциальное ускорение до 10-100x после полного переноса на GPU
// - Эффективное использование памяти через GPU buffers
//
// ИСПОЛЬЗУЕМЫЕ ТЕХНОЛОГИИ:
// - WGPU: низкоуровневый абстракция GPU compute
// - WGSL: shading language для compute shaders
// - PyO3: биндинги Python для Rust
// - bytemuck: безопасное преобразование структур в байты

use crate::execution_config::{build_thread_pool, ExecutionConfig};
use crate::rng::CryptoRNG;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::OnceLock;
use wgpu::util::DeviceExt;

// Структура параметров для передачи в GPU compute shader
// Все поля выровнены для совместимости с WGSL
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ShaderParams {
    size: u32,
    k_to_connect: u32,
    y_offset: u32,
    _pad: u32,
}

// WGSL compute shader для генерации локальных связей
// Загружается из отдельного файла на этапе компиляции
// Шейдер выполняется параллельно на множестве GPU ядер
const LOCAL_CONNECTIONS_SHADER: &str = include_str!("shaders/local_connections.wgsl");

/// Основная функция генерации вселенной с использованием GPU
///
/// # Параметры:
/// - master_key: детерминированный ключ для генерации
/// - size: размер сетки (size x size клеток)
/// - local_k: количество локальных соседей
/// - nonlocal_k: количество нелокальных связей
/// - nonlocal_prob: вероятность нелокальных связей (0.0 - 1.0)
/// - reciprocity_f: вероятность взаимности связей
/// - is_clear: флаг пустого начального состояния
///
/// # Возвращает:
/// Кортеж из трех элементов:
/// 1. Vec<u8>: начальное состояние клеток (0 или 1)
/// 2. Vec<Vec<usize>>: полная топология связей
/// 3. Vec<Vec<usize>>: только нелокальные связи
///
/// # Особенности реализации:
/// - Начальное состояние генерируется на CPU для детерминированности
/// - Локальные связи обрабатываются на GPU через compute shader
/// - Поддерживаются большие размеры через 2D dispatch
/// - Автоматический выбор GPU адаптера
struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline_moore: wgpu::ComputePipeline,
    pipeline_vn: wgpu::ComputePipeline,
}

static GPU_CTX: OnceLock<GpuContext> = OnceLock::new();

fn gpu_ctx() -> &'static GpuContext {
    GPU_CTX.get_or_init(|| {
        // === init WGPU один раз ===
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

        // Печатаем один раз
        println!("Используемый GPU адаптер: {:?}", adapter.get_info());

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
            label: Some("Local Connections Shader"),
            source: wgpu::ShaderSource::Wgsl(LOCAL_CONNECTIONS_SHADER.into()),
        });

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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Compute Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline_moore = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Compute Pipeline (Moore)"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "generate_moore",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        let pipeline_vn = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Compute Pipeline (Von Neumann)"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "generate_von_neumann",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        GpuContext {
            device,
            queue,
            bind_group_layout,
            pipeline_moore,
            pipeline_vn,
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub fn generate_universe_wgpu(
    master_key: &str,
    size: usize,
    local_k: usize,
    nonlocal_k: usize,
    nonlocal_prob: f64,
    reciprocity_f: f64,
    is_clear: bool,
    benchmark_mode: bool,
) -> (Vec<u8>, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let config = ExecutionConfig::default();
    generate_universe_wgpu_with_config(
        master_key,
        size,
        local_k,
        nonlocal_k,
        nonlocal_prob,
        reciprocity_f,
        is_clear,
        benchmark_mode,
        &config,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn generate_universe_wgpu_with_config(
    master_key: &str,
    size: usize,
    local_k: usize,
    nonlocal_k: usize,
    nonlocal_prob: f64,
    reciprocity_f: f64,
    is_clear: bool,
    benchmark_mode: bool,
    config: &ExecutionConfig,
) -> (Vec<u8>, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let total_cells = size * size;

    // =========================================================================
    // ШАГ 1: Генерация начального состояния (CPU для детерминированности)
    // =========================================================================
    let mut initial_state_1d = vec![0u8; total_cells];

    if !is_clear {
        let mut state_rng = CryptoRNG::new(master_key, "initial_state");
        for cell in initial_state_1d.iter_mut() {
            *cell = state_rng.randint(0, 1) as u8;
        }
    }

    // =========================================================================
    // ШАГ 2: Предгенерация случайных чисел для GPU (CPU)
    // =========================================================================
    // Генерируем все необходимые случайные числа заранее для детерминированности
    let mut rng_values = Vec::new();

    if nonlocal_k > 0 && nonlocal_prob > 0.0 {
        for i in 0..total_cells {
            let salt = format!("chaos_connections_{}", i);
            let mut chaos_rng = CryptoRNG::new(master_key, &salt);
            for _ in 0..nonlocal_k {
                let rand_prob = chaos_rng.randint(1, 1000);
                let rand_cell = chaos_rng.randint(0, (total_cells - 1) as u64) as u32;
                rng_values.push((rand_prob, rand_cell));
            }
        }
    }

    // Генерация случайных чисел для взаимности связей
    let mut reciprocity_rng_values = Vec::new();
    if reciprocity_f > 0.0 {
        let mut reciprocity_rng = CryptoRNG::new(master_key, "web_reciprocity");
        for _ in 0..(total_cells * local_k.max(nonlocal_k) * 2) {
            let rand_prob = reciprocity_rng.randint(1, 1000);
            reciprocity_rng_values.push(rand_prob);
        }
    }
    let ctx = gpu_ctx();
    let device = &ctx.device;
    let queue = &ctx.queue;
    let pool = build_thread_pool(config.cpu_threads);
    // =========================================================================
    // ШАГ 4: Генерация локальных связей на GPU через compute shader
    // =========================================================================
    let mut local_web: Vec<Vec<usize>> = if benchmark_mode {
        Vec::new()
    } else {
        vec![Vec::with_capacity(8); total_cells]
    };
    if local_k > 0 {
        // Определение типа соседства и количества связей
        let use_moore = if local_k > 4 { 1u32 } else { 0u32 };
        let pipeline = if use_moore == 1 {
            &ctx.pipeline_moore
        } else {
            &ctx.pipeline_vn
        };
        let k_to_connect = (local_k as u32).min(if use_moore == 1 { 8 } else { 4 });

        // --- 2D dispatch под @workgroup_size(16,16) ---
        let wg_x = 16u32;
        let wg_y = 16u32;
        let x_groups = (size as u32).div_ceil(wg_x);

        let max_workgroups_y = 65535u32;
        let max_stripe_height = max_workgroups_y * wg_y;
        let stripe_height_cap = config
            .gpu_stripe_height
            .unwrap_or(384u32)
            .min(max_stripe_height)
            .min(size as u32);

        // Подготовка параметров для передачи в GPU (первый запуск, y_offset=0)
        let params = ShaderParams {
            size: size as u32,
            k_to_connect,
            y_offset: 0u32,
            _pad: 0u32,
        };

        // Создание uniform буфера для параметров
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Params Buffer"),
            contents: bytemuck::cast_slice(&[params]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // Создание storage буфера для результатов полосы (8 индексов на клетку)
        let stripe_cells_cap = (stripe_height_cap as usize) * size;
        let connections_buffer_size = (stripe_cells_cap * 8 * std::mem::size_of::<u32>()) as u64;
        let connections_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Connections Buffer"),
            size: connections_buffer_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Создание bind group для связывания буферов с шейдером
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Bind Group"),
            layout: &ctx.bind_group_layout,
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

        // Создание staging buffer для чтения результатов с GPU (только если нужно)
        let staging_buffer = if benchmark_mode {
            None
        } else {
            Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Staging Buffer"),
                size: connections_buffer_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        };

        // Диспатчим полосами по Y (совместимо с WGSL @workgroup_size(16,16))
        for y_offset in (0u32..(size as u32)).step_by(stripe_height_cap as usize) {
            let stripe_height = ((size as u32) - y_offset).min(stripe_height_cap);
            let y_groups = stripe_height.div_ceil(wg_y);

            // обновляем параметры под текущую полосу
            let params = ShaderParams {
                size: size as u32,
                k_to_connect,
                y_offset,
                _pad: 0u32,
            };
            queue.write_buffer(&params_buffer, 0, bytemuck::cast_slice(&[params]));

            // Запуск compute shader на GPU
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Compute Encoder"),
            });
            {
                let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Compute Pass"),
                    timestamp_writes: None,
                });
                compute_pass.set_pipeline(pipeline);
                compute_pass.set_bind_group(0, &bind_group, &[]);
                compute_pass.dispatch_workgroups(x_groups, y_groups, 1);
            }

            let stripe_cells = (stripe_height as usize) * size;
            let stripe_bytes = (stripe_cells * 8 * std::mem::size_of::<u32>()) as u64;

            if let Some(staging_buffer) = &staging_buffer {
                // Копирование результатов с GPU на CPU только для текущей полосы
                encoder.copy_buffer_to_buffer(
                    &connections_buffer,
                    0,
                    staging_buffer,
                    0,
                    stripe_bytes,
                );
            }
            queue.submit(Some(encoder.finish()));

            if benchmark_mode {
                continue;
            }

            let staging_buffer = staging_buffer.as_ref().unwrap();
            let buffer_slice = staging_buffer.slice(0..stripe_bytes);
            let (sender, receiver) = futures::channel::oneshot::channel();
            buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).unwrap();
            });

            device.poll(wgpu::Maintain::Wait);
            pollster::block_on(async {
                receiver.await.unwrap().unwrap();
            });

            // Извлечение данных из буфера
            let data = buffer_slice.get_mapped_range();
            let connections_data: &[u32] = bytemuck::cast_slice(&data);

            // Заполняем local_web только для диапазона текущей полосы
            let global_base = (y_offset as usize) * size;
            for i in 0..stripe_cells {
                let base_idx = i * 8;
                let global_i = global_base + i;
                for j in 0..8 {
                    let neighbor_idx = connections_data[base_idx + j];
                    if neighbor_idx != 0xFFFFFFFF {
                        local_web[global_i].push(neighbor_idx as usize);
                    }
                }
            }

            // Освобождение ресурсов
            drop(data);
            staging_buffer.unmap();
        }

        if benchmark_mode {
            // дождаться завершения GPU, но не читать обратно
            device.poll(wgpu::Maintain::Wait);

            // локальные связи не тащим на CPU в режиме бенча
            let empty_web: Vec<Vec<usize>> = vec![Vec::new(); total_cells];
            let empty_nl: Vec<Vec<usize>> = vec![Vec::new(); total_cells];
            return (initial_state_1d, empty_web, empty_nl);
        }
    }

    // Если нелокальные связи и взаимность отключены, не строим HashSet-структуры
    if nonlocal_k == 0 && reciprocity_f == 0.0 {
        let empty_nl: Vec<Vec<usize>> = vec![Vec::new(); total_cells];
        return (initial_state_1d, local_web, empty_nl);
    }

    // =========================================================================
    // ШАГ 5: Генерация нелокальных связей (CPU - будет перенесено на GPU)
    // =========================================================================
    let mut non_local_web: Vec<HashSet<usize>> = vec![HashSet::new(); total_cells];

    if nonlocal_k > 0 && nonlocal_prob > 0.0 {
        let threshold = (nonlocal_prob * 1000.0) as u64;

        let fill_nonlocal = |(i, cell_non_local_neighbors): (usize, &mut HashSet<usize>)| {
            let y = i / size;
            let x = i % size;
            let base = i * nonlocal_k;

            for j in 0..nonlocal_k {
                let idx = base + j;
                if idx < rng_values.len() {
                    let (rand_prob, rand_cell) = rng_values[idx];
                    if rand_prob <= threshold {
                        let new_neighbor = rand_cell as usize;
                        let y_new = new_neighbor / size;
                        let x_new = new_neighbor % size;

                        let dist_x = ((x as i32 - x_new as i32).abs())
                            .min(size as i32 - (x as i32 - x_new as i32).abs())
                            as usize;
                        let dist_y = ((y as i32 - y_new as i32).abs())
                            .min(size as i32 - (y as i32 - y_new as i32).abs())
                            as usize;
                        let max_dist = dist_x.max(dist_y);

                        if max_dist > 1 && new_neighbor != i {
                            cell_non_local_neighbors.insert(new_neighbor);
                        }
                    }
                }
            }
        };

        if let Some(pool) = &pool {
            pool.install(|| {
                non_local_web
                    .par_iter_mut()
                    .enumerate()
                    .for_each(fill_nonlocal);
            });
        } else {
            for (i, cell_non_local_neighbors) in non_local_web.iter_mut().enumerate() {
                fill_nonlocal((i, cell_non_local_neighbors));
            }
        }
    }

    // =========================================================================
    // ШАГ 6: Объединение локальных и нелокальных связей
    // =========================================================================
    let mut web: Vec<HashSet<usize>> = vec![HashSet::new(); total_cells];
    for i in 0..total_cells {
        // локальные (Vec)
        for &n in &local_web[i] {
            web[i].insert(n);
        }
        // нелокальные (HashSet)
        for &n in &non_local_web[i] {
            web[i].insert(n);
        }
    }

    // =========================================================================
    // ШАГ 7: Применение взаимности связей (CPU - будет перенесено на GPU)
    // =========================================================================
    if reciprocity_f > 0.0 {
        let threshold = (reciprocity_f * 1000.0) as u64;

        let mut to_add: Vec<Vec<usize>> = vec![Vec::new(); total_cells];
        let fill_reciprocity = |i: usize| {
            let mut add = Vec::new();
            let neighbors: Vec<usize> = web[i].iter().copied().collect();
            let base = i * local_k.max(nonlocal_k) * 2;

            for (j, neighbor_idx) in neighbors.iter().enumerate() {
                let idx = base + j;
                if idx < reciprocity_rng_values.len() {
                    let rand_prob = reciprocity_rng_values[idx];
                    if rand_prob <= threshold && !web[*neighbor_idx].contains(&i) {
                        add.push(*neighbor_idx);
                    }
                }
            }
            (i, add)
        };

        if let Some(pool) = &pool {
            let collected: Vec<(usize, Vec<usize>)> = pool.install(|| {
                (0..total_cells)
                    .into_par_iter()
                    .map(fill_reciprocity)
                    .collect()
            });
            for (i, add) in collected {
                to_add[i] = add;
            }
        } else {
            for (i, slot) in to_add.iter_mut().enumerate().take(total_cells) {
                let (_, add) = fill_reciprocity(i);
                *slot = add;
            }
        }
        for (i, neighbors_to_add) in to_add.iter().enumerate().take(total_cells) {
            for &neighbor_idx in neighbors_to_add {
                web[neighbor_idx].insert(i);
            }
        }
    }

    // =========================================================================
    // ВОЗВРАТ РЕЗУЛЬТАТОВ
    // =========================================================================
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
