// Предоставляет Python биндинги для Rust функций через PyO3
#![allow(deprecated)]

use numpy::PyArray1;
use pyo3::prelude::*; // Основные типы PyO3
use pyo3::types::PyModule; // Для работы с модулями Python

// Объявляем модули
mod execution_config;
mod rng; // Модуль криптографического RNG
mod simulation_step; // Модуль симуляции
mod simulation_step_wgpu; // GPU шаг симуляции
mod universe_gen; // Модуль генерации вселенных (CPU)
mod universe_gen_wgpu; // Модуль генерации вселенных (GPU)

// Re-экспортируем для использования в биндингах
use execution_config::{build_thread_pool, effective_threads, ExecutionConfig};
use rng::CryptoRNG;
use simulation_step::RustSimulationEngine; // Импортируем класс
use universe_gen::generate_universe;

// --------------------------------------------------------------------------
//                      PyO3 обертки для Python
// --------------------------------------------------------------------------

/// Python обертка для CryptoRNG.randint
#[pyfunction]
fn crypto_randint(seed: &str, salt: &str, start_num: i64, end_num: i64) -> PyResult<i64> {
    let mut rng = CryptoRNG::new(seed, salt);
    let result = rng.randint(start_num as u64, end_num as u64);
    Ok(result as i64)
}

/// Python обертка для generate_universe
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn py_generate_universe<'py>(
    py: Python<'py>,
    master_key: &str,
    size: usize,
    local_k: usize,
    nonlocal_k: usize,
    nonlocal_prob: f64,
    reciprocity_f: f64,
    is_clear: bool,
) -> PyResult<(
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
)> {
    let (initial_state, web, nl_web) = generate_universe(
        master_key,
        size,
        local_k,
        nonlocal_k,
        nonlocal_prob,
        reciprocity_f,
        is_clear,
    );

    let np_state = PyArray1::from_vec(py, initial_state);

    let (web_offsets, web_neighbors) = to_csr(web);
    let (nl_offsets, nl_neighbors) = to_csr(nl_web);

    let np_web_offsets = PyArray1::from_vec(py, web_offsets);
    let np_web_neighbors = PyArray1::from_vec(py, web_neighbors);
    let np_nl_offsets = PyArray1::from_vec(py, nl_offsets);
    let np_nl_neighbors = PyArray1::from_vec(py, nl_neighbors);

    Ok((
        np_state,
        np_web_offsets,
        np_web_neighbors,
        np_nl_offsets,
        np_nl_neighbors,
    ))
}

/// Python обертка для generate_universe с конфигом распараллеливания CPU
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
#[pyo3(signature=(master_key, size, local_k, nonlocal_k, nonlocal_prob, reciprocity_f, is_clear, cpu_threads=None))]
fn py_generate_universe_config<'py>(
    py: Python<'py>,
    master_key: &str,
    size: usize,
    local_k: usize,
    nonlocal_k: usize,
    nonlocal_prob: f64,
    reciprocity_f: f64,
    is_clear: bool,
    cpu_threads: Option<usize>,
) -> PyResult<(
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
)> {
    if nonlocal_k == 0 && reciprocity_f == 0.0 {
        let total_cells = size * size;
        let initial_state = generate_initial_state(master_key, total_cells, is_clear);
        let (web_offsets, web_neighbors) = build_local_csr(size, local_k);
        let nl_offsets = vec![0u32; total_cells + 1];
        let nl_neighbors: Vec<u32> = Vec::new();

        return Ok((
            PyArray1::from_vec(py, initial_state),
            PyArray1::from_vec(py, web_offsets),
            PyArray1::from_vec(py, web_neighbors),
            PyArray1::from_vec(py, nl_offsets),
            PyArray1::from_vec(py, nl_neighbors),
        ));
    }

    let config = ExecutionConfig {
        cpu_threads,
        ..ExecutionConfig::default()
    };
    let (initial_state, web, nl_web) = universe_gen::generate_universe_with_config(
        master_key,
        size,
        local_k,
        nonlocal_k,
        nonlocal_prob,
        reciprocity_f,
        is_clear,
        &config,
    );

    let np_state = PyArray1::from_vec(py, initial_state);
    let (web_offsets, web_neighbors) = to_csr(web);
    let (nl_offsets, nl_neighbors) = to_csr(nl_web);

    let np_web_offsets = PyArray1::from_vec(py, web_offsets);
    let np_web_neighbors = PyArray1::from_vec(py, web_neighbors);
    let np_nl_offsets = PyArray1::from_vec(py, nl_offsets);
    let np_nl_neighbors = PyArray1::from_vec(py, nl_neighbors);

    Ok((
        np_state,
        np_web_offsets,
        np_web_neighbors,
        np_nl_offsets,
        np_nl_neighbors,
    ))
}

/// Возвращает фактическое число потоков Rayon при заданной конфигурации
#[pyfunction]
#[pyo3(signature=(cpu_threads=None))]
fn py_effective_cpu_threads(cpu_threads: Option<usize>) -> PyResult<usize> {
    let pool = build_thread_pool(cpu_threads);
    Ok(effective_threads(pool.as_ref()))
}

/// Python обертка для generate_universe с поддержкой GPU
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn py_generate_universe_gpu<'py>(
    py: Python<'py>,
    master_key: &str,
    size: usize,
    local_k: usize,
    nonlocal_k: usize,
    nonlocal_prob: f64,
    reciprocity_f: f64,
    is_clear: bool,
    use_gpu: bool,
    benchmark_mode: bool,
) -> PyResult<(
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
)> {
    let (initial_state, web, nl_web) = if use_gpu {
        // Используем GPU версию (может упасть если GPU недоступен)
        universe_gen_wgpu::generate_universe_wgpu(
            master_key,
            size,
            local_k,
            nonlocal_k,
            nonlocal_prob,
            reciprocity_f,
            is_clear,
            benchmark_mode,
        )
    } else {
        // Используем CPU версию
        generate_universe(
            master_key,
            size,
            local_k,
            nonlocal_k,
            nonlocal_prob,
            reciprocity_f,
            is_clear,
        )
    };

    let np_state = PyArray1::from_vec(py, initial_state);

    let (web_offsets, web_neighbors) = to_csr(web);
    let (nl_offsets, nl_neighbors) = to_csr(nl_web);

    let np_web_offsets = PyArray1::from_vec(py, web_offsets);
    let np_web_neighbors = PyArray1::from_vec(py, web_neighbors);
    let np_nl_offsets = PyArray1::from_vec(py, nl_offsets);
    let np_nl_neighbors = PyArray1::from_vec(py, nl_neighbors);

    Ok((
        np_state,
        np_web_offsets,
        np_web_neighbors,
        np_nl_offsets,
        np_nl_neighbors,
    ))
}

/// Python обертка для generate_universe с поддержкой GPU и конфигом планировщика
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
#[pyo3(signature=(master_key, size, local_k, nonlocal_k, nonlocal_prob, reciprocity_f, is_clear, use_gpu, benchmark_mode, cpu_threads=None, gpu_stripe_height=None, prefer_gpu=true))]
fn py_generate_universe_gpu_config<'py>(
    py: Python<'py>,
    master_key: &str,
    size: usize,
    local_k: usize,
    nonlocal_k: usize,
    nonlocal_prob: f64,
    reciprocity_f: f64,
    is_clear: bool,
    use_gpu: bool,
    benchmark_mode: bool,
    cpu_threads: Option<usize>,
    gpu_stripe_height: Option<u32>,
    prefer_gpu: bool,
) -> PyResult<(
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
)> {
    let config = ExecutionConfig {
        cpu_threads,
        gpu_stripe_height,
        prefer_gpu,
    };

    let (initial_state, web, nl_web) = if use_gpu && config.prefer_gpu {
        universe_gen_wgpu::generate_universe_wgpu_with_config(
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
    } else {
        universe_gen::generate_universe_with_config(
            master_key,
            size,
            local_k,
            nonlocal_k,
            nonlocal_prob,
            reciprocity_f,
            is_clear,
            &config,
        )
    };

    let np_state = PyArray1::from_vec(py, initial_state);
    let (web_offsets, web_neighbors) = to_csr(web);
    let (nl_offsets, nl_neighbors) = to_csr(nl_web);

    let np_web_offsets = PyArray1::from_vec(py, web_offsets);
    let np_web_neighbors = PyArray1::from_vec(py, web_neighbors);
    let np_nl_offsets = PyArray1::from_vec(py, nl_offsets);
    let np_nl_neighbors = PyArray1::from_vec(py, nl_neighbors);

    Ok((
        np_state,
        np_web_offsets,
        np_web_neighbors,
        np_nl_offsets,
        np_nl_neighbors,
    ))
}
// --------------------------------------------------------------------------
//                      Определение Python модуля
// --------------------------------------------------------------------------

#[pymodule]
fn core_engine_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crypto_randint, m)?)?;
    m.add_function(wrap_pyfunction!(py_generate_universe, m)?)?;
    m.add_function(wrap_pyfunction!(py_generate_universe_config, m)?)?;
    m.add_function(wrap_pyfunction!(py_effective_cpu_threads, m)?)?;
    m.add_function(wrap_pyfunction!(py_generate_universe_gpu, m)?)?;
    m.add_function(wrap_pyfunction!(py_generate_universe_gpu_config, m)?)?;
    m.add_class::<RustSimulationEngine>()?; // Добавляем класс

    Ok(())
}

fn generate_initial_state(master_key: &str, total_cells: usize, is_clear: bool) -> Vec<u8> {
    let mut initial_state = vec![0u8; total_cells];
    if !is_clear {
        let mut state_rng = CryptoRNG::new(master_key, "initial_state");
        for cell in initial_state.iter_mut() {
            *cell = state_rng.randint(0, 1) as u8;
        }
    }
    initial_state
}

fn build_local_csr(size: usize, local_k: usize) -> (Vec<u32>, Vec<u32>) {
    let total_cells = size * size;
    if size == 0 || total_cells == 0 || local_k == 0 {
        return (vec![0u32; total_cells + 1], Vec::new());
    }

    let von_neumann: [(isize, isize); 4] = [(-1, 0), (0, -1), (0, 1), (1, 0)];
    let moore: [(isize, isize); 8] = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ];

    let offsets_ref = if local_k <= 4 {
        &von_neumann[..]
    } else {
        &moore[..]
    };
    let k = local_k.min(offsets_ref.len());
    let size_i = size as isize;

    let mut offsets = Vec::with_capacity(total_cells + 1);
    let mut neighbors = Vec::with_capacity(total_cells * k);
    offsets.push(0);

    for i in 0..total_cells {
        let y = (i / size) as isize;
        let x = (i % size) as isize;

        let mut row: Vec<u32> = Vec::with_capacity(k);
        for &(dy, dx) in offsets_ref.iter().take(k) {
            let ny = ((y + dy + size_i) % size_i) as usize;
            let nx = ((x + dx + size_i) % size_i) as usize;
            row.push((ny * size + nx) as u32);
        }
        row.sort_unstable();
        neighbors.extend_from_slice(&row);
        offsets.push(neighbors.len() as u32);
    }

    (offsets, neighbors)
}

fn to_csr(mut rows: Vec<Vec<usize>>) -> (Vec<u32>, Vec<u32>) {
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    let mut neighbors: Vec<u32> = Vec::new();

    offsets.push(0);
    for row in rows.iter_mut() {
        row.sort_unstable();
        neighbors.extend(row.iter().map(|&v| v as u32));
        offsets.push(neighbors.len() as u32);
    }

    (offsets, neighbors)
}
