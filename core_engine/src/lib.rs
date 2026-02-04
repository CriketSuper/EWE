// Предоставляет Python биндинги для Rust функций через PyO3
#![allow(deprecated)]

use numpy::PyArray1;
use pyo3::prelude::*; // Основные типы PyO3
use pyo3::types::PyModule; // Для работы с модулями Python

// Объявляем модули
mod rng; // Модуль криптографического RNG
mod simulation_step; // Модуль симуляции
mod universe_gen; // Модуль генерации вселенных (CPU)
mod universe_gen_wgpu; // Модуль генерации вселенных (GPU)

// Re-экспортируем для использования в биндингах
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

    Ok((np_state, np_web_offsets, np_web_neighbors, np_nl_offsets, np_nl_neighbors))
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

    Ok((np_state, np_web_offsets, np_web_neighbors, np_nl_offsets, np_nl_neighbors))
}
// --------------------------------------------------------------------------
//                      Определение Python модуля
// --------------------------------------------------------------------------

#[pymodule]
fn core_engine_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crypto_randint, m)?)?;
    m.add_function(wrap_pyfunction!(py_generate_universe, m)?)?;
    m.add_function(wrap_pyfunction!(py_generate_universe_gpu, m)?)?;
    m.add_class::<RustSimulationEngine>()?; // Добавляем класс

    Ok(())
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
