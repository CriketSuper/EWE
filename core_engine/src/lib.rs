// Предоставляет Python биндинги для Rust функций через PyO3
#![allow(deprecated)]

use numpy::PyArray1;
use pyo3::prelude::*; // Основные типы PyO3
use pyo3::types::{PyList, PyModule}; // Для работы со списками и модулями Python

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
    Bound<'py, PyList>,
    Bound<'py, PyList>,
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

    let py_web = PyList::empty(py);
    for neighbors in web {
        let py_neighbors = PyList::new(py, neighbors)?;
        py_web.append(py_neighbors)?;
    }

    let py_nl_web = PyList::empty(py);
    for neighbors in nl_web {
        let py_neighbors = PyList::new(py, neighbors)?;
        py_nl_web.append(py_neighbors)?;
    }

    Ok((np_state, py_web, py_nl_web))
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
) -> PyResult<(Bound<'py, PyArray1<u8>>, Bound<'py, PyList>, Bound<'py, PyList>)> {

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

    let py_web = PyList::empty(py);
    for neighbors in web {
        let py_neighbors = PyList::new(py, neighbors)?;
        py_web.append(py_neighbors)?;
    }

    let py_nl_web = PyList::empty(py);
    for neighbors in nl_web {
        let py_neighbors = PyList::new(py, neighbors)?;
        py_nl_web.append(py_neighbors)?;
    }

    Ok((np_state, py_web, py_nl_web))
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
