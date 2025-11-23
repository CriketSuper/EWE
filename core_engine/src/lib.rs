// Предоставляет Python биндинги для Rust функций через PyO3
#![allow(deprecated)]

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*; // Основные типы PyO3
use pyo3::types::{PyList, PyModule}; // Для работы со списками и модулями Python // Работа с NumPy массивами

// Объявляем модули
mod rng; // Модуль криптографического RNG
mod simulation_step; // Модуль симуляции
mod universe_gen; // Модуль генерации вселенных

// Re-экспортируем для использования в биндингах
use rng::CryptoRNG;
use simulation_step::simulation_step;
use universe_gen::generate_universe;

// --------------------------------------------------------------------------
//                      PyO3 обертки для Python
// --------------------------------------------------------------------------

/// Python обертка для CryptoRNG.randint
/// Создает временный RNG и генерирует одно число
///
/// # Аргументы (Python)
/// * `seed` - строка-затравка
/// * `salt` - соль для контекста
/// * `start_num` - нижняя граница
/// * `end_num` - верхняя граница
///
/// # Возвращает
/// Случайное целое число в диапазоне [start_num, end_num]
#[pyfunction]
fn crypto_randint(seed: &str, salt: &str, start_num: i64, end_num: i64) -> PyResult<i64> {
    // Создаем RNG
    let mut rng = CryptoRNG::new(seed, salt);

    // Генерируем число
    let result = rng.randint(start_num as u64, end_num as u64);

    Ok(result as i64)
}

/// Python обертка для simulation_step
/// Выполняет один шаг симуляции клеточного автомата
///
/// # Аргументы (Python)
/// * `read_buffer` - NumPy массив uint8 с текущим состоянием (только чтение)
/// * `web` - список списков с топологией связей
/// * `survive_rules` - NumPy массив uint8 с правилами выживания
/// * `birth_nums` - NumPy массив uint8 с числами рождения
///
/// # Возвращает
/// NumPy массив uint8 с новым состоянием
#[pyfunction]
fn py_simulation_step<'py>(
    py: Python<'py>,
    read_buffer: PyReadonlyArray1<u8>,
    web: &Bound<'py, PyList>,
    survive_rules: PyReadonlyArray1<u8>,
    birth_nums: PyReadonlyArray1<u8>,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    // Конвертируем NumPy массивы в Rust слайсы
    let read_slice = read_buffer.as_slice()?;
    let survive_slice = survive_rules.as_slice()?;
    let birth_slice = birth_nums.as_slice()?;

    // Конвертируем Python список списков в Rust Vec<Vec<usize>>
    let mut rust_web: Vec<Vec<usize>> = Vec::new();

    for item in web.iter() {
        // Каждый элемент web - это список индексов соседей
        let neighbor_list = item.downcast::<PyList>()?;

        // Конвертируем в Vec<usize>
        let mut neighbors: Vec<usize> = Vec::new();
        for neighbor in neighbor_list.iter() {
            let idx: usize = neighbor.extract()?;
            neighbors.push(idx);
        }

        rust_web.push(neighbors);
    }

    // Создаем выходной буфер
    let mut out_buffer = vec![0u8; read_slice.len()];

    // Вызываем Rust функцию
    simulation_step(
        &mut out_buffer,
        read_slice,
        &rust_web,
        survive_slice,
        birth_slice,
    );

    // Конвертируем результат обратно в NumPy массив
    let result = PyArray1::from_vec(py, out_buffer);

    Ok(result)
}

/// Python обертка для generate_universe
/// Генерирует начальное состояние и топологию вселенной
///
/// # Аргументы (Python)
/// * `master_key` - главный ключ для детерминированной генерации
/// * `size` - размер сетки
/// * `local_k` - количество локальных соседей
/// * `nonlocal_k` - количество попыток нелокальных связей
/// * `nonlocal_prob` - вероятность нелокальной связи
/// * `reciprocity_f` - вероятность взаимности
/// * `is_clear` - пустое начальное состояние?
///
/// # Возвращает
/// Кортеж из трех элементов:
/// 1. NumPy массив uint8 - начальное состояние
/// 2. Список списков - полная топология
/// 3. Список списков - нелокальная топология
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
    // Вызываем Rust функцию
    let (initial_state, web, nl_web) = generate_universe(
        master_key,
        size,
        local_k,
        nonlocal_k,
        nonlocal_prob,
        reciprocity_f,
        is_clear,
    );

    // Конвертируем начальное состояние в NumPy массив
    let np_state = PyArray1::from_vec(py, initial_state);

    // Конвертируем web в Python список списков
    let py_web = PyList::empty(py);
    for neighbors in web {
        let py_neighbors = PyList::new(py, neighbors)?;
        py_web.append(py_neighbors)?;
    }

    // Конвертируем nl_web в Python список списков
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

/// Функция, которая создает Python модуль core_engine
/// Регистрирует все публичные функции
#[pymodule]
fn core_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Добавляем функции в модуль
    m.add_function(wrap_pyfunction!(crypto_randint, m)?)?;
    m.add_function(wrap_pyfunction!(py_simulation_step, m)?)?;
    m.add_function(wrap_pyfunction!(py_generate_universe, m)?)?;

    Ok(())
}
