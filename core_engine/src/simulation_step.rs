// Модуль для выполнения шага симуляции клеточного автомата
// Реализует правила в нотации B/S (Birth/Survive)

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyList;

/// Приватная функция применения правил к одной клетке
/// Аналог Python функции apply_rules_F
#[inline]
fn apply_rules_f(
    current_cell_state: u8,
    neighbor_sum: u8,
    survive_rules: &[u8],
    birth_nums: &[u8],
) -> u8 {
    // Если клетка жива
    if current_cell_state == 1 {
        // Проверяем правила выживания

        // Случай 1: survive_rules задает диапазон [s_min, s_max]
        // Если длина = 2 И первый элемент <= второго, это диапазон
        if survive_rules.len() == 2 && survive_rules[0] <= survive_rules[1] {
            let s_min = survive_rules[0];
            let s_max = survive_rules[1];

            // Проверяем, входит ли neighbor_sum в диапазон
            if neighbor_sum >= s_min && neighbor_sum <= s_max {
                return 1; // Клетка выживает
            }
        } else {
            // Случай 2: survive_rules - это список конкретных значений
            // Проверяем точное совпадение
            for &s in survive_rules {
                if neighbor_sum == s {
                    return 1; // Клетка выживает
                }
            }
        }

        // Если ни одно правило не сработало, клетка умирает
        0
    } else {
        // Если клетка мертва, проверяем правила рождения

        // Проходим по всем числам рождения
        for &b in birth_nums {
            if neighbor_sum == b {
                return 1; // Клетка рождается
            }
        }

        // Если ни одно правило не сработало, клетка остается мертвой
        0
    }
}

/// Публичная функция для выполнения одного шага симуляции
/// Аналог Python функции simulation_step
pub fn simulation_step(
    out_buffer: &mut [u8],
    read_buffer: &[u8],
    web: &[Vec<usize>],
    survive_rules: &[u8],
    birth_nums: &[u8],
) {
    // Получаем количество клеток
    let num_cells = read_buffer.len();

    // Проверяем корректность размеров
    assert_eq!(
        out_buffer.len(),
        num_cells,
        "out_buffer и read_buffer должны быть одинакового размера"
    );
    assert_eq!(
        web.len(),
        num_cells,
        "web должна содержать записи для всех клеток"
    );

    // Проходим по каждой клетке
    for i in 0..num_cells {
        // Получаем текущее состояние клетки i
        let current_state = read_buffer[i];

        // Получаем список индексов соседей клетки i
        let neighbor_indices = &web[i];

        // Суммируем состояния всех соседей
        let mut neighbor_sum: u8 = 0;
        for &neighbor_idx in neighbor_indices {
            // Добавляем состояние соседа к сумме
            neighbor_sum += read_buffer[neighbor_idx];
        }

        // Применяем правила клеточного автомата
        let new_state = apply_rules_f(current_state, neighbor_sum, survive_rules, birth_nums);

        // Записываем новое состояние в выходной буфер
        out_buffer[i] = new_state;
    }
}

/// Stateful класс движка симуляции
/// Хранит топологию (web) внутри, чтобы избежать дорогой конвертации на каждом шаге
#[pyclass]
pub struct RustSimulationEngine {
    web: Vec<Vec<usize>>,
}

#[pymethods]
impl RustSimulationEngine {
    /// Конструктор: принимает топологию один раз
    #[new]
    fn new(web: &Bound<'_, PyList>) -> PyResult<Self> {
        let mut rust_web: Vec<Vec<usize>> = Vec::new();
        for item in web.iter() {
            let neighbor_list = item.downcast::<PyList>()?;
            let mut neighbors: Vec<usize> = Vec::new();
            for neighbor in neighbor_list.iter() {
                let idx: usize = neighbor.extract()?;
                neighbors.push(idx);
            }
            rust_web.push(neighbors);
        }
        Ok(RustSimulationEngine { web: rust_web })
    }

    /// Выполняет шаг симуляции
    fn step<'py>(
        &self,
        py: Python<'py>,
        read_buffer: PyReadonlyArray1<u8>,
        survive_rules: PyReadonlyArray1<u8>,
        birth_nums: PyReadonlyArray1<u8>,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let read_slice = read_buffer.as_slice()?;
        let survive_slice = survive_rules.as_slice()?;
        let birth_slice = birth_nums.as_slice()?;

        // Проверка размера буфера
        if read_slice.len() != self.web.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Buffer size ({}) does not match topology size ({})",
                read_slice.len(),
                self.web.len()
            )));
        }

        let mut out_buffer = vec![0u8; read_slice.len()];

        simulation_step(
            &mut out_buffer,
            read_slice,
            &self.web,
            survive_slice,
            birth_slice,
        );

        let result = PyArray1::from_vec(py, out_buffer);
        Ok(result)
    }
}
