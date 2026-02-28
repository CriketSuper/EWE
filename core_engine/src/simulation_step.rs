// Модуль для выполнения шага симуляции клеточного автомата
// Реализует правила в нотации B/S (Birth/Survive)

use crate::execution_config::{build_thread_pool, effective_threads};
use crate::simulation_step_wgpu::{simulation_step_wgpu, simulation_steps_wgpu};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyList;
use rayon::{prelude::*, ThreadPool, ThreadPoolBuilder};
use std::sync::Mutex;

#[inline]
fn build_rule_mask(values: &[u8], is_range_allowed: bool) -> u16 {
    let mut mask: u16 = 0;
    if is_range_allowed && values.len() == 2 && values[0] <= values[1] {
        let start = values[0];
        let end = values[1];
        for v in start..=end {
            if v <= 15 {
                mask |= 1u16 << v;
            }
        }
    } else {
        for &v in values {
            if v <= 15 {
                mask |= 1u16 << v;
            }
        }
    }
    mask
}

#[inline]
fn apply_rules_mask(
    current_cell_state: u8,
    neighbor_sum: u8,
    survive_mask: u16,
    birth_mask: u16,
) -> u8 {
    // If neighbor_sum exceeds mask width, no rule bit can match.
    // This avoids shift overflow for dense/non-local topologies.
    if neighbor_sum > 15 {
        return 0;
    }
    let bit = 1u16 << neighbor_sum;
    if current_cell_state == 1 {
        if (survive_mask & bit) != 0 {
            1
        } else {
            0
        }
    } else if (birth_mask & bit) != 0 {
        1
    } else {
        0
    }
}

/// Выполняет шаг симуляции на CSR-топологии (offsets + neighbors)
pub fn simulation_step_csr(
    out_buffer: &mut [u8],
    read_buffer: &[u8],
    offsets: &[u32],
    neighbors: &[u32],
    survive_mask: u16,
    birth_mask: u16,
) {
    let num_cells = read_buffer.len();
    assert_eq!(
        out_buffer.len(),
        num_cells,
        "out_buffer и read_buffer должны быть одинакового размера"
    );
    assert_eq!(
        offsets.len(),
        num_cells + 1,
        "offsets должен быть длиной num_cells+1"
    );

    for i in 0..num_cells {
        let start = offsets[i] as usize;
        let end = offsets[i + 1] as usize;
        let mut neighbor_sum: u8 = 0;
        for &n_u32 in neighbors.iter().take(end).skip(start) {
            let n = n_u32 as usize;
            neighbor_sum += read_buffer[n];
        }
        out_buffer[i] = apply_rules_mask(read_buffer[i], neighbor_sum, survive_mask, birth_mask);
    }
}

/// Параллельный шаг симуляции на CSR (Rayon)
pub fn simulation_step_csr_parallel(
    out_buffer: &mut [u8],
    read_buffer: &[u8],
    offsets: &[u32],
    neighbors: &[u32],
    survive_mask: u16,
    birth_mask: u16,
    pool: Option<&ThreadPool>,
) {
    let num_cells = read_buffer.len();
    assert_eq!(
        out_buffer.len(),
        num_cells,
        "out_buffer и read_buffer должны быть одинакового размера"
    );
    assert_eq!(
        offsets.len(),
        num_cells + 1,
        "offsets должен быть длиной num_cells+1"
    );

    let work = |i: usize, out: &mut u8| {
        let start = offsets[i] as usize;
        let end = offsets[i + 1] as usize;
        let mut neighbor_sum: u8 = 0;
        for &n_u32 in neighbors.iter().take(end).skip(start) {
            let n = n_u32 as usize;
            neighbor_sum += read_buffer[n];
        }
        *out = apply_rules_mask(read_buffer[i], neighbor_sum, survive_mask, birth_mask);
    };

    if let Some(pool) = pool {
        pool.install(|| {
            out_buffer
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, out)| work(i, out));
        });
    } else {
        out_buffer
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, out)| work(i, out));
    }
}

/// Stateful класс движка симуляции
/// Хранит топологию (web) внутри, чтобы избежать дорогой конвертации на каждом шаге
#[pyclass]
pub struct RustSimulationEngine {
    offsets: Vec<u32>,
    neighbors: Vec<u32>,
    grid_size: usize,
    total_cells: usize,
    cpu_pool: Mutex<Option<(usize, ThreadPool)>>,
}

impl RustSimulationEngine {
    fn with_cpu_pool<T>(&self, cpu_threads: Option<usize>, f: impl FnOnce(Option<&ThreadPool>) -> T) -> T {
        if let Some(threads) = cpu_threads.map(|v| v.max(1)) {
            let mut guard = self
                .cpu_pool
                .lock()
                .expect("Failed to lock CPU thread pool cache");
            let needs_rebuild = guard
                .as_ref()
                .map(|(cached_threads, _)| *cached_threads != threads)
                .unwrap_or(true);
            if needs_rebuild {
                let pool = ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("Failed to build rayon thread pool");
                *guard = Some((threads, pool));
            }
            let pool_ref = guard.as_ref().map(|(_, p)| p);
            f(pool_ref)
        } else {
            f(None)
        }
    }
}

#[pymethods]
impl RustSimulationEngine {
    /// Конструктор: принимает топологию один раз
    #[new]
    fn new(web: &Bound<'_, PyList>) -> PyResult<Self> {
        let mut offsets: Vec<u32> = Vec::with_capacity(web.len() + 1);
        let mut neighbors: Vec<u32> = Vec::new();
        offsets.push(0);
        for item in web.iter() {
            let neighbor_list = item.downcast::<PyList>()?;
            for neighbor in neighbor_list.iter() {
                let idx: usize = neighbor.extract()?;
                neighbors.push(idx as u32);
            }
            offsets.push(neighbors.len() as u32);
        }
        let total = web.len();
        let grid_size = infer_grid_size(total);
        Ok(RustSimulationEngine {
            offsets,
            neighbors,
            grid_size,
            total_cells: total,
            cpu_pool: Mutex::new(None),
        })
    }

    /// Конструктор из CSR (offsets + neighbors)
    #[staticmethod]
    fn from_csr(
        offsets: PyReadonlyArray1<u32>,
        neighbors: PyReadonlyArray1<u32>,
        size: usize,
    ) -> PyResult<Self> {
        let offsets_vec = offsets.as_slice()?.to_vec();
        let neighbors_vec = neighbors.as_slice()?.to_vec();
        let total_cells = offsets_vec.len().saturating_sub(1);
        Ok(RustSimulationEngine {
            offsets: offsets_vec,
            neighbors: neighbors_vec,
            grid_size: size,
            total_cells,
            cpu_pool: Mutex::new(None),
        })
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
        if read_slice.len() != self.total_cells {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Buffer size ({}) does not match topology size ({})",
                read_slice.len(),
                self.total_cells
            )));
        }

        let mut out_buffer = vec![0u8; read_slice.len()];
        let survive_mask = build_rule_mask(survive_slice, true);
        let birth_mask = build_rule_mask(birth_slice, false);

        simulation_step_csr(
            &mut out_buffer,
            read_slice,
            &self.offsets,
            &self.neighbors,
            survive_mask,
            birth_mask,
        );

        let result = PyArray1::from_vec(py, out_buffer);
        Ok(result)
    }

    /// CPU шаг с управлением потоками
    fn step_cpu<'py>(
        &self,
        py: Python<'py>,
        read_buffer: PyReadonlyArray1<u8>,
        survive_rules: PyReadonlyArray1<u8>,
        birth_nums: PyReadonlyArray1<u8>,
        cpu_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let read_slice = read_buffer.as_slice()?;
        let survive_slice = survive_rules.as_slice()?;
        let birth_slice = birth_nums.as_slice()?;

        if read_slice.len() != self.total_cells {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Buffer size ({}) does not match topology size ({})",
                read_slice.len(),
                self.total_cells
            )));
        }

        let mut out_buffer = vec![0u8; read_slice.len()];
        let survive_mask = build_rule_mask(survive_slice, true);
        let birth_mask = build_rule_mask(birth_slice, false);
        self.with_cpu_pool(cpu_threads, |pool| {
            simulation_step_csr_parallel(
                &mut out_buffer,
                read_slice,
                &self.offsets,
                &self.neighbors,
                survive_mask,
                birth_mask,
                pool,
            );
        });

        Ok(PyArray1::from_vec(py, out_buffer))
    }

    /// GPU шаг через WGPU (с чанками)
    fn step_gpu<'py>(
        &self,
        py: Python<'py>,
        read_buffer: PyReadonlyArray1<u8>,
        survive_rules: PyReadonlyArray1<u8>,
        birth_nums: PyReadonlyArray1<u8>,
        gpu_chunk_height: Option<u32>,
        verbose: Option<bool>,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let read_slice = read_buffer.as_slice()?;
        let survive_slice = survive_rules.as_slice()?;
        let birth_slice = birth_nums.as_slice()?;

        if read_slice.len() != self.total_cells {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Buffer size ({}) does not match topology size ({})",
                read_slice.len(),
                self.total_cells
            )));
        }

        let survive_mask = build_rule_mask(survive_slice, true);
        let birth_mask = build_rule_mask(birth_slice, false);

        let result = simulation_step_wgpu(
            read_slice,
            &self.offsets,
            &self.neighbors,
            self.grid_size,
            survive_mask,
            birth_mask,
            gpu_chunk_height,
            verbose.unwrap_or(false),
        );

        Ok(PyArray1::from_vec(py, result))
    }

    /// Multi-step GPU execution with one readback at the end.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(read_buffer, survive_rules, birth_nums, steps, gpu_chunk_height=None, verbose=None))]
    fn step_gpu_many<'py>(
        &self,
        py: Python<'py>,
        read_buffer: PyReadonlyArray1<u8>,
        survive_rules: PyReadonlyArray1<u8>,
        birth_nums: PyReadonlyArray1<u8>,
        steps: usize,
        gpu_chunk_height: Option<u32>,
        verbose: Option<bool>,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let read_slice = read_buffer.as_slice()?;
        let survive_slice = survive_rules.as_slice()?;
        let birth_slice = birth_nums.as_slice()?;

        if read_slice.len() != self.total_cells {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Buffer size ({}) does not match topology size ({})",
                read_slice.len(),
                self.total_cells
            )));
        }

        let survive_mask = build_rule_mask(survive_slice, true);
        let birth_mask = build_rule_mask(birth_slice, false);

        let result = simulation_steps_wgpu(
            read_slice,
            &self.offsets,
            &self.neighbors,
            self.grid_size,
            survive_mask,
            birth_mask,
            steps,
            gpu_chunk_height,
            verbose.unwrap_or(false),
        );

        Ok(PyArray1::from_vec(py, result))
    }

    /// Автовыбор CPU/GPU
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(read_buffer, survive_rules, birth_nums, cpu_threads=None, gpu_chunk_height=None, prefer_gpu=true, verbose=None))]
    fn step_auto<'py>(
        &self,
        py: Python<'py>,
        read_buffer: PyReadonlyArray1<u8>,
        survive_rules: PyReadonlyArray1<u8>,
        birth_nums: PyReadonlyArray1<u8>,
        cpu_threads: Option<usize>,
        gpu_chunk_height: Option<u32>,
        prefer_gpu: bool,
        verbose: Option<bool>,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        if prefer_gpu {
            self.step_gpu(
                py,
                read_buffer,
                survive_rules,
                birth_nums,
                gpu_chunk_height,
                verbose,
            )
        } else {
            self.step_cpu(py, read_buffer, survive_rules, birth_nums, cpu_threads)
        }
    }

    /// Запуск симуляции на несколько шагов внутри Rust и возврат метрик
    #[allow(clippy::too_many_arguments)]
    fn run_steps_metrics(
        &self,
        read_buffer: PyReadonlyArray1<u8>,
        survive_rules: PyReadonlyArray1<u8>,
        birth_nums: PyReadonlyArray1<u8>,
        steps: usize,
        backend: &str,
        cpu_threads: Option<usize>,
        gpu_chunk_height: Option<u32>,
        prefer_gpu: bool,
    ) -> PyResult<(f64, f64, f64, f64, f64)> {
        let read_slice = read_buffer.as_slice()?;
        let survive_slice = survive_rules.as_slice()?;
        let birth_slice = birth_nums.as_slice()?;

        if read_slice.len() != self.total_cells {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Buffer size ({}) does not match topology size ({})",
                read_slice.len(),
                self.total_cells
            )));
        }

        let survive_mask = build_rule_mask(survive_slice, true);
        let birth_mask = build_rule_mask(birth_slice, false);

        let mut current = read_slice.to_vec();
        let mut next = vec![0u8; current.len()];
        let mut total_active: u64 = 0;
        let mut min_active: u64 = u64::MAX;
        let mut max_active: u64 = 0;
        let mut total_changes: u64 = 0;

        let start = std::time::Instant::now();
        let use_gpu = backend == "gpu" || (backend == "auto" && prefer_gpu);
        if use_gpu {
            for _ in 0..steps {
                let out = simulation_step_wgpu(
                    &current,
                    &self.offsets,
                    &self.neighbors,
                    self.grid_size,
                    survive_mask,
                    birth_mask,
                    gpu_chunk_height,
                    false,
                );
                next.copy_from_slice(&out);

                let active = next.iter().map(|&v| v as u64).sum::<u64>();
                total_active += active;
                min_active = min_active.min(active);
                max_active = max_active.max(active);

                let changes = next
                    .iter()
                    .zip(current.iter())
                    .filter(|(a, b)| a != b)
                    .count() as u64;
                total_changes += changes;
                std::mem::swap(&mut current, &mut next);
            }
        } else {
            self.with_cpu_pool(cpu_threads, |pool| {
                for _ in 0..steps {
                    simulation_step_csr_parallel(
                        &mut next,
                        &current,
                        &self.offsets,
                        &self.neighbors,
                        survive_mask,
                        birth_mask,
                        pool,
                    );

                    let active = next.iter().map(|&v| v as u64).sum::<u64>();
                    total_active += active;
                    min_active = min_active.min(active);
                    max_active = max_active.max(active);

                    let changes = next
                        .iter()
                        .zip(current.iter())
                        .filter(|(a, b)| a != b)
                        .count() as u64;
                    total_changes += changes;
                    std::mem::swap(&mut current, &mut next);
                }
            });
        }

        let elapsed = start.elapsed().as_secs_f64();
        let avg_active = if steps > 0 {
            (total_active as f64) / (steps as f64 * current.len() as f64)
        } else {
            0.0
        };
        let min_active_ratio = if steps > 0 && min_active != u64::MAX {
            (min_active as f64) / (current.len() as f64)
        } else {
            0.0
        };
        let max_active_ratio = if steps > 0 {
            (max_active as f64) / (current.len() as f64)
        } else {
            0.0
        };
        let avg_changes_ratio = if steps > 0 {
            (total_changes as f64) / (steps as f64 * current.len() as f64)
        } else {
            0.0
        };

        Ok((
            elapsed,
            avg_active,
            min_active_ratio,
            max_active_ratio,
            avg_changes_ratio,
        ))
    }

    /// Возвращает фактическое число потоков Rayon
    /// Run many steps and return final state and elapsed time.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(read_buffer, survive_rules, birth_nums, steps, backend="auto", cpu_threads=None, gpu_chunk_height=None, prefer_gpu=true, verbose=None))]
    fn run_steps_benchmark<'py>(
        &self,
        py: Python<'py>,
        read_buffer: PyReadonlyArray1<u8>,
        survive_rules: PyReadonlyArray1<u8>,
        birth_nums: PyReadonlyArray1<u8>,
        steps: usize,
        backend: &str,
        cpu_threads: Option<usize>,
        gpu_chunk_height: Option<u32>,
        prefer_gpu: bool,
        verbose: Option<bool>,
    ) -> PyResult<(Bound<'py, PyArray1<u8>>, f64)> {
        let read_slice = read_buffer.as_slice()?;
        let survive_slice = survive_rules.as_slice()?;
        let birth_slice = birth_nums.as_slice()?;

        if read_slice.len() != self.total_cells {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Buffer size ({}) does not match topology size ({})",
                read_slice.len(),
                self.total_cells
            )));
        }

        let survive_mask = build_rule_mask(survive_slice, true);
        let birth_mask = build_rule_mask(birth_slice, false);
        let start = std::time::Instant::now();

        let final_state = match backend {
            "gpu" => simulation_steps_wgpu(
                read_slice,
                &self.offsets,
                &self.neighbors,
                self.grid_size,
                survive_mask,
                birth_mask,
                steps,
                gpu_chunk_height,
                verbose.unwrap_or(false),
            ),
            "auto" if prefer_gpu => simulation_steps_wgpu(
                read_slice,
                &self.offsets,
                &self.neighbors,
                self.grid_size,
                survive_mask,
                birth_mask,
                steps,
                gpu_chunk_height,
                verbose.unwrap_or(false),
            ),
            _ => {
                let mut current = read_slice.to_vec();
                let mut next = vec![0u8; current.len()];
                self.with_cpu_pool(cpu_threads, |pool| {
                    for _ in 0..steps {
                        simulation_step_csr_parallel(
                            &mut next,
                            &current,
                            &self.offsets,
                            &self.neighbors,
                            survive_mask,
                            birth_mask,
                            pool,
                        );
                        std::mem::swap(&mut current, &mut next);
                    }
                });
                current
            }
        };

        let elapsed = start.elapsed().as_secs_f64();
        Ok((PyArray1::from_vec(py, final_state), elapsed))
    }

    #[staticmethod]
    fn effective_cpu_threads(cpu_threads: Option<usize>) -> PyResult<usize> {
        let pool = build_thread_pool(cpu_threads);
        Ok(effective_threads(pool.as_ref()))
    }
}

fn infer_grid_size(total: usize) -> usize {
    let s = (total as f64).sqrt() as usize;
    if s * s == total {
        s
    } else {
        0
    }
}
