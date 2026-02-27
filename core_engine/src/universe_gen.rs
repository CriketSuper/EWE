// Модуль для генерации "вселенных" - начальных состояний и топологий клеточных автоматов
// Использует криптографический RNG для детерминированной генерации

use crate::execution_config::{build_thread_pool, ExecutionConfig};
use crate::rng::CryptoRNG; // Импортируем наш RNG модуль
use rayon::prelude::*;
use std::collections::HashSet; // Для работы с множествами (избегаем дубликатов)

/// Публичная функция для генерации полной вселенной
/// Аналог Python функции generate_universe
///
/// # Аргументы
/// * `master_key` - главный ключ для детерминированной генерации
/// * `size` - размер сетки (size x size клеток)
/// * `local_k` - количество локальных соседей на клетку
/// * `nonlocal_k` - количество попыток добавить нелокальные связи
/// * `nonlocal_prob` - вероятность создания нелокальной связи (0.0 - 1.0)
/// * `reciprocity_f` - вероятность взаимности связей (0.0 - 1.0)
/// * `is_clear` - если true, начальное состояние пустое (все клетки мертвы)
///
/// # Возвращает
/// Кортеж из трех элементов:
/// 1. initial_state_1d: Vec<u8> - начальное состояние (0 или 1 для каждой клетки)
/// 2. web_topology: Vec<Vec<usize>> - полная топология (локальные + нелокальные связи)
/// 3. non_local_web_topology: Vec<Vec<usize>> - только нелокальные связи
///
/// # Логика
/// 1. Генерируем начальное состояние (случайное или пустое)
/// 2. Создаем локальные связи (фон Неймана или Мура в зависимости от local_k)
/// 3. Добавляем нелокальные "червоточины" с вероятностью nonlocal_prob
/// 4. Применяем взаимность связей с вероятностью reciprocity_f
/// 5. Объединяем все связи и возвращаем результаты
pub fn generate_universe(
    master_key: &str,
    size: usize,
    local_k: usize,
    nonlocal_k: usize,
    nonlocal_prob: f64,
    reciprocity_f: f64,
    is_clear: bool,
) -> (Vec<u8>, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    // Вычисляем общее количество клеток
    let total_cells = size * size;

    // ---------------------------------------------------------------------------
    // Шаг 1: Генерация начального состояния
    // ---------------------------------------------------------------------------

    let mut initial_state_1d = vec![0u8; total_cells]; // Инициализируем нулями

    if !is_clear {
        // Если не clear, генерируем случайное начальное состояние
        // Создаем RNG с солью "initial_state"
        let mut state_rng = CryptoRNG::new(master_key, "initial_state");

        // Для каждой клетки генерируем случайное значение 0 или 1
        for cell in initial_state_1d.iter_mut() {
            *cell = state_rng.randint(0, 1) as u8;
        }
    }
    // Если is_clear = true, все клетки остаются нулями

    // ---------------------------------------------------------------------------
    // Шаг 2: Создание структур для хранения связей
    // ---------------------------------------------------------------------------

    // Используем HashSet для автоматического удаления дубликатов
    let mut local_web: Vec<HashSet<usize>> = vec![HashSet::new(); total_cells];
    let mut non_local_web: Vec<HashSet<usize>> = vec![HashSet::new(); total_cells];

    // ---------------------------------------------------------------------------
    // Шаг 3: Добавление локальных связей
    // ---------------------------------------------------------------------------

    // Определяем смещения для соседства фон Неймана (4 соседа) и Мура (8 соседей)
    let von_neumann_offsets: [(i32, i32); 4] = [
        (-1, 0), // Сверху
        (0, -1), // Слева
        (0, 1),  // Справа
        (1, 0),  // Снизу
    ];

    let moore_offsets: [(i32, i32); 8] = [
        (-1, -1),
        (-1, 0),
        (-1, 1), // Верхний ряд
        (0, -1),
        (0, 1), // Средний ряд (без центра)
        (1, -1),
        (1, 0),
        (1, 1), // Нижний ряд
    ];

    // Если local_k > 0, добавляем локальные связи
    if local_k > 0 {
        // Выбираем тип соседства в зависимости от local_k
        let offsets = if local_k <= 4 {
            &von_neumann_offsets[..] // фон Неймана
        } else {
            &moore_offsets[..] // Мура
        };

        // Количество связей не может превышать количество смещений
        let k_to_connect = local_k.min(offsets.len());

        // Проходим по каждой клетке
        for (i, cell_neighbors) in local_web.iter_mut().enumerate() {
            // Вычисляем координаты клетки (y, x)
            let y = i / size;
            let x = i % size;

            // Добавляем первые k_to_connect соседей
            for &(dy, dx) in &offsets[..k_to_connect] {
                // Вычисляем координаты соседа с тороидальным wraparound
                let ny = ((y as i32 + dy + size as i32) % size as i32) as usize;
                let nx = ((x as i32 + dx + size as i32) % size as i32) as usize;

                // Вычисляем индекс соседа
                let neighbor_idx = ny * size + nx;

                // Добавляем связь в local_web
                cell_neighbors.insert(neighbor_idx);
            }
        }
    }

    // ---------------------------------------------------------------------------
    // Шаг 4: Добавление нелокальных связей ("червоточин")
    // ---------------------------------------------------------------------------

    if nonlocal_k > 0 && nonlocal_prob > 0.0 {
        // Для каждой клетки создаем отдельный RNG для нелокальных связей
        for (i, cell_non_local_neighbors) in non_local_web.iter_mut().enumerate() {
            // Создаем RNG с уникальной солью для клетки i
            let salt = format!("chaos_connections_{}", i);
            let mut chaos_rng = CryptoRNG::new(master_key, &salt);

            // Вычисляем координаты текущей клетки
            let y = i / size;
            let x = i % size;

            // Делаем nonlocal_k попыток добавить нелокальную связь
            for _ in 0..nonlocal_k {
                // Проверяем вероятность с точностью до 0.1%
                // Генерируем число от 1 до 1000 и сравниваем с порогом
                let rand_prob = chaos_rng.randint(1, 1000);
                let threshold = (nonlocal_prob * 1000.0) as u64;

                if rand_prob <= threshold {
                    // Вероятность сработала, ищем подходящего соседа

                    // Rejection sampling: ищем клетку, которая не является прямым соседом
                    loop {
                        // Генерируем случайный индекс клетки
                        let new_neighbor = chaos_rng.randint(0, (total_cells - 1) as u64) as usize;

                        // Вычисляем координаты нового соседа
                        let y_new = new_neighbor / size;
                        let x_new = new_neighbor % size;

                        // Вычисляем расстояние с учетом тороидальности
                        let dist_x = ((x as i32 - x_new as i32).abs())
                            .min(size as i32 - (x as i32 - x_new as i32).abs())
                            as usize;
                        let dist_y = ((y as i32 - y_new as i32).abs())
                            .min(size as i32 - (y as i32 - y_new as i32).abs())
                            as usize;

                        // Максимальное расстояние по осям (метрика Чебышева)
                        let max_dist = dist_x.max(dist_y);

                        // Проверяем: не является ли прямым соседом (dist > 1) и не сама клетка
                        if max_dist > 1 && new_neighbor != i {
                            // Подходящая клетка найдена, добавляем связь
                            cell_non_local_neighbors.insert(new_neighbor);
                            break; // Выходим из цикла rejection sampling
                        }
                        // Иначе повторяем генерацию
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------------------
    // Шаг 5: Объединение локальных и нелокальных связей
    // ---------------------------------------------------------------------------

    // Создаем объединенную топологию
    let mut web: Vec<HashSet<usize>> = vec![HashSet::new(); total_cells];

    for i in 0..total_cells {
        // Объединяем локальные и нелокальные связи для клетки i
        web[i] = local_web[i].union(&non_local_web[i]).copied().collect();
    }

    // ---------------------------------------------------------------------------
    // Шаг 6: Применение взаимности связей
    // ---------------------------------------------------------------------------

    if reciprocity_f > 0.0 {
        // Создаем RNG для взаимности
        let mut reciprocity_rng = CryptoRNG::new(master_key, "web_reciprocity");

        // Проходим по всем клеткам
        for i in 0..total_cells {
            // Клонируем список соседей, чтобы избежать проблем с изменением во время итерации
            let neighbors: Vec<usize> = web[i].iter().copied().collect();

            // Для каждого соседа клетки i
            for neighbor_idx in neighbors {
                // Проверяем, существует ли обратная связь (i в соседях neighbor_idx)
                if !web[neighbor_idx].contains(&i) {
                    // Обратной связи нет, "подбрасываем монетку"
                    let rand_prob = reciprocity_rng.randint(1, 1000);
                    let threshold = (reciprocity_f * 1000.0) as u64;

                    if rand_prob <= threshold {
                        // Создаем обратную связь
                        web[neighbor_idx].insert(i);
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------------------
    // Шаг 7: Конвертация в финальный формат (Vec<Vec<usize>>)
    // ---------------------------------------------------------------------------

    // Конвертируем HashSet в Vec для всех структур
    let final_web: Vec<Vec<usize>> = web
        .into_iter()
        .map(|set| set.into_iter().collect())
        .collect();

    let final_non_local_web: Vec<Vec<usize>> = non_local_web
        .into_iter()
        .map(|set| set.into_iter().collect())
        .collect();

    // Возвращаем все три компонента
    (initial_state_1d, final_web, final_non_local_web)
}

#[allow(clippy::too_many_arguments)]
pub fn generate_universe_with_config(
    master_key: &str,
    size: usize,
    local_k: usize,
    nonlocal_k: usize,
    nonlocal_prob: f64,
    reciprocity_f: f64,
    is_clear: bool,
    config: &ExecutionConfig,
) -> (Vec<u8>, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let total_cells = size * size;

    let mut initial_state_1d = vec![0u8; total_cells];
    if !is_clear {
        let mut state_rng = CryptoRNG::new(master_key, "initial_state");
        for cell in initial_state_1d.iter_mut() {
            *cell = state_rng.randint(0, 1) as u8;
        }
    }

    // Пул потоков Rayon с явным числом потоков (если задано)
    let pool = build_thread_pool(config.cpu_threads);

    let von_neumann_offsets: [(i32, i32); 4] = [(-1, 0), (0, -1), (0, 1), (1, 0)];
    let moore_offsets: [(i32, i32); 8] = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ];

    let offsets = if local_k <= 4 {
        &von_neumann_offsets[..]
    } else {
        &moore_offsets[..]
    };
    let k_to_connect = local_k.min(offsets.len());

    // Быстрый путь: только локальные связи (без нелокальных и взаимности)
    if nonlocal_k == 0 && reciprocity_f == 0.0 {
        let mut local_only: Vec<Vec<usize>> = vec![Vec::with_capacity(k_to_connect); total_cells];
        let fill_local_vec = |(i, cell_neighbors): (usize, &mut Vec<usize>)| {
            let y = i / size;
            let x = i % size;
            for &(dy, dx) in &offsets[..k_to_connect] {
                let ny = ((y as i32 + dy + size as i32) % size as i32) as usize;
                let nx = ((x as i32 + dx + size as i32) % size as i32) as usize;
                let neighbor_idx = ny * size + nx;
                cell_neighbors.push(neighbor_idx);
            }
        };

        if let Some(pool) = &pool {
            pool.install(|| {
                local_only
                    .par_iter_mut()
                    .enumerate()
                    .for_each(fill_local_vec);
            });
        } else {
            for (i, cell_neighbors) in local_only.iter_mut().enumerate() {
                fill_local_vec((i, cell_neighbors));
            }
        }

        // Нелокальных связей нет
        let empty_nl: Vec<Vec<usize>> = vec![Vec::new(); total_cells];
        return (initial_state_1d, local_only, empty_nl);
    }

    let mut local_web: Vec<HashSet<usize>> = vec![HashSet::new(); total_cells];

    if local_k > 0 {
        let fill_local = |(i, cell_neighbors): (usize, &mut HashSet<usize>)| {
            let y = i / size;
            let x = i % size;
            for &(dy, dx) in &offsets[..k_to_connect] {
                let ny = ((y as i32 + dy + size as i32) % size as i32) as usize;
                let nx = ((x as i32 + dx + size as i32) % size as i32) as usize;
                let neighbor_idx = ny * size + nx;
                cell_neighbors.insert(neighbor_idx);
            }
        };

        if let Some(pool) = &pool {
            pool.install(|| {
                local_web.par_iter_mut().enumerate().for_each(fill_local);
            });
        } else {
            for (i, cell_neighbors) in local_web.iter_mut().enumerate() {
                fill_local((i, cell_neighbors));
            }
        }
    }

    let mut non_local_web: Option<Vec<HashSet<usize>>> = None;
    if nonlocal_k > 0 && nonlocal_prob > 0.0 {
        let mut nl = vec![HashSet::new(); total_cells];
        let threshold = (nonlocal_prob * 1000.0) as u64;

        let fill_nonlocal = |(i, cell_non_local_neighbors): (usize, &mut HashSet<usize>)| {
            let salt = format!("chaos_connections_{}", i);
            let mut chaos_rng = CryptoRNG::new(master_key, &salt);

            let y = i / size;
            let x = i % size;

            for _ in 0..nonlocal_k {
                let rand_prob = chaos_rng.randint(1, 1000);
                if rand_prob <= threshold {
                    loop {
                        let new_neighbor = chaos_rng.randint(0, (total_cells - 1) as u64) as usize;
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
                            break;
                        }
                    }
                }
            }
        };

        if let Some(pool) = &pool {
            pool.install(|| {
                nl.par_iter_mut().enumerate().for_each(fill_nonlocal);
            });
        } else {
            for (i, cell_non_local_neighbors) in nl.iter_mut().enumerate() {
                fill_nonlocal((i, cell_non_local_neighbors));
            }
        }

        non_local_web = Some(nl);
    }

    if reciprocity_f == 0.0 {
        let mut final_web: Vec<Vec<usize>> = Vec::with_capacity(total_cells);
        for i in 0..total_cells {
            let mut neighbors: Vec<usize> = local_web[i].iter().copied().collect();
            if let Some(nl) = &non_local_web {
                for &n in &nl[i] {
                    if !local_web[i].contains(&n) {
                        neighbors.push(n);
                    }
                }
            }
            final_web.push(neighbors);
        }

        let final_non_local_web: Vec<Vec<usize>> = if let Some(nl) = non_local_web {
            nl.into_iter()
                .map(|set| set.into_iter().collect())
                .collect()
        } else {
            vec![Vec::new(); total_cells]
        };

        return (initial_state_1d, final_web, final_non_local_web);
    }

    let mut web: Vec<HashSet<usize>> = vec![HashSet::new(); total_cells];
    for i in 0..total_cells {
        if let Some(nl) = &non_local_web {
            web[i] = local_web[i].union(&nl[i]).copied().collect();
        } else {
            web[i] = local_web[i].iter().copied().collect();
        }
    }

    if reciprocity_f > 0.0 {
        let mut reciprocity_rng = CryptoRNG::new(master_key, "web_reciprocity");
        for i in 0..total_cells {
            let neighbors: Vec<usize> = web[i].iter().copied().collect();
            for neighbor_idx in neighbors {
                if !web[neighbor_idx].contains(&i) {
                    let rand_prob = reciprocity_rng.randint(1, 1000);
                    let threshold = (reciprocity_f * 1000.0) as u64;
                    if rand_prob <= threshold {
                        web[neighbor_idx].insert(i);
                    }
                }
            }
        }
    }

    let final_web: Vec<Vec<usize>> = web
        .into_iter()
        .map(|set| set.into_iter().collect())
        .collect();

    let final_non_local_web: Vec<Vec<usize>> = if let Some(nl) = non_local_web {
        nl.into_iter()
            .map(|set| set.into_iter().collect())
            .collect()
    } else {
        vec![Vec::new(); total_cells]
    };

    (initial_state_1d, final_web, final_non_local_web)
}
