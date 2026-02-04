// Compute shader для генерации локальных связей
// Каждый инвариант обрабатывает одну клетку
//
// НАЗНАЧЕНИЕ:
// Этот шейдер параллельно генерирует локальные связи для всех клеток вселенной.
// Использует два типа соседства: фон Неймана (4 соседа) и Мура (8 соседей).
//
// АРХИТЕКТУРА:
// - Входные параметры передаются через uniform буфер
// - Результаты записываются в storage буфер
// - Используется 2D dispatch для поддержки больших размеров
//
// ОГРАНИЧЕНИЯ WGSL:
// - Динамическая индексация массивов запрещена
// - Используются функции-хелперы вместо массивов констант

struct Params {
    size: u32,              // Размер сетки (size x size клеток)
    local_k: u32,           // Количество локальных связей на клетку
    k_to_connect: u32,      // Фактическое количество связей для подключения
    use_moore: u32,         // Тип соседства: 0 = фон Неймана, 1 = Мура
    dispatch_stride: u32,   // Шаг для 2D dispatch (избегает лимит 65535)
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> local_connections: array<u32>;

// Константы для соседства фон Неймана: (-1,0), (0,-1), (0,1), (1,0)
const VON_NEUMANN_DX: array<i32, 4> = array<i32, 4>(-1, 0, 0, 1);
const VON_NEUMANN_DY: array<i32, 4> = array<i32, 4>(0, -1, 1, 0);

// Константы для соседства Мура: все 8 соседей
const MOORE_DX: array<i32, 8> = array<i32, 8>(-1, -1, -1, 0, 0, 1, 1, 1);
const MOORE_DY: array<i32, 8> = array<i32, 8>(-1, 0, 1, -1, 1, -1, 0, 1);

// Функция для получения X-смещения соседства Мура по индексу
fn moore_dx(idx: u32) -> i32 {
    if idx == 0u { return -1; }
    if idx == 1u { return -1; }
    if idx == 2u { return -1; }
    if idx == 3u { return 0; }
    if idx == 4u { return 0; }
    if idx == 5u { return 1; }
    if idx == 6u { return 1; }
    return 1;
}

// Функция для получения Y-смещения соседства Мура по индексу
fn moore_dy(idx: u32) -> i32 {
    if idx == 0u { return -1; }
    if idx == 1u { return 0; }
    if idx == 2u { return 1; }
    if idx == 3u { return -1; }
    if idx == 4u { return 1; }
    if idx == 5u { return -1; }
    if idx == 6u { return 0; }
    return 1;
}

// Функция для получения X-смещения соседства фон Неймана по индексу
fn von_neumann_dx(idx: u32) -> i32 {
    if idx == 0u { return -1; }
    if idx == 1u { return 0; }
    if idx == 2u { return 0; }
    return 1;
}

// Функция для получения Y-смещения соседства фон Неймана по индексу
fn von_neumann_dy(idx: u32) -> i32 {
    if idx == 0u { return 0; }
    if idx == 1u { return -1; }
    if idx == 2u { return 1; }
    return 0;
}

// Функция для тороидальной "заворачивания" координат
// Обеспечивает непрерывность сетки на торе
fn toroidal_wrap(coord: i32, size: u32) -> u32 {
    var result = coord;
    let size_i32 = i32(size);
    if result < 0 {
        result = result + size_i32;
    }
    if result >= size_i32 {
        result = result - size_i32;
    }
    return u32(result);
}

@compute @workgroup_size(64)
fn generate_local_connections(@builtin(global_invocation_id) global_id: vec3<u32>) {
    // Вычисление линейного индекса клетки из 2D dispatch
    let cell_idx = global_id.x + global_id.y * params.dispatch_stride;
    let total_cells = params.size * params.size;
    
    // Пропуск инвариантов, выходящих за пределы сетки
    if cell_idx >= total_cells {
        return;
    }
    
    // Вычисление 2D координат клетки
    let y = cell_idx / params.size;
    let x = cell_idx % params.size;
    
    // Ограничение количества связей (максимум 8 на клетку)
    let k_to_connect = min(params.k_to_connect, 8u);
    let base_idx = cell_idx * 8u;
    
    if params.use_moore == 1u {
        // Генерация связей для соседства Мура (8 соседей)
        for (var i = 0u; i < k_to_connect; i++) {
            let dx = moore_dx(i);
            let dy = moore_dy(i);
            let ny = toroidal_wrap(i32(y) + dy, params.size);
            let nx = toroidal_wrap(i32(x) + dx, params.size);
            let neighbor_idx = ny * params.size + nx;
            local_connections[base_idx + i] = neighbor_idx;
        }
        // Заполняем остальные слоты значением 0xFFFFFFFF (маркер конца)
        for (var i = k_to_connect; i < 8u; i++) {
            local_connections[base_idx + i] = 0xFFFFFFFFu;
        }
    } else {
        // Генерация связей для соседства фон Неймана (4 соседа)
        for (var i = 0u; i < k_to_connect; i++) {
            let dx = von_neumann_dx(i);
            let dy = von_neumann_dy(i);
            let ny = toroidal_wrap(i32(y) + dy, params.size);
            let nx = toroidal_wrap(i32(x) + dx, params.size);
            let neighbor_idx = ny * params.size + nx;
            local_connections[base_idx + i] = neighbor_idx;
        }
        // Заполняем остальные слоты значением 0xFFFFFFFF (маркер конца)
        for (var i = k_to_connect; i < 8u; i++) {
            local_connections[base_idx + i] = 0xFFFFFFFFu;
        }
    }
}
