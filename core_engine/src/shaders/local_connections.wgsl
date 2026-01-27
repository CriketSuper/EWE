// Compute shader для генерации локальных связей
// Каждый инвариант обрабатывает одну клетку

struct Params {
    size: u32,
    local_k: u32,
    k_to_connect: u32,
    use_moore: u32, // 0 = von Neumann, 1 = Moore
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> local_connections: array<u32>;

// Von Neumann offsets: (-1,0), (0,-1), (0,1), (1,0)
const VON_NEUMANN_DX: array<4, i32> = array<i32>(-1, 0, 0, 1);
const VON_NEUMANN_DY: array<4, i32> = array<i32>(0, -1, 1, 0);

// Moore offsets: все 8 соседей
const MOORE_DX: array<8, i32> = array<i32>(-1, -1, -1, 0, 0, 1, 1, 1);
const MOORE_DY: array<8, i32> = array<i32>(-1, 0, 1, -1, 1, -1, 0, 1);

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
    let cell_idx = global_id.x;
    let total_cells = params.size * params.size;
    
    if cell_idx >= total_cells {
        return;
    }
    
    let y = cell_idx / params.size;
    let x = cell_idx % params.size;
    
    let k_to_connect = min(params.k_to_connect, 8u);
    let base_idx = cell_idx * 8u;
    
    if params.use_moore == 1u {
        // Moore neighborhood
        for (var i = 0u; i < k_to_connect; i++) {
            let dx = MOORE_DX[i];
            let dy = MOORE_DY[i];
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
        // Von Neumann neighborhood
        for (var i = 0u; i < k_to_connect; i++) {
            let dx = VON_NEUMANN_DX[i];
            let dy = VON_NEUMANN_DY[i];
            let ny = toroidal_wrap(i32(y) + dy, params.size);
            let nx = toroidal_wrap(i32(x) + dx, params.size);
            let neighbor_idx = ny * params.size + nx;
            local_connections[base_idx + i] = neighbor_idx;
        }
        for (var i = k_to_connect; i < 8u; i++) {
            local_connections[base_idx + i] = 0xFFFFFFFFu;
        }
    }
}
