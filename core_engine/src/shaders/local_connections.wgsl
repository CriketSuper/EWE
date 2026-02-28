// Быстрая генерация локальных связей (Moore или Von Neumann)
// - 2D dispatch: global_id.x = x, global_id.y = y_local
// - Для больших size делай несколько dispatch по Y и задавай params.y_offset

struct Params {
    size: u32,
    k_to_connect: u32,
    y_offset: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> local_connections: array<u32>;

const SENTINEL: u32 = 0xFFFFFFFFu;

// branchless wrap для x-1 / x+1 (и аналогично для y)
fn wrap_m1(v: u32, size: u32) -> u32 {
    // если v==0 -> size-1, иначе v-1
    return select(v - 1u, size - 1u, v == 0u);
}
fn wrap_p1(v: u32, size: u32) -> u32 {
    // если v+1==size -> 0, иначе v+1
    let vp1 = v + 1u;
    return select(vp1, 0u, vp1 == size);
}

// Смещения Мура по индексу 0..7
// порядок: (-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)
fn moore_neighbor_index(i: u32, x: u32, y: u32, size: u32) -> u32 {
    var nx: u32 = x;
    var ny: u32 = y;

    switch(i) {
        case 0u: { nx = wrap_m1(x, size); ny = wrap_m1(y, size); } // -1,-1
        case 1u: { nx = wrap_m1(x, size); ny = y;               } // -1, 0
        case 2u: { nx = wrap_m1(x, size); ny = wrap_p1(y, size); } // -1, 1
        case 3u: { nx = x;               ny = wrap_m1(y, size); } //  0,-1
        case 4u: { nx = x;               ny = wrap_p1(y, size); } //  0, 1
        case 5u: { nx = wrap_p1(x, size); ny = wrap_m1(y, size); } //  1,-1
        case 6u: { nx = wrap_p1(x, size); ny = y;               } //  1, 0
        default: { nx = wrap_p1(x, size); ny = wrap_p1(y, size); } //  1, 1
    }

    return ny * size + nx;
}

// Смещения фон Неймана по индексу 0..3
// порядок: (-1,0), (0,-1), (0,1), (1,0)
fn von_neumann_neighbor_index(i: u32, x: u32, y: u32, size: u32) -> u32 {
    var nx: u32 = x;
    var ny: u32 = y;

    switch(i) {
        case 0u: { nx = wrap_m1(x, size); ny = y;               } // -1,0
        case 1u: { nx = x;               ny = wrap_m1(y, size); } // 0,-1
        case 2u: { nx = x;               ny = wrap_p1(y, size); } // 0, 1
        default: { nx = wrap_p1(x, size); ny = y;               } // 1, 0
    }

    return ny * size + nx;
}

@compute @workgroup_size(16, 16)
fn generate_moore(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y_local = gid.y;
    let y = y_local + params.y_offset;
    let size = params.size;

    if (x >= size || y >= size) { return; }

    let cell_idx = y_local * size + x;
    let base = cell_idx * 8u;

    let k = min(params.k_to_connect, 8u);

    // один цикл: пишем соседа или sentinel
    for (var i = 0u; i < 8u; i = i + 1u) {
        if (i < k) {
            local_connections[base + i] = moore_neighbor_index(i, x, y, size);
        } else {
            local_connections[base + i] = SENTINEL;
        }
    }
}

@compute @workgroup_size(16, 16)
fn generate_von_neumann(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y_local = gid.y;
    let y = y_local + params.y_offset;
    let size = params.size;

    if (x >= size || y >= size) { return; }

    let cell_idx = y_local * size + x;
    let base = cell_idx * 8u;

    // VN максимум 4, но буфер всё равно 8 слотов на клетку
    let k = min(params.k_to_connect, 4u);

    for (var i = 0u; i < 8u; i = i + 1u) {
        if (i < k) {
            local_connections[base + i] = von_neumann_neighbor_index(i, x, y, size);
        } else {
            local_connections[base + i] = SENTINEL;
        }
    }
}
