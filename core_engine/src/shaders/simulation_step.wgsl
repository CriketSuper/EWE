// Шейдер шага симуляции на CSR-топологии
// local_id.x -> индекс клетки

struct Params {
    total: u32,
    survive_mask: u32,
    birth_mask: u32,
    base_offset: u32,
    chunk_cells: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> state_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> state_out: array<u32>;
@group(0) @binding(3) var<storage, read> offsets: array<u32>;
@group(0) @binding(4) var<storage, read> neighbors: array<u32>;

@compute @workgroup_size(256)
fn step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if (local_idx >= params.chunk_cells) { return; }

    let idx = params.base_offset + local_idx;
    if (idx >= params.total) { return; }

    let start = offsets[idx];
    let end = offsets[idx + 1u];

    var sum: u32 = 0u;
    var j: u32 = start;
    loop {
        if (j >= end) { break; }
        let n = neighbors[j];
        sum = sum + state_in[n];
        j = j + 1u;
    }

    let bit = 1u << sum;
    let current = state_in[idx];
    var out: u32 = 0u;
    if (current == 1u) {
        if ((params.survive_mask & bit) != 0u) { out = 1u; }
    } else {
        if ((params.birth_mask & bit) != 0u) { out = 1u; }
    }
    state_out[idx] = out;
}
