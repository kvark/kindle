struct SummaryParams {
    size: u32,
    stream_offset: u32,
    summary_offset: u32,
    _pad: u32,
}

var<storage, read> patches: array<f32>;
var<storage, read_write> summaries: array<f32>;
var<uniform> params: SummaryParams;

// Reduces centered CHW [3, size, size] RGB observation into a 4x4x3 (48-float)
// spatial cell-mean vector matching `summarize_observation`.
@compute @workgroup_size(48)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= 48u { return; }
    let cell = id.x / 3u;
    let c = id.x % 3u;
    let gy = cell / 4u;
    let gx = cell % 4u;
    let size = params.size;
    let y0 = gy * size / 4u;
    let y1 = min(max((gy + 1u) * size / 4u, y0 + 1u), size);
    let x0 = gx * size / 4u;
    let x1 = min(max((gx + 1u) * size / 4u, x0 + 1u), size);
    let plane = size * size;
    let base = params.stream_offset + c * plane;
    var sum = 0.0;
    for (var y = y0; y < y1; y += 1u) {
        let row = base + y * size;
        for (var x = x0; x < x1; x += 1u) {
            sum += patches[row + x];
        }
    }
    let count = f32((y1 - y0) * (x1 - x0));
    summaries[params.summary_offset + id.x] = sum / max(count, 1.0);
}
