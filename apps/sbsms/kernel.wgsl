// One mixed-size forward FFT per workgroup. Offsets count complex pairs.
// SBSMS Live provides bit-reversed, windowed input. Output uses natural order.
@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<storage, read> cfg : array<u32>;
var<workgroup> tile : array<vec2<f32>,2048>;

@compute @workgroup_size(256,1,1)
fn spiral_main(@builtin(workgroup_id) groupId : vec3<u32>,
               @builtin(local_invocation_index) lane : u32) {
    let row = groupId.x;
    var n = 0u;
    var base = 0u;
    // No early returns. Storage-derived bounds must not guard a barrier.
    if (arrayLength(&cfg) >= 4u && row < cfg[0] && row < (arrayLength(&cfg)-2u)/2u) {
        base = cfg[2u + 2u * row];
        let size = cfg[3u + 2u * row];
        let cap = min(cfg[1], min(arrayLength(&src),arrayLength(&dst))/2u);
        if ((size == 512u || size == 1024u || size == 2048u)
             && base <= cap && size <= cap-base) {
            n = size;
        }
    }
    for (var j = lane; j < n; j += 256u) {
        let pos = 2u * (base+j);
        tile[j] = vec2<f32>(src[pos],src[pos+1u]);
    }
    workgroupBarrier();
    // Each stage visits disjoint butterflies. A single tile fits in 16 KiB.
    for (var span = 1u; span < 2048u; span *= 2u) {
        if (span < n) {
            for (var pair = lane; pair < n/2u; pair += 256u) {
                let k = pair & (span-1u);
                let p = 2u*pair-k;
                let angle = -3.141592653589793 * f32(k) / f32(span);
                let a = tile[p];
                let b = tile[p+span];
                let v = b*cos(angle) + vec2<f32>(-b.y,b.x)*sin(angle);
                tile[p] = a + v;
                tile[p+span] = a - v;
            }
        }
        workgroupBarrier();
    }
    for (var j = lane; j < n; j += 256u) {
        let pos = 2u * (base+j);
        dst[pos] = tile[j].x;
        dst[pos+1u] = tile[j].y;
    }
}
