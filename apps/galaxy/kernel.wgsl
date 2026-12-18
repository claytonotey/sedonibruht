// JZ-FMM leaf interactions, Galaxy 0.12.4. See LICENSE-JZ-FMM.
// A lane owns one target and one stripe of its row's source particles.
@group(0) @binding(0) var<storage,read> src: array<f32>;
@group(0) @binding(1) var<storage,read_write> dst: array<f32>;
@group(0) @binding(2) var<storage,read> cfg: array<u32>;
var<workgroup> partials: array<vec4<f32>,128>;
var<workgroup> row_count: u32;

fn load_row(i: u32) -> vec4<f32> {
    let pos = i * 4u;
    return vec4<f32>(src[pos],src[pos+1u],src[pos+2u],src[pos+3u]);
}

@compute @workgroup_size(128)
fn spiral_main(@builtin(workgroup_id) gid: vec3<u32>,
               @builtin(num_workgroups) grid: vec3<u32>,
               @builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) { row_count = cfg[1]; }
    let leaves = workgroupUniformLoad(&row_count);
    let n = cfg[0];
    let eps = bitcast<f32>(cfg[2]);
    let ofs = 5u + leaves;
    let used = ofs + leaves + 1u;
    let links = used + leaves;
    for (var leaf=gid.x; leaf<leaves; leaf+=grid.x) {
        let lo = cfg[4u+leaf];
        let size = cfg[5u+leaf] - lo;
        let stripes = 128u / size;
        let stripe = lane / size;
        let i = lo + lane % size;
        let x = load_row(i).xyz;
        var local_sum = vec4<f32>(0.0);
        if (stripe < stripes) {
            let start = cfg[ofs+leaf];
            let stop = start + cfg[used+leaf];
            for (var slot=start; slot<stop; slot++) {
                let other = cfg[links+slot];
                let end = cfg[5u+other];
                for (var j=cfg[4u+other]+stripe; j<end; j+=stripes) {
                    if (i == j) { continue; }
                    let y = load_row(j);
                    let d = y.xyz - x;
                    let rinv = inverseSqrt(dot(d,d) + eps*eps);
                    let pot = -y.w * rinv;
                    local_sum += vec4<f32>(pot,(pot*(rinv*rinv))*d);
                }
            }
        }
        partials[lane] = local_sum;
        workgroupBarrier();
        if (stripe == 0u) {
            var sum = vec4<f32>(0.0);
            var carry = vec4<f32>(0.0);
            for (var k=0u; k<stripes; k++) {
                let addend = partials[lane+k*size] - carry;
                let next = sum+addend;
                carry = (next-sum)-addend;
                sum = next;
            }
            let result = load_row(n+i) + sum;
            dst[4u*i] = result.x;
            dst[4u*i+1u] = result.y;
            dst[4u*i+2u] = result.z;
            dst[4u*i+3u] = result.w;
        }
        workgroupBarrier();
    }
}
