// One invocation per output pixel. Channel values are exact integers in [0,255].
// The first two image arrays are followed by (dx16,dy16,mix,slices) cells.
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> cfg: array<u32>;

fn rs_nearest(x: i32, denominator: i32) -> i32 {
    return (x + select(denominator/2, -denominator/2, x < 0)) / denominator;
}
fn rs_index(i: i32, j: i32, nx: i32, ny: i32) -> i32 {
    return 4 * (clamp(j, 0, ny-1)*nx + clamp(i, 0, nx-1));
}
fn rs_sample(base: i32, w: i32, h: i32, lanes: i32, ch: i32,
             x: i32, y: i32, fx: i32, fy: i32) -> i32 {
    let ix = (fx+65536)/16 - 4096;
    let iy = (fy+65536)/16 - 4096;
    let u = fx - 16*ix;
    let v = fy - 16*iy;
    let l = clamp(x+ix, 0, w-1)*lanes + ch;
    let r = clamp(x+ix+1, 0, w-1)*lanes + ch;
    let t = base + clamp(y+iy, 0, h-1)*w*lanes;
    let b = base + clamp(y+iy+1, 0, h-1)*w*lanes;
    return ((16-u)*i32(src[t+l])+u*i32(src[t+r]))*(16-v)
         + ((16-u)*i32(src[b+l])+u*i32(src[b+r]))*v;
}
@compute @workgroup_size(256)
fn spiral_main(@builtin(global_invocation_id) tid: vec3<u32>) {
    let w = i32(cfg[0]);
    let h = i32(cfg[1]);
    let lanes = i32(cfg[2]);
    if (tid.x >= u32(w*h)) { return; }
    let scale = i32(cfg[3]);
    let cell = i32(cfg[4]);
    let t = i32(cfg[5]);
    let tail = i32(cfg[6]);
    let blockSpan = cell/scale;
    let nx = (w+blockSpan-1)/blockSpan;
    let ny = (h+blockSpan-1)/blockSpan;
    let x = i32(tid.x)%w;
    let y = i32(tid.x)/w;
    let i = x/blockSpan;
    let j = y/blockSpan;
    let right = w*h*lanes;
    let off = i32(tid.x)*lanes;
    let shifts = 2*right;
    let m = shifts + rs_index(i,j,nx,ny);
    var dx = i32(src[m]);
    var dy = i32(src[m+1]);
    let weight = i32(src[m+2]);
    let slices = i32(src[m+3]);
    if (dx==0 && dy==0) {
        let phase = select(tail,t,weight!=0);
        for (var c=0; c<lanes; c++) {
            dst[off+c] = f32(((256-phase)*i32(src[off+c])+phase*i32(src[right+off+c])+128)/256);
        }
        return;
    }
    let rx = x-i*blockSpan;
    let ry = y-j*blockSpan;
    if (slices>1) {
        let sub = blockSpan/slices;
        let u = 4*(2*(rx/sub)+1-slices)/slices;
        let v = 4*(2*(ry/sub)+1-slices)/slices;
        var sx = 0;
        var sy = 0;
        var denom = 0;
        for (var b=0; b<=1; b++) {
            for (var a=0; a<=1; a++) {
                let k = shifts + rs_index(i+select(a,-a,u<0),j+select(b,-b,v<0),nx,ny);
                let ex = i32(src[k]);
                let ey = i32(src[k+1]);
                if ((ex==0 && ey==0) || abs(ex-dx)+abs(ey-dy)>18*cell) { continue; }
                let factor = select(8-abs(u),abs(u),a!=0)*select(8-abs(v),abs(v),b!=0);
                sx += factor*ex;
                sy += factor*ey;
                denom += factor;
            }
        }
        dx = sx/denom;
        dy = sy/denom;
    }
    let ax = rs_nearest(-dx*t,256*scale);
    let ay = rs_nearest(-dy*t,256*scale);
    let bx = rs_nearest(dx*(256-t),256*scale);
    let by = rs_nearest(dy*(256-t),256*scale);
    let ramp = 1024*scale/cell;
    var mask = weight;
    for (var d=0; d<4; d++) {
        let di = select(select(0,1,d==1),-1,d==0);
        let dj = select(select(0,1,d==3),-1,d==2);
        let other = i32(src[shifts+rs_index(i+di,j+dj,nx,ny)+2]);
        let distX = select(min(blockSpan-1-rx,w-1-x),rx,d==0);
        let distY = select(min(blockSpan-1-ry,h-1-y),ry,d==2);
        let dist = select(distY,distX,d<2);
        mask = min(mask, (weight+other)/2 + ramp*dist);
    }
    for (var c=0; c<lanes; c++) {
        let first = rs_sample(0,w,h,lanes,c,x,y,ax,ay);
        let last = rs_sample(right,w,h,lanes,c,x,y,bx,by);
        let aligned = ((256-t)*first+t*last+32768)/65536;
        let plain = ((256-tail)*i32(src[off+c])+tail*i32(src[right+off+c])+128)/256;
        dst[off+c] = f32((mask*aligned+(256-mask)*plain+128)/256);
    }
}
