// Generated from pixel.inc by bake.sh
#define RS_FN static __device__ __forceinline__
#define RS_RO const float*
#define RS_RW float*
#define RS_CFG const unsigned*
// Integer translation stage from ReelSort's rs_time::Between::draw.
// RS_FN is a per-backend function qualifier, RS_RO a read-only float pointer.
RS_FN int rs_min(int a, int b) { return a < b ? a : b; }
RS_FN int rs_clip(int x, int n) { return x < 0 ? 0 : rs_min(x, n-1); }
RS_FN int rs_abs(int x) { return x < 0 ? -x : x; }
RS_FN int rs_nearest(int x, int denominator) {
    // Round ties away from zero, as in std::lround.
    return (x + (x < 0 ? -denominator/2 : denominator/2)) / denominator;
}
RS_FN int rs_index(int i, int j, int nx, int ny) {
    return 4 * (rs_clip(j,ny) * nx + rs_clip(i,nx));
}
RS_FN int rs_sample(RS_RO p, int w, int h, int lanes, int ch,
                    int x, int y, int fx, int fy) {
    const int ix = (fx+65536)/16-4096, iy = (fy+65536)/16-4096;
    const int u = fx-16*ix, v = fy-16*iy;
    const int l = rs_clip(x+ix,w)*lanes+ch, r = rs_clip(x+ix+1,w)*lanes+ch;
    const int t = rs_clip(y+iy,h)*w*lanes, b = rs_clip(y+iy+1,h)*w*lanes;
    return ((16-u)*(int)p[t+l]+u*(int)p[t+r])*(16-v)
         + ((16-u)*(int)p[b+l]+u*(int)p[b+r])*v;
}
RS_FN void rs_pixel(RS_RO src, RS_RW dst, RS_CFG cfg, unsigned tid) {
    const int w=(int)cfg[0], h=(int)cfg[1], lanes=(int)cfg[2];
    if(tid >= (unsigned)(w*h)) return;
    const int scale=(int)cfg[3], cell=(int)cfg[4], t=(int)cfg[5], tail=(int)cfg[6];
    const int step=cell/scale, nx=(w+step-1)/step, ny=(h+step-1)/step;
    const int x=(int)tid%w, y=(int)tid/w, i=x/step, j=y/step;
    const int stride=w*h*lanes, off=(int)tid*lanes;
    RS_RO right=src+stride;
    RS_RO shifts=right+stride;
    const int m=rs_index(i,j,nx,ny);
    int dx=(int)shifts[m], dy=(int)shifts[m+1];
    const int weight=(int)shifts[m+2], slices=(int)shifts[m+3];
    if(dx==0 && dy==0) {
        const int phase=weight ? t : tail;
        for(int c=0;c<lanes;++c)
            dst[off+c]=(float)(((256-phase)*(int)src[off+c]+phase*(int)right[off+c]+128)/256);
        return;
    }
    const int rx=x-i*step, ry=y-j*step;
    if(slices>1) {
        const int sub=step/slices;
        const int u=4*(2*(rx/sub)+1-slices)/slices;
        const int v=4*(2*(ry/sub)+1-slices)/slices;
        int sx=0, sy=0, denom=0;
        for(int b=0;b<=1;++b) for(int a=0;a<=1;++a) {
            const int k=rs_index(i+(u<0?-a:a),j+(v<0?-b:b),nx,ny);
            const int ex=(int)shifts[k], ey=(int)shifts[k+1];
            if((ex==0 && ey==0) || rs_abs(ex-dx)+rs_abs(ey-dy)>18*cell) continue;
            const int factor=(a ? rs_abs(u) : 8-rs_abs(u))*(b ? rs_abs(v) : 8-rs_abs(v));
            sx+=factor*ex; sy+=factor*ey; denom+=factor;
        }
        // The nonzero center motion always contributes.
        dx=sx/denom; dy=sy/denom;
    }
    const int ax=rs_nearest(-dx*t,256*scale), ay=rs_nearest(-dy*t,256*scale);
    const int bx=rs_nearest(dx*(256-t),256*scale), by=rs_nearest(dy*(256-t),256*scale);
    const int ramp=1024*scale/cell;
    int mask=weight;
    for(int d=0;d<4;++d) {
        const int di=d==0?-1:(d==1?1:0), dj=d==2?-1:(d==3?1:0);
        const int other=(int)shifts[rs_index(i+di,j+dj,nx,ny)+2];
        const int dist=d==0?rx:(d==1?rs_min(step-1-rx,w-1-x):
                             (d==2?ry:rs_min(step-1-ry,h-1-y)));
        mask=rs_min(mask,(weight+other)/2+ramp*dist);
    }
    for(int c=0;c<lanes;++c) {
        const int first=rs_sample(src,w,h,lanes,c,x,y,ax,ay);
        const int last=rs_sample(right,w,h,lanes,c,x,y,bx,by);
        const int aligned=((256-t)*first+t*last+32768)/65536;
        const int plain=((256-tail)*(int)src[off+c]+tail*(int)right[off+c]+128)/256;
        dst[off+c]=(float)((mask*aligned+(256-mask)*plain+128)/256);
    }
}
extern "C" __global__ void spiral_main(RS_RO src, RS_RW dst, RS_CFG cfg) {
    rs_pixel(src,dst,cfg,blockIdx.x*blockDim.x+threadIdx.x);
}
