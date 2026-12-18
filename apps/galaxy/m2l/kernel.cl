// Galaxy 0.12.4 scaled Plummer M2L. One work group per CSR row.
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void spiral_main(__global const float* src,__global float* dst,__global const unsigned* cfg) {
    __local float radial[6],deriv[112],moment[336];
    const unsigned first=get_group_id(0),k=get_local_id(0);
    const unsigned p=cfg[0], ns=cfg[1], nt=cfg[2], w=cfg[4];
    const float eps=as_float(cfg[3]);
    for(unsigned t=first;t<nt;t+=get_num_groups(0)){
        const unsigned row=6+t, edgeBase=7+nt;
        const unsigned table=edgeBase+cfg[5]+8*(k<w?k:w-1);
        const unsigned degree=cfg[table], fbits=cfg[table+1];
        const unsigned prev=cfg[table+2], prev2=cfg[table+3], axis=cfg[table+4];
        const float num=(float)cfg[table+5];
        const unsigned terms=cfg[table+6], indices=cfg[table+7];
        const unsigned a=(ns+t)*(4+w);
        const int targetExp=(int)src[a+3];
        float acc=k<w?src[a+4+k]:0.f;
        for(unsigned edge=cfg[row];edge<cfg[row+1];++edge){
            const unsigned b=cfg[edgeBase+edge]*(4+w);
            const float dx=src[b]-src[a], dy=src[b+1]-src[a+1], dz=src[b+2]-src[a+2];
            const int sourceExp=(int)src[b+3];
            const float extent=fmax(fabs(dx),fmax(fabs(dy),fabs(dz)));
            const int expDist=(int)(as_uint(extent)>>23)-127;
            int scaleExp=sourceExp>targetExp?sourceExp:targetExp;
            if(expDist>scaleExp)scaleExp=expDist;
            scaleExp=scaleExp>126?126:(scaleExp < -32 ? -32 : scaleExp);
            const float invScale=as_float((unsigned)(127-scaleExp)<<23);
            const float da=(axis==0?dx:axis==1?dy:dz)*invScale;
            if(k==0){
                const float x=dx*invScale,y=dy*invScale,z=dz*invScale,e=eps*invScale;
                const float inv=rsqrt(x*x+y*y+z*z+e*e);
                const float inv2=inv*inv;
                float g=-inv;
                for(unsigned i=0;i<=p;++i){
                    const float u=g*invScale;
                    radial[i]=(as_uint(u)&0x7f800000u)==0x7f800000u?0.f:u;
                    if(i<p)g=-(float)(2*i+1)*g*inv2;
                }
                deriv[0]=radial[p];
            }
            if(k<w){
                const float m=src[b+4+k];
                for(unsigned j=0;j<=p-degree;++j){
                    const int shift=(int)degree*(sourceExp-scaleExp)+(int)j*(targetExp-scaleExp);
                    const int eb=(int)(fbits>>23)+shift;
                    const float weight=eb>0?as_float((fbits&0x7fffffu)|((unsigned)eb<<23)):0.f;
                    moment[j*w+k]=m*weight;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            unsigned old=0;
            for(unsigned level=1;level<=p;++level){
                const unsigned next=56-old;
                if(k==0)deriv[next]=radial[p-level];
                else if(k<w && degree<=level){
                    float v=da*deriv[old+prev];
                    if(num>0.f)v+=num*deriv[old+prev2];
                    deriv[next+k]=v;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                old=next;
            }
            if(k<w){
                float sum=0.f;
                for(unsigned n=0;n<terms;++n)sum+=deriv[old+cfg[indices+n]]*moment[degree*w+n];
                const float factor=as_float(fbits);
                acc+=sum*(degree&1?-factor:factor);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if(k<w)dst[t*w+k]=acc;
    }
}
