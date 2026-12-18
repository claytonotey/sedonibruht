'use strict';
// Native SBSMS packets are already windowed and bit-reversed. A web caller
// can also supply windowed rows in chronological order and use pack().
class SBSMSPacket {
    constructor(lengths) {
        if (!lengths?.length || lengths.length > 80) throw RangeError('Expected 1 to 80 rows');
        this.cfg = new Uint32Array(2 + 2 * lengths.length);
        this.cfg[0] = lengths.length;
        let count = 0;
        for (const [i,n] of Array.from(lengths).entries()) {
            if (![512,1024,2048].includes(n)) throw RangeError('Unsupported FFT length');
            this.cfg[2+2*i] = count;
            this.cfg[3+2*i] = n;
            count += n;
        }
        this.cfg[1] = count;
        this.words = 2 * count;
        this.order = new Uint32Array(count);
        for (let r=0; r<this.cfg[0]; ++r) {
            const base=this.cfg[2+2*r], n=this.cfg[3+2*r];
            for (let j=0; j<n; ++j) {
                let t=j, k=0;
                for (let s=1; s<n; s*=2,t>>>=1) k=2*k+(t&1);
                this.order[base+j]=2*(base+k);
            }
        }
    }
    static fromViews(channels, longLengths) {
        if (![1,2].includes(channels) || longLengths?.length!==10)
            throw RangeError('Expected mono or stereo with ten long-window sizes');
        const lengths=[];
        for (const n of longLengths) {
            for (let row=0; row<4*channels; ++row)
                lengths.push(row<3*channels ? 512 : n);
        }
        return new SBSMSPacket(lengths);
    }
    pack(data, out=new Float32Array(this.words)) {
        if (!(data instanceof Float32Array) || data.length!==this.words ||
            !(out instanceof Float32Array) || out.length!==this.words || out.buffer===data.buffer)
            throw RangeError('Use separate interleaved complex Float32Array rows');
        for (let j=0; j<this.order.length; ++j) {
            const k=this.order[j];
            out[k]=data[2*j];out[k+1]=data[2*j+1];
        }
        return out;
    }
    run(executor,packed,name='sbsms') {
        if (!(packed instanceof Float32Array) || packed.length!==this.words)
            throw RangeError('Wrong packed FFT length');
        return executor.run(name,packed,this.words,this.cfg,this.cfg[0]);
    }
}
if (typeof module!=='undefined') module.exports=SBSMSPacket;
