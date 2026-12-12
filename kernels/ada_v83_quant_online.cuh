// SPDX-License-Identifier: ISC
#pragma once
#if defined(ADA_V83_QUANT_ONLINE)
#if !defined(ADA_V83_QUANT_PROBE) || !defined(ADA_V82_B_PACK) || !defined(ADA_V79_LOCAL)
#error V83 quant qualification requires the sealed V82 and exact fused quantization code
#endif
// Result 0 means all bytes equal. Nonzero represents exactly how many bytes
// differed, so no cancellation or partial-comparison ambiguity is possible.
__global__ void v83_quant_equal(const uint32_t* a,const uint32_t* b,uint32_t* bad) {
    constexpr size_t words=size_t(v83q::a_rows)*v83q::cols/4;
    uint32_t n=0;
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<words;i+=size_t(blockDim.x)*gridDim.x) {
        const uint32_t d=a[i]^b[i];
        n+=unsigned((d&0x000000ffu)!=0)+unsigned((d&0x0000ff00u)!=0)+
            unsigned((d&0x00ff0000u)!=0)+unsigned((d&0xff000000u)!=0);
    }
    for(unsigned s=16;s;s>>=1)n+=__shfl_down_sync(0xffffffffu,n,s);
    if((threadIdx.x&31u)==0&&n)atomicAdd(bad,n);
}
static bool v83_quant_same(const uint8_t* a,const uint8_t* b,Buffer<uint32_t>& audit) {
    ck(cudaMemsetAsync(audit.p,0,4));
    v83_quant_equal<<<128,256>>>(reinterpret_cast<const uint32_t*>(a),reinterpret_cast<const uint32_t*>(b),audit.p);
    ck(cudaGetLastError());
    uint32_t bad=~0u;
    ck(cudaMemcpy(&bad,audit.p,4,cudaMemcpyDeviceToHost));
    return bad==0;
}
struct V83QuantInputs {
    const uint8_t *a,*b,*ad,*bd,*raw;
    const Meta15 *am,*bm;
    const uint32_t* meta;
    uint32_t* noise;
    uint8_t* quant;
    static constexpr int m=v83q::a_rows,n=v83q::cols;
    static constexpr size_t cells=size_t(m)*n;
    void standard(uint8_t* dest) const {
        noise38_exact<<<(v83q::warp_tiles+3)/4,128>>>(a,b,ad,bd,am,bm,noise,m,n);
        ck(cudaGetLastError());
        quant26<<<(cells/4+255)/256,256>>>(raw,meta,noise,quant,m,n);
        ck(cudaGetLastError());
        ck(cudaMemcpyAsync(dest,quant,cells,cudaMemcpyDeviceToDevice));
    }
    void fused(uint8_t* dest) const {
        noise38_quant83<<<(v83q::warp_tiles+3)/4,128>>>(a,b,ad,bd,am,bm,raw,meta,dest);
        ck(cudaGetLastError());
    }
    bool qualify(uint8_t* accepted,unsigned seq) const {
        // All arms use exactly this invocation's legal immutable A, noise
        // operands and metadata. No duplicate output is published or credited.
        cudaFuncAttributes f{};
        int blocks=0;
        auto err=cudaFuncGetAttributes(&f,noise38_quant83);
        if(err==cudaSuccess)err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,noise38_quant83,128,0);
        if(err!=cudaSuccess||f.binaryVersion!=89||f.numRegs>40||f.localSizeBytes||f.sharedSizeBytes||blocks<8){
            (void)cudaGetLastError();
            standard(accepted);
            std::fprintf(stderr,"[ADA_V83_Q_ABBA] seq=%u valid=0 reason=resource fallback=V82\n",seq);
            return false;
        }
        Buffer<uint8_t> other(cells);
        Buffer<uint32_t> audit(1);
        Timer event;
        // Untimed heating of both paths; fail before any candidate result can
        // enter the resident job. Leave the legacy buffer as the only output.
        standard(accepted);
        fused(other.p);
        bool exact=v83_quant_same(accepted,other.p,audit);
        float ms[4]={};
        if(exact)for(unsigned j=0;j<4;++j) {
            ck(cudaEventRecord(event.a));
            if(j==1||j==2)fused(other.p);else standard(other.p);
            ck(cudaEventRecord(event.b));ck(cudaEventSynchronize(event.b));
            ck(cudaEventElapsedTime(&ms[j],event.a,event.b));
            // Includes repeated reference stability, every B arm, and all bytes.
            if(!v83_quant_same(accepted,other.p,audit)){exact=false;break;}
        }
        const float save=((ms[0]-ms[1])+(ms[3]-ms[2]))*0.5f;
        const bool pass=exact&&ms[0]>ms[1]&&ms[3]>ms[2]&&ms[1]>0&&ms[2]>0&&save>=0.100f;
        std::fprintf(stderr,"[ADA_V83_Q_ABBA] seq=%u bytes=%zu exact=%u A1=%.6f B1=%.6f B2=%.6f A2=%.6f saved_ms=%.6f eligible=%u product_path=V82 scope=quant_events include_old_d2d=1\n",
            seq,cells,unsigned(exact),ms[0],ms[1],ms[2],ms[3],save,unsigned(pass));
        return pass;
    }
};
#endif
