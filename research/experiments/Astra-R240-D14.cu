// SPDX-License-Identifier: ISC
#include "Astra-R240-D14-test.h"

int astra_d14_selftest() {
    n9_test::run();
    d14_test::run();
    return 0;
}

namespace v122 {
__global__ void d14_probe(uint4* dst) {
    __shared__ uint32_t fifth[3][32];
    const unsigned lane=threadIdx.x, id=blockIdx.x*32+lane;
    const unsigned za=id&15u,zb=(id>>4)&15u,d=id>>8;
    const unsigned d1=(d+1+lane%7)%23;
    uint32_t dp[3];
    auto a=probe_input(za,dp[0]);
    auto b=probe_input(zb,dp[1]);
    auto c=probe_input(15-zb,dp[2]);
    for(int j=0;j<3;++j) fifth[j][lane]=dp[j];
    __syncwarp();
    const uint32_t mag0=0x4000u+(d<<7)+((lane&1)?0x7fu:0u);
    const uint32_t mag1=0x4000u+(d1<<7)+((lane&2)?0x7fu:0u);
    const uint32_t pair=mag0|(mag1<<16)|((lane&4)?0x80000000u:0x8000u);
    uint4 out;
    const uint32_t high=d14_prefix(a,b,c,pair,out.x,out.y);
    // Mixed old tails verify OR retention and suppression of the peeled bit.
    out.z=0x55555555u; out.w=0xaaaaaaaau;
    if(high)
        d14_extend(pair,smem_addr(fifth[0]+lane),smem_addr(fifth[1]+lane),
                   smem_addr(fifth[2]+lane),a.b[0],b.b[0],c.b[0],out.x,out.y,out.z,out.w);
    dst[id]=out;
}
}
namespace {
void d14_check_gpu() {
    constexpr unsigned n=23*16*16;
    Buffer<uint4> buf(n);
    v122::d14_probe<<<n/32,32>>>(buf.p);
    ck(cudaGetLastError());
    std::vector<uint4> out(n);
    ck(cudaMemcpy(out.data(),buf.p,n*sizeof(uint4),cudaMemcpyDeviceToHost));
    auto sample=[](unsigned z) {
        n9_test::Item x{};
        x.n=z>=4 && z<=9; x.x=z==4 || z==10; x.dp=x.x || z==5 || z==11;
        return x;
    };
    for(unsigned i=0;i<n;++i) {
        unsigned za=i&15u,zb=(i>>4)&15u,d=i>>8,d1=(d+1+(i&31)%7)%23;
        auto a=sample(za),b=sample(zb),c=sample(15-zb);
        const auto& r=out[i];
        require(r.x==0u-unsigned(d14_test::prefix(a,b,d)) &&
                r.y==0u-unsigned(d14_test::prefix(a,c,d1)) &&
                r.z==(0x55555555u|(0u-unsigned(d14_test::expand(a,b,d)))) &&
                r.w==(0xaaaaaaaau|(0u-unsigned(d14_test::expand(a,c,d1)))),
                "D14 paired prefix/extension mismatch");
    }
    std::puts("[D14_GPU] PASS paired PTX masks=23552");
}
}
