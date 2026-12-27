// SPDX-License-Identifier: ISC
// This fragment is included by scan_v122.cu. Use the production inline PTX
// for both mask policies, including warp-uniform and mixed high-d votes.
#include "Astra-R240-N9-test.h"

extern "C" __declspec(dllexport) const char* pm_payload_selected_arm() {
    try { return v122_arm_name(v122_selected_arm()); }
    catch (...) { return "INVALID_ARM"; }
}
int astra_n9_selftest() {
    n9_test::run();
    return 0;
}

namespace v122 {
__device__ __forceinline__ ExpPlanes probe_input(unsigned z, uint32_t& dp) {
    ExpPlanes p{};
    n9_planes(0u-(z&1u),0u-(z>>1&1u),0u-(z>>2&1u),0u-(z>>3),
              p.b[0],p.b[1],dp);
    p.b[2]=0u-unsigned(z!=0 && z<4);
    return p;
}
__global__ void n9_mask_probe(uint4* out) {
    __shared__ uint32_t fifth[3][32];
    const unsigned lane=threadIdx.x, id=blockIdx.x*32+lane;
    const unsigned za=id&15u, zb=(id>>4)&15u, d=id>>8;
    const unsigned d1=lane<16 ? d : (d+1)%23;
    uint32_t dp[3];
    const auto a=probe_input(za,dp[0]);
    const auto b=probe_input(zb,dp[1]);
    const auto c=probe_input(15-zb,dp[2]);
    for(int j=0;j<3;++j) fifth[j][lane]=dp[j];
    __syncwarp();
    // Include both signs and the last mantissa bits below the next cut.
    const unsigned mag0=0x4000u+(d<<7)+((lane&1)?0x7fu:0u);
    const unsigned mag1=0x4000u+(d1<<7)+((lane&2)?0x7fu:0u);
    const uint32_t pair=mag0|(mag1<<16)|((lane&4)?0x80000000u:0x8000u);
    const uint32_t pa=smem_addr(&fifth[0][lane]);
    const uint32_t pb=smem_addr(&fifth[1][lane]);
    const uint32_t pc=smem_addr(&fifth[2][lane]);
    uint4 r;
    pending_pair_n9<false>(a,b,c,pair,pa,pb,pc,r.x,r.y);
    pending_pair_n9<true>(a,b,c,pair,pa,pb,pc,r.z,r.w);
    out[id]=r;
}
} // namespace v122

namespace {
using n9_test::require;
void n9_check_gpu() {
    constexpr unsigned size=23*16*16;
    Buffer<uint4> buf(size);
    v122::n9_mask_probe<<<size/32,32>>>(buf.p);
    ck(cudaGetLastError());
    std::vector<uint4> out(size);
    ck(cudaMemcpy(out.data(),buf.p,sizeof(uint4)*size,cudaMemcpyDeviceToHost));
    auto sample=[](unsigned z) {
        n9_test::Item p{};
        p.n=z>=4 && z<=9; p.x=z==4 || z==10;
        p.dp=p.x || z==5 || z==11; p.tiny=z>0 && z<4;
        return p;
    };
    for(unsigned id=0;id<size;++id) {
        const unsigned za=id&15u, zb=(id>>4)&15u, d=id>>8;
        const unsigned d1=(id&31)<16 ? d : (d+1)%23;
        const uint4 m=out[id];
        auto expected=[&](unsigned b,unsigned shift,bool f) {
            return 0u-unsigned(n9_test::select(sample(za),sample(b),shift,f));
        };
        require(m.x==expected(zb,d,false) && m.y==expected(15-zb,d1,false)
             && m.z==expected(zb,d,true) && m.w==expected(15-zb,d1,true),
                "N9 GPU/PTX mask differs from CPU");
    }
    std::puts("[N9_GPU] PASS paired PTX masks=23552");
}
} // namespace
