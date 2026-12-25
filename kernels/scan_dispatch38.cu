#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_host_api.cuh"
#include "scan_abi.cuh"
bool cpu_gate32(const std::vector<uint8_t>&,const std::vector<uint8_t>&,int,int,int);
const void* scan_lookup_38(const char*);
#ifdef ADA_V122_BUILD
#include "ada_v122_kernels.cuh"
const void* scan_lookup_v122(const char*);
v122::Arm v122_selected_arm();
const char* v122_arm_name(v122::Arm arm);
unsigned v122_grid_x(v122::Arm arm);
size_t v122_dyn_smem(v122::Arm arm);
int v122_min_cta(v122::Arm arm);
void v122_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false);
void v122_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V121_BUILD)
#include "ada_v121_kernels.cuh"
const void* scan_lookup_v121(const char*);
v121::Arm v121_selected_arm();
const char* v121_arm_name(v121::Arm arm);
unsigned v121_grid_x(v121::Arm arm);
size_t v121_dyn_smem(v121::Arm arm);
int v121_min_cta(v121::Arm arm);
void v121_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false);
void v121_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V120_BUILD)
#include "ada_v120_kernels.cuh"
const void* scan_lookup_v120(const char*);
v120::Arm v120_selected_arm();
const char* v120_arm_name(v120::Arm arm);
unsigned v120_grid_x(v120::Arm arm);
size_t v120_dyn_smem(v120::Arm arm);
int v120_min_cta(v120::Arm arm);
void v120_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false);
void v120_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V119_BUILD)
#include "ada_v119_kernels.cuh"
const void* scan_lookup_v119(const char*);
v119::Arm v119_selected_arm();
const char* v119_arm_name(v119::Arm arm);
unsigned v119_grid_x(v119::Arm arm);
size_t v119_dyn_smem(v119::Arm arm);
int v119_min_cta(v119::Arm arm);
void v119_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false);
void v119_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* dpa, const uint32_t* dpb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V118_BUILD)
#include "ada_v118_kernels.cuh"
const void* scan_lookup_v118(const char*);
v118::Arm v118_selected_arm();
const char* v118_arm_name(v118::Arm arm);
unsigned v118_grid_x(v118::Arm arm);
size_t v118_dyn_smem(v118::Arm arm);
int v118_min_cta(v118::Arm arm);
void v118_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false);
void v118_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V117_BUILD)
#include "ada_v117_kernels.cuh"
const void* scan_lookup_v117(const char*);
v117::Arm v117_selected_arm();
const char* v117_arm_name(v117::Arm arm);
unsigned v117_grid_x(v117::Arm arm);
size_t v117_dyn_smem(v117::Arm arm);
int v117_min_cta(v117::Arm arm);
void v117_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false);
void v117_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V116_BUILD)
#include "ada_v116_kernels.cuh"
const void* scan_lookup_v116(const char*);
v116::Arm v116_selected_arm();
const char* v116_arm_name(v116::Arm arm);
unsigned v116_grid_x(v116::Arm arm);
size_t v116_dyn_smem(v116::Arm arm);
int v116_min_cta(v116::Arm arm);
void v116_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false);
void v116_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V115_BUILD)
#include "ada_v115_kernels.cuh"
const void* scan_lookup_v115(const char*);
v115::Arm v115_selected_arm();
const char* v115_arm_name(v115::Arm arm);
unsigned v115_grid_x(v115::Arm arm);
size_t v115_dyn_smem(v115::Arm arm);
int v115_min_cta(v115::Arm arm);
void v115_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false);
void v115_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V114_BUILD)
#include "ada_v114_kernels.cuh"
const void* scan_lookup_v114(const char*);
v114::Arm v114_selected_arm();
const char* v114_arm_name(v114::Arm arm);
unsigned v114_grid_x(v114::Arm arm);
size_t v114_dyn_smem(v114::Arm arm);
int v114_min_cta(v114::Arm arm);
void v114_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false);
void v114_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V113_BUILD)
#include "ada_v113_kernels.cuh"
const void* scan_lookup_v113(const char*);
v113::Arm v113_selected_arm();
const char* v113_arm_name(v113::Arm arm);
unsigned v113_grid_x(v113::Arm arm);
size_t v113_dyn_smem(v113::Arm arm);
int v113_min_cta(v113::Arm arm);
void v113_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false);
void v113_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V112_BUILD)
#include "ada_v112_kernels.cuh"
const void* scan_lookup_v112(const char*);
v112::Arm v112_selected_arm();
const char* v112_arm_name(v112::Arm arm);
unsigned v112_grid_x(v112::Arm arm);
size_t v112_dyn_smem(v112::Arm arm);
int v112_min_cta(v112::Arm arm);
void v112_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false);
void v112_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V111_BUILD)
#include "ada_v111_kernels.cuh"
const void* scan_lookup_v111(const char*);
v111::Arm v111_selected_arm();
const char* v111_arm_name(v111::Arm arm);
unsigned v111_grid_x(v111::Arm arm);
size_t v111_dyn_smem(v111::Arm arm);
int v111_min_cta(v111::Arm arm);
void v111_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0u, bool is_diag = false);
void v111_launch_scan_on(
    const void* fn, unsigned grid_x, size_t dyn_smem, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V110_BUILD)
#include "ada_v110_kernels.cuh"
const void* scan_lookup_v110(const char*);
v110::Arm v110_selected_arm();
const char* v110_arm_name(v110::Arm arm);
void v110_check_resource(const void* fn, const char* label, int min_cta, bool is_diag = false);
void v110_launch_scan_on(
    const void* fn, unsigned grid_x, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint8_t* p8a, const uint8_t* p8b,
    const uint32_t* ta, const uint32_t* tb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V109_BUILD)
#include "ada_v109_kernels.cuh"
const void* scan_lookup_v109(const char*);
v109::Arm v109_selected_arm();
const char* v109_arm_name(v109::Arm arm);
void v109_check_resource(const void* fn, const char* label, int min_cta, bool is_diag = false);
void v109_launch_scan_on(
    const void* fn, unsigned grid_x, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V108_BUILD)
#include "ada_v108_kernels.cuh"
const void* scan_lookup_v108(const char*);
v108::Arm v108_selected_arm();
const char* v108_arm_name(v108::Arm arm);
void v108_check_resource(const void* fn, const char* label, int min_cta, bool is_diag = false);
void v108_launch_scan_on(
    const void* fn, unsigned grid_x, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V107_BUILD)
#include "ada_v107_kernels.cuh"
const void* scan_lookup_v107(const char*);
v107::Arm v107_selected_arm();
const char* v107_arm_name(v107::Arm arm);
void v107_check_resource(const void* fn, const char* label, int min_cta, bool is_diag = false);
void v107_launch_scan_on(
    const void* fn, unsigned grid_x, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V106_BUILD)
#include "ada_v106_kernels.cuh"
const void* scan_lookup_v106(const char*);
v106::Arm v106_selected_arm();
const char* v106_arm_name(v106::Arm arm);
void v106_check_resource(const void* fn, const char* label, int min_cta, bool is_diag = false);
void v106_launch_scan_on(
    const void* fn, unsigned grid_x, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V105_BUILD)
#include "ada_v105_kernels.cuh"
const void* scan_lookup_v105(const char*);
v105::Arm v105_selected_arm();
const char* v105_arm_name(v105::Arm arm);
void v105_check_resource(const void* fn, const char* label, int min_cta, bool is_diag = false);
void v105_launch_scan_on(
    const void* fn, unsigned grid_x, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V104_BUILD)
#include "ada_v104_kernels.cuh"
const void* scan_lookup_v104(const char*);
v104::Arm v104_selected_arm();
const char* v104_arm_name(v104::Arm arm);
void v104_check_resource(const void* fn, const char* label, int min_cta, bool is_diag = false);
void v104_launch_scan_on(
    const void* fn, unsigned grid_x, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V103_BUILD)
#include "ada_v103_kernels.cuh"
const void* scan_lookup_v103(const char*);
v103::Arm v103_selected_arm();
const char* v103_arm_name(v103::Arm arm);
void v103_check_resource(const void* fn, const char* label, int min_cta, size_t dyn_smem = 0, bool is_diag = false);
void v103_launch_scan_on(
    const void* fn, size_t dyn_smem, unsigned grid_x, cudaStream_t stream,
    const uint8_t* pa, const uint8_t* pb,
    const uint32_t* key, const uint32_t* bound,
    uint32_t* count, uint32_t* hits, uint32_t* digests,
    uint32_t* fb_count, unsigned long long* diag);
#elif defined(ADA_V102_BUILD)
#include "ada_v102_kernels.cuh"
const void* scan_lookup_v102(const char*);
v102::Arm v102_selected_arm();
const char* v102_arm_name(v102::Arm arm);
void v102_check_resource(const void* fn, const char* label, bool require_3cta, bool is_diag = false, int carveout = 100);
#elif defined(ADA_V101_BUILD)
#include "ada_v101_kernels.cuh"
const void* scan_lookup_v101(const char*);
v101::Arm v101_selected_arm();
const char* v101_arm_name(v101::Arm arm);
void v101_check_resource(const void* fn, const char* label, bool require_3cta, bool is_diag = false);
#elif defined(ADA_V100_BUILD)
#include "ada_v100_kernels.cuh"
const void* scan_lookup_v100(const char*);
v100::Arm v100_selected_arm();
const char* v100_arm_name(v100::Arm arm);
void v100_configure_carveout(const void* fn, const char* label, bool require_3cta);
#endif
extern "C" int pm_f780_pack(const void*,void*,int,int,int,void*);
extern "C" int pm_f780_launch(const void*,const void*,int,int,int,const void*,const void*,void*,void*,int,void*,int,void*,void*);
static const void* scan_ref32(const char* name){
    const void* p=nullptr;
    if((p=scan_lookup_32(name))||(p=scan_lookup_38(name)))return p;
#ifdef ADA_V122_BUILD
    if((p=scan_lookup_v122(name)))return p;
#endif
#ifdef ADA_V121_BUILD
    if((p=scan_lookup_v121(name)))return p;
#endif
#ifdef ADA_V120_BUILD
    if((p=scan_lookup_v120(name)))return p;
#endif
#ifdef ADA_V119_BUILD
    if((p=scan_lookup_v119(name)))return p;
#elif defined(ADA_V118_BUILD)
    if((p=scan_lookup_v118(name)))return p;
#elif defined(ADA_V117_BUILD)
    if((p=scan_lookup_v117(name)))return p;
#elif defined(ADA_V116_BUILD)
    if((p=scan_lookup_v116(name)))return p;
#elif defined(ADA_V115_BUILD)
    if((p=scan_lookup_v115(name)))return p;
#elif defined(ADA_V114_BUILD)
    if((p=scan_lookup_v114(name)))return p;
#elif defined(ADA_V113_BUILD)
    if((p=scan_lookup_v113(name)))return p;
#elif defined(ADA_V112_BUILD)
    if((p=scan_lookup_v112(name)))return p;
#elif defined(ADA_V111_BUILD)
    if((p=scan_lookup_v111(name)))return p;
#elif defined(ADA_V110_BUILD)
    if((p=scan_lookup_v110(name)))return p;
#elif defined(ADA_V109_BUILD)
    if((p=scan_lookup_v109(name)))return p;
#elif defined(ADA_V108_BUILD)
    if((p=scan_lookup_v108(name)))return p;
#elif defined(ADA_V107_BUILD)
    if((p=scan_lookup_v107(name)))return p;
#elif defined(ADA_V106_BUILD)
    if((p=scan_lookup_v106(name)))return p;
#elif defined(ADA_V105_BUILD)
    if((p=scan_lookup_v105(name)))return p;
#elif defined(ADA_V104_BUILD)
    if((p=scan_lookup_v104(name)))return p;
#elif defined(ADA_V103_BUILD)
    if((p=scan_lookup_v103(name)))return p;
#elif defined(ADA_V102_BUILD)
    if((p=scan_lookup_v102(name)))return p;
#elif defined(ADA_V101_BUILD)
    if((p=scan_lookup_v101(name)))return p;
#elif defined(ADA_V100_BUILD)
    if((p=scan_lookup_v100(name)))return p;
#endif
    throw std::runtime_error(std::string("unregistered release CUDA kernel: ")+name);
}
inline void* scan_arg32(std::nullptr_t){return nullptr;}
template<class T> inline T scan_arg32(T a){return a;}
template<class... T> static void scan_launch32_on(const void* fn,dim3 grid,dim3 block,cudaStream_t stream,T... args){
    auto v=std::make_tuple(scan_arg32(args)...);
    std::apply([&](auto&... a){void* ptrs[]={static_cast<void*>(&a)...};ck(cudaLaunchKernel(fn,grid,block,ptrs,0,stream));},v);
}
template<class... T> static void scan_launch32(const void* fn,dim3 grid,dim3 block,T... args){
    scan_launch32_on(fn,grid,block,nullptr,args...);
}
template<int B> static bool weight_gate28(const std::vector<uint8_t>& lut){
    int maxabs=0;for(auto x:lut)maxabs=std::max(maxabs,std::abs(signbyte14(x)));
    int64_t dotbound=int64_t(32)*maxabs*maxabs,lo=0,hi=0;
    for(int i=0;i<5;++i){lo+=int64_t(std::abs(weight_lo28<B>(i)))*dotbound;hi+=int64_t(std::abs(weight_hi28<B>(i)))*dotbound;}
    if(lo>2147483647ll||hi>2147483647ll)return false;
    for(int a=0;a<256;++a)if((a&127)!=127)for(int b=0;b<256;++b)if((b&127)!=127){
        int l=0,h=0;
        for(int i=0;i<5;++i){int x=signbyte14(lut[a*5+i])*signbyte14(lut[b*5+i]);l+=x*weight_lo28<B>(i);h+=x*weight_hi28<B>(i);}
        if(int64_t(l)+4096ll*h!=int64_t(fixed_fp8(uint8_t(a)))*fixed_fp8(uint8_t(b)))return false;
    }
    std::printf("[WEIGHT28_GATE] radix=%d maxabs=%d lo_bound=%lld hi_bound=%lld finite_pairs=64516 PASS\n",B,maxabs,(long long)lo,(long long)hi);
    return true;
}
#include "ada_v38_release.cuh"
