// V91B pure keeps the authenticated pipe v1 and the original V82 numerical path.
#ifdef ADA_V79_LOCAL
#include "ada_v79_mode.h"
#ifdef ADA_V80_SIGNED
#include "ada_v80_tags.h"
#endif
#endif
#include "ada_v75_pack.h"
#include "ada_v73_anchor.h"
#include "ada_v71_carry.h"
struct XPlane64Buffers{
    int device;
    const bool valuation;
    Buffer<uint32_t> a{size_t(1600)*128*5},b{size_t(10240)*128*5};
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    std::unique_ptr<Buffer<uint8_t>> native_a;
    // The older V82 layout is retained solely for its independent oracle.
    // No panel, B-validity flag or generation owner is shared with that path.
    std::unique_ptr<Buffer<uint8_t>> tri_a,tri_b;
    std::shared_ptr<Buffer<uint8_t>> tri_owner_b;
    bool b_records=false;
    explicit XPlane64Buffers(int dev,bool val):device(dev),valuation(val){}
    const char* pack(bool records) const {
        if(valuation&&!records)throw std::runtime_error("V74 valuation requires record layout");
        return valuation?"v74_valuation_pack":records?"v71_exact_row_pack":"xplane64_pack";
    }
};
static std::unique_ptr<XPlane64Buffers>& xplane64_slot(bool valuation){
    // Separate encoding identity and B generation during fair warm ABBA.
    // The rejected buffer is released after the final event is synchronized.
    static std::unique_ptr<XPlane64Buffers> slots[2];
    return slots[int(valuation)];
}
static XPlane64Buffers& xplane64_buffers(int dev,bool valuation=false){
    auto& slot=xplane64_slot(valuation);
    if(!slot)slot=std::make_unique<XPlane64Buffers>(dev,valuation);
    if(slot->device!=dev)throw std::runtime_error("XPlane sidecar ownership changed GPU");
    return *slot;
}
static constexpr size_t tri_stride=11264u;
static constexpr size_t tri_a_bytes=25u*128u*tri_stride,tri_b_bytes=160u*128u*tri_stride;
static_assert(tri_a_bytes==36044800u && tri_b_bytes==230686720u);
static void tri_allocate(XPlane64Buffers& z){
    if(!z.valuation)throw std::runtime_error("Z0 requires a dedicated valuation slot");
    if(!z.tri_a)z.tri_a=std::make_unique<Buffer<uint8_t>>(tri_a_bytes);
    if(!z.tri_b){
        z.tri_owner_b.reset();
        z.tri_b=std::make_unique<Buffer<uint8_t>>(tri_b_bytes);
    }
}
static const Meta15* tri_prepare_a(XPlane64Buffers& z,const uint8_t* raw){
    if(!z.tri_a||!raw)throw std::runtime_error("Z0 A panel was not admitted");
    scan_launch32(scan_ref32("tri_z0_pack_a"),1600*128/32,256,raw,z.tri_a->p);
    ck(cudaGetLastError());
    return reinterpret_cast<const Meta15*>(z.tri_a->p);
}
static bool tri_prepare_b(XPlane64Buffers& z,const std::shared_ptr<Buffer<uint8_t>>& b){
    if(!z.tri_b||!b)throw std::runtime_error("Z0 B panel was not admitted");
    if(z.tri_owner_b==b)return false;
    // Immutable quantized input. Packing and every consumer use the same
    // default stream; the strong owner prevents allocator-address aliasing.
    z.tri_owner_b.reset();
    scan_launch32(scan_ref32("tri_z0_pack_b"),10240*128/32,256,b->p,z.tri_b->p);
    ck(cudaGetLastError());
    z.tri_owner_b=b;
    return true;
}
#ifdef ADA_V122_BUILD
struct V122LiveBuffers {
    int device;
    v122::Arm active_arm = v122::ARM_BASE_SMEM5P_EB;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V122LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v122::STRIDE_5P);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v122::STRIDE_5P);
    }
    const char* scan_name(v122::Arm arm) const {
        if (arm == v122::ARM_BASE_SMEM5P_EB)  return "v122_base_smem5p";
        if (arm == v122::ARM_LAZY_TINY)       return "v122_lazy_tiny";
        if (arm == v122::ARM_LT_EB6F2I)       return "v122_lt_eb6f2i";
        if (arm == v122::ARM_LT_EB8F2I)       return "v122_lt_eb8f2i";
        return "v122_lt_eb6f2i_jmax";
    }
};
static V122LiveBuffers& v122_live_buffers(int dev) {
    static std::unique_ptr<V122LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V122LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V122 live buffers changed GPU");
    return *slot;
}
static void v122_prepare_a(V122LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v122_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v122_prepare_b(V122LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v122_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V121_BUILD)
struct V121LiveBuffers {
    int device;
    v121::Arm active_arm = v121::ARM_BASE_SMEM5P_EB;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V121LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v121::STRIDE_5P);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v121::STRIDE_5P);
    }
    const char* scan_name(v121::Arm arm) const {
        if (arm == v121::ARM_BASE_SMEM5P_EB) return "v121_base_smem5p";
        if (arm == v121::ARM_SMEM5P_EB2)     return "v121_eb2";
        if (arm == v121::ARM_K32VOTE)        return "v121_k32vote";
        if (arm == v121::ARM_K32VOTE_EB2)    return "v121_k32vote_eb2";
        return "v121_jmax_skip";
    }
};
static V121LiveBuffers& v121_live_buffers(int dev) {
    static std::unique_ptr<V121LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V121LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V121 live buffers changed GPU");
    return *slot;
}
static void v121_prepare_a(V121LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v121_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v121_prepare_b(V121LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v121_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V120_BUILD)
struct V120LiveBuffers {
    int device;
    v120::Arm active_arm = v120::ARM_BASE_TRI64;
    bool owner_b_5p = false;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V120LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v120::STRIDE_5P);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v120::STRIDE_5P);
    }
    const char* scan_name(v120::Arm arm) const {
        if (arm == v120::ARM_BASE_TRI64)  return "v120_base_tri64";
        if (arm == v120::ARM_TRI64_EB)    return "v120_tri64_eb";
        if (arm == v120::ARM_SMEM5P)      return "v120_smem5p";
        if (arm == v120::ARM_SMEM5P_EB)   return "v120_smem5p_eb";
        return "v120_smem5p_jmax";
    }
};
static V120LiveBuffers& v120_live_buffers(int dev) {
    static std::unique_ptr<V120LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V120LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V120 live buffers changed GPU");
    return *slot;
}
static void v120_prepare_a(V120LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    const bool p5 = v120::arm_uses_5p(v.active_arm);
    scan_launch32(scan_ref32(p5 ? "v120_pack_5p_a" : "v120_pack_orig_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v120_prepare_b(V120LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    const bool want_5p = v120::arm_uses_5p(v.active_arm);
    if (v.owner_b == b && v.owner_b_5p == want_5p) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32(want_5p ? "v120_pack_5p_b" : "v120_pack_orig_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    v.owner_b_5p = want_5p;
    return true;
}
#elif defined(ADA_V119_BUILD)
struct V119LiveBuffers {
    int device;
    v119::Arm active_arm = v119::ARM_BASE_PEEL;
    bool owner_b_cb5 = false;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::unique_ptr<Buffer<uint32_t>> dpa, dpb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V119LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa)  pa  = std::make_unique<Buffer<uint8_t>>(25u * 128u * v119::STRIDE);
        if (!pb)  pb  = std::make_unique<Buffer<uint8_t>>(160u * 128u * v119::STRIDE);
        if (!dpa) dpa = std::make_unique<Buffer<uint32_t>>(v119::DP_A_U32);
        if (!dpb) dpb = std::make_unique<Buffer<uint32_t>>(v119::DP_B_U32);
    }
    const char* scan_name(v119::Arm arm) const {
        if (arm == v119::ARM_BASE_PEEL)     return "v119_base_peel";
        if (arm == v119::ARM_SC_TRI64)      return "v119_sc_tri64";
        if (arm == v119::ARM_SC_TRI64_NOE0) return "v119_sc_tri64_noe0";
        if (arm == v119::ARM_NOE0_EB)       return "v119_noe0_eb";
        return "v119_l2dp_cb5";
    }
};
static V119LiveBuffers& v119_live_buffers(int dev) {
    static std::unique_ptr<V119LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V119LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V119 live buffers changed GPU");
    return *slot;
}
static void v119_prepare_a(V119LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    const bool cb5 = v119::arm_uses_cb5(v.active_arm);
    uint32_t* dp_dst = cb5 ? v.dpa->p : nullptr;
    scan_launch32(scan_ref32(cb5 ? "v119_pack_cb5_a" : "v119_pack_orig_a"), 1600 * 128 / 32, 256, raw, v.pa->p, dp_dst);
    ck(cudaGetLastError());
}
static bool v119_prepare_b(V119LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    const bool want_cb5 = v119::arm_uses_cb5(v.active_arm);
    if (v.owner_b == b && v.owner_b_cb5 == want_cb5) return false;
    v.owner_b.reset();
    uint32_t* dp_dst = want_cb5 ? v.dpb->p : nullptr;
    scan_launch32(scan_ref32(want_cb5 ? "v119_pack_cb5_b" : "v119_pack_orig_b"), 10240 * 128 / 32, 256, b->p, v.pb->p, dp_dst);
    ck(cudaGetLastError());
    v.owner_b = b;
    v.owner_b_cb5 = want_cb5;
    return true;
}
#elif defined(ADA_V118_BUILD)
struct V118LiveBuffers {
    int device;
    v118::Arm active_arm = v118::ARM_BASE_PEEL;
    bool owner_b_cb5 = false;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V118LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v118::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v118::STRIDE);
    }
    const char* scan_name(v118::Arm arm) const {
        if (arm == v118::ARM_BASE_PEEL)        return "v118_base_peel";
        if (arm == v118::ARM_V117_COMBO)       return "v118_v117_combo";
        if (arm == v118::ARM_COMPACT_B5)       return "v118_compact_b5";
        if (arm == v118::ARM_COMPACT_B5_S1H)   return "v118_compact_b5_s1h";
        return "v118_compact_b5_combo";
    }
};
static V118LiveBuffers& v118_live_buffers(int dev) {
    static std::unique_ptr<V118LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V118LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V118 live buffers changed GPU");
    return *slot;
}
static void v118_prepare_a(V118LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    const char* pka = v118::arm_uses_cb5(v.active_arm) ? "v118_pack_cb5_a" : "v118_pack_orig_a";
    scan_launch32(scan_ref32(pka), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v118_prepare_b(V118LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    const bool want_cb5 = v118::arm_uses_cb5(v.active_arm);
    if (v.owner_b == b && v.owner_b_cb5 == want_cb5) return false;
    v.owner_b.reset();
    const char* pkb = want_cb5 ? "v118_pack_cb5_b" : "v118_pack_orig_b";
    scan_launch32(scan_ref32(pkb), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    v.owner_b_cb5 = want_cb5;
    return true;
}
#elif defined(ADA_V117_BUILD)
struct V117LiveBuffers {
    int device;
    v117::Arm active_arm = v117::ARM_BASE_PEEL;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V117LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v117::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v117::STRIDE);
    }
    const char* scan_name(v117::Arm arm) const {
        if (arm == v117::ARM_BASE_PEEL)          return "v117_base_peel";
        if (arm == v117::ARM_SCALECOMB)          return "v117_scalecomb";
        if (arm == v117::ARM_SCALECOMB_EARLYBAR) return "v117_scalecomb_earlybar";
        if (arm == v117::ARM_SCALECOMB_S1HOIST)  return "v117_scalecomb_s1hoist";
        return "v117_full_combo";
    }
};
static V117LiveBuffers& v117_live_buffers(int dev) {
    static std::unique_ptr<V117LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V117LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V117 live buffers changed GPU");
    return *slot;
}
static void v117_prepare_a(V117LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v117_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v117_prepare_b(V117LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v117_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V116_BUILD)
struct V116LiveBuffers {
    int device;
    v116::Arm active_arm = v116::ARM_BASE_S3OPT;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V116LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v116::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v116::STRIDE);
    }
    const char* scan_name(v116::Arm arm) const {
        if (arm == v116::ARM_BASE_S3OPT)         return "v116_base_s3opt";
        if (arm == v116::ARM_PACED3_S3OPT)       return "v116_paced3_s3opt";
        if (arm == v116::ARM_MID_SP25_S3OPT)     return "v116_mid_sp25_s3opt";
        if (arm == v116::ARM_PACED3_S3OPT2)      return "v116_paced3_s3opt2";
        return "v116_paced3_s3opt2_peel";
    }
};
static V116LiveBuffers& v116_live_buffers(int dev) {
    static std::unique_ptr<V116LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V116LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V116 live buffers changed GPU");
    return *slot;
}
static void v116_prepare_a(V116LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v116_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v116_prepare_b(V116LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v116_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V115_BUILD)
struct V115LiveBuffers {
    int device;
    v115::Arm active_arm = v115::ARM_BASE_PACED_SP25;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V115LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v115::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v115::STRIDE);
    }
    const char* scan_name(v115::Arm arm) const {
        if (arm == v115::ARM_BASE_PACED_SP25)   return "v115_base_paced_sp25";
        if (arm == v115::ARM_PACED_CLEAN_SP25)  return "v115_paced_clean_sp25";
        if (arm == v115::ARM_PACED3_CLEAN_SP25) return "v115_paced3_clean_sp25";
        if (arm == v115::ARM_PACED_EARLY_SP25)  return "v115_paced_early_sp25";
        return "v115_paced_sp25_s3opt";
    }
};
static V115LiveBuffers& v115_live_buffers(int dev) {
    static std::unique_ptr<V115LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V115LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V115 live buffers changed GPU");
    return *slot;
}
static void v115_prepare_a(V115LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v115_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v115_prepare_b(V115LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v115_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V114_BUILD)
struct V114LiveBuffers {
    int device;
    v114::Arm active_arm = v114::ARM_BASE_PMID;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V114LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v114::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v114::STRIDE);
    }
    const char* scan_name(v114::Arm arm) const {
        if (arm == v114::ARM_BASE_PMID)       return "v114_base_pmid";
        if (arm == v114::ARM_PMID_SP25)       return "v114_pmid_sp25";
        if (arm == v114::ARM_PMID_DEFER)      return "v114_pmid_defer";
        if (arm == v114::ARM_PMID_PACED)      return "v114_pmid_paced";
        return "v114_pmid_paced_sp25";
    }
};
static V114LiveBuffers& v114_live_buffers(int dev) {
    static std::unique_ptr<V114LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V114LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V114 live buffers changed GPU");
    return *slot;
}
static void v114_prepare_a(V114LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v114_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v114_prepare_b(V114LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v114_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V113_BUILD)
struct V113LiveBuffers {
    int device;
    v113::Arm active_arm = v113::ARM_BASE_DB2;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V113LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v113::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v113::STRIDE);
    }
    const char* scan_name(v113::Arm arm) const {
        if (arm == v113::ARM_BASE_DB2)     return "v113_base_db2";
        if (arm == v113::ARM_DB2_PIPE_TOP) return "v113_db2_pipe_top";
        if (arm == v113::ARM_DB2_PIPE_MID) return "v113_db2_pipe_mid";
        if (arm == v113::ARM_B2X_STAG_CA)  return "v113_b2x_stag_ca";
        return "v113_i32_opt_ca";
    }
};
static V113LiveBuffers& v113_live_buffers(int dev) {
    static std::unique_ptr<V113LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V113LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V113 live buffers changed GPU");
    return *slot;
}
static void v113_prepare_a(V113LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v113_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v113_prepare_b(V113LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v113_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V112_BUILD)
struct V112LiveBuffers {
    int device;
    v112::Arm active_arm = v112::ARM_BASE_DB2;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V112LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v112::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v112::STRIDE);
    }
    const char* scan_name(v112::Arm arm) const {
        if (arm == v112::ARM_BASE_DB2)    return "v112_base_db2";
        if (arm == v112::ARM_DB2_PIPE)    return "v112_db2_pipe";
        if (arm == v112::ARM_DB2_CTRLEND) return "v112_db2_ctrlend";
        if (arm == v112::ARM_B2X_STAG_DB) return "v112_b2x_stag_db";
        return "v112_i32_opt";
    }
};
static V112LiveBuffers& v112_live_buffers(int dev) {
    static std::unique_ptr<V112LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V112LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V112 live buffers changed GPU");
    return *slot;
}
static void v112_prepare_a(V112LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v112_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v112_prepare_b(V112LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v112_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V111_BUILD)
struct V111LiveBuffers {
    int device;
    v111::Arm active_arm = v111::ARM_BASE_P8HOIST;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V111LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v111::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v111::STRIDE);
    }
    const char* scan_name(v111::Arm arm) const {
        if (arm == v111::ARM_BASE_P8HOIST) return "v111_base_p8hoist";
        if (arm == v111::ARM_I32_END)      return "v111_i32_end";
        if (arm == v111::ARM_B2X_128x64)   return "v111_b2x_128x64";
        if (arm == v111::ARM_E5M2_DB2CTA)  return "v111_e5m2_db2cta";
        return "v111_ahead3cta";
    }
};
static V111LiveBuffers& v111_live_buffers(int dev) {
    static std::unique_ptr<V111LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V111LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V111 live buffers changed GPU");
    return *slot;
}
static bool v111_arm_is_e5m2(v111::Arm arm) {
    return arm == v111::ARM_BASE_P8HOIST || arm == v111::ARM_I32_END ||
           arm == v111::ARM_B2X_128x64 || arm == v111::ARM_E5M2_DB2CTA;
}
static void v111_prepare_a(V111LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v111_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v111_prepare_b(V111LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v111_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V110_BUILD)
struct V110LiveBuffers {
    int device;
    v110::Arm active_arm = v110::ARM_BASE_P8HOIST;
    std::unique_ptr<Buffer<uint8_t>> pa, pb, p8a, p8b;
    std::unique_ptr<Buffer<uint32_t>> ta, tb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V110LiveBuffers(int dev) : device(dev) {}
    void ensure(bool is_slim) {
        const size_t stride = is_slim ? v110::STRIDE_SLIM : v110::STRIDE_BASE;
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * stride);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * stride);
        if (!ta) ta = std::make_unique<Buffer<uint32_t>>(25u * 128u);
        if (!tb) tb = std::make_unique<Buffer<uint32_t>>(160u * 128u);
        if (is_slim) {
            if (!p8a) p8a = std::make_unique<Buffer<uint8_t>>(1600u * 4096u);
            if (!p8b) p8b = std::make_unique<Buffer<uint8_t>>(10240u * 4096u);
        }
    }
    const char* scan_name(v110::Arm arm) const {
        if (arm == v110::ARM_BASE_P8HOIST) return "v110_base_p8hoist";
        if (arm == v110::ARM_FAST_S3)      return "v110_fast_s3";
        if (arm == v110::ARM_SLIM_OVL)     return "v110_slim_ovl";
        if (arm == v110::ARM_TURBO)        return "v110_turbo";
        return "v110_ahead3cta";
    }
};
static V110LiveBuffers& v110_live_buffers(int dev) {
    static std::unique_ptr<V110LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V110LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V110 live buffers changed GPU");
    return *slot;
}
static bool v110_arm_is_e5m2(v110::Arm arm) {
    return arm == v110::ARM_BASE_P8HOIST || arm == v110::ARM_FAST_S3 ||
           arm == v110::ARM_SLIM_OVL || arm == v110::ARM_TURBO;
}
static bool v110_arm_is_slim(v110::Arm arm) {
    return arm == v110::ARM_SLIM_OVL || arm == v110::ARM_TURBO;
}
static void v110_prepare_a(V110LiveBuffers& v, const uint8_t* raw) {
    const bool is_slim = v110_arm_is_slim(v.active_arm);
    v.ensure(is_slim);
    ck(cudaMemsetAsync(v.ta->p, 0, 25u * 128u * 4u));
    uint8_t* p8a_p = is_slim ? v.p8a->p : nullptr;
    scan_launch32(scan_ref32(is_slim ? "v110_pack_a_slim" : "v110_pack_a_base"),
        1600 * 128 / 32, 256, raw, v.pa->p, p8a_p, v.ta->p);
    ck(cudaGetLastError());
}
static bool v110_prepare_b(V110LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    const bool is_slim = v110_arm_is_slim(v.active_arm);
    v.ensure(is_slim);
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    ck(cudaMemsetAsync(v.tb->p, 0, 160u * 128u * 4u));
    uint8_t* p8b_p = is_slim ? v.p8b->p : nullptr;
    scan_launch32(scan_ref32(is_slim ? "v110_pack_b_slim" : "v110_pack_b_base"),
        10240 * 128 / 32, 256, b->p, v.pb->p, p8b_p, v.tb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V109_BUILD)
struct V109LiveBuffers {
    int device;
    v109::Arm active_arm = v109::ARM_BASE_P8HOIST;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V109LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v109::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v109::STRIDE);
    }
    const char* scan_name(v109::Arm arm) const {
        if (arm == v109::ARM_BASE_P8HOIST) return "v109_base_p8hoist";
        if (arm == v109::ARM_TPACK_H1)     return "v109_tpack_h1";
        if (arm == v109::ARM_TPACK_H2)     return "v109_tpack_h2";
        if (arm == v109::ARM_TPACK_H2_TA)  return "v109_tpack_h2_ta";
        return "v109_ahead3cta";
    }
};
static V109LiveBuffers& v109_live_buffers(int dev) {
    static std::unique_ptr<V109LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V109LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V109 live buffers changed GPU");
    return *slot;
}
static bool v109_arm_is_e5m2(v109::Arm arm) {
    return arm == v109::ARM_BASE_P8HOIST || arm == v109::ARM_TPACK_H1 ||
           arm == v109::ARM_TPACK_H2 || arm == v109::ARM_TPACK_H2_TA;
}
static void v109_prepare_a(V109LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v109_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v109_prepare_b(V109LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v109_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V108_BUILD)
struct V108LiveBuffers {
    int device;
    v108::Arm active_arm = v108::ARM_E5M2_AHEAD_H1;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V108LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v108::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v108::STRIDE);
    }
    const char* scan_name(v108::Arm arm) const {
        if (arm == v108::ARM_BASE_P8HOIST)  return "v108_base_p8hoist";
        if (arm == v108::ARM_E5M2_AHEAD)    return "v108_e5m2_ahead";
        if (arm == v108::ARM_E5M2_AHEAD_H1) return "v108_e5m2_ahead_h1";
        if (arm == v108::ARM_E5M2_AHEAD_H2) return "v108_e5m2_ahead_h2";
        return "v108_ahead3cta";
    }
};
static V108LiveBuffers& v108_live_buffers(int dev) {
    static std::unique_ptr<V108LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V108LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V108 live buffers changed GPU");
    return *slot;
}
static bool v108_arm_is_e5m2(v108::Arm arm) {
    return arm == v108::ARM_BASE_P8HOIST || arm == v108::ARM_E5M2_AHEAD ||
           arm == v108::ARM_E5M2_AHEAD_H1 || arm == v108::ARM_E5M2_AHEAD_H2;
}
static void v108_prepare_a(V108LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v108_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v108_prepare_b(V108LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v108_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V107_BUILD)
struct V107LiveBuffers {
    int device;
    v107::Arm active_arm = v107::ARM_HOIST2_X4;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V107LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v107::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v107::STRIDE);
    }
    const char* scan_name(v107::Arm arm) const {
        if (arm == v107::ARM_BASE_P8HOIST) return "v107_base_p8hoist";
        if (arm == v107::ARM_HOIST2)       return "v107_hoist2";
        if (arm == v107::ARM_LDSMX4)       return "v107_ldsmx4";
        if (arm == v107::ARM_HOIST2_X4)    return "v107_hoist2_x4";
        return "v107_ahead3cta";
    }
};
static V107LiveBuffers& v107_live_buffers(int dev) {
    static std::unique_ptr<V107LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V107LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V107 live buffers changed GPU");
    return *slot;
}
static bool v107_arm_is_e5m2(v107::Arm arm) {
    return arm == v107::ARM_BASE_P8HOIST || arm == v107::ARM_HOIST2 ||
           arm == v107::ARM_LDSMX4 || arm == v107::ARM_HOIST2_X4;
}
static void v107_prepare_a(V107LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v107_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v107_prepare_b(V107LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v107_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V106_BUILD)
struct V106LiveBuffers {
    int device;
    v106::Arm active_arm = v106::ARM_SPREAD_P8FAST;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    bool owner_b_p106 = false;
    explicit V106LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v106::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v106::STRIDE);
    }
    const char* scan_name(v106::Arm arm) const {
        if (arm == v106::ARM_BASE_SPREAD)    return "v106_base_spread";
        if (arm == v106::ARM_SPREAD_LEAN)    return "v106_spread_lean";
        if (arm == v106::ARM_SPREAD_P8FAST)  return "v106_spread_p8fast";
        if (arm == v106::ARM_SPREAD_P8HOIST) return "v106_spread_p8hoist";
        return "v106_ahead3cta";
    }
};
static V106LiveBuffers& v106_live_buffers(int dev) {
    static std::unique_ptr<V106LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V106LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V106 live buffers changed GPU");
    return *slot;
}
static bool v106_arm_is_e5m2(v106::Arm arm) {
    return arm == v106::ARM_BASE_SPREAD || arm == v106::ARM_SPREAD_LEAN ||
           arm == v106::ARM_SPREAD_P8FAST || arm == v106::ARM_SPREAD_P8HOIST;
}
static bool v106_arm_uses_p106(v106::Arm arm) {
    return arm == v106::ARM_SPREAD_P8FAST || arm == v106::ARM_SPREAD_P8HOIST;
}
static void v106_prepare_a(V106LiveBuffers& v, const uint8_t* raw, bool use_p106) {
    v.ensure();
    scan_launch32(scan_ref32(use_p106 ? "v106_pack_a_v106" : "v106_pack_a_v105"),
        1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v106_prepare_b(V106LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b, bool use_p106) {
    v.ensure();
    if (v.owner_b == b && v.owner_b_p106 == use_p106) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32(use_p106 ? "v106_pack_b_v106" : "v106_pack_b_v105"),
        10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    v.owner_b_p106 = use_p106;
    return true;
}
#elif defined(ADA_V105_BUILD)
struct V105LiveBuffers {
    int device;
    v105::Arm active_arm = v105::ARM_AHEAD_HOIST;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V105LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v105::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v105::STRIDE);
    }
    const char* scan_name(v105::Arm arm) const {
        if (arm == v105::ARM_AHEAD3CTA)   return "v105_ahead3cta";
        if (arm == v105::ARM_AHEAD_HOIST) return "v105_ahead_hoist";
        if (arm == v105::ARM_E5M2_MX)     return "v105_e5m2_mx";
        return "v105_e5m2_spread";
    }
};
static V105LiveBuffers& v105_live_buffers(int dev) {
    static std::unique_ptr<V105LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V105LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V105 live buffers changed GPU");
    return *slot;
}
static void v105_prepare_a(V105LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v105_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v105_prepare_b(V105LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v105_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V104_BUILD)
struct V104LiveBuffers {
    int device;
    v104::Arm active_arm = v104::ARM_E5M2_PDB3CTA;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V104LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v104::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v104::STRIDE);
    }
    const char* scan_name(v104::Arm arm) const {
        if (arm == v104::ARM_AHEAD3CTA)    return "v104_ahead3cta";
        if (arm == v104::ARM_E5M2_SFB)     return "v104_e5m2_sfb";
        if (arm == v104::ARM_PDB3CTA)      return "v104_pdb3cta";
        return "v104_e5m2_pdb3cta";
    }
};
static V104LiveBuffers& v104_live_buffers(int dev) {
    static std::unique_ptr<V104LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V104LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V104 live buffers changed GPU");
    return *slot;
}
static void v104_prepare_a(V104LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v104_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v104_prepare_b(V104LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v104_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V103_BUILD)
struct V103LiveBuffers {
    int device;
    v103::Arm active_arm = v103::ARM_DB2CTA;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V103LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v103::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v103::STRIDE);
    }
    const char* scan_name(v103::Arm arm) const {
        if (arm == v103::ARM_AHEAD3CTA)   return "v103_ahead3cta";
        if (arm == v103::ARM_DB2CTA)      return "v103_db2cta";
        if (arm == v103::ARM_E5M2_RAW8)   return "v103_e5m2_raw8";
        return "v103_e5m2_db2cta";
    }
};
static V103LiveBuffers& v103_live_buffers(int dev) {
    static std::unique_ptr<V103LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V103LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V103 live buffers changed GPU");
    return *slot;
}
static void v103_prepare_a(V103LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v103_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v103_prepare_b(V103LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v103_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V102_BUILD)
struct V102LiveBuffers {
    int device;
    v102::Arm active_arm = v102::ARM_SLIM;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V102LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v102::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v102::STRIDE);
    }
    const char* scan_name(v102::Arm arm) const {
        if (arm == v102::ARM_SELF319) return "v102_self319";
        if (arm == v102::ARM_END)     return "v102_end";
        if (arm == v102::ARM_AHEAD)   return "v102_ahead";
        return "v102_slim";
    }
};
static V102LiveBuffers& v102_live_buffers(int dev) {
    static std::unique_ptr<V102LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V102LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V102 live buffers changed GPU");
    return *slot;
}
static void v102_prepare_a(V102LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v102_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v102_prepare_b(V102LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v102_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V101_BUILD)
struct V101LiveBuffers {
    int device;
    v101::Arm active_arm = v101::ARM_V101_A;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    explicit V101LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa) pa = std::make_unique<Buffer<uint8_t>>(25u * 128u * v101::STRIDE);
        if (!pb) pb = std::make_unique<Buffer<uint8_t>>(160u * 128u * v101::STRIDE);
    }
    const char* scan_name(v101::Arm arm) const {
        if (arm == v101::ARM_V101_A_AHEAD) return "v101_a_ahead";
        if (arm == v101::ARM_V101_B)       return "v101_b";
        return "v101_a";
    }
};
static V101LiveBuffers& v101_live_buffers(int dev) {
    static std::unique_ptr<V101LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V101LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V101 live buffers changed GPU");
    return *slot;
}
static void v101_prepare_a(V101LiveBuffers& v, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32("v101_pack_a"), 1600 * 128 / 32, 256, raw, v.pa->p);
    ck(cudaGetLastError());
}
static bool v101_prepare_b(V101LiveBuffers& v, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32("v101_pack_b"), 10240 * 128 / 32, 256, b->p, v.pb->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    return true;
}
#elif defined(ADA_V100_BUILD)
struct V100LiveBuffers {
    int device;
    v100::Arm active_arm = v100::ARM_P1_P3;
    std::unique_ptr<Buffer<uint8_t>> pa, pb;
    std::unique_ptr<Buffer<uint4>> s1a, s1b;
    std::shared_ptr<Buffer<uint8_t>> owner_b;
    v100::Arm owner_b_arm = v100::ARM_319;
    explicit V100LiveBuffers(int dev) : device(dev) {}
    void ensure() {
        if (!pa)  pa  = std::make_unique<Buffer<uint8_t>>(25u * 128u * v100::P1_STRIDE);
        if (!pb)  pb  = std::make_unique<Buffer<uint8_t>>(160u * 128u * v100::P1_STRIDE);
        if (!s1a) s1a = std::make_unique<Buffer<uint4>>(25u * 128u * 64u);
        if (!s1b) s1b = std::make_unique<Buffer<uint4>>(160u * 128u * 64u);
    }
    const char* pack_a_name(v100::Arm arm) const {
        if (arm == v100::ARM_P1_WF_P3) return "v100_pack_p1wf_a";
        if (arm == v100::ARM_P2_P3)    return "v100_pack_p2_a";
        return "v100_pack_p1_a";
    }
    const char* pack_b_name(v100::Arm arm) const {
        if (arm == v100::ARM_P1_WF_P3) return "v100_pack_p1wf_b";
        if (arm == v100::ARM_P2_P3)    return "v100_pack_p2_b";
        return "v100_pack_p1_b";
    }
    const char* scan_name(v100::Arm arm) const {
        if (arm == v100::ARM_P1)       return "v100_scan_p1";
        if (arm == v100::ARM_P1_P3)    return "v100_scan_p1_p3";
        if (arm == v100::ARM_P1_WF_P3) return "v100_scan_p1_wf_p3";
        return "v100_scan_p2_p3";
    }
};
static V100LiveBuffers& v100_live_buffers(int dev) {
    static std::unique_ptr<V100LiveBuffers> slot;
    if (!slot) slot = std::make_unique<V100LiveBuffers>(dev);
    if (slot->device != dev) throw std::runtime_error("V100 live buffers changed GPU");
    return *slot;
}
static void v100_prepare_a(V100LiveBuffers& v, v100::Arm arm, const uint8_t* raw) {
    v.ensure();
    scan_launch32(scan_ref32(v.pack_a_name(arm)), 1600 * 128 / 32, 256, raw, v.pa->p, v.s1a->p);
    ck(cudaGetLastError());
}
static bool v100_prepare_b(V100LiveBuffers& v, v100::Arm arm, const std::shared_ptr<Buffer<uint8_t>>& b) {
    v.ensure();
    if (v.owner_b == b && v.owner_b_arm == arm) return false;
    v.owner_b.reset();
    scan_launch32(scan_ref32(v.pack_b_name(arm)), 10240 * 128 / 32, 256, b->p, v.pb->p, v.s1b->p);
    ck(cudaGetLastError());
    v.owner_b = b;
    v.owner_b_arm = arm;
    return true;
}
#endif
static const Meta15* xplane75_a(XPlane64Buffers& z,const uint8_t* raw,const uint64_t* lut) {
    if(!z.valuation||!z.native_a||!lut)throw std::runtime_error("V75 encoded A owner was not admitted");
    scan_launch32(scan_ref32("v75_native_pack_a"),v75::rows*v75::windows/32,256,
        raw,z.native_a->p,z.a.p,lut);
    ck(cudaGetLastError());
    return reinterpret_cast<const Meta15*>(z.native_a->p);
}
static bool xplane64_b(XPlane64Buffers& z,const std::shared_ptr<Buffer<uint8_t>>& b,bool records=false,bool refresh=false){
    if(!b)throw std::runtime_error("XPlane missing quantized B identity");
    if(z.owner_b==b&&z.b_records==records&&!refresh)return false;
    scan_launch32(scan_ref32(z.pack(records)),10240*128/32,256,b->p,z.b.p,10240,128);
    ck(cudaGetLastError());
    // B is immutable while the reference lives; every consumer is ordered
    // after this launch on the original default stream.
    z.owner_b=b;z.b_records=records;
    return true;
}
// Preserve the five signed Toom coefficients in the low 40 bits.
static std::vector<uint64_t> pack59_lut(){
    auto p=v4_pack18(toom_table14<64>());
    for(unsigned i=0;i<256;++i){
        if((i&127u)==127u)continue;
        int x=fixed_fp8(uint8_t(i));
        p[i]|=uint64_t(x<0?-x:x)<<40;
    }
    return p;
}
struct ScanBuffers25{
    Buffer<uint8_t> da,db,ad,bd;
    Buffer<Meta15> am,bm;Buffer<uint32_t> dk,dt,count,hits,dig;
    Buffer<uint64_t> p64;Timer timer,split_timer;
    std::unique_ptr<Buffer<uint64_t>> p71,p75;
#ifdef ADA_V80_SIGNED
    std::unique_ptr<Buffer<uint64_t>> p80;
#endif
    const uint64_t* prepared_a_lut(bool signed_tags=false){
#ifdef ADA_V80_SIGNED
        auto& slot=signed_tags?p80:p75;
#else
        if(signed_tags)throw std::runtime_error("signed A tag table is unavailable");
        auto& slot=p75;
#endif
        if(!slot){
            auto lut=v4_pack18(toom_table14<64>());
            for(unsigned i=0;i<256;++i){
                const auto tag=
#ifdef ADA_V80_SIGNED
                    signed_tags?v80::tag(uint8_t(i)):
#endif
                    v73::tag(uint8_t(i));
                lut[i]=(lut[i]&0xffffffffffull)|(uint64_t(tag)<<48);
            }
            auto tmp=std::make_unique<Buffer<uint64_t>>(lut.size());
            ck(cudaMemcpy(tmp->p,lut.data(),lut.size()*sizeof(uint64_t),cudaMemcpyHostToDevice));
            slot=std::move(tmp);
        }
        return slot->p;
    }
    const uint64_t* r15_lut(){
        if(!p71){
            auto lut=v4_pack18(toom_table14<64>());
            for(auto& x:lut)x=v71_pack_b_signs(x);
            auto tmp=std::make_unique<Buffer<uint64_t>>(lut.size());
            ck(cudaMemcpy(tmp->p,lut.data(),lut.size()*sizeof(uint64_t),cudaMemcpyHostToDevice));
            p71=std::move(tmp);
        }
        return p71->p;
    }
    std::unique_ptr<Buffer<uint32_t>> pa41,pb41;
    Buffer<uint32_t> fallback41{1};
    void ensure41(size_t a,size_t b){if(!pa41)pa41=std::make_unique<Buffer<uint32_t>>(a/32*29);if(!pb41)pb41=std::make_unique<Buffer<uint32_t>>(b/32*29);}
    std::vector<uint8_t> last_b;std::shared_ptr<Buffer<uint8_t>> last_b27;std::string packed_mode;
    ScanBuffers25(size_t a,size_t b,int tiles,bool sm120,int m,int n,int k):
      da(a),db(b),ad(sm120?a:1),bd(sm120?b:1),am(1),bm(1),
      dk(8),dt(8),count(1),hits(tiles),dig(size_t(tiles)*8),p64(256){}
};

// V91B pure: one numerical admission on the only production backend. No timing arms.
static constexpr int pure_m=1600,pure_n=10240,pure_k=4096;
static constexpr int pure_tiles=(pure_m/16)*(pure_n/32);
static_assert(pure_tiles==32000 && ADA_PAIR_SIGNED_TAGS);
#if !defined(ADA_V82_B_LUT) || !defined(ADA_V82_B_PACK) || !defined(ADA_V80_SIGNED) || !defined(ADA_V91_SCAN_WAIT) || ADA_V91_SCAN_WAIT!=1 || defined(ADA_V80_SAMPLE_D2H)
#error Pure production DLL requires signed V82 SM89 with V91 blocking and no sample trial.
#endif

#if !defined(ADA_A3_RTZ_LOWACC) || !defined(ADA_V79_LOCAL)
#error The Z0 release requires arm319 and the independent arm63 reference.
#endif
static void pure_v82_resource(const void* fn,bool scan,size_t expected_smem=32768u,bool tri_pack=false){
    cudaFuncAttributes a{};
    ck(cudaFuncGetAttributes(&a,fn));
    if(a.binaryVersion!=89||a.maxThreadsPerBlock<256)
        throw std::runtime_error("V82 pure requires the registered SM89 kernel and 256 threads");
    if(tri_pack&&(a.numRegs>36||a.localSizeBytes||a.sharedSizeBytes))
        throw std::runtime_error("Z0 panel resource gate failed");
    if(scan){
        int occupancy=0;
        ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy,fn,256,0));
        if(a.numRegs>80||a.localSizeBytes||a.sharedSizeBytes!=expected_smem||occupancy<3)
            throw std::runtime_error("V82 pure SM89 resource gate failed");
    }
}

int production_scan21(const std::string& dir,bool cpu,const std::string& results,int dev,const std::string& mode,const ResidentJob27* job){
    if(cpu||mode!="ADA_ONLINE18_ADMIT"||dev<0||!job||!job->a||!job->b)
        throw std::runtime_error("V82 pure admission requires an online resident job");
    constexpr int m=pure_m,n=pure_n,k=pure_k,tiles=pure_tiles;
    constexpr size_t asize=size_t(m)*k,bsize=size_t(n)*k;
    auto params=read(dir+"/params.bin",84);
    if(std::memcmp(params.data(),"PRLSCN01",8)||le(params.data()+8)!=m||le(params.data()+12)!=n||le(params.data()+16)!=k)
        throw std::runtime_error("V82 pure admission requires 1600x10240x4096");
    const auto a=read(dir+"/a.bin",asize),b=read(dir+"/b.bin",bsize);
    for(auto* operand:{&a,&b})for(uint8_t x:*operand)
        if((x&127)==127)throw std::runtime_error("V82 pure admission nonfinite input");
    const auto samples=read(dir+"/samples.bin",16u*36);
    uint32_t key[8],bound[8];
    for(int i=0;i<8;++i){key[i]=le(params.data()+20+4*i);bound[i]=le(params.data()+52+4*i);}

    for(int i=0;i<16;++i){
        const auto* sample=samples.data()+36*i;
        const uint32_t id=le(sample);
        if(id>=uint32_t(tiles))throw std::runtime_error("V82 pure admission sample ID out of range");
        for(int j=0;j<i;++j)if(id==le(samples.data()+36*j))
            throw std::runtime_error("V82 pure admission duplicate sample ID");
        const int row=int(id/(n/32))*16,col=int(id%(n/32))*32;
        uint32_t msg[16]={},d[8];
        for(int r=0;r<16;++r)for(int c=0;c<32;++c)
            msg[r]=scan_fold21(msg[r],dot(a.data()+size_t(row+r)*k,b.data()+size_t(col+c)*k,k));
        blake3_keyed64(key,msg,d);
        for(int j=0;j<8;++j)if(d[j]!=le(sample+4+4*j))
            throw std::runtime_error("V82 pure independent official CPU digest mismatch");
    }
    if(!cpu_gate32(a,b,m,n,k)||!weight_gate28<64>(toom_table14<64>()))
        throw std::runtime_error("V82 pure exact finite arithmetic gate failed");

    ck(cudaSetDevice(dev));
    cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
    if(prop.major!=8||prop.minor!=9)throw std::runtime_error("V82 pure requires Ada SM89");
    const void* fn=scan_ref32(ADA_V79_FN);
    pure_v82_resource(fn,true,24960u);
    pure_v82_resource(scan_ref32("tri_z0_pack_a"),false,0,true);
    pure_v82_resource(scan_ref32("tri_z0_pack_b"),false,0,true);
    // Exact original V82 is reachable only as an uncredited, untimed oracle.
    // Steady queue28 resolves ADA_V79_FN exclusively and cannot select it.
    const void* ref=scan_ref32("A3_RTZ_V82_REFERENCE");
    if(!ref||ref==fn)throw std::runtime_error("Ada RTZ independent V82 reference missing");
    pure_v82_resource(ref,true);
    pure_v82_resource(scan_ref32("v75_native_pack_a"),false);
    pure_v82_resource(scan_ref32("v74_valuation_pack"),false);

    ScanBuffers25 z(asize,bsize,tiles,false,m,n,k);
    ck(cudaMemcpy(z.dk.p,key,32,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(z.dt.p,bound,32,cudaMemcpyHostToDevice));
    auto& xp=xplane64_buffers(dev,true);
    if(!xp.native_a)xp.native_a=std::make_unique<Buffer<uint8_t>>(v75::allocation);
    const auto* ar=xplane75_a(xp,job->a->p,z.prepared_a_lut(true));
    xplane64_b(xp,job->b,true);
    tri_allocate(xp);
    const auto* arg_a=tri_prepare_a(xp,job->a->p);
    tri_prepare_b(xp,job->b);
    const auto* arg_b=reinterpret_cast<const Meta15*>(xp.tri_b->p);
    const auto* lut=z.r15_lut();
    auto run=[&](const void* kernel,uint32_t* digest){
        ck(cudaMemsetAsync(z.count.p,0,4));
        scan_launch32(kernel,(m/64)*(n/64),256,job->a->p,job->b->p,
            reinterpret_cast<const uint8_t*>(xp.a.p),reinterpret_cast<const uint8_t*>(xp.b.p),
            kernel==fn?arg_a:ar,kernel==fn?arg_b:z.bm.p,lut,m,n,k,z.dk.p,z.dt.p,z.count.p,z.hits.p,digest,nullptr,nullptr);
        ck(cudaGetLastError());ck(cudaDeviceSynchronize());
        uint32_t count=0;ck(cudaMemcpy(&count,z.count.p,4,cudaMemcpyDeviceToHost));
        if(count>uint32_t(tiles))throw std::runtime_error("V82 pure admission hit overflow");
        std::vector<uint32_t> ids(count);
        if(count)ck(cudaMemcpy(ids.data(),z.hits.p,ids.size()*4,cudaMemcpyDeviceToHost));
        std::sort(ids.begin(),ids.end());return ids;
    };
    ck(cudaMemsetAsync(z.dig.p,0xff,size_t(tiles)*8*4));
    const auto hits=run(fn,z.dig.p);
    std::vector<uint32_t> dig(size_t(tiles)*8),expected;
    ck(cudaMemcpy(dig.data(),z.dig.p,dig.size()*4,cudaMemcpyDeviceToHost));
    for(int i=0;i<16;++i){
        const auto* sample=samples.data()+36*i;
        for(int j=0;j<8;++j)if(dig[size_t(le(sample))*8+j]!=le(sample+4+4*j))
            throw std::runtime_error("V82 pure GPU digest differs from official sample");
    }
    for(int id=0;id<tiles;++id){
        bool ok=true;
        for(int j=7;j>=0;--j){
            uint32_t x=dig[size_t(id)*8+j];
            if(x>bound[j]){ok=false;break;}
            if(x<bound[j])break;
        }
        if(ok)expected.push_back((uint32_t(id/(n/32))<<16)|uint32_t(id%(n/32)));
    }
    if(hits!=expected)
        throw std::runtime_error("Ada RTZ admission digest hit set mismatch");
    ck(cudaMemsetAsync(z.dig.p,0xff,size_t(tiles)*8*4));
    const auto reference_hits=run(ref,z.dig.p);
    std::vector<uint32_t> reference_digest(size_t(tiles)*8);
    ck(cudaMemcpy(reference_digest.data(),z.dig.p,reference_digest.size()*4,cudaMemcpyDeviceToHost));
    if(reference_digest!=dig||reference_hits!=expected)
        throw std::runtime_error("Ada RTZ admission differs from independent original V82 full digest/hit set");
    if(run(fn,nullptr)!=expected)
        throw std::runtime_error("V82 pure admission digest/plain hit set mismatch");
#ifdef ADA_V122_BUILD
    {
        auto& v122b = v122_live_buffers(dev);
        v122b.active_arm = v122_selected_arm();
        if (v122b.active_arm != v122::ARM_319) {
            const unsigned gx = v122_grid_x(v122b.active_arm);
            const size_t dsm  = v122_dyn_smem(v122b.active_arm);
            const int min_cta = v122_min_cta(v122b.active_arm);
            const void* vfn   = scan_ref32(v122b.scan_name(v122b.active_arm));
            v122_check_resource(vfn, v122_arm_name(v122b.active_arm), min_cta, dsm, false);
            v122_prepare_a(v122b, job->a->p);
            v122_prepare_b(v122b, job->b);
            auto run_v122 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v122_launch_scan_on(vfn, gx, dsm, nullptr,
                    v122b.pa->p, v122b.pb->p,
                    z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V122 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v122_hits = run_v122(z.dig.p);
            std::vector<uint32_t> v122_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v122_dig.data(), z.dig.p, v122_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v122_dig != reference_digest || v122_hits != expected)
                throw std::runtime_error("V122 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v122(nullptr) != expected)
                throw std::runtime_error("V122 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V122_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v122_arm_name(v122b.active_arm));
        } else {
            std::printf("[ADA_V122_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V121_BUILD)
    {
        auto& v121b = v121_live_buffers(dev);
        v121b.active_arm = v121_selected_arm();
        if (v121b.active_arm != v121::ARM_319) {
            const unsigned gx = v121_grid_x(v121b.active_arm);
            const size_t dsm  = v121_dyn_smem(v121b.active_arm);
            const int min_cta = v121_min_cta(v121b.active_arm);
            const void* vfn   = scan_ref32(v121b.scan_name(v121b.active_arm));
            v121_check_resource(vfn, v121_arm_name(v121b.active_arm), min_cta, dsm, false);
            v121_prepare_a(v121b, job->a->p);
            v121_prepare_b(v121b, job->b);
            auto run_v121 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v121_launch_scan_on(vfn, gx, dsm, nullptr,
                    v121b.pa->p, v121b.pb->p,
                    z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V121 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v121_hits = run_v121(z.dig.p);
            std::vector<uint32_t> v121_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v121_dig.data(), z.dig.p, v121_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v121_dig != reference_digest || v121_hits != expected)
                throw std::runtime_error("V121 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v121(nullptr) != expected)
                throw std::runtime_error("V121 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V121_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v121_arm_name(v121b.active_arm));
        } else {
            std::printf("[ADA_V121_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V120_BUILD)
    {
        auto& v120b = v120_live_buffers(dev);
        v120b.active_arm = v120_selected_arm();
        if (v120b.active_arm != v120::ARM_319) {
            const unsigned gx = v120_grid_x(v120b.active_arm);
            const size_t dsm  = v120_dyn_smem(v120b.active_arm);
            const int min_cta = v120_min_cta(v120b.active_arm);
            const void* vfn   = scan_ref32(v120b.scan_name(v120b.active_arm));
            v120_check_resource(vfn, v120_arm_name(v120b.active_arm), min_cta, dsm, false);
            v120_prepare_a(v120b, job->a->p);
            v120_prepare_b(v120b, job->b);
            auto run_v120 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v120_launch_scan_on(vfn, gx, dsm, nullptr,
                    v120b.pa->p, v120b.pb->p,
                    z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V120 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v120_hits = run_v120(z.dig.p);
            std::vector<uint32_t> v120_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v120_dig.data(), z.dig.p, v120_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v120_dig != reference_digest || v120_hits != expected)
                throw std::runtime_error("V120 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v120(nullptr) != expected)
                throw std::runtime_error("V120 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V120_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v120_arm_name(v120b.active_arm));
        } else {
            std::printf("[ADA_V120_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V119_BUILD)
    {
        auto& v119b = v119_live_buffers(dev);
        v119b.active_arm = v119_selected_arm();
        if (v119b.active_arm != v119::ARM_319) {
            const unsigned gx = v119_grid_x(v119b.active_arm);
            const size_t dsm  = v119_dyn_smem(v119b.active_arm);
            const int min_cta = v119_min_cta(v119b.active_arm);
            const void* vfn   = scan_ref32(v119b.scan_name(v119b.active_arm));
            v119_check_resource(vfn, v119_arm_name(v119b.active_arm), min_cta, dsm, false);
            v119_prepare_a(v119b, job->a->p);
            v119_prepare_b(v119b, job->b);
            const bool cb5 = v119::arm_uses_cb5(v119b.active_arm);
            auto run_v119 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v119_launch_scan_on(vfn, gx, dsm, nullptr,
                    v119b.pa->p, v119b.pb->p,
                    cb5 ? v119b.dpa->p : nullptr, cb5 ? v119b.dpb->p : nullptr,
                    z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V119 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v119_hits = run_v119(z.dig.p);
            std::vector<uint32_t> v119_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v119_dig.data(), z.dig.p, v119_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v119_dig != reference_digest || v119_hits != expected)
                throw std::runtime_error("V119 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v119(nullptr) != expected)
                throw std::runtime_error("V119 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V119_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v119_arm_name(v119b.active_arm));
        } else {
            std::printf("[ADA_V119_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V118_BUILD)
    {
        auto& v118b = v118_live_buffers(dev);
        v118b.active_arm = v118_selected_arm();
        if (v118b.active_arm != v118::ARM_319) {
            const unsigned gx = v118_grid_x(v118b.active_arm);
            const size_t dsm  = v118_dyn_smem(v118b.active_arm);
            const int min_cta = v118_min_cta(v118b.active_arm);
            const void* vfn   = scan_ref32(v118b.scan_name(v118b.active_arm));
            v118_check_resource(vfn, v118_arm_name(v118b.active_arm), min_cta, dsm, false);
            v118_prepare_a(v118b, job->a->p);
            v118_prepare_b(v118b, job->b);
            auto run_v118 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v118_launch_scan_on(vfn, gx, dsm, nullptr,
                    v118b.pa->p, v118b.pb->p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V118 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v118_hits = run_v118(z.dig.p);
            std::vector<uint32_t> v118_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v118_dig.data(), z.dig.p, v118_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v118_dig != reference_digest || v118_hits != expected)
                throw std::runtime_error("V118 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v118(nullptr) != expected)
                throw std::runtime_error("V118 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V118_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v118_arm_name(v118b.active_arm));
        } else {
            std::printf("[ADA_V118_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V117_BUILD)
    {
        auto& v117b = v117_live_buffers(dev);
        v117b.active_arm = v117_selected_arm();
        if (v117b.active_arm != v117::ARM_319) {
            const unsigned gx = v117_grid_x(v117b.active_arm);
            const size_t dsm  = v117_dyn_smem(v117b.active_arm);
            const int min_cta = v117_min_cta(v117b.active_arm);
            const void* vfn   = scan_ref32(v117b.scan_name(v117b.active_arm));
            v117_check_resource(vfn, v117_arm_name(v117b.active_arm), min_cta, dsm, false);
            v117_prepare_a(v117b, job->a->p);
            v117_prepare_b(v117b, job->b);
            auto run_v117 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v117_launch_scan_on(vfn, gx, dsm, nullptr,
                    v117b.pa->p, v117b.pb->p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V117 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v117_hits = run_v117(z.dig.p);
            std::vector<uint32_t> v117_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v117_dig.data(), z.dig.p, v117_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v117_dig != reference_digest || v117_hits != expected)
                throw std::runtime_error("V117 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v117(nullptr) != expected)
                throw std::runtime_error("V117 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V117_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v117_arm_name(v117b.active_arm));
        } else {
            std::printf("[ADA_V117_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V116_BUILD)
    {
        auto& v116b = v116_live_buffers(dev);
        v116b.active_arm = v116_selected_arm();
        if (v116b.active_arm != v116::ARM_319) {
            const unsigned gx = v116_grid_x(v116b.active_arm);
            const size_t dsm  = v116_dyn_smem(v116b.active_arm);
            const int min_cta = v116_min_cta(v116b.active_arm);
            const void* vfn   = scan_ref32(v116b.scan_name(v116b.active_arm));
            v116_check_resource(vfn, v116_arm_name(v116b.active_arm), min_cta, dsm, false);
            v116_prepare_a(v116b, job->a->p);
            v116_prepare_b(v116b, job->b);
            auto run_v116 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v116_launch_scan_on(vfn, gx, dsm, nullptr,
                    v116b.pa->p, v116b.pb->p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V116 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v116_hits = run_v116(z.dig.p);
            std::vector<uint32_t> v116_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v116_dig.data(), z.dig.p, v116_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v116_dig != reference_digest || v116_hits != expected)
                throw std::runtime_error("V116 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v116(nullptr) != expected)
                throw std::runtime_error("V116 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V116_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v116_arm_name(v116b.active_arm));
        } else {
            std::printf("[ADA_V116_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V115_BUILD)
    {
        auto& v115b = v115_live_buffers(dev);
        v115b.active_arm = v115_selected_arm();
        if (v115b.active_arm != v115::ARM_319) {
            const unsigned gx = v115_grid_x(v115b.active_arm);
            const size_t dsm  = v115_dyn_smem(v115b.active_arm);
            const int min_cta = v115_min_cta(v115b.active_arm);
            const void* vfn   = scan_ref32(v115b.scan_name(v115b.active_arm));
            v115_check_resource(vfn, v115_arm_name(v115b.active_arm), min_cta, dsm, false);
            v115_prepare_a(v115b, job->a->p);
            v115_prepare_b(v115b, job->b);
            auto run_v115 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v115_launch_scan_on(vfn, gx, dsm, nullptr,
                    v115b.pa->p, v115b.pb->p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V115 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v115_hits = run_v115(z.dig.p);
            std::vector<uint32_t> v115_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v115_dig.data(), z.dig.p, v115_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v115_dig != reference_digest || v115_hits != expected)
                throw std::runtime_error("V115 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v115(nullptr) != expected)
                throw std::runtime_error("V115 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V115_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v115_arm_name(v115b.active_arm));
        } else {
            std::printf("[ADA_V115_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V114_BUILD)
    {
        auto& v114b = v114_live_buffers(dev);
        v114b.active_arm = v114_selected_arm();
        if (v114b.active_arm != v114::ARM_319) {
            const unsigned gx = v114_grid_x(v114b.active_arm);
            const size_t dsm  = v114_dyn_smem(v114b.active_arm);
            const int min_cta = v114_min_cta(v114b.active_arm);
            const void* vfn   = scan_ref32(v114b.scan_name(v114b.active_arm));
            v114_check_resource(vfn, v114_arm_name(v114b.active_arm), min_cta, dsm, false);
            v114_prepare_a(v114b, job->a->p);
            v114_prepare_b(v114b, job->b);
            auto run_v114 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v114_launch_scan_on(vfn, gx, dsm, nullptr,
                    v114b.pa->p, v114b.pb->p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V114 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v114_hits = run_v114(z.dig.p);
            std::vector<uint32_t> v114_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v114_dig.data(), z.dig.p, v114_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v114_dig != reference_digest || v114_hits != expected)
                throw std::runtime_error("V114 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v114(nullptr) != expected)
                throw std::runtime_error("V114 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V114_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v114_arm_name(v114b.active_arm));
        } else {
            std::printf("[ADA_V114_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V113_BUILD)
    {
        auto& v113b = v113_live_buffers(dev);
        v113b.active_arm = v113_selected_arm();
        if (v113b.active_arm != v113::ARM_319) {
            const unsigned gx = v113_grid_x(v113b.active_arm);
            const size_t dsm  = v113_dyn_smem(v113b.active_arm);
            const int min_cta = v113_min_cta(v113b.active_arm);
            const void* vfn   = scan_ref32(v113b.scan_name(v113b.active_arm));
            v113_check_resource(vfn, v113_arm_name(v113b.active_arm), min_cta, dsm, false);
            v113_prepare_a(v113b, job->a->p);
            v113_prepare_b(v113b, job->b);
            auto run_v113 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v113_launch_scan_on(vfn, gx, dsm, nullptr,
                    v113b.pa->p, v113b.pb->p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V113 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v113_hits = run_v113(z.dig.p);
            std::vector<uint32_t> v113_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v113_dig.data(), z.dig.p, v113_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v113_dig != reference_digest || v113_hits != expected)
                throw std::runtime_error("V113 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v113(nullptr) != expected)
                throw std::runtime_error("V113 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V113_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v113_arm_name(v113b.active_arm));
        } else {
            std::printf("[ADA_V113_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V112_BUILD)
    {
        auto& v112b = v112_live_buffers(dev);
        v112b.active_arm = v112_selected_arm();
        if (v112b.active_arm != v112::ARM_319) {
            const unsigned gx = v112_grid_x(v112b.active_arm);
            const size_t dsm  = v112_dyn_smem(v112b.active_arm);
            const int min_cta = v112_min_cta(v112b.active_arm);
            const void* vfn   = scan_ref32(v112b.scan_name(v112b.active_arm));
            v112_check_resource(vfn, v112_arm_name(v112b.active_arm), min_cta, dsm, false);
            v112_prepare_a(v112b, job->a->p);
            v112_prepare_b(v112b, job->b);
            auto run_v112 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v112_launch_scan_on(vfn, gx, dsm, nullptr,
                    v112b.pa->p, v112b.pb->p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V112 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v112_hits = run_v112(z.dig.p);
            std::vector<uint32_t> v112_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v112_dig.data(), z.dig.p, v112_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v112_dig != reference_digest || v112_hits != expected)
                throw std::runtime_error("V112 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v112(nullptr) != expected)
                throw std::runtime_error("V112 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V112_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v112_arm_name(v112b.active_arm));
        } else {
            std::printf("[ADA_V112_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V111_BUILD)
    {
        auto& v111b = v111_live_buffers(dev);
        v111b.active_arm = v111_selected_arm();
        if (v111b.active_arm != v111::ARM_319) {
            const bool is_e5m2 = v111_arm_is_e5m2(v111b.active_arm);
            const unsigned gx  = v111_grid_x(v111b.active_arm);
            const size_t dsm   = v111_dyn_smem(v111b.active_arm);
            const int min_cta  = v111_min_cta(v111b.active_arm);
            const void* vfn = scan_ref32(v111b.scan_name(v111b.active_arm));
            v111_check_resource(vfn, v111_arm_name(v111b.active_arm), min_cta, dsm, false);
            const uint8_t* pa_p = nullptr;
            const uint8_t* pb_p = nullptr;
            if (is_e5m2) {
                v111_prepare_a(v111b, job->a->p);
                v111_prepare_b(v111b, job->b);
                pa_p = v111b.pa->p;
                pb_p = v111b.pb->p;
            } else {
                pa_p = xp.tri_a->p;
                pb_p = xp.tri_b->p;
            }
            auto run_v111 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v111_launch_scan_on(vfn, gx, dsm, nullptr,
                    pa_p, pb_p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V111 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v111_hits = run_v111(z.dig.p);
            std::vector<uint32_t> v111_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v111_dig.data(), z.dig.p, v111_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v111_dig != reference_digest || v111_hits != expected)
                throw std::runtime_error("V111 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v111(nullptr) != expected)
                throw std::runtime_error("V111 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V111_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v111_arm_name(v111b.active_arm));
        } else {
            std::printf("[ADA_V111_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V110_BUILD)
    {
        auto& v110b = v110_live_buffers(dev);
        v110b.active_arm = v110_selected_arm();
        if (v110b.active_arm != v110::ARM_319) {
            const bool is_e5m2 = v110_arm_is_e5m2(v110b.active_arm);
            const bool is_slim = v110_arm_is_slim(v110b.active_arm);
            const void* vfn = scan_ref32(v110b.scan_name(v110b.active_arm));
            v110_check_resource(vfn, v110_arm_name(v110b.active_arm), 3, false);
            const uint8_t* pa_p = nullptr;
            const uint8_t* pb_p = nullptr;
            const uint8_t* p8a_p = nullptr;
            const uint8_t* p8b_p = nullptr;
            const uint32_t* ta_p = nullptr;
            const uint32_t* tb_p = nullptr;
            if (is_e5m2) {
                v110_prepare_a(v110b, job->a->p);
                v110_prepare_b(v110b, job->b);
                pa_p = v110b.pa->p;
                pb_p = v110b.pb->p;
                ta_p = v110b.ta->p;
                tb_p = v110b.tb->p;
                if (is_slim) {
                    p8a_p = v110b.p8a->p;
                    p8b_p = v110b.p8b->p;
                }
            } else {
                pa_p = xp.tri_a->p;
                pb_p = xp.tri_b->p;
            }
            auto run_v110 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v110_launch_scan_on(vfn, unsigned((m/64)*(n/64)), nullptr,
                    pa_p, pb_p, p8a_p, p8b_p, ta_p, tb_p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V110 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v110_hits = run_v110(z.dig.p);
            std::vector<uint32_t> v110_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v110_dig.data(), z.dig.p, v110_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v110_dig != reference_digest || v110_hits != expected)
                throw std::runtime_error("V110 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v110(nullptr) != expected)
                throw std::runtime_error("V110 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V110_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v110_arm_name(v110b.active_arm));
        } else {
            std::printf("[ADA_V110_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V109_BUILD)
    {
        auto& v109b = v109_live_buffers(dev);
        v109b.active_arm = v109_selected_arm();
        if (v109b.active_arm != v109::ARM_319) {
            const bool is_e5m2 = v109_arm_is_e5m2(v109b.active_arm);
            const void* vfn = scan_ref32(v109b.scan_name(v109b.active_arm));
            v109_check_resource(vfn, v109_arm_name(v109b.active_arm), 3, false);
            const uint8_t* pa_p = nullptr;
            const uint8_t* pb_p = nullptr;
            if (is_e5m2) {
                v109_prepare_a(v109b, job->a->p);
                v109_prepare_b(v109b, job->b);
                pa_p = v109b.pa->p;
                pb_p = v109b.pb->p;
            } else {
                pa_p = xp.tri_a->p;
                pb_p = xp.tri_b->p;
            }
            auto run_v109 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v109_launch_scan_on(vfn, unsigned((m/64)*(n/64)), nullptr,
                    pa_p, pb_p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V109 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v109_hits = run_v109(z.dig.p);
            std::vector<uint32_t> v109_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v109_dig.data(), z.dig.p, v109_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v109_dig != reference_digest || v109_hits != expected)
                throw std::runtime_error("V109 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v109(nullptr) != expected)
                throw std::runtime_error("V109 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V109_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v109_arm_name(v109b.active_arm));
        } else {
            std::printf("[ADA_V109_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V108_BUILD)
    {
        auto& v108b = v108_live_buffers(dev);
        v108b.active_arm = v108_selected_arm();
        if (v108b.active_arm != v108::ARM_319) {
            const bool is_e5m2 = v108_arm_is_e5m2(v108b.active_arm);
            const void* vfn = scan_ref32(v108b.scan_name(v108b.active_arm));
            v108_check_resource(vfn, v108_arm_name(v108b.active_arm), 3, false);
            const uint8_t* pa_p = nullptr;
            const uint8_t* pb_p = nullptr;
            if (is_e5m2) {
                v108_prepare_a(v108b, job->a->p);
                v108_prepare_b(v108b, job->b);
                pa_p = v108b.pa->p;
                pb_p = v108b.pb->p;
            } else {
                pa_p = xp.tri_a->p;
                pb_p = xp.tri_b->p;
            }
            auto run_v108 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v108_launch_scan_on(vfn, unsigned((m/64)*(n/64)), nullptr,
                    pa_p, pb_p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V108 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v108_hits = run_v108(z.dig.p);
            std::vector<uint32_t> v108_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v108_dig.data(), z.dig.p, v108_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v108_dig != reference_digest || v108_hits != expected)
                throw std::runtime_error("V108 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v108(nullptr) != expected)
                throw std::runtime_error("V108 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V108_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v108_arm_name(v108b.active_arm));
        } else {
            std::printf("[ADA_V108_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V107_BUILD)
    {
        auto& v107b = v107_live_buffers(dev);
        v107b.active_arm = v107_selected_arm();
        if (v107b.active_arm != v107::ARM_319) {
            const bool is_e5m2 = v107_arm_is_e5m2(v107b.active_arm);
            const void* vfn = scan_ref32(v107b.scan_name(v107b.active_arm));
            v107_check_resource(vfn, v107_arm_name(v107b.active_arm), 3, false);
            const uint8_t* pa_p = nullptr;
            const uint8_t* pb_p = nullptr;
            if (is_e5m2) {
                v107_prepare_a(v107b, job->a->p);
                v107_prepare_b(v107b, job->b);
                pa_p = v107b.pa->p;
                pb_p = v107b.pb->p;
            } else {
                pa_p = xp.tri_a->p;
                pb_p = xp.tri_b->p;
            }
            auto run_v107 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v107_launch_scan_on(vfn, unsigned((m/64)*(n/64)), nullptr,
                    pa_p, pb_p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V107 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v107_hits = run_v107(z.dig.p);
            std::vector<uint32_t> v107_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v107_dig.data(), z.dig.p, v107_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v107_dig != reference_digest || v107_hits != expected)
                throw std::runtime_error("V107 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v107(nullptr) != expected)
                throw std::runtime_error("V107 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V107_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v107_arm_name(v107b.active_arm));
        } else {
            std::printf("[ADA_V107_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V106_BUILD)
    {
        auto& v106b = v106_live_buffers(dev);
        v106b.active_arm = v106_selected_arm();
        if (v106b.active_arm != v106::ARM_319) {
            const bool is_e5m2 = v106_arm_is_e5m2(v106b.active_arm);
            const bool use_p106 = v106_arm_uses_p106(v106b.active_arm);
            const void* vfn = scan_ref32(v106b.scan_name(v106b.active_arm));
            v106_check_resource(vfn, v106_arm_name(v106b.active_arm), 3, false);
            const uint8_t* pa_p = nullptr;
            const uint8_t* pb_p = nullptr;
            if (is_e5m2) {
                v106_prepare_a(v106b, job->a->p, use_p106);
                v106_prepare_b(v106b, job->b, use_p106);
                pa_p = v106b.pa->p;
                pb_p = v106b.pb->p;
            } else {
                pa_p = xp.tri_a->p;
                pb_p = xp.tri_b->p;
            }
            auto run_v106 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v106_launch_scan_on(vfn, unsigned((m/64)*(n/64)), nullptr,
                    pa_p, pb_p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V106 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v106_hits = run_v106(z.dig.p);
            std::vector<uint32_t> v106_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v106_dig.data(), z.dig.p, v106_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v106_dig != reference_digest || v106_hits != expected)
                throw std::runtime_error("V106 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v106(nullptr) != expected)
                throw std::runtime_error("V106 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V106_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v106_arm_name(v106b.active_arm));
        } else {
            std::printf("[ADA_V106_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V105_BUILD)
    {
        auto& v105b = v105_live_buffers(dev);
        v105b.active_arm = v105_selected_arm();
        if (v105b.active_arm != v105::ARM_319) {
            const bool is_e5m2 = (v105b.active_arm == v105::ARM_E5M2_MX || v105b.active_arm == v105::ARM_E5M2_SPREAD);
            const void* vfn = scan_ref32(v105b.scan_name(v105b.active_arm));
            v105_check_resource(vfn, v105_arm_name(v105b.active_arm), 3, false);
            const uint8_t* pa_p = nullptr;
            const uint8_t* pb_p = nullptr;
            if (is_e5m2) {
                v105_prepare_a(v105b, job->a->p);
                v105_prepare_b(v105b, job->b);
                pa_p = v105b.pa->p;
                pb_p = v105b.pb->p;
            } else {
                pa_p = xp.tri_a->p;
                pb_p = xp.tri_b->p;
            }
            auto run_v105 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v105_launch_scan_on(vfn, unsigned((m/64)*(n/64)), nullptr,
                    pa_p, pb_p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V105 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v105_hits = run_v105(z.dig.p);
            std::vector<uint32_t> v105_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v105_dig.data(), z.dig.p, v105_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v105_dig != reference_digest || v105_hits != expected)
                throw std::runtime_error("V105 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v105(nullptr) != expected)
                throw std::runtime_error("V105 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V105_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v105_arm_name(v105b.active_arm));
        } else {
            std::printf("[ADA_V105_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V104_BUILD)
    {
        auto& v104b = v104_live_buffers(dev);
        v104b.active_arm = v104_selected_arm();
        if (v104b.active_arm != v104::ARM_319) {
            const bool is_e5m2 = (v104b.active_arm == v104::ARM_E5M2_SFB || v104b.active_arm == v104::ARM_E5M2_PDB3CTA);
            const void* vfn = scan_ref32(v104b.scan_name(v104b.active_arm));
            v104_check_resource(vfn, v104_arm_name(v104b.active_arm), 3, false);
            const uint8_t* pa_p = nullptr;
            const uint8_t* pb_p = nullptr;
            if (is_e5m2) {
                v104_prepare_a(v104b, job->a->p);
                v104_prepare_b(v104b, job->b);
                pa_p = v104b.pa->p;
                pb_p = v104b.pb->p;
            } else {
                pa_p = xp.tri_a->p;
                pb_p = xp.tri_b->p;
            }
            auto run_v104 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v104_launch_scan_on(vfn, unsigned((m/64)*(n/64)), nullptr,
                    pa_p, pb_p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V104 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v104_hits = run_v104(z.dig.p);
            std::vector<uint32_t> v104_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v104_dig.data(), z.dig.p, v104_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v104_dig != reference_digest || v104_hits != expected)
                throw std::runtime_error("V104 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v104(nullptr) != expected)
                throw std::runtime_error("V104 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V104_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v104_arm_name(v104b.active_arm));
        } else {
            std::printf("[ADA_V104_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V103_BUILD)
    {
        auto& v103b = v103_live_buffers(dev);
        v103b.active_arm = v103_selected_arm();
        if (v103b.active_arm != v103::ARM_319) {
            const bool is_e5m2 = (v103b.active_arm == v103::ARM_E5M2_RAW8 || v103b.active_arm == v103::ARM_E5M2_DB2CTA);
            const bool is_db2  = (v103b.active_arm == v103::ARM_DB2CTA || v103b.active_arm == v103::ARM_E5M2_DB2CTA);
            const size_t dsmem = is_db2 ? v103::DB2_SMEM : 0u;
            const void* vfn = scan_ref32(v103b.scan_name(v103b.active_arm));
            v103_check_resource(vfn, v103_arm_name(v103b.active_arm), is_db2 ? 2 : 3, dsmem, false);
            const uint8_t* pa_p = nullptr;
            const uint8_t* pb_p = nullptr;
            if (is_e5m2) {
                v103_prepare_a(v103b, job->a->p);
                v103_prepare_b(v103b, job->b);
                pa_p = v103b.pa->p;
                pb_p = v103b.pb->p;
            } else {
                pa_p = xp.tri_a->p;
                pb_p = xp.tri_b->p;
            }
            auto run_v103 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                v103_launch_scan_on(vfn, dsmem, unsigned((m/64)*(n/64)), nullptr,
                    pa_p, pb_p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V103 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v103_hits = run_v103(z.dig.p);
            std::vector<uint32_t> v103_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v103_dig.data(), z.dig.p, v103_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v103_dig != reference_digest || v103_hits != expected)
                throw std::runtime_error("V103 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v103(nullptr) != expected)
                throw std::runtime_error("V103 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V103_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v103_arm_name(v103b.active_arm));
        } else {
            std::printf("[ADA_V103_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V102_BUILD)
    {
        auto& v102b = v102_live_buffers(dev);
        v102b.active_arm = v102_selected_arm();
        if (v102b.active_arm != v102::ARM_319) {
            const bool is_slim = (v102b.active_arm == v102::ARM_SLIM);
            const void* vfn = scan_ref32(v102b.scan_name(v102b.active_arm));
            v102_check_resource(vfn, v102_arm_name(v102b.active_arm), true, false, is_slim ? 65 : 100);
            const uint8_t* pa_p = nullptr;
            const uint8_t* pb_p = nullptr;
            if (is_slim) {
                v102_prepare_a(v102b, job->a->p);
                v102_prepare_b(v102b, job->b);
                pa_p = v102b.pa->p;
                pb_p = v102b.pb->p;
            } else {
                pa_p = xp.tri_a->p;
                pb_p = xp.tri_b->p;
            }
            auto run_v102 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                scan_launch32(vfn, (m/64)*(n/64), 256,
                    pa_p, pb_p, job->a->p, job->b->p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V102 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v102_hits = run_v102(z.dig.p);
            std::vector<uint32_t> v102_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v102_dig.data(), z.dig.p, v102_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v102_dig != reference_digest || v102_hits != expected)
                throw std::runtime_error("V102 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v102(nullptr) != expected)
                throw std::runtime_error("V102 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V102_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v102_arm_name(v102b.active_arm));
        } else {
            std::printf("[ADA_V102_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V101_BUILD)
    {
        auto& v101b = v101_live_buffers(dev);
        v101b.active_arm = v101_selected_arm();
        if (v101b.active_arm != v101::ARM_319) {
            const void* vfn = scan_ref32(v101b.scan_name(v101b.active_arm));
            v101_check_resource(vfn, v101_arm_name(v101b.active_arm), true);
            v101_prepare_a(v101b, job->a->p);
            v101_prepare_b(v101b, job->b);
            auto run_v101 = [&](uint32_t* digest_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                scan_launch32(vfn, (m/64)*(n/64), 256,
                    v101b.pa->p, v101b.pb->p, z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, nullptr);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V101 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v101_hits = run_v101(z.dig.p);
            std::vector<uint32_t> v101_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v101_dig.data(), z.dig.p, v101_dig.size()*4, cudaMemcpyDeviceToHost));
            if (v101_dig != reference_digest || v101_hits != expected)
                throw std::runtime_error("V101 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v101(nullptr) != expected)
                throw std::runtime_error("V101 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V101_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n",
                v101_arm_name(v101b.active_arm));
        } else {
            std::printf("[ADA_V101_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#elif defined(ADA_V100_BUILD)
    {
        auto& v100b = v100_live_buffers(dev);
        v100b.active_arm = v100_selected_arm();
        if (v100b.active_arm != v100::ARM_319) {
            const void* vfn = scan_ref32(v100b.scan_name(v100b.active_arm));
            v100_configure_carveout(vfn, v100_arm_name(v100b.active_arm), true);
            v100_prepare_a(v100b, v100b.active_arm, job->a->p);
            v100_prepare_b(v100b, v100b.active_arm, job->b);
            Buffer<uint32_t> fb(1);
            auto run_v100 = [&](uint32_t* digest_dst, uint32_t* fb_dst) {
                ck(cudaMemsetAsync(z.count.p, 0, 4));
                if (fb_dst) ck(cudaMemsetAsync(fb_dst, 0, 4));
                scan_launch32(vfn, (m/64)*(n/64), 256,
                    job->a->p, job->b->p, v100b.pa->p, v100b.pb->p, v100b.s1a->p, v100b.s1b->p,
                    z.dk.p, z.dt.p, z.count.p, z.hits.p, digest_dst, fb_dst);
                ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
                uint32_t c = 0; ck(cudaMemcpy(&c, z.count.p, 4, cudaMemcpyDeviceToHost));
                if (c > uint32_t(tiles)) throw std::runtime_error("V100 admission hit overflow");
                std::vector<uint32_t> ids(c);
                if (c) ck(cudaMemcpy(ids.data(), z.hits.p, ids.size()*4, cudaMemcpyDeviceToHost));
                std::sort(ids.begin(), ids.end()); return ids;
            };
            ck(cudaMemsetAsync(z.dig.p, 0xff, size_t(tiles)*8*4));
            const auto v100_hits = run_v100(z.dig.p, fb.p);
            std::vector<uint32_t> v100_dig(size_t(tiles)*8);
            ck(cudaMemcpy(v100_dig.data(), z.dig.p, v100_dig.size()*4, cudaMemcpyDeviceToHost));
            uint32_t fb_cnt = 0; ck(cudaMemcpy(&fb_cnt, fb.p, 4, cudaMemcpyDeviceToHost));
            if (v100_dig != reference_digest || v100_hits != expected)
                throw std::runtime_error("V100 admission differs from independent V82 arm63 full digest/hit set");
            if (run_v100(nullptr, nullptr) != expected)
                throw std::runtime_error("V100 admission digest-disabled hit set mismatch");
            std::printf("[ADA_V100_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 fb=%u oracle=arm63 PASS\n",
                v100_arm_name(v100b.active_arm), fb_cnt);
        } else {
            std::printf("[ADA_V100_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\n");
        }
    }
#endif
    std::ofstream out(results+"/gpu-"+std::to_string(dev)+".bin",std::ios::binary);
    auto put=[&](uint32_t x){char q[4];for(int j=0;j<4;++j)q[j]=char(x>>(8*j));out.write(q,4);};
    for(uint32_t h:hits){
        const uint32_t id=(h>>16)*(n/32)+(h&65535u);
        put(id);for(int j=0;j<8;++j)put(dig[size_t(id)*8+j]);
    }
    out.close();if(!out)throw std::runtime_error("V82 pure admission output write failed");
    std::printf("[ADA_V82_RTZ_BUILD] variant=TRI-R240-S1-FOLD13 candidate=S1-H4-B5-ZH-NRTN base_709=3c1025499d5ae1fd3f905820050e6126cf8b433bd44c56a8a9f128bc4f368d6d reference=ce460ddab8195f63 all_tiles=32000 digest_words=256000 untimed=1 credit=0 no_fallback=1 PASS\n");
    std::printf("[ADA_CUDA_ADMISSION] device=%d sm=89 backend=%s all_tiles=%d official_samples=16 exact_hit_sets=1 digest_disabled_hits=1 PASS\n",
        dev,ADA_V79_BACKEND,tiles);
    return 0;
}

// Queue independent jobs with separate output buffers. The same default
// stream orders reused scratch encoding and kernels, without a host wait
// between jobs. Input ownership remains alive until the final fence.
struct Params28{uint32_t key[8],bound[8];};
__global__ void params28(Params28 x,uint32_t* key,uint32_t* bound,uint32_t* count){
    int i=threadIdx.x;if(i<8){key[i]=x.key[i];bound[i]=x.bound[i];}if(!i)*count=0;
}
struct BatchSlot28{
    bool xplane_b_rebuilt=false;
    Timer xplane_a;
    Buffer<uint32_t> key,bound,count,hits,dig;
    Timer time,split;
    std::vector<uint8_t> samples;
    Params28 params{};
    BatchSlot28(int tiles):key(8),bound(8),count(1),hits(tiles),dig(size_t(tiles)*8){}
};
#if defined(ADA_V91_SCAN_WAIT)
#include "ada_v91_scan_wait.cuh"
#endif
// C09: C08 after 07D. Exactly one admitted L command and one immutable A/B pair at a time.
// The readback stream is NOT a producer of input data. Its two waits are
// one-way: pack -> strips, scan -> full digest/count. No default-stream wait
// for the strip I/O. The temporary directory is private until DONE + P0.
struct Collect08 final {
    static constexpr size_t abytes=16u*pure_k,bbytes=32u*pure_k;
    static constexpr size_t strip_bytes=2*(abytes+bbytes);
    static constexpr size_t digest_words=pure_tiles*8u;
    static constexpr size_t allocated=strip_bytes+sizeof(uint32_t)*(digest_words+1);
    static_assert(strip_bytes==393216 && allocated==1417220);
    const int device;
    cudaStream_t copy{};
    cudaEvent_t strip_begin{},strip_end{},digest_begin{},digest_end{};
    uint32_t* mem=nullptr;
    bool poisoned=false;
    explicit Collect08(int dev):device(dev){
        try{
            ck(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));
            ck(cudaEventCreate(&strip_begin));
            ck(cudaEventCreateWithFlags(&strip_end,cudaEventBlockingSync));
            ck(cudaEventCreate(&digest_begin));
            ck(cudaEventCreateWithFlags(&digest_end,cudaEventBlockingSync));
            ck(cudaHostAlloc(reinterpret_cast<void**>(&mem),allocated,cudaHostAllocDefault));
        }catch(...){release();throw;}
    }
    Collect08(const Collect08&)=delete;
    Collect08& operator=(const Collect08&)=delete;
    ~Collect08(){if(!poisoned)release();}
    void release() noexcept {
        if(mem)(void)cudaFreeHost(mem);
        if(digest_end)(void)cudaEventDestroy(digest_end);
        if(digest_begin)(void)cudaEventDestroy(digest_begin);
        if(strip_end)(void)cudaEventDestroy(strip_end);
        if(strip_begin)(void)cudaEventDestroy(strip_begin);
        if(copy)(void)cudaStreamDestroy(copy);
    }
    uint32_t* words() const {return mem+strip_bytes/sizeof(uint32_t);}
    void submit_strips(BatchSlot28& slot,const ResidentJob27& job){
        ck(cudaStreamWaitEvent(copy,slot.split.a,0));
        ck(cudaEventRecord(strip_begin,copy));
        for(unsigned j=0;j<2;++j){
            const uint32_t id=le(slot.samples.data()+36*j); // checked before launch
            auto* dst=reinterpret_cast<uint8_t*>(mem)+size_t(j)*(abytes+bbytes);
            const size_t row=id/(pure_n/32),col=id%(pure_n/32);
            ck(cudaMemcpyAsync(dst,job.a->p+row*abytes,abytes,cudaMemcpyDeviceToHost,copy));
            ck(cudaMemcpyAsync(dst+abytes,job.b->p+col*bbytes,bbytes,cudaMemcpyDeviceToHost,copy));
        }
        ck(cudaEventRecord(strip_end,copy));
    }
    void submit_digest(BatchSlot28& slot,cudaEvent_t scanned){
        ck(cudaStreamWaitEvent(copy,scanned,0));
        ck(cudaEventRecord(digest_begin,copy));
        ck(cudaMemcpyAsync(words(),slot.dig.p,digest_words*sizeof(uint32_t),cudaMemcpyDeviceToHost,copy));
        ck(cudaMemcpyAsync(words()+digest_words,slot.count.p,sizeof(uint32_t),cudaMemcpyDeviceToHost,copy));
        ck(cudaEventRecord(digest_end,copy));
    }
};
struct CollectGuard08 final{
    Collect08* state;bool complete=false;
    ~CollectGuard08(){
        // Only on failure: quiesce both streams before the caller drops jobs.
        // On device loss do not try to recycle pages with indeterminate DMA.
        if(state&&!complete&&cudaDeviceSynchronize()!=cudaSuccess)state->poisoned=true;
    }
};
// Single synchronous writer. Parent freshly owns this byte range, and
// the reader drains it on the same pipe after NEXT_ACK1. No logging within.
static void emit_j1(const char* tag,unsigned parent,const void* bytes,unsigned n){
    if(std::printf("[ADA_%s1] %u %u\n",tag,parent,n)<0 ||
       std::fwrite(bytes,1,n,stdout)!=n ||
       std::printf("[ADA_%s_END1] %u\n",tag,parent)<0 || std::fflush(stdout))
        throw std::runtime_error("incomplete J sample frame");
}
#include <sstream>
#include <locale>
// The pipe is binary and has one synchronous writer. Construct the
// bounded result frames only after full hit equality and sample encoding.
// One checked write; no stdout logging inside a header/payload pair.
static void emit_k2_results(unsigned seq,const uint8_t (&rec)[72],
        const std::vector<uint32_t>& hits,const uint32_t* digest,
        const std::string& backend,float ms){
    constexpr unsigned tiles=32000u,cols=320u;
    if(!seq||hits.size()>tiles||backend!=ADA_V79_BACKEND||
       !std::isfinite(ms)||ms<=0.f)
        throw std::runtime_error("invalid K2 result");
    const size_t bytes=36u*hits.size();
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text.precision(10);text<<backend<<" "<<ms<<"\n";
    const auto stats=text.str();
    if(!text||stats.empty()||stats.size()>128)
        throw std::runtime_error("invalid K2 stats");
    const std::string id=std::to_string(seq);
    std::string wire;
    wire.reserve(bytes+512u);
    wire+="[ADA_REC1] "+id+" 72\n";
    wire.append(reinterpret_cast<const char*>(rec),sizeof(rec));
    wire+="[ADA_REC_END1] "+id+"\n[ADA_HITS1] "+id+" "+
          std::to_string(hits.size())+" "+std::to_string(bytes)+"\n";
    const size_t at=wire.size();
    auto put=[&](uint32_t x){for(unsigned j=0;j<4;++j)wire.push_back(char(x>>(8u*j)));};
    unsigned last=0;
    for(uint32_t h:hits){
        const unsigned r=h>>16,c=h&65535u,tile=r*cols+c;
        if(r>=tiles/cols||c>=cols||(wire.size()!=at&&tile<=last))
            throw std::runtime_error("invalid K2 hit index");
        put(tile);for(unsigned j=0;j<8;++j)put(digest[size_t(tile)*8+j]);
        last=tile;
    }
    if(wire.size()-at!=bytes)throw std::runtime_error("invalid K2 hit length");
    wire+="[ADA_HITS_END1] "+id+"\n[ADA_STATS1] "+id+" "+
          std::to_string(stats.size())+"\n"+stats+"[ADA_STATS_END1] "+id+"\n";
    if(wire.size()>bytes+512u||std::fwrite(wire.data(),1,wire.size(),stdout)!=wire.size()||
       std::fflush(stdout)||std::ferror(stdout))
        throw std::runtime_error("incomplete K2 result frames");
}
int queue_batch28(const Batch28& batch,const std::map<unsigned,ResidentJob27>& jobs,int dev,const std::string& mode,
    cudaStream_t scan_stream,const std::function<void()>& next_a,bool direct_samples
){
    if(direct_samples&&!next_a)throw std::runtime_error("J requires admitted L window");
    if(bool(scan_stream)!=bool(next_a))throw std::runtime_error("partial L window");
    constexpr int m=1600,n=10240,k=4096,tiles=(m/16)*(n/32),mac_blocks=(m/160)*(n/256);
    constexpr size_t asize=size_t(m)*k,bsize=size_t(n)*k;
    if(batch.size()!=1||mode!=ADA_V79_BACKEND)throw std::runtime_error("V82 pure requires one admitted production group");
    const auto* packet=std::get_if<InlineScanK2>(&batch.front().second);
    if(packet&&(!direct_samples||!next_a||jobs.size()!=1||!batch.front().first||
               jobs.begin()->first!=batch.front().first))
        throw std::runtime_error("K2 requires one admitted framed job");
    ck(cudaSetDevice(dev));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
    if(prop.major!=8||prop.minor!=9)throw std::runtime_error("V82 pure queued device not SM89");
    static std::unique_ptr<ScanBuffers25> cache;
    static std::vector<std::unique_ptr<BatchSlot28>> slots;
    if(!cache){
        cache=std::make_unique<ScanBuffers25>(asize,bsize,tiles,false,m,n,k);
        auto p64=pack59_lut();ck(cudaMemcpy(cache->p64.p,p64.data(),p64.size()*8,cudaMemcpyHostToDevice));
        for(int i=0;i<8;++i)slots.push_back(std::make_unique<BatchSlot28>(tiles));
    }
    auto& z=*cache;
    auto started=std::chrono::steady_clock::now();
    // A K packet implies exactly one framed job. Only K stages the
    // three consecutive post-result receipts. No interactive response
    // is buffered here; other modes still call printf at each site.
    char summaries[2048];
    size_t used=0;
    unsigned lines=0;
    auto summary=[&](const char* format,auto... args){
        if(!packet)return std::printf(format,args...);
        const size_t left=sizeof(summaries)-used;
        const int count=std::snprintf(summaries+used,left,format,args...);
        if(count<=0||size_t(count)>=left)throw std::runtime_error("K2 summary format failed");
        used+=size_t(count);
        ++lines;
        return count;
    };
    // Read all metadata before enqueuing, so no filesystem or console work
    // occurs between kernel submissions.
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];
        std::vector<uint8_t> file_params;
        const uint8_t* p=nullptr;
        if(packet){
            p=packet->bytes;
            if(p[156]!='1')throw std::runtime_error("invalid K2 deferred marker");
            for(unsigned j=0;j<2;++j)for(unsigned z=4;z<36;++z)
                if(p[84+36*j+z]!=0)throw std::runtime_error("invalid K2 sample placeholder");
            slot.samples.assign(p+84,p+156);
        }else{
            const auto& dir=std::get<std::string>(batch[i].second);
            file_params=read(dir+"/params.bin",84);slot.samples=read(dir+"/samples.bin",72);
            if(!std::ifstream(dir+"/deferred26.flag").good())throw std::runtime_error("missing deferred marker");
            p=file_params.data();
        }
        if(std::memcmp(p,"PRLSCN01",8)||le(p+8)!=m||le(p+12)!=n||le(p+16)!=k)
            throw std::runtime_error("bad queued job metadata");
        for(int j=0;j<8;++j){slot.params.key[j]=le(p+20+4*j);slot.params.bound[j]=le(p+52+4*j);}
        for(int j=0;j<2;++j)if(le(slot.samples.data()+36*j)>=tiles)throw std::runtime_error("queued sample out of range");
        if(direct_samples&&(le(slot.samples.data())!=0||le(slot.samples.data()+36)==0))
            throw std::runtime_error("invalid J sample pair");
    }
    #if defined(ADA_V91_SCAN_WAIT)
    ada_v91_wait::QueueTimer total(ada_v91_wait::eligible(prop.major,prop.minor,batch.size(),
        mode=="SCAN32_4x2_V82_B_LUT_TRANSPOSE"));
    #else
    Timer total;
    #endif
    // B remains the legacy path: no staging, new allocation or stream.
    static std::unique_ptr<Collect08> staging;
    if(next_a&&!staging)staging=std::make_unique<Collect08>(dev);
    auto* io=next_a?staging.get():nullptr;
    if(io&&(io->device!=dev||io->poisoned))throw std::runtime_error("collect owner changed or failed");
    CollectGuard08 guard{io};
    ck(cudaEventRecord(total.a));
    unsigned b_reuse=0;
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];const auto& job=jobs.at(batch[i].first);if(!job.a||!job.b)throw std::runtime_error("missing resident operands");
        auto ap=job.a->p,bp=job.b->p;
        ck(cudaEventRecord(slot.time.a));
        params28<<<1,32>>>(slot.params,slot.key.p,slot.bound.p,slot.count.p);ck(cudaGetLastError());
        auto& xp=xplane64_buffers(dev,true);
        ck(cudaEventRecord(slot.xplane_a.a));
#ifdef ADA_V122_BUILD
        auto& v122b = v122_live_buffers(dev);
        const bool is_319 = (v122b.active_arm == v122::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (!is_319) {
            v122_prepare_a(v122b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v122_prepare_b(v122b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            v122_launch_scan_on(scan_ref32(v122b.scan_name(v122b.active_arm)),
                v122_grid_x(v122b.active_arm), v122_dyn_smem(v122b.active_arm), scan_stream,
                v122b.pa->p, v122b.pb->p,
                slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V121_BUILD)
        auto& v121b = v121_live_buffers(dev);
        const bool is_319 = (v121b.active_arm == v121::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (!is_319) {
            v121_prepare_a(v121b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v121_prepare_b(v121b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            v121_launch_scan_on(scan_ref32(v121b.scan_name(v121b.active_arm)),
                v121_grid_x(v121b.active_arm), v121_dyn_smem(v121b.active_arm), scan_stream,
                v121b.pa->p, v121b.pb->p,
                slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V120_BUILD)
        auto& v120b = v120_live_buffers(dev);
        const bool is_319 = (v120b.active_arm == v120::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (!is_319) {
            v120_prepare_a(v120b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v120_prepare_b(v120b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            v120_launch_scan_on(scan_ref32(v120b.scan_name(v120b.active_arm)),
                v120_grid_x(v120b.active_arm), v120_dyn_smem(v120b.active_arm), scan_stream,
                v120b.pa->p, v120b.pb->p,
                slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V119_BUILD)
        auto& v119b = v119_live_buffers(dev);
        const bool is_319 = (v119b.active_arm == v119::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (!is_319) {
            v119_prepare_a(v119b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v119_prepare_b(v119b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            const bool cb5 = v119::arm_uses_cb5(v119b.active_arm);
            v119_launch_scan_on(scan_ref32(v119b.scan_name(v119b.active_arm)),
                v119_grid_x(v119b.active_arm), v119_dyn_smem(v119b.active_arm), scan_stream,
                v119b.pa->p, v119b.pb->p,
                cb5 ? v119b.dpa->p : nullptr, cb5 ? v119b.dpb->p : nullptr,
                slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V118_BUILD)
        auto& v118b = v118_live_buffers(dev);
        const bool is_319 = (v118b.active_arm == v118::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (!is_319) {
            v118_prepare_a(v118b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v118_prepare_b(v118b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            v118_launch_scan_on(scan_ref32(v118b.scan_name(v118b.active_arm)),
                v118_grid_x(v118b.active_arm), v118_dyn_smem(v118b.active_arm), scan_stream,
                v118b.pa->p, v118b.pb->p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V117_BUILD)
        auto& v117b = v117_live_buffers(dev);
        const bool is_319 = (v117b.active_arm == v117::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (!is_319) {
            v117_prepare_a(v117b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v117_prepare_b(v117b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            v117_launch_scan_on(scan_ref32(v117b.scan_name(v117b.active_arm)),
                v117_grid_x(v117b.active_arm), v117_dyn_smem(v117b.active_arm), scan_stream,
                v117b.pa->p, v117b.pb->p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V116_BUILD)
        auto& v116b = v116_live_buffers(dev);
        const bool is_319 = (v116b.active_arm == v116::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (!is_319) {
            v116_prepare_a(v116b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v116_prepare_b(v116b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            v116_launch_scan_on(scan_ref32(v116b.scan_name(v116b.active_arm)),
                v116_grid_x(v116b.active_arm), v116_dyn_smem(v116b.active_arm), scan_stream,
                v116b.pa->p, v116b.pb->p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V115_BUILD)
        auto& v115b = v115_live_buffers(dev);
        const bool is_319 = (v115b.active_arm == v115::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (!is_319) {
            v115_prepare_a(v115b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v115_prepare_b(v115b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            v115_launch_scan_on(scan_ref32(v115b.scan_name(v115b.active_arm)),
                v115_grid_x(v115b.active_arm), v115_dyn_smem(v115b.active_arm), scan_stream,
                v115b.pa->p, v115b.pb->p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V114_BUILD)
        auto& v114b = v114_live_buffers(dev);
        const bool is_319 = (v114b.active_arm == v114::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (!is_319) {
            v114_prepare_a(v114b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v114_prepare_b(v114b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            v114_launch_scan_on(scan_ref32(v114b.scan_name(v114b.active_arm)),
                v114_grid_x(v114b.active_arm), v114_dyn_smem(v114b.active_arm), scan_stream,
                v114b.pa->p, v114b.pb->p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V113_BUILD)
        auto& v113b = v113_live_buffers(dev);
        const bool is_319 = (v113b.active_arm == v113::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (!is_319) {
            v113_prepare_a(v113b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v113_prepare_b(v113b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            v113_launch_scan_on(scan_ref32(v113b.scan_name(v113b.active_arm)),
                v113_grid_x(v113b.active_arm), v113_dyn_smem(v113b.active_arm), scan_stream,
                v113b.pa->p, v113b.pb->p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V112_BUILD)
        auto& v112b = v112_live_buffers(dev);
        const bool is_319 = (v112b.active_arm == v112::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (!is_319) {
            v112_prepare_a(v112b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v112_prepare_b(v112b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            v112_launch_scan_on(scan_ref32(v112b.scan_name(v112b.active_arm)),
                v112_grid_x(v112b.active_arm), v112_dyn_smem(v112b.active_arm), scan_stream,
                v112b.pa->p, v112b.pb->p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V111_BUILD)
        auto& v111b = v111_live_buffers(dev);
        const bool is_e5m2 = v111_arm_is_e5m2(v111b.active_arm);
        const bool is_319  = (v111b.active_arm == v111::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (is_e5m2) {
            v111_prepare_a(v111b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v111_prepare_b(v111b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            const uint8_t* pa_p = is_e5m2 ? v111b.pa->p : xp.tri_a->p;
            const uint8_t* pb_p = is_e5m2 ? v111b.pb->p : xp.tri_b->p;
            v111_launch_scan_on(scan_ref32(v111b.scan_name(v111b.active_arm)),
                v111_grid_x(v111b.active_arm), v111_dyn_smem(v111b.active_arm), scan_stream,
                pa_p, pb_p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V110_BUILD)
        auto& v110b = v110_live_buffers(dev);
        const bool is_e5m2 = v110_arm_is_e5m2(v110b.active_arm);
        const bool is_slim = v110_arm_is_slim(v110b.active_arm);
        const bool is_319  = (v110b.active_arm == v110::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (is_e5m2) {
            v110_prepare_a(v110b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v110_prepare_b(v110b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            const uint8_t* pa_p  = is_e5m2 ? v110b.pa->p : xp.tri_a->p;
            const uint8_t* pb_p  = is_e5m2 ? v110b.pb->p : xp.tri_b->p;
            const uint8_t* p8a_p = (is_e5m2 && is_slim) ? v110b.p8a->p : nullptr;
            const uint8_t* p8b_p = (is_e5m2 && is_slim) ? v110b.p8b->p : nullptr;
            const uint32_t* ta_p = is_e5m2 ? v110b.ta->p : nullptr;
            const uint32_t* tb_p = is_e5m2 ? v110b.tb->p : nullptr;
            v110_launch_scan_on(scan_ref32(v110b.scan_name(v110b.active_arm)),
                unsigned((m/64)*(n/64)), scan_stream,
                pa_p, pb_p, p8a_p, p8b_p, ta_p, tb_p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V109_BUILD)
        auto& v109b = v109_live_buffers(dev);
        const bool is_e5m2 = v109_arm_is_e5m2(v109b.active_arm);
        const bool is_319  = (v109b.active_arm == v109::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (is_e5m2) {
            v109_prepare_a(v109b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v109_prepare_b(v109b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            const uint8_t* pa_p = is_e5m2 ? v109b.pa->p : xp.tri_a->p;
            const uint8_t* pb_p = is_e5m2 ? v109b.pb->p : xp.tri_b->p;
            v109_launch_scan_on(scan_ref32(v109b.scan_name(v109b.active_arm)),
                unsigned((m/64)*(n/64)), scan_stream,
                pa_p, pb_p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V108_BUILD)
        auto& v108b = v108_live_buffers(dev);
        const bool is_e5m2 = v108_arm_is_e5m2(v108b.active_arm);
        const bool is_319  = (v108b.active_arm == v108::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (is_e5m2) {
            v108_prepare_a(v108b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v108_prepare_b(v108b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            const uint8_t* pa_p = is_e5m2 ? v108b.pa->p : xp.tri_a->p;
            const uint8_t* pb_p = is_e5m2 ? v108b.pb->p : xp.tri_b->p;
            v108_launch_scan_on(scan_ref32(v108b.scan_name(v108b.active_arm)),
                unsigned((m/64)*(n/64)), scan_stream,
                pa_p, pb_p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V107_BUILD)
        auto& v107b = v107_live_buffers(dev);
        const bool is_e5m2 = v107_arm_is_e5m2(v107b.active_arm);
        const bool is_319  = (v107b.active_arm == v107::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (is_e5m2) {
            v107_prepare_a(v107b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v107_prepare_b(v107b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            const uint8_t* pa_p = is_e5m2 ? v107b.pa->p : xp.tri_a->p;
            const uint8_t* pb_p = is_e5m2 ? v107b.pb->p : xp.tri_b->p;
            v107_launch_scan_on(scan_ref32(v107b.scan_name(v107b.active_arm)),
                unsigned((m/64)*(n/64)), scan_stream,
                pa_p, pb_p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V106_BUILD)
        auto& v106b = v106_live_buffers(dev);
        const bool is_e5m2 = v106_arm_is_e5m2(v106b.active_arm);
        const bool use_p106 = v106_arm_uses_p106(v106b.active_arm);
        const bool is_319  = (v106b.active_arm == v106::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (is_e5m2) {
            v106_prepare_a(v106b, ap, use_p106);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v106_prepare_b(v106b, job.b, use_p106);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            const uint8_t* pa_p = is_e5m2 ? v106b.pa->p : xp.tri_a->p;
            const uint8_t* pb_p = is_e5m2 ? v106b.pb->p : xp.tri_b->p;
            v106_launch_scan_on(scan_ref32(v106b.scan_name(v106b.active_arm)),
                unsigned((m/64)*(n/64)), scan_stream,
                pa_p, pb_p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V105_BUILD)
        auto& v105b = v105_live_buffers(dev);
        const bool is_e5m2 = (v105b.active_arm == v105::ARM_E5M2_MX || v105b.active_arm == v105::ARM_E5M2_SPREAD);
        const bool is_319  = (v105b.active_arm == v105::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (is_e5m2) {
            v105_prepare_a(v105b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v105_prepare_b(v105b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            const uint8_t* pa_p = is_e5m2 ? v105b.pa->p : xp.tri_a->p;
            const uint8_t* pb_p = is_e5m2 ? v105b.pb->p : xp.tri_b->p;
            v105_launch_scan_on(scan_ref32(v105b.scan_name(v105b.active_arm)),
                unsigned((m/64)*(n/64)), scan_stream,
                pa_p, pb_p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V104_BUILD)
        auto& v104b = v104_live_buffers(dev);
        const bool is_e5m2 = (v104b.active_arm == v104::ARM_E5M2_SFB || v104b.active_arm == v104::ARM_E5M2_PDB3CTA);
        const bool is_319  = (v104b.active_arm == v104::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (is_e5m2) {
            v104_prepare_a(v104b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v104_prepare_b(v104b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            const uint8_t* pa_p = is_e5m2 ? v104b.pa->p : xp.tri_a->p;
            const uint8_t* pb_p = is_e5m2 ? v104b.pb->p : xp.tri_b->p;
            v104_launch_scan_on(scan_ref32(v104b.scan_name(v104b.active_arm)),
                unsigned((m/64)*(n/64)), scan_stream,
                pa_p, pb_p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V103_BUILD)
        auto& v103b = v103_live_buffers(dev);
        const bool is_e5m2 = (v103b.active_arm == v103::ARM_E5M2_RAW8 || v103b.active_arm == v103::ARM_E5M2_DB2CTA);
        const bool is_db2  = (v103b.active_arm == v103::ARM_DB2CTA || v103b.active_arm == v103::ARM_E5M2_DB2CTA);
        const bool is_319  = (v103b.active_arm == v103::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (is_e5m2) {
            v103_prepare_a(v103b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v103_prepare_b(v103b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            const uint8_t* pa_p = is_e5m2 ? v103b.pa->p : xp.tri_a->p;
            const uint8_t* pb_p = is_e5m2 ? v103b.pb->p : xp.tri_b->p;
            v103_launch_scan_on(scan_ref32(v103b.scan_name(v103b.active_arm)), is_db2 ? v103::DB2_SMEM : 0u,
                unsigned((m/64)*(n/64)), scan_stream,
                pa_p, pb_p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V102_BUILD)
        auto& v102b = v102_live_buffers(dev);
        const bool is_slim = (v102b.active_arm == v102::ARM_SLIM);
        const bool is_319  = (v102b.active_arm == v102::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (is_slim) {
            v102_prepare_a(v102b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v102_prepare_b(v102b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (is_319) {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        } else {
            const uint8_t* pa_p = is_slim ? v102b.pa->p : xp.tri_a->p;
            const uint8_t* pb_p = is_slim ? v102b.pb->p : xp.tri_b->p;
            scan_launch32_on(scan_ref32(v102b.scan_name(v102b.active_arm)), (m/64)*(n/64), 256, scan_stream,
                pa_p, pb_p, ap, bp, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V101_BUILD)
        auto& v101b = v101_live_buffers(dev);
        const bool use_v101 = (v101b.active_arm != v101::ARM_319);
        const uint64_t* live_lut = z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (use_v101) {
            v101_prepare_a(v101b, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v101_prepare_b(v101b, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a = tri_prepare_a(xp, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = tri_prepare_b(xp, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
            arg_b = reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if (scan_stream) ck(cudaStreamWaitEvent(scan_stream, slot.split.a, 0));
        if (use_v101) {
            scan_launch32_on(scan_ref32(v101b.scan_name(v101b.active_arm)), (m/64)*(n/64), 256, scan_stream,
                v101b.pa->p, v101b.pb->p, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr);
        } else {
            scan_launch32_on(scan_ref32(ADA_V79_FN), (m/64)*(n/64), 256, scan_stream, ap, bp,
                reinterpret_cast<const uint8_t*>(xp.a.p), reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a, arg_b, live_lut, m, n, k, slot.key.p, slot.bound.p, slot.count.p, slot.hits.p, slot.dig.p, nullptr, nullptr);
        }
#elif defined(ADA_V100_BUILD)
        auto& v100b = v100_live_buffers(dev);
        const bool use_v100 = (v100b.active_arm != v100::ARM_319);
        const uint64_t* live_lut=z.r15_lut();
        const Meta15* arg_a = nullptr;
        const Meta15* arg_b = nullptr;
        if (use_v100) {
            v100_prepare_a(v100b, v100b.active_arm, ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt = v100_prepare_b(v100b, v100b.active_arm, job.b);
            b_reuse += !slot.xplane_b_rebuilt;
        } else {
            arg_a=tri_prepare_a(xp,ap);
            ck(cudaEventRecord(slot.xplane_a.b));
            slot.xplane_b_rebuilt=tri_prepare_b(xp,job.b);
            b_reuse+=!slot.xplane_b_rebuilt;
            arg_b=reinterpret_cast<const Meta15*>(xp.tri_b->p);
        }
        ck(cudaEventRecord(slot.split.a));
        if(scan_stream)ck(cudaStreamWaitEvent(scan_stream,slot.split.a,0));
        if (use_v100) {
            scan_launch32_on(scan_ref32(v100b.scan_name(v100b.active_arm)),(m/64)*(n/64),256,scan_stream,
                ap,bp,v100b.pa->p,v100b.pb->p,v100b.s1a->p,v100b.s1b->p,
                slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);
        } else {
            scan_launch32_on(scan_ref32(ADA_V79_FN),(m/64)*(n/64),256,scan_stream,ap,bp,
                reinterpret_cast<const uint8_t*>(xp.a.p),reinterpret_cast<const uint8_t*>(xp.b.p),
                arg_a,arg_b,live_lut,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr,nullptr);
        }
#else
        const uint64_t* live_lut=z.r15_lut();
        const Meta15* arg_a=tri_prepare_a(xp,ap);
        ck(cudaEventRecord(slot.xplane_a.b));
        slot.xplane_b_rebuilt=tri_prepare_b(xp,job.b);
        b_reuse+=!slot.xplane_b_rebuilt;
        const auto* arg_b=reinterpret_cast<const Meta15*>(xp.tri_b->p);
        ck(cudaEventRecord(slot.split.a));
        // Nonblocking only on the explicitly negotiated L route. The
        // split event publishes params/count/A pack and any B rebuild;
        // no other scan can start before this one's receipt and P0.
        if(scan_stream)ck(cudaStreamWaitEvent(scan_stream,slot.split.a,0));
        scan_launch32_on(scan_ref32(ADA_V79_FN),(m/64)*(n/64),256,scan_stream,ap,bp,
            reinterpret_cast<const uint8_t*>(xp.a.p),reinterpret_cast<const uint8_t*>(xp.b.p),
            arg_a,arg_b,live_lut,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr,nullptr);
#endif
        ck(cudaGetLastError());
        ck(cudaEventRecord(slot.time.b,scan_stream));
    }
    ck(cudaEventRecord(total.b,scan_stream));
    // Schedule only independent, read-only copies before NEXT-A. Do not
    // put a scan-completion wait in the D2H queue before its 64-cell check.
    // In particular, no file open or strip synchronization delays the invitation.
    const auto before_strips=std::chrono::steady_clock::now();
    if(io)io->submit_strips(*slots.front(),jobs.at(batch.front().first));
    const auto before_next=std::chrono::steady_clock::now();
    // This is a synchronous host call, not a CUDA callback. The next
    // A uses only Q scratch and the other retained quant allocation.
    // If any nested step fails, the owning side drains before teardown,
    // no DONE is issued, and neither lease can be credited.
    if(next_a) next_a();
    const auto remaining_at=next_a?std::chrono::steady_clock::now():started;
    using Clock08=std::chrono::steady_clock;
    auto us08=[](Clock08::time_point a,Clock08::time_point b){return std::chrono::duration<double,std::micro>(b-a).count();};
    auto open_begin=remaining_at,opened=remaining_at,strip_ready=remaining_at,strips_closed=remaining_at;
    std::ofstream o,sample,strips,stats;
    if(io){
        // NEXT-A, including the synchronous 64-cell D2H check and ACK1
        // (or N + ACK1), is already complete. Queue the scan-dependent
        // full digest only now, so its wait cannot serialize NEXT-A.
        auto& only=*slots.front();
        io->submit_digest(only,total.b);
        open_begin=Clock08::now();
        if(!packet){
            const auto& dir=std::get<std::string>(batch.front().second);
            o.open(dir+"/gpu-"+std::to_string(dev)+".bin",std::ios::binary);
            if(!direct_samples){
                sample.open(dir+"/gpu-samples.bin",std::ios::binary);
                strips.open(dir+"/gpu-strips.bin",std::ios::binary);
            }
            stats.open(dir+"/worker-stats.txt");
            if(!o||(!direct_samples&&(!sample||!strips))||!stats)throw std::runtime_error("queued output open failed");
        }
        opened=Clock08::now();
        ck(cudaEventSynchronize(io->strip_end));
        strip_ready=Clock08::now();
        if(direct_samples){
            // Not a proof or completion: the parent must hold these bytes
            // privately until the exact digest/hit gate, DONE and pinned P0.
            emit_j1("STRIP",batch.front().first,io->mem,Collect08::strip_bytes);
        }else{
            strips.write(reinterpret_cast<const char*>(io->mem),Collect08::strip_bytes);
            strips.close();if(!strips)throw std::runtime_error("queued strip output write failed");
        }
        strips_closed=Clock08::now();
    }
    #if defined(ADA_V91_SCAN_WAIT)
    total.synchronize(batch.front().first);
    #else
    ck(cudaEventSynchronize(total.b));
    #endif
    const auto synced_at=next_a?std::chrono::steady_clock::now():started;
    float total_ms=0;ck(cudaEventElapsedTime(&total_ms,total.a,total.b));
    auto submitted=std::chrono::steady_clock::now();
    if(io)ck(cudaEventSynchronize(io->digest_end));
    guard.complete=true;
    const auto full_ready=io?Clock08::now():submitted;
    std::vector<uint32_t> regular_digest(io?0:size_t(tiles)*8);
    std::vector<uint8_t> strip(io?0:size_t(32)*k);
    const uint32_t* digest=io?io->words():regular_digest.data();
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];const auto& job=jobs.at(batch[i].first);
        float ms=0,scan=0,pack=0;ck(cudaEventElapsedTime(&ms,slot.time.a,slot.time.b));ck(cudaEventElapsedTime(&scan,slot.split.a,slot.time.b));ck(cudaEventElapsedTime(&pack,slot.time.a,slot.split.a));
        uint32_t cnt=0;
        if(io)cnt=digest[Collect08::digest_words];
        else{
            ck(cudaMemcpy(regular_digest.data(),slot.dig.p,regular_digest.size()*4,cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(&cnt,slot.count.p,4,cudaMemcpyDeviceToHost));
        }
        if(cnt>tiles)throw std::runtime_error("queued hit overflow");
        std::vector<uint32_t> hits(cnt),expected;
        if(cnt)ck(cudaMemcpy(hits.data(),slot.hits.p,4*cnt,cudaMemcpyDeviceToHost));
        for(int id=0;id<tiles;++id){
            bool ok=true;for(int j=7;j>=0;--j){uint32_t x=digest[size_t(id)*8+j];if(x>slot.params.bound[j]){ok=false;break;}if(x<slot.params.bound[j])break;}
            if(ok)expected.push_back((uint32_t(id/(n/32))<<16)|uint32_t(id%(n/32)));
        }
        std::sort(hits.begin(),hits.end());std::sort(expected.begin(),expected.end());
        if(hits!=expected)throw std::runtime_error("queued digest/hit mismatch");
        auto write32=[](std::ofstream& f,uint32_t x){char b[4];for(int j=0;j<4;++j)b[j]=char(x>>(8*j));f.write(b,4);};
        const auto matched=io?Clock08::now():full_ready;
        if(!io){
            const auto& dir=std::get<std::string>(batch[i].second);
            o.open(dir+"/gpu-"+std::to_string(dev)+".bin",std::ios::binary);
            sample.open(dir+"/gpu-samples.bin",std::ios::binary);
            strips.open(dir+"/gpu-strips.bin",std::ios::binary);
        }
        if(!packet)for(uint32_t h:hits){uint32_t id=(h>>16)*(n/32)+(h&65535);write32(o,id);for(int j=0;j<8;++j)write32(o,digest[size_t(id)*8+j]);}
        // The full set equality check above must precede record generation.
        uint8_t records[72];
        auto record32=[&](unsigned off,uint32_t x){
            if(!direct_samples){write32(sample,x);return;}
            for(unsigned byte=0;byte<4;++byte)records[off+byte]=uint8_t(x>>(8*byte));
        };
        for(int j=0;j<2;++j){
            uint32_t id=le(slot.samples.data()+36*j);
            record32(36*j,id);
            for(int z=0;z<8;++z)record32(36*j+4+4*z,digest[size_t(id)*8+z]);
            if(!io){
                ck(cudaMemcpy(strip.data(),job.a->p+size_t(id/(n/32))*16*k,size_t(16)*k,cudaMemcpyDeviceToHost));
                strips.write(reinterpret_cast<char*>(strip.data()),16*k);
                ck(cudaMemcpy(strip.data(),job.b->p+size_t(id%(n/32))*32*k,size_t(32)*k,cudaMemcpyDeviceToHost));
                strips.write(reinterpret_cast<char*>(strip.data()),32*k);
            }
        }
        if(packet){
            emit_k2_results(batch[i].first,records,hits,digest,mode,ms);
        }else{
            o.close();
            if(!direct_samples){sample.close();if(!io)strips.close();}
            if(!o||(!direct_samples&&(!sample||!strips)))throw std::runtime_error("queued output write failed");
            if(!io)stats.open(std::get<std::string>(batch[i].second)+"/worker-stats.txt");
            stats.precision(10);stats<<mode<<" "<<ms<<"\n";stats.close();if(!stats)throw std::runtime_error("queued stats write failed");
            if(direct_samples)emit_j1("REC",batch[i].first,records,sizeof(records));
        }
        {
            if(io){
                const auto files_done=Clock08::now();
                float strip_t0=0,strip_t1=0,dma_digest=0;
                ck(cudaEventElapsedTime(&strip_t0,slot.split.a,io->strip_begin));
                ck(cudaEventElapsedTime(&strip_t1,slot.split.a,io->strip_end));
                ck(cudaEventElapsedTime(&dma_digest,io->digest_begin,io->digest_end));
                // Fence timeline intersection; not saved time or copy engine busy time.
                const float intersection=std::max(0.f,std::min(scan,strip_t1)-std::max(0.f,strip_t0));
                if(summary("[ADA_C09] seq=%u c091_split=1 pre_next_strip_enqueue_us=%.1f after_next_submit_us=%.1f open_us=%.1f strip_wait_us=%.1f strip_write_us=%.1f scan_fence_us=%.1f digest_wait_us=%.1f exact_gate_us=%.1f result_write_us=%.1f strip_interval_ms=%.6f intersect_ms=%.6f digest_interval_ms=%.6f\n",
                    batch[i].first,us08(before_strips,before_next),us08(remaining_at,open_begin),us08(open_begin,opened),us08(opened,strip_ready),us08(strip_ready,strips_closed),
                    us08(strips_closed,submitted),us08(submitted,full_ready),us08(full_ready,matched),us08(matched,files_done),
                    strip_t1-strip_t0,intersection,dma_digest)<0)throw std::runtime_error("queue summary write failed");
            }
            float a_ms=0,b_ms=0;
            ck(cudaEventElapsedTime(&a_ms,slot.xplane_a.a,slot.xplane_a.b));
            ck(cudaEventElapsedTime(&b_ms,slot.xplane_a.b,slot.split.a));
            if(summary("[ADA_V64_PREP] seq=%u A_ms=%.6f B_ms=%.6f B_rebuilt=%d scan_ms=%.6f bytes_A=36044800 bytes_B=230686720\n",
                batch[i].first,a_ms,b_ms,int(slot.xplane_b_rebuilt),scan)<0)throw std::runtime_error("queue summary write failed");
        }
        if(summary("[SCAN_QUEUE28] device=%d seq=%u backend=%s pack_ms=%.6f scan_ms=%.6f full_ms=%.6f full_TMAC_s=%.6f hits=%u all_digest_decisions=PASS deferred_samples=2\n",dev,batch[i].first,mode.c_str(),pack,scan,ms,double(m)*n*k/(ms*1e9),cnt)<0)throw std::runtime_error("queue summary write failed");
        if(packet&&(lines!=3||std::fwrite(summaries,1,used,stdout)!=used||
                    std::fflush(stdout)||std::ferror(stdout)))
            throw std::runtime_error("incomplete K2 summaries");
    }
    double collect=std::chrono::duration<double>(std::chrono::steady_clock::now()-submitted).count();
    double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    if(next_a)std::fprintf(stderr,"[ADA_L_WAIT] seq=%u post_q_wait_us=%.3f scope=wall_includes_c09_not_gpu_overlap\n",
        batch.front().first,std::chrono::duration<double,std::micro>(synced_at-remaining_at).count());
    if(std::printf("[QUEUE_BATCH28] device=%d jobs=%zu B_pack_reuse=%u gpu_span_ms=%.6f collect_s=%.6f wall_s=%.6f\n",dev,batch.size(),b_reuse,total_ms,collect,wall)<0||std::ferror(stdout))throw std::runtime_error("queue summary write failed");
    return 0;
}

