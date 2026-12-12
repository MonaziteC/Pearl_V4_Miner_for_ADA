// V60 diagnostics: retain MODE18 and profile the exact packed K8 warp-uniform grid.
#include "scan_common.cuh"
#include "scan_abi.cuh"
#include "ada_v32_warp.cuh"
#include "ada_v72_mode.h"
#include "ada_v73_mode.h"
#include "ada_v74_mode.h"
#include "ada_v75_mode.h"
#ifdef ADA_V79_LOCAL
#include "ada_v79_mode.h"
#endif
const void* scan_lookup_32(const char* name){
    if(!std::strcmp(name,"ada_scan32<4,2,4,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,4,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6>);
    if(!std::strcmp(name,"ada_scan32<4,2,22,false,6>"))return reinterpret_cast<const void*>(ada_scan32<4,2,22,false,6>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,2>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,2>);
    if(!std::strcmp(name,"ada_scan32<4,2,22,false,6,false,-1,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,22,false,6,false,-1,true>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,-1,false,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,-1,false,true>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,-1,false,true,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,-1,false,true,true>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,-1,false,true,true,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,-1,false,true,true,true>);
    if(!std::strcmp(name,ADA_V72_FN))
        return reinterpret_cast<const void*>(ada_scan32_v72<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,false,true>);
    if(!std::strcmp(name,ADA_V73_FN))
        return reinterpret_cast<const void*>(ada_scan32_v73<4,2,18,false,6,false,-1,false,true,true,false,false,true,true>);
    if(!std::strcmp(name,ADA_V74_FN))
        return reinterpret_cast<const void*>(ada_scan32_v74<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true>);
    if(!std::strcmp(name,"v74_valuation_pack"))return reinterpret_cast<const void*>(xplane74_pack);
#ifdef ADA_V79_LOCAL
    if(!std::strcmp(name,ADA_V79_FN)){
#if defined(ADA_V82_B_PACK)
        return reinterpret_cast<const void*>(ada_scan32_v79<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,63>);
#elif defined(ADA_V82_B_LUT)
        return reinterpret_cast<const void*>(ada_scan32_v79<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,31>);
#elif defined(ADA_V81_DESCENDING)
        return reinterpret_cast<const void*>(ada_scan32_v79<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,15>);
#elif defined(ADA_V80_SIGNED)
        return reinterpret_cast<const void*>(ada_scan32_v79<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,7>);
#else
        return reinterpret_cast<const void*>(ada_scan32_v79<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,3>);
#endif
    }
#endif
    if(!std::strcmp(name,ADA_V75_FN))
        return reinterpret_cast<const void*>(ada_scan32_v75<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true>);
    if(!std::strcmp(name,"v75_native_pack_a"))return reinterpret_cast<const void*>(xplane75_pack_a);
#ifdef ADA_V74_ABLATIONS
    if(!std::strcmp(name,"V74_NATIVE_VALUATION_ONLY"))
        return reinterpret_cast<const void*>(ada_scan32_v74<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,false>);
#endif
#ifdef ADA_V72_ABLATIONS
    if(!std::strcmp(name,"V72_NATIVE_PROOF_ONLY"))
        return reinterpret_cast<const void*>(ada_scan32_v72<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,false,false>);
    if(!std::strcmp(name,"V72_NATIVE_QPAIR_ONLY"))
        return reinterpret_cast<const void*>(ada_scan32_v72<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,false,true,false>);
    if(!std::strcmp(name,"V72_NATIVE_BOTH"))
        return reinterpret_cast<const void*>(ada_scan32_v72<4,2,18,false,6,false,-1,false,true,true,false,false,true,true,true,true,true>);
    if(!std::strcmp(name,"V71_NATIVE_BASELINE"))
        return reinterpret_cast<const void*>(ada_scan32_v71<4,2,18,false,6,false,-1,false,true,true,false,false,true,true>);
#endif
    if(!std::strcmp(name,"v71_exact_row_pack"))return reinterpret_cast<const void*>(xplane68_pack);
    if(!std::strcmp(name,"xplane64_pack"))return reinterpret_cast<const void*>(xplane64_pack);
    return nullptr;
}
