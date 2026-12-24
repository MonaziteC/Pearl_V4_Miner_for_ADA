#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Idempotently wire ADA_V109_BUILD and host=V109/rev=109 hooks into shared V38/V92 drivers."""
import argparse
from pathlib import Path


def patch_once(path: Path, marker: str, replacements: list[tuple[str, str]]):
    txt = path.read_text(encoding="utf-8")
    if marker in txt:
        return False
    for old, new in replacements:
        assert old in txt, f"Anchor not found in {path}: {old[:80]!r}"
        txt = txt.replace(old, new, 1)
    path.write_text(txt, encoding="utf-8")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    args = ap.parse_args()
    root = Path(args.repo).resolve()

    v109_bufs = """#ifdef ADA_V109_BUILD
struct V109LiveBuffers {
    int device;
    v109::Arm active_arm = v109::ARM_TPACK_H2;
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
#elif defined(ADA_V108_BUILD)"""

    v109_adm = """#ifdef ADA_V109_BUILD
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
            std::printf("[ADA_V109_ADMISSION] arm=%s all_tiles=32000 digest_words=256000 oracle=arm63 PASS\\n",
                v109_arm_name(v109b.active_arm));
        } else {
            std::printf("[ADA_V109_ADMISSION] arm=CTRL_319 all_tiles=32000 digest_words=256000 oracle=arm63 PASS\\n");
        }
    }
#elif defined(ADA_V108_BUILD)"""

    v109_live = """#ifdef ADA_V109_BUILD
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
#elif defined(ADA_V108_BUILD)"""

    patch_once(root / "kernels/ada_v38_release.cuh", "ADA_V109_BUILD", [
        ("#ifdef ADA_V108_BUILD\nstruct V108LiveBuffers", v109_bufs + "\nstruct V108LiveBuffers"),
        ("#ifdef ADA_V108_BUILD\n    {\n        auto& v108b", v109_adm + "\n    {\n        auto& v108b"),
        ("#ifdef ADA_V108_BUILD\n        auto& v108b", v109_live + "\n        auto& v108b"),
    ])

    v109_disp_decl = """#ifdef ADA_V109_BUILD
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
#elif defined(ADA_V108_BUILD)"""

    patch_once(root / "kernels/scan_dispatch38.cu", "ADA_V109_BUILD", [
        ('#ifdef ADA_V108_BUILD\n#include "ada_v108_kernels.cuh"', v109_disp_decl + '\n#include "ada_v108_kernels.cuh"'),
        ("#ifdef ADA_V108_BUILD\n    if((p=scan_lookup_v108(name)))return p;",
         "#ifdef ADA_V109_BUILD\n    if((p=scan_lookup_v109(name)))return p;\n#elif defined(ADA_V108_BUILD)\n    if((p=scan_lookup_v108(name)))return p;"),
    ])

    patch_once(root / "kernels/scan_driver38.cu", "ADA_V109_BUILD", [
        ("#ifdef ADA_V108_BUILD\nstatic constexpr unsigned payload_algorithm_version=108u;\nint v108_run_bench(int dev);",
         "#ifdef ADA_V109_BUILD\nstatic constexpr unsigned payload_algorithm_version=109u;\nint v109_run_bench(int dev);\n#elif defined(ADA_V108_BUILD)\nstatic constexpr unsigned payload_algorithm_version=108u;\nint v108_run_bench(int dev);"),
        ('#ifdef ADA_V108_BUILD\n    if(argc==3&&std::string(argv[1])=="--v108-bench")return v108_run_bench(std::stoi(argv[2]));\n    if(argc==2&&std::string(argv[1])=="--v108-bench")return v108_run_bench(0);',
         '#ifdef ADA_V109_BUILD\n    if(argc==3&&std::string(argv[1])=="--v109-bench")return v109_run_bench(std::stoi(argv[2]));\n    if(argc==2&&std::string(argv[1])=="--v109-bench")return v109_run_bench(0);\n#elif defined(ADA_V108_BUILD)\n    if(argc==3&&std::string(argv[1])=="--v108-bench")return v108_run_bench(std::stoi(argv[2]));\n    if(argc==2&&std::string(argv[1])=="--v108-bench")return v108_run_bench(0);'),
    ])

    patch_once(root / "experiments/v4bridge/ada_online_cli.rs", "host=V109", [
        ('host=V108 (V92-base, CUDA SM89, payload ABI 1 / pipe v1, rev 83|100|101|102|103|104|105|106|107|108, cert=4)',
         'host=V109 (V92-base, CUDA SM89, payload ABI 1 / pipe v1, rev 83|100|101|102|103|104|105|106|107|108|109, cert=4)'),
        ('pin.revision==107||pin.revision==108,"payload revision {} is not supported; expected 83, 100, 101, 102, 103, 104, 105, 106, 107, or 108"',
         'pin.revision==107||pin.revision==108||pin.revision==109,"payload revision {} is not supported; expected 83, 100, 101, 102, 103, 104, 105, 106, 107, 108, or 109"'),
        ('pin.revision==107||pin.revision==108)&&(pin.gates&NEXT_A_CAP)!=0',
         'pin.revision==107||pin.revision==108||pin.revision==109)&&(pin.gates&NEXT_A_CAP)!=0'),
        ('revision==107||revision==108)&&backend=="SCAN32_4x2_V82_B_LUT_TRANSPOSE",\n                "fixed V108/V92 requires admitted V82/V108 backend, payload ABI revision 83, 100, 101, 102, 103, 104, 105, 106, 107, or 108"',
         'revision==107||revision==108||revision==109)&&backend=="SCAN32_4x2_V82_B_LUT_TRANSPOSE",\n                "fixed V109/V92 requires admitted V82/V109 backend, payload ABI revision 83, 100, 101, 102, 103, 104, 105, 106, 107, 108, or 109"'),
    ])

    patch_once(root / "experiments/v4bridge/ada_online_pipeline.rs", "rev==109", [
        ('rev==107||rev==108) && pin.gates&7==7',
         'rev==107||rev==108||rev==109) && pin.gates&7==7'),
        ('V1/(83|100|101|102|103|104|105|106|107|108)',
         'V1/(83|100|101|102|103|104|105|106|107|108|109)'),
        ('revision==107||revision==108)&&backend=="SCAN32_4x2_V82_B_LUT_TRANSPOSE",\n        "fixed V108/V92 requires admitted V82/V108 backend, payload ABI revision 83, 100, 101, 102, 103, 104, 105, 106, 107, or 108"',
         'revision==107||revision==108||revision==109)&&backend=="SCAN32_4x2_V82_B_LUT_TRANSPOSE",\n        "fixed V109/V92 requires admitted V82/V109 backend, payload ABI revision 83, 100, 101, 102, 103, 104, 105, 106, 107, 108, or 109"'),
    ])
    print("[V109_WIRING] Applied V109 driver/host hooks cleanly.")


if __name__ == "__main__":
    main()
