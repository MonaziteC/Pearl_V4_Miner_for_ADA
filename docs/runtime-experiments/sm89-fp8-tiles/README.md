# Standalone SM89 FP8 GEMM tiling benchmark

This is an isolated synthetic matrix benchmark, not part of the application or its build.
The GitHub Actions job compiles the Windows x64 executable and inspects its SM89 binary image for native QMMA FP8 instructions. It does not run the executable or use a GPU.

Fixed library: [NVIDIA CUTLASS 3.9.2](https://github.com/NVIDIA/cutlass/tree/ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e).
The runner uses CUDA 12.8.1 and native SM89 code. The three tiling arms share the
same E4M3 inputs, FP32 accumulation and output, row-major A/C/D, column-major B,
alpha 1, beta 0, normal accumulation, split K 1, and three stages.

From a Windows terminal, with a compatible NVIDIA driver and an SM89 GPU:

    .\sm89_fp8_gemm.exe 0 > tiles.csv 2> audit.txt

The zero selects CUDA GPU ordinal 0. Treat any nonzero exit as a failed experiment;
partial timings written before a failure are not a pass. The application does not
open a network connection or consume any external data. It checks every output
against an exact analytical input fixture before timing; a logical 80×144×80 case
checks M, N and K fringes. It then checks deterministic dense inputs against an
independent exact reference (all outputs for the small case, 260 positions for
each larger case) and compares the complete output between variants.

Kernel timing uses same-stream CUDA events, 15 rotated rounds and 16 launches per
reported average, with warm-ups, allocations, copying and verification outside
the timing. Compare paired rows within each matrix shape. A win on these
synthetic cases is not evidence of a speed change in another workload.

Local compile with CUDA and MSVC on PATH, from this directory:

    nvcc -std=c++17 -O3 --expt-relaxed-constexpr -Xcompiler=/Zc:__cplusplus -Xcompiler=/bigobj -gencode arch=compute_89,code=sm_89 -Xptxas=-v -cudart static -I C:\path\to\cutlass\include sm89_fp8_gemm.cu -o sm89_fp8_gemm.exe
