param(
  [Parameter(Mandatory=$true)][string] $SourceRoot,
  [Parameter(Mandatory=$true)][string] $PatchPath
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$PatchPath = (Resolve-Path $PatchPath).Path
$SourceRoot = (Resolve-Path $SourceRoot).Path
Set-Location $SourceRoot
function Verify-Sha([string]$Path,[string]$Expected) {
  if ((Get-FileHash $Path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Expected) {
    throw "Unexpected source bytes: $Path"
  }
}
function Invoke-Checked {
  param([string]$Executable,[string[]]$ArgList)
  & $Executable @ArgList
  if ($LASTEXITCODE -ne 0) { throw "$Executable failed ($LASTEXITCODE)" }
}
if ((git rev-parse HEAD).Trim() -ne '5c9f34bb8b03a7972053eeb83f6ea90b1d13d441') { throw 'Unexpected source revision' }
Verify-Sha 'kernels/scan_driver38.cu' '8c601e95ae9f0f2cdd1031c99b40c02824e566421342d4f944adb7d31cf1d2bb'
Verify-Sha $PatchPath '370718cd86470225b45fa95aa8440e6f9d7eef569279b76b8a58b4c05f964fbc'
if (Test-Path build) { throw 'Unexpected pre-existing build directory' }
Invoke-Checked python @('scripts/stage_controls.py')
Invoke-Checked python @('experiments/fp8/gen_scan_common32.py')
New-Item -ItemType Directory -Force build/transfer | Out-Null
$base89=@('-O3','-std=c++17','-lineinfo','-cudart','static','-Ibuild/generated','-Ikernels','-gencode','arch=compute_89,code=sm_89')
$defs=@('-DADA_V79_LOCAL=1','-DADA_V80_SIGNED=1','-DADA_V81_DESCENDING=1','-DADA_V82_B_LUT=1','-DADA_V82_B_PACK=1')
Invoke-Checked nvcc @('-O3','-std=c++20','-cudart','static','-gencode','arch=compute_120,code=sm_120','-c','kernels/f780.cu','-o','build/transfer/f780.obj')
Invoke-Checked nvcc ($base89+@('-c','kernels/scan_native38.cu','-o','build/transfer/native38.obj'))
Invoke-Checked git @('restore','--source=HEAD','--worktree','--','kernels')
Verify-Sha 'kernels/scan_driver38.cu' '8c601e95ae9f0f2cdd1031c99b40c02824e566421342d4f944adb7d31cf1d2bb'
Invoke-Checked git @('apply','--check',$PatchPath)
Invoke-Checked git @('apply',$PatchPath)
if ((@(git diff --name-only) -join ',') -ne 'kernels/scan_driver38.cu') { throw 'Candidate scope changed' }
Verify-Sha 'kernels/scan_driver38.cu' '69e419a7e5c78adc87838739ccc9fe8fea4fd3ff3cf79d6c02e60ee3bee3beb1'
& nvcc @base89 @defs -Xptxas=-v -c kernels/scan_driver38.cu -o build/transfer/jfs-driver.obj 2>&1 | ForEach-Object ToString | Tee-Object build/transfer/driver-ptxas.txt
if ($LASTEXITCODE -ne 0) { throw 'Candidate driver failed' }
$log=Get-Content -Raw build/transfer/driver-ptxas.txt
if (([regex]::Matches($log,'0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads')).Count -ne 7) {
  throw 'Driver resource gate differs from the control'
}
$rtz=@('-DADA_A3_RTZ_LOWACC=1')
Invoke-Checked nvcc ($base89+$defs+$rtz+@('-DADA_A3_REPLAY_ALU=1','-c','kernels/scan_fallback38.cu','-o','build/transfer/rtz-fallback.obj'))
Invoke-Checked nvcc ($base89+$defs+$rtz+@('-gencode','arch=compute_120,code=sm_120','-DADA_V91_SCAN_WAIT=1','-c','kernels/scan_dispatch38.cu','-o','build/transfer/rtz-dispatch.obj'))
Invoke-Checked nvprune @('-arch','sm_89','-o','build/transfer/f780-sm89.obj','build/transfer/f780.obj')
Invoke-Checked nvprune @('-arch','sm_89','-o','build/transfer/rtz-dispatch-sm89.obj','build/transfer/rtz-dispatch.obj')
Invoke-Checked nvcc @('-shared','-cudart','static','-gencode','arch=compute_89,code=sm_89','build/transfer/jfs-driver.obj','build/transfer/rtz-dispatch-sm89.obj','build/transfer/rtz-fallback.obj','build/transfer/native38.obj','build/transfer/f780-sm89.obj','-o','build/transfer/fp8-payload.dll')
