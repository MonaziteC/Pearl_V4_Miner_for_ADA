@echo off
setlocal
cd /d "%~dp0"
echo [Astra-HMMA Phase-1] Hardware Proof + Warp Telemetry + SM89 Compute Microbenchmark
.\Astra-HMMA-bench.exe 2>&1
if errorlevel 1 (
    echo [ERROR] Astra-HMMA-bench.exe exited with code %ERRORLEVEL%
)
echo.
pause
