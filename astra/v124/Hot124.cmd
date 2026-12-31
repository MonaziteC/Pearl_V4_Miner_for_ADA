@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "ASTRA124_HOT=1"
set "ADA_ASTRA_ARM=control"
echo 60s warmup + ten 30s windows. Keep miner closed. Output in Hot124.log.
powershell -NoProfile -Command "& .\fp8-engine.exe --v122-bench 0 2>&1 | Tee-Object -FilePath Hot124.log; exit $LASTEXITCODE"
set "rc=%errorlevel%"
echo Exit code %rc%. Return Hot124.log.
popd
pause
exit /b %rc%
