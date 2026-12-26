@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
title Pearl Ada - Astra-R240-S64
set "ADA_V122_ARM=s64"
set "GPU=0"
set "POOL=prl-test.suprnova.cc:3390"
set "WORKER=4070S-S64"
set "SECONDS=0"

echo.
echo     Pearl Ada    /    Astra-R240-S64    /    GPU %GPU%
echo.
echo     [1] Bench       Full power, V122 + S64, 6 rounds, no network
echo     [2] Mine        Suprnova testnet, S64, Ctrl+C to stop
echo.
choice /c 12 /n /m "Select [1/2] "
set "MODE=%ERRORLEVEL%"
if not "%MODE%"=="1" if not "%MODE%"=="2" exit /b 1
if not exist "fp8-engine.exe" goto missing
if not exist "fp8-payload.dll" goto missing
fp8-engine.exe --s64-info
if errorlevel 1 goto fail
if "%MODE%"=="1" goto bench
if not exist "Pearl-Ada.exe" goto missing
rem PEARL_WALLET is only needed for mining. Use the testnet payout address.
if not defined PEARL_WALLET goto wallet
echo [Mine] %POOL% / %WORKER% / GPU %GPU% / S64
echo Press Ctrl+C to stop.
Pearl-Ada.exe --pool %POOL% --worker %WORKER% --gpu %GPU% --seconds %SECONDS%
goto done

:bench
echo [Bench] Checking results, then 12 samples per kernel. No pool connection.
fp8-engine.exe --s64-bench %GPU%
:done
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto fail
echo.
echo Finished.
pause
exit /b 0

:missing
echo Missing a required file. Extract the entire ZIP to one folder.
goto fail
:wallet
echo Set PEARL_WALLET to your Suprnova testnet address before selecting Mine.
:fail
echo Startup or execution failed. See above for details.
pause
exit /b 1
