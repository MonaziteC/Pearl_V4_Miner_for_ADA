@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
title Pearl Ada - Astra-Cut v5 (R256_EB6 vs CUT / CUT_128B / CUT_256B)
set "ADA_V122_ARM=r256"
if /i "%~1"=="r256" set "ADA_V122_ARM=r256"
if /i "%~1"=="cut" set "ADA_V122_ARM=cut"
if /i "%~1"=="cut128" set "ADA_V122_ARM=cut128"
if /i "%~1"=="cut256" set "ADA_V122_ARM=cut256"
if /i "%~1"=="n9fr" set "ADA_V122_ARM=n9fr"
if not "%~1"=="" if /i not "%~1"=="%ADA_V122_ARM%" goto invalid
set "GPU=0"
set "POOL=prl-test.suprnova.cc:3390"
set "WORKER=4070S-CUT"
set "SECONDS=0"
echo.
echo     Pearl Ada    /    Astra-Cut v5 (Pure-Subtraction and Stall Elimination)    /    GPU %GPU%
echo.
echo     [1] Bench       R256_EB6 / CUT / CUT_128B / CUT_256B (32k Gate + ABBA + 3s Steady)
echo     [2] Mine        Suprnova testnet, %ADA_V122_ARM%, Ctrl+C to stop
echo.
choice /c 12 /n /m "Select [1/2] "
set "MODE=%ERRORLEVEL%"
if not "%MODE%"=="1" if not "%MODE%"=="2" exit /b 1
if not exist "fp8-engine.exe" goto missing
if not exist "fp8-payload.dll" goto missing
fp8-engine.exe --cut-info
if errorlevel 1 goto fail
if "%MODE%"=="1" goto bench
if not exist "Pearl-Ada.exe" goto missing
if not defined PEARL_WALLET goto wallet
echo [Mine] %POOL% / %WORKER% / GPU %GPU% / %ADA_V122_ARM%
echo Press Ctrl+C to stop.
Pearl-Ada.exe --pool %POOL% --worker %WORKER% --gpu %GPU% --seconds %SECONDS%
goto done

:bench
echo [Bench] Running stress/regular 32,000-tile exact gate + ABBA + 3s NVML/Energy steady burst.
fp8-engine.exe --cut-bench %GPU%
:done
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto fail
echo.
echo Finished.
pause
exit /b 0

:invalid
echo Usage: Start.bat [r256 ^| cut ^| cut128 ^| cut256 ^| n9fr]
goto fail
:missing
echo Missing a required file. Extract the entire ZIP to one folder.
goto fail
:wallet
echo Set PEARL_WALLET to your Suprnova testnet address before selecting Mine.
:fail
echo Startup or execution failed. See above for details.
pause
exit /b 1
