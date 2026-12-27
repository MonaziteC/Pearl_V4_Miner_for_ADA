@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
title Pearl Ada - Astra-R240-N9
set "ADA_V122_ARM=n9f"
if /i "%~1"=="eb6" set "ADA_V122_ARM=eb6"
if /i "%~1"=="n9" set "ADA_V122_ARM=n9"
if /i "%~1"=="n9f" set "ADA_V122_ARM=n9f"
if not "%~1"=="" if /i not "%~1"=="%ADA_V122_ARM%" goto invalid
set "GPU=0"
set "POOL=prl-test.suprnova.cc:3390"
set "WORKER=4070S-N9"
set "SECONDS=0"
echo.
echo     Pearl Ada    /    Astra-R240-N9    /    GPU %GPU%
echo.
echo     [1] Bench       EB6 / N9 / N9F, 6 rounds, no network
echo     [2] Mine        Suprnova testnet, %ADA_V122_ARM%, Ctrl+C to stop
echo.
choice /c 12 /n /m "Select [1/2] "
set "MODE=%ERRORLEVEL%"
if not "%MODE%"=="1" if not "%MODE%"=="2" exit /b 1
if not exist "fp8-engine.exe" goto missing
if not exist "fp8-payload.dll" goto missing
fp8-engine.exe --n9-info
if errorlevel 1 goto fail
if "%MODE%"=="1" goto bench
if not exist "Pearl-Ada.exe" goto missing
if not defined PEARL_WALLET goto wallet
echo [Mine] %POOL% / %WORKER% / GPU %GPU% / %ADA_V122_ARM%
echo Press Ctrl+C to stop.
Pearl-Ada.exe --pool %POOL% --worker %WORKER% --gpu %GPU% --seconds %SECONDS%
goto done

:bench
echo [Bench] Checking stress and regular inputs. 12 samples per kernel.
fp8-engine.exe --n9-bench %GPU%
:done
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto fail
echo.
echo Finished.
pause
exit /b 0

:invalid
echo Usage: Start.bat [n9f ^| n9 ^| eb6]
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
