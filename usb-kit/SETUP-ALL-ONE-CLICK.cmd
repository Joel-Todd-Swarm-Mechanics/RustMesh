@echo off
setlocal
title RustMesh v2.3.0 Universal One-Click Setup

set "SCRIPT_PATH=%~dp0Setup-Host-Admin-And-RustMesh.ps1"
if not exist "%SCRIPT_PATH%" (
    echo ERROR: Missing "%SCRIPT_PATH%"
    pause
    exit /b 1
)

set "PS_HOST=powershell.exe"
where pwsh >nul 2>nul
if %ERRORLEVEL%==0 set "PS_HOST=pwsh.exe"

net session >nul 2>&1
if %errorlevel% equ 0 (
    "%PS_HOST%" -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_PATH%" %*
    set "EXIT_CODE=%ERRORLEVEL%"
    echo.
    echo Setup finished with exit code %EXIT_CODE%.
    pause
    exit /b %EXIT_CODE%
)

echo Requesting Administrator approval...
set "RM_SETUP_PS1=%SCRIPT_PATH%"
set "RM_SETUP_HOST=%PS_HOST%"
set "RM_SETUP_ARGS=%*"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$q=[char]34; $argStr='-NoProfile -ExecutionPolicy Bypass -NoExit -File ' + $q + $env:RM_SETUP_PS1 + $q; if (-not [string]::IsNullOrWhiteSpace($env:RM_SETUP_ARGS)) { $argStr += ' ' + $env:RM_SETUP_ARGS }; Start-Process -FilePath $env:RM_SETUP_HOST -Verb RunAs -ArgumentList $argStr"
if %errorlevel% neq 0 (
    echo.
    echo Elevation failed or was cancelled. Right-click SETUP-ALL-ONE-CLICK.cmd and choose 'Run as administrator'.
    pause
    exit /b 1
)
exit /b 0
