@echo off
setlocal
title RustMesh v2.3.0 Compute Node (Plug-and-Play USB)
cd /d "%~dp0"

echo ============================================================
echo   RUSTMESH v2.3.0 COMPUTE NODE - PLUG-AND-PLAY LAUNCHER
echo ============================================================
echo.

where pwsh >nul 2>nul
if %ERRORLEVEL%==0 (
    pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0Join-RustMesh.ps1" %*
) else (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Join-RustMesh.ps1" %*
)

set EXIT_CODE=%ERRORLEVEL%
echo.
if not %EXIT_CODE%==0 (
    echo [RustMesh] Exited with code %EXIT_CODE%. Press any key to close.
    pause >nul
)
exit /b %EXIT_CODE%
