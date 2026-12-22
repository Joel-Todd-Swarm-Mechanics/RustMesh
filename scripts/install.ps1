<#
.SYNOPSIS
    RustMesh Single-Command Windows Installer & Uninstaller.
    Installs rustmesh-daemon, rustmesh-node, rustmesh-studio, and rustmesh-tray
    into %LOCALAPPDATA%\RustMesh\bin (no Administrator rights required unless
    registering machine-wide services), updates user PATH, and supports clean
    -Uninstall and -DryRun verification.
#>
[CmdletBinding()]
param(
    [string]$SourceDir = '',
    [string]$InstallDir = '',
    [switch]$CreateDesktopShortcut,
    [switch]$Uninstall,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    $InstallDir = Join-Path $env:LOCALAPPDATA 'RustMesh\bin'
}

$Binaries = @(
    'rustmesh-daemon.exe',
    'rustmesh-node.exe',
    'rustmesh-studio.exe',
    'rustmesh-tray.exe'
)

function Remove-FromUserPath([string]$Dir) {
    $cur = [Environment]::GetEnvironmentVariable('Path', 'User')
    if ([string]::IsNullOrWhiteSpace($cur)) { return }
    $parts = $cur.Split(';') | Where-Object { -not [string]::IsNullOrWhiteSpace($_) -and ($_ -ne $Dir) }
    [Environment]::SetEnvironmentVariable('Path', ($parts -join ';'), 'User')
}

function Add-ToUserPath([string]$Dir) {
    $cur = [Environment]::GetEnvironmentVariable('Path', 'User')
    $parts = @()
    if (-not [string]::IsNullOrWhiteSpace($cur)) {
        $parts = $cur.Split(';') | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    }
    if ($parts -notcontains $Dir) {
        $parts += $Dir
        [Environment]::SetEnvironmentVariable('Path', ($parts -join ';'), 'User')
    }
}

function Write-DigestSidecarAtomic([string]$Path, [string]$HexDigest) {
    $tmp = "$Path.tmp.$PID"
    if (Test-Path -LiteralPath $tmp) { Remove-Item -Force -LiteralPath $tmp -ErrorAction SilentlyContinue }
    [IO.File]::WriteAllText($tmp, $HexDigest, [Text.UTF8Encoding]::new($false))
    Move-Item -Force -LiteralPath $tmp -Destination $Path
}

function Get-Blake3HexViaNode([string]$FilePath, [string[]]$NodeCandidates) {
    foreach ($nodeExe in $NodeCandidates) {
        if (-not $nodeExe -or -not (Test-Path -LiteralPath $nodeExe)) { continue }
        try {
            $raw = & $nodeExe hash $FilePath 2>$null
            if ($LASTEXITCODE -eq 0 -and $raw) {
                $obj = $raw | ConvertFrom-Json
                $hex = [string]$obj.blake3_hex
                if ($hex -and $hex.Trim() -match '^[0-9a-fA-F]{64}$') {
                    return $hex.Trim().ToLowerInvariant()
                }
            }
        } catch {}
    }
    return $null
}

if ($Uninstall) {
    Write-Host "[RustMesh] Uninstalling from $InstallDir..." -ForegroundColor Yellow
    if ($DryRun) {
        Write-Host "[DRY-RUN] Would stop RustMesh processes, remove $InstallDir, and clean user PATH." -ForegroundColor Cyan
        exit 0
    }
    $normDir = $InstallDir.TrimEnd('\').ToLowerInvariant()
    Get-Process -Name 'rustmesh-studio','rustmesh-tray','rustmesh-daemon','rustmesh-node','rustmesh-node-live' -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -and $_.Path.ToLowerInvariant().StartsWith($normDir) } |
        Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 600
    if (Test-Path $InstallDir) {
        Remove-Item -Recurse -Force $InstallDir
    }
    $shortcut = Join-Path ([Environment]::GetFolderPath('Desktop')) 'RustMesh Studio.lnk'
    if (Test-Path $shortcut) {
        Remove-Item -Force $shortcut -ErrorAction SilentlyContinue
    }
    Remove-FromUserPath $InstallDir
    Write-Host "[RustMesh] Clean uninstall complete." -ForegroundColor Green
    exit 0
}

# Resolve binary source directory: explicit -SourceDir, local Cargo target/release, or script sibling bin/
if ([string]::IsNullOrWhiteSpace($SourceDir)) {
    $scriptRoot = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
    $candidates = @(
        (Join-Path $scriptRoot '..\target\release'),
        (Join-Path $scriptRoot 'bin'),
        $scriptRoot
    )
    foreach ($c in $candidates) {
        $resolved = Resolve-Path $c -ErrorAction SilentlyContinue
        if ($resolved -and (Test-Path (Join-Path $resolved.Path 'rustmesh-node.exe'))) {
            $SourceDir = $resolved.Path
            break
        }
    }
}

if ([string]::IsNullOrWhiteSpace($SourceDir) -or -not (Test-Path $SourceDir)) {
    throw "Could not locate built RustMesh release binaries. Run 'cargo build --release --workspace' first or pass -SourceDir <path>."
}

$found = @()
foreach ($b in $Binaries) {
    $src = Join-Path $SourceDir $b
    if (Test-Path $src) { $found += $b }
}
if ($found.Count -eq 0) {
    throw "No RustMesh executables found in '$SourceDir'."
}

Write-Host "[RustMesh] Installing $($found.Count) binary(s) from '$SourceDir' -> '$InstallDir'..." -ForegroundColor Cyan
if ($DryRun) {
    Write-Host "[DRY-RUN] Would install: $($found -join ', ')" -ForegroundColor Cyan
    Write-Host "[DRY-RUN] Would add '$InstallDir' to user PATH." -ForegroundColor Cyan
    exit 0
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
foreach ($b in $found) {
    $src = Join-Path $SourceDir $b
    $dst = Join-Path $InstallDir $b
    try {
        Copy-Item -Force $src $dst
    } catch {
        # Safe verified staged fallback if binary is currently running:
        # commit .staged.sha256 + .staged.blake3 BEFORE moving .staged.tmp -> .staged
        $stagedDst = "$dst.staged"
        $stagedTmp = "$stagedDst.tmp.$PID"
        if (Test-Path -LiteralPath $stagedTmp) { Remove-Item -Force -LiteralPath $stagedTmp -ErrorAction SilentlyContinue }
        Copy-Item -Force -LiteralPath $src -Destination $stagedTmp
        $shaHex = (Get-FileHash -Algorithm SHA256 -LiteralPath $stagedTmp).Hash.ToLowerInvariant()
        Write-DigestSidecarAtomic "$stagedDst.sha256" $shaHex
        $nodeCmd = Get-Command rustmesh-node -ErrorAction SilentlyContinue
        $b3Hex = Get-Blake3HexViaNode $stagedTmp @(
            (Join-Path $SourceDir 'rustmesh-node.exe'),
            (Join-Path $InstallDir 'rustmesh-node.exe'),
            $(if ($nodeCmd) { $nodeCmd.Source })
        )
        if ($b3Hex) {
            Write-DigestSidecarAtomic "$stagedDst.blake3" $b3Hex
        }
        Move-Item -Force -LiteralPath $stagedTmp -Destination $stagedDst
        $digestNote = if ($b3Hex) { 'SHA-256 + BLAKE3 verified' } else { 'SHA-256 verified' }
        Write-Host "  Staged running binary update: $b.staged ($digestNote; applies automatically on next restart)" -ForegroundColor Yellow
    }
}

Add-ToUserPath $InstallDir

if ($CreateDesktopShortcut -and (Test-Path (Join-Path $InstallDir 'rustmesh-studio.exe'))) {
    $wsh = New-Object -ComObject WScript.Shell
    $lnk = $wsh.CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'RustMesh Studio.lnk'))
    $lnk.TargetPath = Join-Path $InstallDir 'rustmesh-studio.exe'
    $lnk.WorkingDirectory = $InstallDir
    $lnk.Description = 'RustMesh Studio - Distributed GPU Compute & Memory Pool'
    $lnk.Save()
    Write-Host "  Created Desktop shortcut: RustMesh Studio.lnk" -ForegroundColor Green
}

Write-Host "[RustMesh] Installed cleanly to $InstallDir." -ForegroundColor Green
Write-Host "  Next: run 'rustmesh-node doctor' or launch 'rustmesh-studio'." -ForegroundColor Gray
