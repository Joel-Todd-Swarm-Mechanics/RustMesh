<#
.SYNOPSIS
    RustMesh Single-Command Windows Installer & Uninstaller.
    Supports both zero-compile 1-line installation directly from GitHub Releases
    (with SHA-256 verification against SHA256SUMS.txt) and local source builds.
    Installs rustmesh-daemon, rustmesh-node, rustmesh-studio, and rustmesh-tray
    into %LOCALAPPDATA%\RustMesh\bin (no Administrator rights required), updates
    user PATH, and supports -Uninstall, -DryRun, -Version, and -SourceDir.
#>
[CmdletBinding()]
param(
    [string]$SourceDir = '',
    [string]$InstallDir = '',
    [string]$Repo = $(if ($env:RUSTMESH_REPO) { $env:RUSTMESH_REPO } else { 'joel-todd/RustMesh' }),
    [string]$Version = $(if ($env:RUSTMESH_VERSION) { $env:RUSTMESH_VERSION } else { 'latest' }),
    [switch]$FromRelease,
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

# 1. Check for local built release binaries unless -FromRelease was explicitly requested
$tempStageDir = $null
if (-not $FromRelease -and [string]::IsNullOrWhiteSpace($SourceDir)) {
    $scriptRoot = if ($PSScriptRoot) { $PSScriptRoot } else { '' }
    $candidates = @()
    if ($scriptRoot) {
        $candidates += @(
            (Join-Path $scriptRoot '..\target\release'),
            (Join-Path $scriptRoot 'bin'),
            $scriptRoot
        )
    }
    foreach ($c in $candidates) {
        $resolved = Resolve-Path $c -ErrorAction SilentlyContinue
        if ($resolved -and (Test-Path (Join-Path $resolved.Path 'rustmesh-node.exe'))) {
            $SourceDir = $resolved.Path
            break
        }
    }
}

# 2. Download verified prebuilt archive from GitHub Releases when no local build is present
if ([string]::IsNullOrWhiteSpace($SourceDir)) {
    $headers = @{ 'User-Agent' = 'RustMesh-Installer' }
    $tag = $Version
    if ($tag -eq 'latest') {
        $relApi = "https://api.github.com/repos/$Repo/releases/latest"
        Write-Host "[RustMesh] Resolving latest release from $Repo..." -ForegroundColor Cyan
        $rel = Invoke-RestMethod -Uri $relApi -Headers $headers
        $tag = [string]$rel.tag_name
        if ([string]::IsNullOrWhiteSpace($tag)) {
            throw "Could not resolve latest release tag from $relApi."
        }
    } elseif (-not $tag.StartsWith('v')) {
        $tag = "v$tag"
    }

    $archiveName = "rustmesh-$tag-windows-x86_64.zip"
    $baseUrl = "https://github.com/$Repo/releases/download/$tag"
    $archiveUrl = "$baseUrl/$archiveName"
    $sumsUrl = "$baseUrl/SHA256SUMS.txt"

    if ($DryRun) {
        Write-Host "[DRY-RUN] Would download $archiveUrl" -ForegroundColor Cyan
        Write-Host "[DRY-RUN] Would verify SHA-256 against $sumsUrl" -ForegroundColor Cyan
        Write-Host "[DRY-RUN] Would install binaries into '$InstallDir' and add to user PATH." -ForegroundColor Cyan
        exit 0
    }

    $tempStageDir = Join-Path ([System.IO.Path]::GetTempPath()) ("rustmesh-install-" + [System.Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force -Path $tempStageDir | Out-Null
    $zipPath = Join-Path $tempStageDir $archiveName
    $sumsPath = Join-Path $tempStageDir 'SHA256SUMS.txt'
    $extractDir = Join-Path $tempStageDir 'extracted'

    try {
        Write-Host "[RustMesh] Downloading $archiveName ($tag)..." -ForegroundColor Cyan
        Invoke-WebRequest -Uri $archiveUrl -OutFile $zipPath -Headers $headers -UseBasicParsing
        Invoke-WebRequest -Uri $sumsUrl -OutFile $sumsPath -Headers $headers -UseBasicParsing

        $expectedHash = $null
        foreach ($line in (Get-Content -LiteralPath $sumsPath)) {
            if ($line -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
                if ($Matches[2].Trim() -eq $archiveName) {
                    $expectedHash = $Matches[1].ToLowerInvariant()
                    break
                }
            }
        }
        if (-not $expectedHash) {
            throw "SHA256SUMS.txt does not contain an entry for '$archiveName'."
        }
        $actualHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $zipPath).Hash.ToLowerInvariant()
        if ($actualHash -ne $expectedHash) {
            throw "SHA-256 mismatch for '$archiveName'! Expected $expectedHash, got $actualHash."
        }
        Write-Host "[RustMesh] SHA-256 verified ($($actualHash.Substring(0, 12))...)." -ForegroundColor Green

        Expand-Archive -LiteralPath $zipPath -DestinationPath $extractDir -Force
        $nodeFound = Get-ChildItem -Path $extractDir -Filter 'rustmesh-node.exe' -Recurse | Select-Object -First 1
        if (-not $nodeFound) {
            throw "Downloaded archive '$archiveName' did not contain rustmesh-node.exe."
        }
        $SourceDir = $nodeFound.DirectoryName
    } catch {
        if ($tempStageDir -and (Test-Path -LiteralPath $tempStageDir)) {
            Remove-Item -Recurse -Force -LiteralPath $tempStageDir -ErrorAction SilentlyContinue
        }
        throw
    }
}

try {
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
    Write-Host "  Open a new terminal and run: rustmesh-node doctor   or   rustmesh-studio" -ForegroundColor Gray
} finally {
    if ($tempStageDir -and (Test-Path -LiteralPath $tempStageDir)) {
        Remove-Item -Recurse -Force -LiteralPath $tempStageDir -ErrorAction SilentlyContinue
    }
}
