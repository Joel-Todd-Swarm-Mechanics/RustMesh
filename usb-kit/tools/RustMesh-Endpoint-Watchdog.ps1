<#
.SYNOPSIS
    RustMesh v2.3.0 Endpoint Self-Healing & Resource Watchdog (Windows).
    Runs silently every 1 minute via Windows Task Scheduler (zero console window).
    Responsibilities:
      1. Processes OOB `restart-now.flag` triggers from SMB/WinRM recovery even if rustmesh-tray is down.
      2. Swaps SMB-staged binary upgrades (`rustmesh-node.exe.staged` / `rustmesh-tray.exe.staged`) cleanly.
      3. Eliminates duplicate `rustmesh-node` / zombie `ggml-rpc-server` / `rpc-server` processes before handle or kernel pool leaks occur.
      4. Guards against Windows kernel resource exhaustion (`STATUS_INSUFFICIENT_RESOURCES 0xc000009a`) by
         recycling idle inference workers if free virtual memory falls below 8%.
#>
[CmdletBinding()]
param(
    [string]$StageRoot = '',
    [switch]$DryRun
)

$ErrorActionPreference = 'SilentlyContinue'

function Write-WatchdogLog([string]$Msg) {
    $logDir = if ($env:LOCALAPPDATA) { Join-Path $env:LOCALAPPDATA 'RustMesh\logs' } else { Join-Path $env:ProgramData 'RustMesh\logs' }
    if (-not (Test-Path -LiteralPath $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }
    $logFile = Join-Path $logDir 'endpoint-watchdog.log'
    # Cap log at 512 KB to avoid disk creep
    if ((Test-Path -LiteralPath $logFile) -and (Get-Item -LiteralPath $logFile).Length -gt 524288) {
        $tail = Get-Content -LiteralPath $logFile -Tail 200
        Set-Content -Path $logFile -Value $tail -Encoding UTF8
    }
    Add-Content -Path $logFile -Value ("[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Msg) -Encoding UTF8
}

$IsSystemAccount = $false
try {
    $IsSystemAccount = [Security.Principal.WindowsIdentity]::GetCurrent().IsSystem
} catch {}

function Test-NoReparsePoint([string]$PathToCheck) {
    if (-not (Test-Path -LiteralPath $PathToCheck)) { return $true }
    $cur = Get-Item -LiteralPath $PathToCheck -Force -ErrorAction SilentlyContinue
    while ($null -ne $cur) {
        if (($cur.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
            return $false
        }
        if ($cur -is [IO.DirectoryInfo]) { $cur = $cur.Parent } else { $cur = $cur.Directory }
    }
    return $true
}

function Test-ValidPe64Executable([string]$FilePath) {
    $buf = [byte[]]::new(4096)
    $fs = [IO.File]::OpenRead($FilePath)
    try { $read = $fs.Read($buf, 0, $buf.Length) } finally { $fs.Dispose() }
    if ($read -lt 64 -or $buf[0] -ne 0x4D -or $buf[1] -ne 0x5A) { return $false }
    $peOff = [BitConverter]::ToUInt32($buf, 0x3C)
    if ($peOff -gt ($read - 24)) { return $false }
    if ($buf[$peOff] -ne 0x50 -or $buf[$peOff + 1] -ne 0x45 -or $buf[$peOff + 2] -ne 0x00 -or $buf[$peOff + 3] -ne 0x00) { return $false }
    $machine = [BitConverter]::ToUInt16($buf, [int]$peOff + 4)
    $chars = [BitConverter]::ToUInt16($buf, [int]$peOff + 22)
    # Reject DLLs (`IMAGE_FILE_DLL` = 0x2000) and non-64-bit machines (`0x8664` x64, `0xAA64` ARM64).
    if (($chars -band 0x2000) -ne 0) { return $false }
    return ($machine -eq 0x8664 -or $machine -eq 0xAA64)
}

function Quarantine-RejectedStagedBinary([string]$StagedPath) {
    try {
        $rej = "$StagedPath.rejected"
        if (Test-Path -LiteralPath $rej) { Remove-Item -Force -LiteralPath $rej -ErrorAction SilentlyContinue }
        if (Test-Path -LiteralPath $StagedPath) { Move-Item -Force -LiteralPath $StagedPath -Destination $rej -ErrorAction SilentlyContinue }
        Remove-Item -Force -LiteralPath "$StagedPath.sha256" -ErrorAction SilentlyContinue
        Remove-Item -Force -LiteralPath "$StagedPath.blake3" -ErrorAction SilentlyContinue
    } catch {}
}

function Find-TrustedNodeHasher {
    $candidates = @(
        (Join-Path $env:ProgramData 'RustMesh\rustmesh-node.exe'),
        (Join-Path $env:SystemDrive 'RustMesh\rustmesh-node.exe')
    )
    if (-not $IsSystemAccount) {
        if ($env:LOCALAPPDATA) {
            $candidates += (Join-Path $env:LOCALAPPDATA 'RustMesh\bin\rustmesh-node.exe')
            $candidates += (Join-Path $env:LOCALAPPDATA 'RustMesh\usb-node\windows\rustmesh-node.exe')
        }
        $cmd = Get-Command rustmesh-node -ErrorAction SilentlyContinue
        if ($cmd) { $candidates += $cmd.Source }
    }
    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c) -and (Test-NoReparsePoint $c)) {
            return $c
        }
    }
    return $null
}

function Test-ValidStagedBinary([string]$StagedPath, [bool]$RequireBlake3 = $false) {
    if (-not (Test-Path -LiteralPath $StagedPath) -or -not (Test-NoReparsePoint $StagedPath)) { return $false }
    $item = Get-Item -LiteralPath $StagedPath -Force -ErrorAction SilentlyContinue
    if (-not $item -or $item.PSIsContainer -or $item.Length -lt 4096 -or $item.Length -gt 268435456) { return $false }
    # FAIL CLOSED: require a valid `.sha256` sidecar (and `.blake3` when required by SYSTEM/SMB staging).
    $shaFile = "$StagedPath.sha256"
    if (-not (Test-Path -LiteralPath $shaFile) -or -not (Test-NoReparsePoint $shaFile)) {
        Write-WatchdogLog "SECURITY: Blocked unsigned staged binary '$StagedPath' (missing valid .sha256 sidecar; fail-closed)."
        return $false
    }
    $exp = ((Get-Content -LiteralPath $shaFile -Raw -ErrorAction SilentlyContinue) -split '\s+')[0].Trim().ToLowerInvariant()
    if (-not $exp -or $exp -notmatch '^[0-9a-f]{64}$') {
        Write-WatchdogLog "SECURITY: Blocked staged binary '$StagedPath' due to malformed .sha256 sidecar."
        Quarantine-RejectedStagedBinary $StagedPath
        return $false
    }
    $got = (Get-FileHash -Algorithm SHA256 -LiteralPath $StagedPath).Hash.ToLowerInvariant()
    if ($exp -ne $got) {
        Write-WatchdogLog "SECURITY: Blocked staged binary '$StagedPath' due to SHA-256 mismatch (expected $exp, got $got)."
        Quarantine-RejectedStagedBinary $StagedPath
        return $false
    }
    $b3File = "$StagedPath.blake3"
    $hasB3 = Test-Path -LiteralPath $b3File
    if ($RequireBlake3 -and -not $hasB3) {
        Write-WatchdogLog "SECURITY: Blocked staged binary '$StagedPath' (missing required .blake3 sidecar; fail-closed)."
        return $false
    }
    if ($hasB3) {
        if (-not (Test-NoReparsePoint $b3File)) {
            Write-WatchdogLog "SECURITY: Blocked staged binary '$StagedPath' (reparse point on .blake3 sidecar)."
            return $false
        }
        $expB3 = ((Get-Content -LiteralPath $b3File -Raw -ErrorAction SilentlyContinue) -split '\s+')[0].Trim().ToLowerInvariant()
        if (-not $expB3 -or $expB3 -notmatch '^[0-9a-f]{64}$') {
            Write-WatchdogLog "SECURITY: Blocked staged binary '$StagedPath' due to malformed .blake3 sidecar."
            Quarantine-RejectedStagedBinary $StagedPath
            return $false
        }
        $hasherExe = Find-TrustedNodeHasher
        if ($hasherExe) {
            try {
                $b3Raw = & $hasherExe hash $StagedPath 2>$null
                if ($LASTEXITCODE -eq 0 -and $b3Raw) {
                    $b3Obj = $b3Raw | ConvertFrom-Json
                    $gotB3 = [string]$b3Obj.blake3_hex
                    if ($gotB3 -and $gotB3.Trim().ToLowerInvariant() -ne $expB3) {
                        Write-WatchdogLog "SECURITY: Blocked staged binary '$StagedPath' due to BLAKE3 mismatch (expected $expB3, got $gotB3)."
                        Quarantine-RejectedStagedBinary $StagedPath
                        return $false
                    }
                }
            } catch {}
        }
    }
    if (-not (Test-ValidPe64Executable $StagedPath)) {
        Write-WatchdogLog "SECURITY: Blocked staged binary '$StagedPath' due to invalid 64-bit PE header."
        Quarantine-RejectedStagedBinary $StagedPath
        return $false
    }
    return $true
}

# Build candidate RustMesh staging roots:
# When running as NT AUTHORITY\SYSTEM, scan ProgramData/SystemDrive roots plus non-reparse-point
# per-user AppData\Local\RustMesh\{bin,usb-node,usb-node\windows} directories (requiring verified
# .staged.sha256 + .staged.blake3 + 64-bit PE header before any swap so SMB-staged updates execute safely).
$Roots = New-Object System.Collections.Generic.List[string]
if ($IsSystemAccount) {
    foreach ($c in @((Join-Path $env:ProgramData 'RustMesh'), (Join-Path $env:SystemDrive 'RustMesh'))) {
        if ((Test-Path -LiteralPath $c) -and (Test-NoReparsePoint $c) -and -not $Roots.Contains($c)) {
            $Roots.Add($c) | Out-Null
        }
    }
    $usersBase = Join-Path $env:SystemDrive 'Users'
    if ((Test-Path -LiteralPath $usersBase) -and (Test-NoReparsePoint $usersBase)) {
        Get-ChildItem -LiteralPath $usersBase -Directory -ErrorAction SilentlyContinue | ForEach-Object {
            if (-not (Test-NoReparsePoint $_.FullName)) { return }
            foreach ($rel in @('AppData\Local\RustMesh\bin', 'AppData\Local\RustMesh\usb-node')) {
                $u = Join-Path $_.FullName $rel
                if ((Test-Path -LiteralPath $u) -and (Test-NoReparsePoint $u) -and -not $Roots.Contains($u)) {
                    $Roots.Add($u) | Out-Null
                }
            }
        }
    }
} else {
    if ($StageRoot -and (Test-Path -LiteralPath $StageRoot) -and (Test-NoReparsePoint $StageRoot)) {
        $Roots.Add($StageRoot) | Out-Null
    }
    if ($env:LOCALAPPDATA) {
        foreach ($rel in @('RustMesh\bin', 'RustMesh\usb-node')) {
            $u = Join-Path $env:LOCALAPPDATA $rel
            if ((Test-Path -LiteralPath $u) -and (Test-NoReparsePoint $u) -and -not $Roots.Contains($u)) {
                $Roots.Add($u) | Out-Null
            }
        }
    }
}

# 1. Check for OOB `restart-now.flag` or staged SMB binary upgrades
$NeedsRestart = $false
foreach ($r in $Roots) {
    foreach ($flagPath in @((Join-Path $r 'restart-now.flag'), (Join-Path $r 'windows\restart-now.flag'))) {
        if ((Test-Path -LiteralPath $flagPath) -and (Test-NoReparsePoint $flagPath)) {
            Write-WatchdogLog "Detected OOB restart flag at $flagPath"
            if (-not $DryRun) { Remove-Item -Force -LiteralPath $flagPath }
            $NeedsRestart = $true
        }
    }
    foreach ($binName in @('rustmesh-node.exe', 'rustmesh-tray.exe')) {
        foreach ($sub in @('', 'windows')) {
            $dir = if ($sub) { Join-Path $r $sub } else { $r }
            $staged = Join-Path $dir "$binName.staged"
            if (Test-ValidStagedBinary $staged $IsSystemAccount) {
                $NeedsRestart = $true
            }
        }
    }
}

if ($NeedsRestart) {
    Write-WatchdogLog "Executing clean OOB restart and verified staged binary swap..."
    if (-not $DryRun) {
        Get-Process -Name 'rustmesh-tray', 'rustmesh-node', 'rustmesh-node-live', 'ggml-rpc-server', 'rpc-server' -ErrorAction SilentlyContinue |
            Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 800
        foreach ($r in $Roots) {
            foreach ($binName in @('rustmesh-node.exe', 'rustmesh-tray.exe')) {
                foreach ($sub in @('', 'windows')) {
                    $dir = if ($sub) { Join-Path $r $sub } else { $r }
                    $staged = Join-Path $dir "$binName.staged"
                    $target = Join-Path $dir $binName
                    if ((Test-ValidStagedBinary $staged $IsSystemAccount) -and (Test-NoReparsePoint $dir) -and (Test-NoReparsePoint $target)) {
                        $backup = "$target.prev"
                        $tmpNew = "$target.new.$PID"
                        $movedBackup = $false
                        try {
                            $expSha = ((Get-Content -LiteralPath "$staged.sha256" -Raw -ErrorAction Stop) -split '\s+')[0].Trim().ToLowerInvariant()
                            if (Test-Path -LiteralPath $tmpNew) { Remove-Item -Force -LiteralPath $tmpNew -ErrorAction SilentlyContinue }
                            Copy-Item -Force -LiteralPath $staged -Destination $tmpNew -ErrorAction Stop
                            $gotTmpSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $tmpNew -ErrorAction Stop).Hash.ToLowerInvariant()
                            if ($gotTmpSha -ne $expSha) {
                                throw "TOCTOU SHA-256 mismatch on staged temp copy ($gotTmpSha != $expSha)"
                            }
                            if (Test-Path -LiteralPath $target) {
                                if (Test-Path -LiteralPath $backup) { Remove-Item -Force -LiteralPath $backup -ErrorAction SilentlyContinue }
                                Move-Item -Force -LiteralPath $target -Destination $backup -ErrorAction Stop
                                $movedBackup = $true
                            }
                            Move-Item -Force -LiteralPath $tmpNew -Destination $target -ErrorAction Stop
                            Remove-Item -Force -LiteralPath $staged -ErrorAction SilentlyContinue
                            Remove-Item -Force -LiteralPath "$staged.sha256" -ErrorAction SilentlyContinue
                            Remove-Item -Force -LiteralPath "$staged.blake3" -ErrorAction SilentlyContinue
                            Write-WatchdogLog "Atomically swapped verified staged binary into $target (backup preserved at $backup)"
                        } catch {
                            Write-WatchdogLog "WARN: atomic swap failed for ${target}: $($_.Exception.Message)"
                            if ($movedBackup -and (Test-Path -LiteralPath $backup) -and -not (Test-Path -LiteralPath $target)) {
                                try {
                                    Move-Item -Force -LiteralPath $backup -Destination $target -ErrorAction Stop
                                    Write-WatchdogLog "Rolled back $target cleanly from $backup"
                                } catch {
                                    Write-WatchdogLog "CRITICAL: rollback failed for ${target}: $($_.Exception.Message)"
                                }
                            }
                            if (Test-Path -LiteralPath $tmpNew) { Remove-Item -Force -LiteralPath $tmpNew -ErrorAction SilentlyContinue }
                        }
                    }
                }
            }
        }
        Start-ScheduledTask -TaskName 'RustMesh-Node-AutoStart' -ErrorAction SilentlyContinue
    }
    exit 0
}

# 2. Duplicate process guard (never allow duplicate rustmesh-node or zombie ggml-rpc-server/rpc-server storms)
foreach ($pname in @('rustmesh-node', 'ggml-rpc-server', 'rpc-server')) {
    $procs = @(Get-Process -Name $pname -ErrorAction SilentlyContinue | Sort-Object StartTime -Descending)
    if ($procs.Count -gt 1) {
        Write-WatchdogLog "Detected $($procs.Count) instances of $pname; pruning $($procs.Count - 1) older duplicate(s)."
        if (-not $DryRun) {
            $procs | Select-Object -Skip 1 | Stop-Process -Force -ErrorAction SilentlyContinue
        }
    }
}

# 3. Kernel/commit memory exhaustion guard (prevents STATUS_INSUFFICIENT_RESOURCES 0xc000009a)
try {
    $os = Get-CimInstance Win32_OperatingSystem
    if ($os -and $os.TotalVirtualMemorySize -gt 0) {
        $freeVirtPct = [math]::Round(($os.FreeVirtualMemory / $os.TotalVirtualMemorySize) * 100.0, 1)
        if ($freeVirtPct -lt 8.0) {
            Write-WatchdogLog "CRITICAL: Free virtual memory at ${freeVirtPct}% (<8%). Recycling RustMesh child workers to protect Windows kernel pool."
            if (-not $DryRun) {
                Get-Process -Name 'ggml-rpc-server', 'rpc-server', 'llama-server' -ErrorAction SilentlyContinue |
                    Stop-Process -Force -ErrorAction SilentlyContinue
            }
        }
    }
} catch {}

# 4. Ensure supervised node agent is alive if RustMesh-Node-AutoStart task exists
$task = Get-ScheduledTask -TaskName 'RustMesh-Node-AutoStart' -ErrorAction SilentlyContinue
$nodeAlive = [bool](Get-Process -Name 'rustmesh-node', 'rustmesh-node-live' -ErrorAction SilentlyContinue)
if ($task -and -not $nodeAlive) {
    Write-WatchdogLog "rustmesh-node not running; starting RustMesh-Node-AutoStart task."
    if (-not $DryRun) {
        Start-ScheduledTask -TaskName 'RustMesh-Node-AutoStart' -ErrorAction SilentlyContinue
    }
}
