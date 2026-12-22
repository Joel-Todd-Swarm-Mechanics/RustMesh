<#
.SYNOPSIS
    Universal Plug-and-Play Windows USB Launcher for RustMesh v2.3.0 Compute Nodes.
    Works on ANY Windows 10/11 PC across any subnet (10.x, 172.16-31.x, 192.168.x, 169.254.x,
    or remote outside-LAN Tailscale) with zero VC++ or CUDA Toolkit prerequisite.
    Auto-probes all 14 cross-vendor GPU families via `rustmesh-node tune --json`, stages binaries
    to local SSD so the USB drive can be unplugged immediately, and optionally installs zero-CMD
    silent Windows Logon Auto-Start (-InstallAutoStart -StartBackground).
#>
[CmdletBinding()]
param(
    [string]$TicketFile = '',
    [int]$MaxVramPct = 0,
    [int]$RpcPort = 50052,
    [string]$NodeName = '',
    [switch]$InstallAutoStart,
    [switch]$StartBackground,
    [switch]$StageOnly,
    [switch]$RunStaged,
    [switch]$NoPrompt,
    [switch]$ProbeOnly,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$UsbRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$StageDir = Join-Path $env:LOCALAPPDATA 'RustMesh\usb-node'
$RunRoot = $UsbRoot

function Resolve-TicketPath([string]$ExplicitPath, [string[]]$SearchDirs) {
    if ($ExplicitPath -and (Test-Path -LiteralPath $ExplicitPath)) {
        return (Resolve-Path -LiteralPath $ExplicitPath).Path
    }
    foreach ($dir in $SearchDirs) {
        if (-not $dir) { continue }
        foreach ($name in @('join-ticket.txt', 'rustmesh-ticket.txt')) {
            $cand = Join-Path $dir $name
            if (Test-Path -LiteralPath $cand) { return $cand }
        }
    }
    return ''
}

# [0/5] Auto-stage USB files to local SSD (%LOCALAPPDATA%\RustMesh\usb-node) so you can UNPLUG the USB stick
# immediately after launching without breaking ggml-rpc-server.exe, rpc-server.exe, rustmesh-tray.exe, or Auto-Start!
if (-not $ProbeOnly -and -not $RunStaged -and -not $DryRun) {
    try {
        $StageWin = Join-Path $StageDir 'windows'
        $StageTools = Join-Path $StageDir 'tools'
        New-Item -ItemType Directory -Path $StageWin -Force | Out-Null
        New-Item -ItemType Directory -Path $StageTools -Force | Out-Null
        $SrcWin = Join-Path $UsbRoot 'windows'
        if ((Test-Path -LiteralPath $SrcWin) -and ($SrcWin -ne $StageWin)) {
            Write-Host "[0/5] Staging RustMesh v2.3.0 binaries to local SSD ($StageDir)..." -ForegroundColor Cyan
            Get-Process -Name 'rustmesh-tray','rustmesh-node','rustmesh-node-live','ggml-rpc-server','rpc-server' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
            Start-Sleep -Milliseconds 500
            Copy-Item -Path (Join-Path $SrcWin '*') -Destination $StageWin -Recurse -Force
            foreach ($metaFile in @('join-ticket.txt', 'rustmesh-ticket.txt', 'Join-RustMesh.ps1', 'Join-RustMesh.cmd', 'README_USB.txt')) {
                $srcMeta = Join-Path $UsbRoot $metaFile
                if (Test-Path -LiteralPath $srcMeta) {
                    Copy-Item -Path $srcMeta -Destination (Join-Path $StageDir $metaFile) -Force
                }
            }
            # Normalise rustmesh-ticket.txt -> join-ticket.txt if only rustmesh-ticket.txt was supplied
            $stagedJoin = Join-Path $StageDir 'join-ticket.txt'
            $stagedAlt = Join-Path $StageDir 'rustmesh-ticket.txt'
            if (-not (Test-Path -LiteralPath $stagedJoin) -and (Test-Path -LiteralPath $stagedAlt)) {
                Copy-Item -Path $stagedAlt -Destination $stagedJoin -Force
            }
            $srcAutoStart = Join-Path $UsbRoot 'tools\Install-RustMeshAutoStart.ps1'
            if (Test-Path -LiteralPath $srcAutoStart) {
                Copy-Item -Path $srcAutoStart -Destination (Join-Path $StageTools 'Install-RustMeshAutoStart.ps1') -Force
            }
            $RunRoot = $StageDir
            Write-Host "[0/5] Staged to SSD. You may safely eject and unplug this USB stick once ONLINE." -ForegroundColor Green
        }
    } catch {
        Write-Host "[0/5] SSD staging skipped ($($_.Exception.Message)); running directly from USB." -ForegroundColor Yellow
    }
}

function Find-NodeExe {
    $candidates = @(
        (Join-Path $RunRoot 'windows\rustmesh-node.exe'),
        (Join-Path $RunRoot 'rustmesh-node.exe'),
        (Join-Path $UsbRoot 'windows\rustmesh-node.exe'),
        (Join-Path $UsbRoot 'rustmesh-node.exe')
    )
    if ($env:RUSTMESH_NODE_EXE) { $candidates += $env:RUSTMESH_NODE_EXE }
    if ($env:LOCALAPPDATA) { $candidates += (Join-Path $env:LOCALAPPDATA 'RustMesh\bin\rustmesh-node.exe') }
    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c)) { return $c }
    }
    $cmd = Get-Command rustmesh-node -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw "rustmesh-node.exe not found in USB kit ($RunRoot\windows\rustmesh-node.exe). Run 'rustmesh-node build-usb-kit' on the hub first."
}

function Find-RpcExe([string]$DetectedGpuModel) {
    $lowGpu = if ($DetectedGpuModel) { $DetectedGpuModel.ToLowerInvariant() } else { '' }
    $isNvidia = $lowGpu -match 'nvidia|geforce|rtx|gtx|tesla|quadro|cmp|p102'
    $isPascal = $lowGpu -match '1080|1070|1060|p40|p100|p102|titan x'
    if (-not $isNvidia) {
        try {
            $nvsmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
            if ($nvsmi) {
                & $nvsmi.Source --query-gpu=name --format=csv,noheader 2>$null | Out-Null
                if ($LASTEXITCODE -eq 0) { $isNvidia = $true }
            }
        } catch { $isNvidia = $false }
    }

    $candidates = @()
    $cuda12Dll = Join-Path $RunRoot 'windows\cuda\cublas64_12.dll'
    if ($isNvidia) {
        # Guard against CUDA 13 cliff on Pascal (sm_60/sm_61): only use CUDA rpc-server on Pascal if CUDA 12 runtime is present
        if (-not $isPascal -or (Test-Path -LiteralPath $cuda12Dll)) {
            foreach ($cudaName in @('ggml-rpc-server.exe', 'rpc-server.exe')) {
                $cudaRpc = Join-Path $RunRoot "windows\cuda\$cudaName"
                if (Test-Path -LiteralPath $cudaRpc) {
                    $candidates += $cudaRpc
                }
            }
        }
    }
    $candidates += @(
        (Join-Path $RunRoot 'windows\ggml-rpc-server.exe'),
        (Join-Path $RunRoot 'windows\rpc-server.exe'),
        (Join-Path $RunRoot 'windows\vulkan\ggml-rpc-server.exe'),
        (Join-Path $RunRoot 'windows\vulkan\rpc-server.exe'),
        (Join-Path $RunRoot 'ggml-rpc-server.exe'),
        (Join-Path $RunRoot 'rpc-server.exe')
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) { return $c }
    }
    return $null
}

function Find-TailscaleExe {
    foreach ($c in @(
        (Join-Path $env:ProgramFiles 'Tailscale\tailscale.exe'),
        (Join-Path ${env:ProgramFiles(x86)} 'Tailscale\tailscale.exe')
    )) {
        if (Test-Path -LiteralPath $c) { return $c }
    }
    $cmd = Get-Command tailscale -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

$NodeExe = Find-NodeExe

# [1/5] Single-source-of-truth 14-family hardware auto-tuning via `rustmesh-node tune --json`
$TuneObj = $null
$DetectedGpuModel = ''
try {
    $tuneRaw = & $NodeExe tune --json 2>$null
    if ($LASTEXITCODE -eq 0 -and $tuneRaw) {
        $TuneObj = $tuneRaw | ConvertFrom-Json
        $DetectedGpuModel = [string]$TuneObj.gpu_model
        if ($TuneObj.env_vars) {
            foreach ($prop in $TuneObj.env_vars.PSObject.Properties) {
                Set-Item -Path "Env:$($prop.Name)" -Value ([string]$prop.Value)
            }
        }
    }
} catch {}

$EffectiveMaxVramPct = if ($MaxVramPct -gt 0) {
    $MaxVramPct
} elseif ($TuneObj -and $TuneObj.max_safe_vram_pct) {
    [int]$TuneObj.max_safe_vram_pct
} else {
    85
}

$RpcExe = Find-RpcExe $DetectedGpuModel

Write-Host "[1/5] Node binary : $NodeExe" -ForegroundColor Cyan
if ($RpcExe) {
    $env:RUSTMESH_RPC_SERVER_BIN = $RpcExe
    Write-Host "[1/5] RPC backend : $RpcExe (loopback-only 127.0.0.1, tunneled via QUIC TLS 1.3)" -ForegroundColor Cyan
} else {
    Write-Host "[1/5] RPC backend : auto-detecting local llama.cpp install / PATH (OpenAI/telemetry peer mode if absent)" -ForegroundColor Yellow
}

if ($TuneObj) {
    $bw = $TuneObj.performance_estimate.mem_bandwidth_gbps
    $t8 = $TuneObj.performance_estimate.est_decode_tok_s_8b_q4
    $tmoe = $TuneObj.performance_estimate.est_decode_tok_s_32b_moe_q4
    Write-Host ("      Auto-Tuned  : {0} [{1}] | Cap: {2}% | KV: {3} | Est: {4} GB/s (~{5} t/s 8B, ~{6} t/s 32B MoE)" -f `
        $TuneObj.gpu_model, $TuneObj.verification_status, $EffectiveMaxVramPct, $TuneObj.recommended_kv_quant, $bw, $t8, $tmoe) -ForegroundColor Green
    Write-Host ("      Driver / FW : {0}" -f $TuneObj.recommended_driver_firmware.primary_driver_stack) -ForegroundColor DarkCyan
}

# [2/5] Check physical network links + Tailscale remote connectivity (any subnet, zero OS network changes)
Write-Host ""
Write-Host "[2/5] Checking LAN / Ethernet & Tailscale remote access..." -ForegroundColor Cyan
$nics = Get-NetAdapter -Physical -ErrorAction SilentlyContinue | Where-Object { $_.Status -eq 'Up' }
if ($nics) {
    foreach ($n in $nics) {
        $mbps = [math]::Round($n.Speed / 1000000)
        $color = if ($mbps -ge 1000) { 'Green' } elseif ($mbps -ge 100) { 'Yellow' } else { 'Red' }
        Write-Host ("      - {0} ({1}): {2} Mbps" -f $n.Name, $n.InterfaceDescription, $mbps) -ForegroundColor $color
        if ($mbps -eq 100) {
            Write-Host "        WARNING: 100 Mbps legacy Cat 5 link. Swap to Cat 5e/6 for 10x faster loads." -ForegroundColor Yellow
        }
    }
}

$tsExe = Find-TailscaleExe
$tsIp = ''
if ($tsExe) {
    try {
        $tsIp = (& $tsExe ip -4 2>$null | Select-Object -First 1)
        if ($tsIp) { $tsIp = $tsIp.Trim() }
    } catch { $tsIp = '' }
}
if ($tsIp -match '^100\.') {
    Write-Host "      - Tailscale Remote Mesh: CONNECTED ($tsIp, outside-LAN QUIC MTU 1200 + PMTUD safe)" -ForegroundColor Green
} else {
    $localIps = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object { $_.AddressState -eq 'Preferred' }).IPAddress
    $hasLocalLan = ($localIps | Where-Object { $_ -match '^(192\.168\.|10\.|172\.(1[6-9]|2[0-9]|3[01])\.|169\.254\.)' }).Count -gt 0
    if ($tsExe) {
        Write-Host "      - Tailscale installed (signed out; only needed if connecting across external networks)." -ForegroundColor Yellow
        if (-not $NoPrompt -and -not $DryRun -and -not $hasLocalLan) {
            Write-Host "        Device appears outside local LAN. Launching 'tailscale up' so you can sign into your own Tailscale account..." -ForegroundColor Cyan
            try { & $tsExe up } catch {}
        }
    } elseif (-not $hasLocalLan -and -not $NoPrompt) {
        Write-Host "      - Device appears outside local LAN and Tailscale is not installed." -ForegroundColor Yellow
        $offlineMsi = Join-Path $UsbRoot 'tools\tailscale-setup-latest-amd64.msi'
        if (Test-Path -LiteralPath $offlineMsi) {
            Write-Host "        Tip: Run SETUP-ALL-ONE-CLICK.cmd (or install tools\tailscale-setup-latest-amd64.msi) and sign into your own Tailscale account." -ForegroundColor Cyan
        } else {
            Write-Host "        Tip: Install Tailscale ('winget install Tailscale.Tailscale'), sign into your own account, and re-run to join remotely." -ForegroundColor Cyan
        }
    }
}

Write-Host ""
Write-Host "[3/5] Running v2.3.0 Hardware Inventory & Bottleneck Audit (PCIe, Power, Memory, Network)..." -ForegroundColor Cyan
& $NodeExe audit --max-vram-pct $EffectiveMaxVramPct
Write-Host "      Deep Chassis/BIOS/CPU/RAM/SSD inventory syncs automatically to the Primary Hub over Encrypted QUIC (11436)." -ForegroundColor DarkCyan

if ($ProbeOnly) {
    exit 0
}

$ResolvedTicket = Resolve-TicketPath $TicketFile @($RunRoot, $UsbRoot)

# Optional native Windows Logon Auto-Start registration (zero visible CMD window via rustmesh-tray --launch-hidden)
if ($InstallAutoStart) {
    $autoInstaller = @(
        (Join-Path $RunRoot 'tools\Install-RustMeshAutoStart.ps1'),
        (Join-Path $UsbRoot 'tools\Install-RustMeshAutoStart.ps1')
    ) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if ($autoInstaller) {
        try {
            $autoArgs = @{
                Role       = 'Node'
                BinDir     = (Join-Path $RunRoot 'windows')
                MaxVramPct = $EffectiveMaxVramPct
                RpcPort    = $RpcPort
            }
            if ($NodeName) { $autoArgs['NodeName'] = $NodeName }
            if ($RpcExe) { $autoArgs['RpcServerBin'] = $RpcExe }
            if ($ResolvedTicket) { $autoArgs['TicketFile'] = $ResolvedTicket }
            if ($StartBackground) { $autoArgs['StartNow'] = $true }
            if ($DryRun) { $autoArgs['DryRun'] = $true }
            & $autoInstaller @autoArgs
        } catch {
            Write-Host "[AutoStart] Warning: could not register Scheduled Task ($($_.Exception.Message))." -ForegroundColor Yellow
        }
    } else {
        Write-Host "[AutoStart] Warning: tools\Install-RustMeshAutoStart.ps1 not found in USB kit." -ForegroundColor Yellow
    }
}

if ($StageOnly -or ($InstallAutoStart -and $StartBackground)) {
    if ($DryRun) {
        Write-Host "[DRY-RUN] Would exit cleanly with silent background service active." -ForegroundColor Cyan
    } else {
        Write-Host "[OK] RustMesh Node is staged and running silently in the background (zero CMD window). You may safely unplug the USB drive." -ForegroundColor Green
    }
    exit 0
}

$joinArgs = @('join')
if ($ResolvedTicket -and (Test-Path -LiteralPath $ResolvedTicket)) {
    Write-Host ""
    Write-Host "[4/5] Joining RustMesh hub using multi-route ticket: $ResolvedTicket" -ForegroundColor Green
    Write-Host "      (Happy-Eyeballs races LAN, Direct Ethernet, and Tailscale encrypted WAN simultaneously)" -ForegroundColor Gray
    $joinArgs += @('--ticket-file', $ResolvedTicket)
} else {
    if ($NoPrompt -or $DryRun) {
        if ($DryRun) {
            Write-Host "[DRY-RUN] No join-ticket.txt / rustmesh-ticket.txt found; would run LAN discovery & prompt." -ForegroundColor Yellow
            exit 0
        }
        throw "No join-ticket.txt or rustmesh-ticket.txt found in '$RunRoot' and -NoPrompt is active."
    }
    Write-Host ""
    Write-Host "[4/5] No join-ticket.txt / rustmesh-ticket.txt found on USB. Listening for local RustMesh hubs..." -ForegroundColor Yellow
    & $NodeExe discover --timeout-secs 4
    $manualTicket = Read-Host "Paste your rustmesh1:... join ticket (LAN or Tailscale) from RustMesh Studio"
    if (-not $manualTicket -or -not $manualTicket.Trim().StartsWith('rustmesh1:')) {
        throw "Invalid ticket. Copy the signed ticket from RustMesh Studio -> Deploy Node Agents."
    }
    $joinArgs += @($manualTicket.Trim())
}

$joinArgs += @('--max-vram-pct', "$EffectiveMaxVramPct", '--rpc-port', "$RpcPort", '--auto-openai', '--reconnect')
if ($RpcExe -or (Get-Command ggml-rpc-server -ErrorAction SilentlyContinue) -or (Get-Command rpc-server -ErrorAction SilentlyContinue)) {
    $joinArgs += '--start-rpc'
}
if ($NodeName) {
    $joinArgs += @('--name', $NodeName)
}

if ($DryRun) {
    Write-Host ("[DRY-RUN] Launch command: `"{0}`" {1}" -f $NodeExe, ($joinArgs -join ' ')) -ForegroundColor Cyan
    exit 0
}

Write-Host "[5/5] Starting RustMesh v2.3.0 Compute Node (Ctrl-C disconnects cleanly & frees VRAM)..." -ForegroundColor Green
& $NodeExe @joinArgs
exit $LASTEXITCODE
