<#
.SYNOPSIS
    RustMesh v2.3.0 Universal One-Click Windows Administrator Setup & Node Provisioner.
    Works on ANY Windows 10/11 PC and any network subnet (10.x, 172.16-31.x, 192.168.x, 169.254.x,
    or Tailscale) without modifying OS routes, DHCP, or NIC metrics.

    Supports all 14 cross-vendor GPU families via `rustmesh-node tune --json` (NVIDIA Blackwell
    through Pascal + CMP compute cards, AMD RDNA 2-4 / Strix Halo UMA / CDNA, Intel Arc).

    Configures:
      1. RustMesh Native Encrypted QUIC Mesh (UDP 11436, LocalSubnet + Tailscale 100.64.0.0/10)
      2. Optional Private LAN + Tailscale Remote Admin (RDP 3389, WinRM 5985, OpenSSH 22, SMB 445)
         strictly opt-in via -EnableRemoteAdmin or interactive confirmation (safe default: off)
      3. Automatic 14-family GPU tuning, Optimus dGPU pinning, AC high-performance power
      4. Zero-CMD-window silent Boot Auto-Start (lightweight rustmesh-node agent only; no Hub/Studio GUI bloat)
#>
[CmdletBinding()]
param(
    [switch]$EnableRemoteAdmin,
    [switch]$SkipRemoteAdmin,
    [int]$MaxVramPct = 0,
    [int]$QuicPort = 11436,
    [string]$NodeName = '',
    [string]$TicketFile = '',
    [switch]$Foreground,
    [switch]$DryRun
)

$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$AllowedCidrs = @('LocalSubnet', '100.64.0.0/10')

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  RUSTMESH v2.3.0 - UNIVERSAL WINDOWS NODE & AUTO-TUNING SETUP" -ForegroundColor Cyan
Write-Host "========================================================================" -ForegroundColor Cyan

# Decide optional Private/Tailscale Remote Admin policy safely
$DoRemoteAdmin = $false
if ($EnableRemoteAdmin) {
    $DoRemoteAdmin = $true
} elseif ($SkipRemoteAdmin -or $DryRun) {
    $DoRemoteAdmin = $false
} else {
    Write-Host ""
    Write-Host "RustMesh manages nodes over Encrypted QUIC (UDP 11436) with zero extra open ports." -ForegroundColor Gray
    $ans = Read-Host "Optional: Also enable Private LAN + Tailscale Remote Admin (RDP/WinRM/OpenSSH/SMB) for headless server management? [y/N]"
    if ($ans -match '^(y|yes)$') {
        $DoRemoteAdmin = $true
    }
}

if ($env:RUSTMESH_QUIC_PORT -and $QuicPort -eq 11436) {
    $parsedPort = 0
    if ([int]::TryParse($env:RUSTMESH_QUIC_PORT, [ref]$parsedPort) -and $parsedPort -ge 1024 -and $parsedPort -le 65535) {
        $QuicPort = $parsedPort
    }
}
# [1/6] RustMesh Encrypted QUIC Mesh Firewall (Domain/Private LocalSubnet + Tailscale CGNAT)
Write-Host "[1/6] Configuring RustMesh Encrypted QUIC firewall rule (UDP $QuicPort, Private LAN + Tailscale)..." -ForegroundColor Yellow
if (-not $DryRun) {
    Remove-NetFirewallRule -DisplayName 'RustMesh QUIC Mesh LocalSubnet' -ErrorAction SilentlyContinue
    Remove-NetFirewallRule -DisplayName 'RustMesh QUIC Mesh Tailscale' -ErrorAction SilentlyContinue
    New-NetFirewallRule -DisplayName 'RustMesh QUIC Mesh LocalSubnet' -Direction Inbound -Protocol UDP -LocalPort $QuicPort -Profile Domain,Private -RemoteAddress 'LocalSubnet' -Action Allow | Out-Null
    New-NetFirewallRule -DisplayName 'RustMesh QUIC Mesh Tailscale' -Direction Inbound -Protocol UDP -LocalPort $QuicPort -Profile Domain,Private,Public -RemoteAddress '100.64.0.0/10' -Action Allow | Out-Null
    Write-Host "      QUIC UDP $QuicPort ALLOWED for Domain/Private LocalSubnet + Tailscale (100.64.0.0/10)." -ForegroundColor Green
} else {
    Write-Host "      [DRY-RUN] Would allow inbound UDP $QuicPort for Domain/Private LocalSubnet + 100.64.0.0/10." -ForegroundColor Cyan
}

# [2/6] Optional Private LAN + Tailscale Remote Admin (strictly opt-in)
if ($DoRemoteAdmin) {
    Write-Host "[2/6] Enabling optional Private LAN + Tailscale Remote Admin (RDP 3389, WinRM 5985, SMB 445, OpenSSH 22)..." -ForegroundColor Yellow
    Set-ItemProperty -Path 'HKLM:\System\CurrentControlSet\Control\Terminal Server' -Name 'fDenyTSConnections' -Value 0 -Type DWord
    Set-ItemProperty -Path 'HKLM:\System\CurrentControlSet\Control\Terminal Server\WinStations\RDP-Tcp' -Name 'UserAuthentication' -Value 1 -Type DWord
    Enable-NetFirewallRule -DisplayGroup 'Remote Desktop' -ErrorAction SilentlyContinue
    Remove-NetFirewallRule -DisplayName 'RustMesh RDP LocalSubnet' -ErrorAction SilentlyContinue
    Remove-NetFirewallRule -DisplayName 'RustMesh RDP Tailscale' -ErrorAction SilentlyContinue
    New-NetFirewallRule -DisplayName 'RustMesh RDP LocalSubnet' -Direction Inbound -Protocol TCP -LocalPort 3389 -Profile Domain,Private -RemoteAddress 'LocalSubnet' -Action Allow | Out-Null
    New-NetFirewallRule -DisplayName 'RustMesh RDP Tailscale' -Direction Inbound -Protocol TCP -LocalPort 3389 -Profile Domain,Private,Public -RemoteAddress '100.64.0.0/10' -Action Allow | Out-Null
    Start-Service TermService -ErrorAction SilentlyContinue

    # Harden Windows SMB server & kernel non-paged memory pools (prevents STATUS_INSUFFICIENT_RESOURCES 0xc000009a under heavy GGUF/SMB traffic)
    try {
        $lanmanKey = 'HKLM:\SYSTEM\CurrentControlSet\Services\LanmanServer\Parameters'
        if (Test-Path $lanmanKey) {
            Set-ItemProperty -Path $lanmanKey -Name 'IRPStackSize' -Value 32 -Type DWord -ErrorAction SilentlyContinue
            Set-ItemProperty -Path $lanmanKey -Name 'Size' -Value 3 -Type DWord -ErrorAction SilentlyContinue
            Set-ItemProperty -Path $lanmanKey -Name 'MaxWorkItems' -Value 4096 -Type DWord -ErrorAction SilentlyContinue
            Set-ItemProperty -Path $lanmanKey -Name 'MaxMpxCt' -Value 2048 -Type DWord -ErrorAction SilentlyContinue
            Set-ItemProperty -Path $lanmanKey -Name 'AutoDisconnect' -Value 0xFFFFFFFF -Type DWord -ErrorAction SilentlyContinue
        }
        $mmKey = 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management'
        if (Test-Path $mmKey) {
            # LargeSystemCache=0 stops multi-GB GGUF file cache reads from starving kernel non-paged pool
            Set-ItemProperty -Path $mmKey -Name 'LargeSystemCache' -Value 0 -Type DWord -ErrorAction SilentlyContinue
        }
        # Ensure Windows system-managed pagefile is enabled so virtual commit never hits a fixed low ceiling
        $cs = Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue
        if ($cs -and -not $cs.AutomaticManagedPagefile) {
            $cs | Set-CimInstance -Property @{ AutomaticManagedPagefile = $true } -ErrorAction SilentlyContinue | Out-Null
        }
    } catch {}
    try {
        Enable-PSRemoting -Force -SkipNetworkProfileCheck -ErrorAction SilentlyContinue | Out-Null
        Set-Item WSMan:\localhost\Client\TrustedHosts -Value '169.254.*,192.168.*,10.*,172.16.*' -Force -ErrorAction SilentlyContinue
        Set-Service -Name WinRM -StartupType Automatic -ErrorAction SilentlyContinue
        Start-Service -Name WinRM -ErrorAction SilentlyContinue
    } catch {}
    foreach ($rule in @(
        @{ Name = 'RustMesh WinRM'; Proto = 'TCP'; Port = 5985 },
        @{ Name = 'RustMesh SMB';   Proto = 'TCP'; Port = 445  }
    )) {
        Remove-NetFirewallRule -DisplayName "$($rule.Name) LocalSubnet" -ErrorAction SilentlyContinue
        Remove-NetFirewallRule -DisplayName "$($rule.Name) Tailscale" -ErrorAction SilentlyContinue
        New-NetFirewallRule -DisplayName "$($rule.Name) LocalSubnet" -Direction Inbound -Protocol $rule.Proto -LocalPort $rule.Port -Profile Domain,Private -RemoteAddress 'LocalSubnet' -Action Allow | Out-Null
        New-NetFirewallRule -DisplayName "$($rule.Name) Tailscale" -Direction Inbound -Protocol $rule.Proto -LocalPort $rule.Port -Profile Domain,Private,Public -RemoteAddress '100.64.0.0/10' -Action Allow | Out-Null
    }
    Remove-NetFirewallRule -DisplayName 'RustMesh ICMP LocalSubnet' -ErrorAction SilentlyContinue
    Remove-NetFirewallRule -DisplayName 'RustMesh ICMP Tailscale' -ErrorAction SilentlyContinue
    New-NetFirewallRule -DisplayName 'RustMesh ICMP LocalSubnet' -Direction Inbound -Protocol ICMPv4 -IcmpType 8 -Profile Domain,Private -RemoteAddress 'LocalSubnet' -Action Allow | Out-Null
    New-NetFirewallRule -DisplayName 'RustMesh ICMP Tailscale' -Direction Inbound -Protocol ICMPv4 -IcmpType 8 -Profile Domain,Private,Public -RemoteAddress '100.64.0.0/10' -Action Allow | Out-Null

    $sshSvc = Get-Service -Name sshd -ErrorAction SilentlyContinue
    if (-not $sshSvc) {
        try {
            $cap = Get-WindowsCapability -Online -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'OpenSSH.Server*' } | Select-Object -First 1
            if ($cap -and $cap.State -ne 'Installed') {
                Write-Host "      Installing OpenSSH.Server capability..." -ForegroundColor Gray
                Add-WindowsCapability -Online -Name $cap.Name -ErrorAction SilentlyContinue | Out-Null
            }
            $sshSvc = Get-Service -Name sshd -ErrorAction SilentlyContinue
        } catch {}
    }
    if ($sshSvc) {
        Set-Service -Name sshd -StartupType Automatic -ErrorAction SilentlyContinue
        Start-Service sshd -ErrorAction SilentlyContinue
        Remove-NetFirewallRule -DisplayName 'RustMesh OpenSSH LocalSubnet' -ErrorAction SilentlyContinue
        Remove-NetFirewallRule -DisplayName 'RustMesh OpenSSH Tailscale' -ErrorAction SilentlyContinue
        New-NetFirewallRule -DisplayName 'RustMesh OpenSSH LocalSubnet' -Direction Inbound -Protocol TCP -LocalPort 22 -Profile Domain,Private -RemoteAddress 'LocalSubnet' -Action Allow | Out-Null
        New-NetFirewallRule -DisplayName 'RustMesh OpenSSH Tailscale' -Direction Inbound -Protocol TCP -LocalPort 22 -Profile Domain,Private,Public -RemoteAddress '100.64.0.0/10' -Action Allow | Out-Null
        # Ensure %ProgramData%\ssh directory exists for key-based OOB recovery
        $sshDir = Join-Path $env:ProgramData 'ssh'
        if (-not (Test-Path $sshDir)) { New-Item -ItemType Directory -Path $sshDir -Force | Out-Null }
        $hubPubFile = Join-Path $Root 'hub-oob.pub'
        if (Test-Path -LiteralPath $hubPubFile) {
            $pubKey = (Get-Content -LiteralPath $hubPubFile -Raw -ErrorAction SilentlyContinue).Trim()
            if ($pubKey -match '^ssh-(ed25519|rsa|ecdsa)\s+') {
                $adminKeys = Join-Path $sshDir 'administrators_authorized_keys'
                if (-not (Test-Path $adminKeys) -or -not ((Get-Content $adminKeys -Raw -ErrorAction SilentlyContinue) -match [regex]::Escape($pubKey))) {
                    Add-Content -Path $adminKeys -Value $pubKey -Encoding ascii
                }
                icacls.exe $adminKeys /inheritance:r /grant "Administrators:F" /grant "SYSTEM:F" | Out-Null
                $userSsh = Join-Path $env:USERPROFILE '.ssh'
                New-Item -ItemType Directory -Path $userSsh -Force | Out-Null
                $userKeys = Join-Path $userSsh 'authorized_keys'
                if (-not (Test-Path $userKeys) -or -not ((Get-Content $userKeys -Raw -ErrorAction SilentlyContinue) -match [regex]::Escape($pubKey))) {
                    Add-Content -Path $userKeys -Value $pubKey -Encoding ascii
                }
                Write-Host "      Authorized Hub OOB public SSH key from hub-oob.pub (zero-password recovery ready)." -ForegroundColor Green
            }
        }
        Write-Host "      RDP 3389 + WinRM 5985 + SMB 445 (hardened kernel pool) + OpenSSH 22 ENABLED (LAN + Tailscale only)." -ForegroundColor Green
    } else {
        Write-Host "      RDP 3389 + WinRM 5985 + SMB 445 (hardened kernel pool) ENABLED (OpenSSH offline capability not cached)." -ForegroundColor Green
    }
} else {
    Write-Host "[2/6] Skipping optional RDP/WinRM/SMB/SSH ports (QUIC 11436 handles full RustMesh management)." -ForegroundColor Gray
}

# [3/6] 14-Family Auto-Tuning Probe, Optimus dGPU Pinning & AC Power Hygiene
Write-Host "[3/6] Auto-probing GPU (14-family tuner) & configuring power / Optimus dGPU pinning..." -ForegroundColor Yellow
$UsbNodeExe = @(
    (Join-Path $Root 'windows\rustmesh-node.exe'),
    (Join-Path $Root 'rustmesh-node.exe'),
    (Join-Path $env:LOCALAPPDATA 'RustMesh\bin\rustmesh-node.exe')
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1

$DetectedMaxVramPct = if ($MaxVramPct -gt 0) { $MaxVramPct } else { 85 }
$TuneText = ''
if ($UsbNodeExe) {
    try {
        $tuneJson = & $UsbNodeExe tune --json 2>$null
        if ($LASTEXITCODE -eq 0 -and $tuneJson) {
            $t = $tuneJson | ConvertFrom-Json
            if ($MaxVramPct -le 0 -and $t.max_safe_vram_pct) {
                $DetectedMaxVramPct = [int]$t.max_safe_vram_pct
            }
            Write-Host ("      GPU Profile : {0} [{1}] | Safe VRAM Cap: {2}% | KV: {3}" -f `
                $t.gpu_model, $t.verification_status, $DetectedMaxVramPct, $t.recommended_kv_quant) -ForegroundColor Green
            Write-Host ("      Driver / FW : {0}" -f $t.recommended_driver_firmware.primary_driver_stack) -ForegroundColor Cyan
            Write-Host ("      Est. Speed  : {0} GB/s | ~{1} tok/s (8B Q4) | ~{2} tok/s (32B MoE Q4)" -f `
                $t.performance_estimate.mem_bandwidth_gbps, $t.performance_estimate.est_decode_tok_s_8b_q4, $t.performance_estimate.est_decode_tok_s_32b_moe_q4) -ForegroundColor Cyan
        }
        $TuneText = (& $UsbNodeExe tune 2>$null | Out-String)
    } catch {}
}

if (-not $DryRun) {
    $gpuPrefKey = 'HKCU:\Software\Microsoft\DirectX\UserGpuPreferences'
    if (-not (Test-Path $gpuPrefKey)) { New-Item -Path $gpuPrefKey -Force | Out-Null }
    $stageRoot = Join-Path $env:LOCALAPPDATA 'RustMesh\usb-node'
    foreach ($relExe in @(
        'windows\rustmesh-node.exe',
        'windows\cuda\llama-server.exe',
        'windows\cuda\ggml-rpc-server.exe',
        'windows\cuda\rpc-server.exe',
        'windows\ggml-rpc-server.exe',
        'windows\rpc-server.exe',
        'windows\vulkan\ggml-rpc-server.exe',
        'windows\vulkan\rpc-server.exe'
    )) {
        $fullExe = Join-Path $stageRoot $relExe
        Set-ItemProperty -Path $gpuPrefKey -Name $fullExe -Value 'GpuPreference=2;' -Type String -ErrorAction SilentlyContinue
    }
    powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c 2>$null | Out-Null
    powercfg /change standby-timeout-ac 0 2>$null | Out-Null
    powercfg /change hibernate-timeout-ac 0 2>$null | Out-Null
    powercfg /change disk-timeout-ac 0 2>$null | Out-Null
    powercfg /setacvalueindex SCHEME_CURRENT SUB_PCIEXPRESS ASPM 0 2>$null | Out-Null
    powercfg /setacvalueindex SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 48e6b7a6-50f5-4782-a5d4-53bb8f07e226 0 2>$null | Out-Null
    powercfg /setactive SCHEME_CURRENT 2>$null | Out-Null
    # Disable Windows NIC idle sleep & Energy-Efficient Ethernet so direct/LAN QUIC links never drop
    try {
        Get-NetAdapter -Physical -ErrorAction SilentlyContinue | Where-Object { $_.Status -eq 'Up' } | ForEach-Object {
            Disable-NetAdapterPowerManagement -Name $_.Name -NoRestart -ErrorAction SilentlyContinue | Out-Null
            Set-NetAdapterAdvancedProperty -Name $_.Name -DisplayName '*Energy*Efficient*Ethernet*' -DisplayValue 'Disabled' -NoRestart -ErrorAction SilentlyContinue | Out-Null
            Set-NetAdapterAdvancedProperty -Name $_.Name -DisplayName '*Green*Ethernet*' -DisplayValue 'Disabled' -NoRestart -ErrorAction SilentlyContinue | Out-Null
            Set-NetAdapterAdvancedProperty -Name $_.Name -DisplayName '*Wake on Magic Packet*' -DisplayValue 'Enabled' -NoRestart -ErrorAction SilentlyContinue | Out-Null
        }
    } catch {}
    # Prevent surprise Windows Update auto-reboots on compute peers mid-job
    try {
        $wuKey = 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\AU'
        if (-not (Test-Path $wuKey)) { New-Item -Path $wuKey -Force | Out-Null }
        Set-ItemProperty -Path $wuKey -Name 'NoAutoRebootWithLoggedOnUsers' -Value 1 -Type DWord -ErrorAction SilentlyContinue
        Set-ItemProperty -Path $wuKey -Name 'AUOptions' -Value 3 -Type DWord -ErrorAction SilentlyContinue
    } catch {}
    # Optional explicit transient-spike GPU power cap only when RUSTMESH_GPU_POWER_LIMIT_W is set
    if ($env:RUSTMESH_GPU_POWER_LIMIT_W) {
        try {
            $capW = [int]$env:RUSTMESH_GPU_POWER_LIMIT_W
            if ($capW -ge 100) {
                & nvidia-smi -pl $capW 2>$null | Out-Null
                Write-Host "      Applied explicit ${capW}W GPU power limit from RUSTMESH_GPU_POWER_LIMIT_W." -ForegroundColor Cyan
            }
        } catch {}
    }
    Write-Host "      High-Performance AC zero-sleep, PCIe ASPM off, NIC EEE off, Windows Update no-auto-reboot, and Optimus dGPU pinning configured." -ForegroundColor Green
} else {
    Write-Host "      [DRY-RUN] Would pin Optimus dGPU preference and disable AC sleep / PCIe ASPM." -ForegroundColor Cyan
}

# [4/6] Optional Tailscale installation from bundled offline MSI (100% generic, user signs into own tailnet)
Write-Host "[4/6] Checking optional Tailscale (for remote outside-LAN pooling)..." -ForegroundColor Yellow
$tsInstalled = (Get-Command tailscale -ErrorAction SilentlyContinue) -or (Test-Path (Join-Path $env:ProgramFiles 'Tailscale\tailscale.exe')) -or (Test-Path (Join-Path ${env:ProgramFiles(x86)} 'Tailscale\tailscale.exe'))
$tsMsi = Join-Path $Root 'tools\tailscale-setup-latest-amd64.msi'
if ($tsInstalled) {
    Write-Host "      Tailscale already installed." -ForegroundColor Green
} elseif ((Test-Path -LiteralPath $tsMsi) -and -not $DryRun) {
    $proc = Start-Process -FilePath 'msiexec.exe' -ArgumentList "/i `"$tsMsi`" /qn /norestart" -Wait -PassThru
    Write-Host ("      Tailscale MSI install finished (exit={0}). Optional: sign into your own Tailscale account only if connecting across external networks." -f $proc.ExitCode) -ForegroundColor Green
} else {
    Write-Host "      Tailscale not installed (optional for remote WAN; LAN/Direct Ethernet works immediately)." -ForegroundColor Gray
}

# [5/6] Install lightweight RustMesh compute node agent only (no Hub daemon or Studio GUI on endpoints)
Write-Host "[5/6] Installing lightweight RustMesh Node Agent to %LOCALAPPDATA%\RustMesh\bin..." -ForegroundColor Yellow
$localBin = Join-Path $env:LOCALAPPDATA 'RustMesh\bin'
$localNodeDir = Join-Path $env:LOCALAPPDATA 'RustMesh\node'
if (-not $DryRun) {
    $isAdminNow = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    $localToolsDir = Join-Path $env:LOCALAPPDATA 'RustMesh\tools'
    New-Item -ItemType Directory -Path $localBin, $localNodeDir, $localToolsDir -Force | Out-Null
    $watchdogToolsDir = if ($isAdminNow) {
        $progRoot = Join-Path $env:ProgramData 'RustMesh'
        $progTools = Join-Path $progRoot 'tools'
        New-Item -ItemType Directory -Path $progRoot, $progTools -Force | Out-Null
        # Lock ProgramData\RustMesh strictly to SYSTEM + Administrators so unprivileged users can NEVER tamper with a SYSTEM watchdog!
        icacls.exe $progRoot /inheritance:r /grant "Administrators:(OI)(CI)F" /grant "SYSTEM:(OI)(CI)F" /grant "Users:(OI)(CI)RX" | Out-Null
        icacls.exe $progTools /inheritance:r /grant "Administrators:(OI)(CI)F" /grant "SYSTEM:(OI)(CI)F" | Out-Null
        $progTools
    } else {
        $localToolsDir
    }
    foreach ($toolScript in @('RustMesh-Endpoint-Watchdog.ps1', 'Endpoint-Diagnostics.ps1', 'Install-RustMeshAutoStart.ps1')) {
        $srcTool = Join-Path $Root "tools\$toolScript"
        if (Test-Path -LiteralPath $srcTool) {
            Copy-Item -Force $srcTool (Join-Path $localToolsDir $toolScript)
            if ($isAdminNow) {
                Copy-Item -Force $srcTool (Join-Path $watchdogToolsDir $toolScript)
            }
        }
    }
    # Register 1-minute hidden Endpoint Health & SMB-Upgrade Watchdog:
    # When elevated, executes ONLY from Administrators/SYSTEM-ACL'd ProgramData\RustMesh\tools (never %LOCALAPPDATA%).
    $stagedWatchdog = Join-Path $watchdogToolsDir 'RustMesh-Endpoint-Watchdog.ps1'
    if (Test-Path -LiteralPath $stagedWatchdog) {
        try {
            $wAct = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$stagedWatchdog`""
            $wTrig = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 1) -RepetitionDuration (New-TimeSpan -Days 3650)
            $wSet = New-ScheduledTaskSettingsSet -Hidden -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 2) -MultipleInstances IgnoreNew
            if ($isAdminNow) {
                $wPrin = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
                Register-ScheduledTask -TaskName 'RustMesh-Endpoint-Watchdog' -Action $wAct -Trigger $wTrig -Settings $wSet -Principal $wPrin -Force | Out-Null
            } else {
                Register-ScheduledTask -TaskName 'RustMesh-Endpoint-Watchdog' -Action $wAct -Trigger $wTrig -Settings $wSet -Force | Out-Null
            }
            Write-Host "      Registered 1-minute silent RustMesh-Endpoint-Watchdog (ACL-hardened SMB OTA swap + kernel RAM guard)." -ForegroundColor Green
        } catch {}
    }
    foreach ($appExe in @('rustmesh-node.exe', 'rustmesh-tray.exe')) {
        $srcApp = Join-Path $Root "windows\$appExe"
        if (Test-Path -LiteralPath $srcApp) {
            Copy-Item -Force $srcApp (Join-Path $localBin $appExe)
        }
    }
    # Clean up any Hub-only binaries or Studio desktop shortcut if copied by an older kit
    foreach ($hubOnly in @('rustmesh-studio.exe', 'rustmesh-daemon.exe')) {
        $staleBin = Join-Path $localBin $hubOnly
        if (Test-Path -LiteralPath $staleBin) {
            Remove-Item -Force $staleBin -ErrorAction SilentlyContinue
        }
    }
    $staleShortcut = Join-Path ([Environment]::GetFolderPath('Desktop')) 'RustMesh Studio.lnk'
    if (Test-Path -LiteralPath $staleShortcut) {
        Remove-Item -Force $staleShortcut -ErrorAction SilentlyContinue
    }

    $reportPath = Join-Path $localNodeDir 'NODE_HARDWARE_REPORT.txt'
    $rep = @()
    $rep += "=== RUSTMESH v2.3.0 NODE HARDWARE & DRIVER AUDIT ($(Get-Date -Format o)) ==="
    if ($TuneText) {
        $rep += $TuneText
    }
    $rep += "--- NETWORK ADAPTERS ---"
    $rep += (Get-CimInstance Win32_NetworkAdapter | Select-Object Name, NetEnabled, Status, PNPDeviceID | Format-Table -AutoSize | Out-String)
    $rep += "--- MISSING OR ERROR DRIVERS (ConfigManagerErrorCode != 0) ---"
    $errs = Get-CimInstance Win32_PnPEntity | Where-Object { $_.ConfigManagerErrorCode -ne 0 } | Select-Object Name, PNPClass, ConfigManagerErrorCode, DeviceID
    if ($errs) { $rep += ($errs | Format-Table -AutoSize | Out-String) } else { $rep += "NONE - all detected devices have working drivers." }
    Set-Content -Path $reportPath -Value ($rep -join "`r`n") -Encoding UTF8
    Write-Host "      Saved hardware report to $reportPath" -ForegroundColor Green
} else {
    Write-Host "      [DRY-RUN] Would install binaries to $localBin and save NODE_HARDWARE_REPORT.txt." -ForegroundColor Cyan
}

# [6/6] Stage full v2.3.0 bundle to SSD, install zero-CMD Boot Auto-Start, and launch silently!
Write-Host "[6/6] Staging v2.3.0 to local SSD & registering zero-CMD Boot Auto-Start (MaxVramPct=$DetectedMaxVramPct)..." -ForegroundColor Cyan
$joinCall = @{
    InstallAutoStart = $true
    MaxVramPct       = $DetectedMaxVramPct
}
if (-not $Foreground) { $joinCall['StartBackground'] = $true }
if ($NodeName) { $joinCall['NodeName'] = $NodeName }
if ($TicketFile) { $joinCall['TicketFile'] = $TicketFile }
if ($DryRun) { $joinCall['DryRun'] = $true }

& (Join-Path $Root 'Join-RustMesh.ps1') @joinCall
