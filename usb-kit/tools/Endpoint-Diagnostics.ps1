<#
.SYNOPSIS
    RustMesh v2.3.0 Full Endpoint Management Diagnostics & OOB Profile Generator (Windows).
    Read-only health check printing network IPs, Wake-on-LAN MACs, SSH/WinRM/SMB/RDP readiness,
    GPU telemetry, commit memory headroom, and a ready-to-import RustMesh Studio OOB profile JSON.
#>
[CmdletBinding()]
param(
    [switch]$Json
)

$ErrorActionPreference = 'SilentlyContinue'
$Root = Split-Path -Parent $PSScriptRoot
$HostName = $env:COMPUTERNAME

$Ips = @(Get-NetIPAddress -AddressFamily IPv4 | Where-Object {
    $_.IPAddress -notlike '127.*' -and $_.PrefixOrigin -ne 'WellKnown'
} | Select-Object InterfaceAlias, IPAddress, PrefixLength)

$Macs = @(Get-NetAdapter -Physical | Where-Object { $_.Status -eq 'Up' } | Select-Object Name, LinkSpeed, MacAddress)
$PhysicalNames = @($Macs | ForEach-Object { $_.Name })
$TailscaleIp = ($Ips | Where-Object { $_.IPAddress -like '100.*' } | Select-Object -First 1).IPAddress
$DirectOrLanIp = ($Ips | Where-Object {
    $_.InterfaceAlias -in $PhysicalNames -and $_.PrefixLength -lt 32 -and
    ($_.IPAddress -like '169.254.*' -or $_.IPAddress -like '192.168.*' -or $_.IPAddress -like '10.*' -or $_.IPAddress -like '172.*')
} | Select-Object -First 1).IPAddress
if (-not $DirectOrLanIp) {
    $DirectOrLanIp = ($Ips | Where-Object {
        $_.PrefixLength -lt 32 -and $_.InterfaceAlias -notmatch 'VPN|WireGuard|Tailscale|vEthernet|WSL|Loopback' -and
        ($_.IPAddress -like '169.254.*' -or $_.IPAddress -like '192.168.*' -or $_.IPAddress -like '10.*' -or $_.IPAddress -like '172.*')
    } | Select-Object -First 1).IPAddress
}
$PrimaryMac = ($Macs | Select-Object -First 1).MacAddress

function Test-LocalListen([int]$Port) {
    return [bool](Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1)
}

$Services = [ordered]@{
    ssh_22_listening   = Test-LocalListen 22
    winrm_5985_listen  = Test-LocalListen 5985
    smb_445_listening  = Test-LocalListen 445
    rdp_3389_listening = Test-LocalListen 3389
    rpc_50052_listen   = Test-LocalListen 50052
    node_running       = [bool](Get-Process -Name 'rustmesh-node', 'rustmesh-node-live' -ErrorAction SilentlyContinue)
    tray_supervisor    = [bool](Get-Process -Name 'rustmesh-tray' -ErrorAction SilentlyContinue)
    autostart_task     = [string]((Get-ScheduledTask -TaskName 'RustMesh-Node-AutoStart').State)
    watchdog_task      = [string]((Get-ScheduledTask -TaskName 'RustMesh-Endpoint-Watchdog').State)
}

$OsMem = Get-CimInstance Win32_OperatingSystem
$FreeVirtPct = if ($OsMem -and $OsMem.TotalVirtualMemorySize -gt 0) {
    [math]::Round(($OsMem.FreeVirtualMemory / $OsMem.TotalVirtualMemorySize) * 100.0, 1)
} else { 0.0 }

$GpuSummary = (& nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,temperature.gpu,power.draw --format=csv,noheader 2>$null | Select-Object -First 1)
if (-not $GpuSummary) { $GpuSummary = 'No NVIDIA GPU detected (check AMD/Intel via rustmesh-node probe)' }

$OobProfile = [ordered]@{
    node_id           = $HostName.ToLowerInvariant()
    host_ip           = $DirectOrLanIp
    tailscale_ip      = $TailscaleIp
    mac_address       = if ($PrimaryMac) { $PrimaryMac.Replace('-', ':') } else { $null }
    os_family         = 'windows'
    ssh_user          = $env:USERNAME
    ssh_port          = 22
    winrm_user        = "$HostName\$($env:USERNAME)"
    winrm_port        = 5985
    allow_auto_rejoin = $true
}

$Report = [ordered]@{
    hostname            = $HostName
    gpu                 = $GpuSummary
    free_virtual_mem_pct = $FreeVirtPct
    interfaces          = $Ips
    physical_nics       = $Macs
    services            = $Services
    studio_oob_profile  = $OobProfile
}

if ($Json) {
    $Report | ConvertTo-Json -Depth 6
    exit 0
}

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  RUSTMESH v2.3.0 ENDPOINT MANAGEMENT DIAGNOSTICS ($HostName)" -ForegroundColor Cyan
Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "GPU                : $GpuSummary" -ForegroundColor Green
Write-Host "Free Virtual RAM   : ${FreeVirtPct}% (healthy >= 15%)" -ForegroundColor $(if ($FreeVirtPct -lt 15) { 'Yellow' } else { 'Green' })
Write-Host "SSH 22 / WinRM 5985: $($Services.ssh_22_listening) / $($Services.winrm_5985_listen)" -ForegroundColor Gray
Write-Host "SMB 445 / RDP 3389 : $($Services.smb_445_listening) / $($Services.rdp_3389_listening)" -ForegroundColor Gray
Write-Host "Node / Supervisor  : $($Services.node_running) / $($Services.tray_supervisor) (Tasks: AutoStart=$($Services.autostart_task), Watchdog=$($Services.watchdog_task))" -ForegroundColor Gray
Write-Host ""
Write-Host "Network Addresses:" -ForegroundColor Yellow
$Ips | Format-Table -AutoSize
Write-Host "Physical NICs (Wake-on-LAN MAC):" -ForegroundColor Yellow
$Macs | Format-Table -AutoSize
Write-Host "Ready-to-import RustMesh Studio OOB Recovery Profile JSON:" -ForegroundColor Cyan
$OobProfile | ConvertTo-Json -Depth 4

$NodeExe = @(
    (Join-Path $Root 'windows\rustmesh-node.exe'),
    (Join-Path $env:LOCALAPPDATA 'RustMesh\usb-node\windows\rustmesh-node.exe'),
    (Join-Path $env:LOCALAPPDATA 'RustMesh\bin\rustmesh-node.exe')
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
if ($NodeExe) {
    Write-Host ""
    & $NodeExe doctor
}
