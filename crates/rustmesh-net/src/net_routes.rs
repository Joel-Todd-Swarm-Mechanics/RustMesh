//! Cross-OS local IPv4 interface discovery, VPN/virtual adapter filtering,
//! Tailscale CGNAT classification, and subnet-aware bind-address selection.

use std::collections::BTreeSet;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Active local IPv4 address tagged with its OS network adapter name so RustMesh can bind
/// every interface while preferring real physical LAN NICs over VPN exit tunnels or VM switches
/// without ever hardcoding or excluding any user IP subnet (such as `10.x.x.x`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalIpv4Interface {
    pub ip: Ipv4Addr,
    pub adapter_name: String,
    pub is_virtual_or_vpn: bool,
}

/// Classifies whether an OS network adapter name represents a VPN exit tunnel, container bridge,
/// or hypervisor virtual switch rather than a physical LAN/Wi-Fi NIC. Never blocks or guesses by
/// IP prefix, so any custom physical internal subnet (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`,
/// VLANs, etc.) receives full #1 LAN priority.
pub fn is_virtual_or_vpn_adapter_name(adapter_name: &str) -> bool {
    let low = adapter_name.trim().to_ascii_lowercase();
    if low.is_empty() {
        return false;
    }
    let contains_any = [
        "protonvpn",
        "wireguard",
        "openvpn",
        "mullvad",
        "nordlynx",
        "surfshark",
        "expressvpn",
        "tailscale",
        "zerotier",
        "wintun",
        "vmware",
        "vmnet",
        "vethernet",
        "hyper-v",
        "virtualbox",
        "vbox",
        "docker",
        "podman",
        "virbr",
        "flannel",
        "calico",
        "kube",
        "loopback",
        "vpn",
    ];
    if contains_any.iter().any(|k| low.contains(k)) {
        return true;
    }
    // Check Unix/Linux/macOS short virtual interface prefixes as whole tokens
    for tok in low.split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_') {
        if tok.is_empty() {
            continue;
        }
        if tok == "lo"
            || tok.starts_with("utun")
            || tok.starts_with("tun")
            || tok.starts_with("tap")
            || tok.starts_with("wg")
            || tok.starts_with("veth")
            || tok.starts_with("br-")
            || tok.starts_with("cni")
            || tok.starts_with("awdl")
            || tok.starts_with("llw")
            || tok.starts_with("ppp")
            || tok.starts_with("wsl")
        {
            return true;
        }
    }
    false
}

/// Parses Windows `ipconfig` output into `(ip, adapter_name, is_virtual_or_vpn)` records.
pub fn parse_windows_ipconfig_interfaces(text: &str) -> Vec<LocalIpv4Interface> {
    let mut out = Vec::new();
    let mut current_adapter = String::new();
    for line in text.lines() {
        let trimmed_end = line.trim_end();
        if trimmed_end.is_empty() {
            continue;
        }
        // Adapter headers start at column 0 and end with ':' (e.g. "Ethernet adapter Ethernet:",
        // "Wireless LAN adapter Wi-Fi:", "Unknown adapter ProtonVPN:")
        if !line.starts_with(' ') && !line.starts_with('\t') && trimmed_end.ends_with(':') {
            current_adapter = trimmed_end.trim_end_matches(':').trim().to_string();
            continue;
        }
        if !line.contains("IPv4") && !line.contains("Autoconfiguration IPv4") {
            continue;
        }
        if let Some((_, rhs)) = line.split_once(':') {
            let token = rhs
                .trim()
                .split(|c: char| !c.is_ascii_digit() && c != '.')
                .next()
                .unwrap_or("");
            if let Ok(ip) = token.parse::<Ipv4Addr>() {
                if !ip.is_unspecified() && !ip.is_multicast() && !ip.is_broadcast() {
                    let is_virt = is_virtual_or_vpn_adapter_name(&current_adapter);
                    out.push(LocalIpv4Interface {
                        ip,
                        adapter_name: current_adapter.clone(),
                        is_virtual_or_vpn: is_virt,
                    });
                }
            }
        }
    }
    out
}

/// Parses Linux `ip -4 -o addr show` or macOS/BSD `ifconfig` output into adapter-tagged IPv4 records.
pub fn parse_unix_ip_addr_interfaces(text: &str) -> Vec<LocalIpv4Interface> {
    let mut out = Vec::new();
    let mut current_iface = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Linux `ip -4 -o addr show`: "2: enp4s0    inet 10.2.0.50/24 brd ..."
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() >= 4
            && parts[0].ends_with(':')
            && parts[0].trim_end_matches(':').chars().all(|c| c.is_ascii_digit())
            && parts[2] == "inet"
        {
            let iface = parts[1].trim_end_matches(':').to_string();
            let bare = parts[3].split('/').next().unwrap_or("");
            if let Ok(ip) = bare.parse::<Ipv4Addr>() {
                if !ip.is_unspecified() && !ip.is_multicast() && !ip.is_broadcast() {
                    let is_virt = is_virtual_or_vpn_adapter_name(&iface);
                    out.push(LocalIpv4Interface {
                        ip,
                        adapter_name: iface,
                        is_virtual_or_vpn: is_virt,
                    });
                }
            }
            continue;
        }
        // macOS / BSD `ifconfig` header: "en0: flags=8863<UP,BROADCAST,...>"
        if !line.starts_with(' ') && !line.starts_with('\t') {
            if let Some((iface, _)) = line.split_once(':') {
                current_iface = iface.trim().to_string();
            }
            continue;
        }
        // macOS / BSD `ifconfig` inet line: "inet 10.0.1.25 netmask ..." or "inet addr:10.0.1.25 ..."
        if parts.len() >= 2 && parts[0] == "inet" {
            let bare = parts[1]
                .split('/')
                .next()
                .unwrap_or(parts[1])
                .trim_start_matches("addr:");
            if let Ok(ip) = bare.parse::<Ipv4Addr>() {
                if !ip.is_unspecified() && !ip.is_multicast() && !ip.is_broadcast() {
                    let is_virt = is_virtual_or_vpn_adapter_name(&current_iface);
                    out.push(LocalIpv4Interface {
                        ip,
                        adapter_name: current_iface.clone(),
                        is_virtual_or_vpn: is_virt,
                    });
                }
            }
        }
    }
    out
}

fn probe_local_ipv4_interfaces_live() -> Vec<LocalIpv4Interface> {
    let capture = |program: &str, args: &[&str]| -> Option<String> {
        let mut cmd = Command::new(program);
        cmd.args(args);
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let out = cmd.output().ok()?;
        if !out.status.success() {
            return None;
        }
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    };

    #[cfg(target_os = "windows")]
    let mut list = capture("ipconfig", &[])
        .map(|t| parse_windows_ipconfig_interfaces(&t))
        .unwrap_or_default();

    #[cfg(not(target_os = "windows"))]
    let mut list = capture("ip", &["-4", "-o", "addr", "show"])
        .or_else(|| capture("/sbin/ip", &["-4", "-o", "addr", "show"]))
        .or_else(|| capture("/usr/sbin/ip", &["-4", "-o", "addr", "show"]))
        .or_else(|| capture("ifconfig", &[]))
        .or_else(|| capture("/sbin/ifconfig", &[]))
        .or_else(|| capture("/usr/sbin/ifconfig", &[]))
        .map(|t| parse_unix_ip_addr_interfaces(&t))
        .unwrap_or_default();

    if !list.iter().any(|i| i.ip == Ipv4Addr::LOCALHOST) {
        list.push(LocalIpv4Interface {
            ip: Ipv4Addr::LOCALHOST,
            adapter_name: "loopback".to_string(),
            is_virtual_or_vpn: true,
        });
    }
    list
}

/// Discovers active local IPv4 interfaces with OS adapter metadata (zero external crates).
/// Uses single-flight cold init + stale-while-revalidate background refresh (15s TTL) so
/// burst control-plane requests NEVER trigger a thundering-herd `ipconfig`/`ip` storm.
pub fn discover_local_ipv4_interfaces() -> Vec<LocalIpv4Interface> {
    type IfaceCache = Mutex<Option<(Instant, Vec<LocalIpv4Interface>)>>;
    static IFACE_CACHE: std::sync::OnceLock<IfaceCache> = std::sync::OnceLock::new();
    static IFACE_COLD_INIT_LOCK: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();
    static IFACE_REFRESH_IN_FLIGHT: AtomicBool = AtomicBool::new(false);

    let cache = IFACE_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache.lock() {
        if let Some((ts, ref cached)) = *guard {
            if ts.elapsed() >= Duration::from_secs(15)
                && IFACE_REFRESH_IN_FLIGHT
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                let _ = std::thread::Builder::new()
                    .name("rustmesh-iface-refresh".into())
                    .spawn(|| {
                        let fresh = probe_local_ipv4_interfaces_live();
                        if let Some(c) = IFACE_CACHE.get() {
                            if let Ok(mut g) = c.lock() {
                                *g = Some((Instant::now(), fresh));
                            }
                        }
                        IFACE_REFRESH_IN_FLIGHT.store(false, Ordering::Release);
                    });
            }
            return cached.clone();
        }
    }

    // Single-flight cold initialization so concurrent first callers never stampede OS probes.
    let init_lock = IFACE_COLD_INIT_LOCK.get_or_init(|| Mutex::new(()));
    let _init_guard = init_lock.lock().unwrap_or_else(|p| p.into_inner());
    if let Ok(guard) = cache.lock() {
        if let Some((_, ref cached)) = *guard {
            return cached.clone();
        }
    }
    let list = probe_local_ipv4_interfaces_live();
    if let Ok(mut guard) = cache.lock() {
        *guard = Some((Instant::now(), list.clone()));
    }
    list
}

/// Discovers ALL active local IPv4 addresses on this machine without external crates so
/// `MeshQuicHub` can bind per-interface UDP sockets across every subnet (`10.x`, `172.16-31.x`,
/// `192.168.x`, `169.254.x`, `100.64-127.x`, `127.0.0.1`, VLANs, etc.). Explicit per-interface
/// source binding prevents VPN default routes (`0.0.0.0/0`) from hijacking direct LAN/Ethernet replies.
pub fn discover_local_bind_ipv4s() -> Vec<Ipv4Addr> {
    let mut set = BTreeSet::new();
    set.insert(Ipv4Addr::LOCALHOST);
    for iface in discover_local_ipv4_interfaces() {
        set.insert(iface.ip);
    }
    set.into_iter().collect()
}

/// Returns `true` when `ip` falls inside Tailscale's RFC 6598 CGNAT range (`100.64.0.0/10`).
#[inline]
pub fn is_tailscale_cgnat_ip(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    o[0] == 100 && (64..=127).contains(&o[1])
}

/// Classifies how a peer is physically/logically connected to the Hub for live topology maps
/// and bottleneck diagnostics (`direct_ethernet`, `home_lan`, `tailscale_encrypted_wan`,
/// `loopback`, or `wan_public`).
pub fn classify_connection_route(addr: SocketAddr) -> &'static str {
    match addr {
        SocketAddr::V4(v4) => {
            let ip = *v4.ip();
            if ip.is_loopback() {
                "loopback"
            } else if is_tailscale_cgnat_ip(ip) {
                "tailscale_encrypted_wan"
            } else if ip.is_link_local() {
                "direct_ethernet"
            } else if ip.is_private() {
                "home_lan"
            } else {
                "wan_public"
            }
        }
        SocketAddr::V6(v6) => {
            let ip = *v6.ip();
            let segs = ip.segments();
            let is_tailscale_v6 = segs[0] == 0xfd7a && segs[1] == 0x115c && segs[2] == 0xa1e0;
            if ip.is_loopback() {
                "loopback"
            } else if is_tailscale_v6 {
                "tailscale_encrypted_wan"
            } else if (segs[0] & 0xfe00) == 0xfc00 {
                "home_lan"
            } else if (segs[0] & 0xffc0) == 0xfe80 {
                "direct_ethernet"
            } else {
                "wan_public"
            }
        }
    }
}

/// Returns `true` when the remote QUIC endpoint traverses Tailscale WireGuard (`MTU 1280`)
/// or the public Internet, requiring conservative 1200-byte initial QUIC MTU + PMTUD and
/// WAN-safe RTT/keepalive timers instead of aggressive 1452-byte LAN Ethernet assumptions.
#[inline]
pub fn is_wan_or_tailscale_addr(addr: SocketAddr) -> bool {
    match addr {
        SocketAddr::V4(v4) => {
            let ip = *v4.ip();
            if is_tailscale_cgnat_ip(ip) {
                return true;
            }
            !(ip.is_loopback() || ip.is_private() || ip.is_link_local())
        }
        SocketAddr::V6(v6) => {
            let ip = *v6.ip();
            let segs = ip.segments();
            if segs[0] == 0xfd7a && segs[1] == 0x115c && segs[2] == 0xa1e0 {
                return true;
            }
            !(ip.is_loopback() || (segs[0] & 0xfe00) == 0xfc00 || (segs[0] & 0xffc0) == 0xfe80)
        }
    }
}

/// Selects the best local IPv4 source address for dialing `target` without ever modifying
/// OS routing tables or interface metrics. Handles link-local (`169.254.0.0/16`), Tailscale
/// CGNAT (`100.64.0.0/10`), and all RFC 1918 private LAN ranges (`10.0.0.0/8`,
/// `172.16.0.0/12`, `192.168.0.0/16`) by longest matching prefix (`/24`, then `/16`, then
/// matching RFC 1918 range), falling back cleanly to `None` (`0.0.0.0:0`) for cross-VLAN routes.
pub fn pick_matching_local_ipv4(target: Ipv4Addr, locals: &[Ipv4Addr]) -> Option<Ipv4Addr> {
    if target.is_loopback() {
        return None;
    }
    if target.is_link_local() {
        return locals.iter().copied().find(|ip| ip.is_link_local());
    }
    if is_tailscale_cgnat_ip(target) {
        return locals.iter().copied().find(|ip| is_tailscale_cgnat_ip(*ip));
    }
    if target.is_private() {
        let t = target.octets();
        // 1. Exact /24 subnet match (e.g. 10.0.0.x, 172.16.4.x, 192.168.1.x)
        if let Some(ip) = locals.iter().copied().find(|ip| {
            let o = ip.octets();
            ip.is_private() && o[0] == t[0] && o[1] == t[1] && o[2] == t[2]
        }) {
            return Some(ip);
        }
        // 2. Same /16 subnet match (e.g. 10.20.x.y, 172.16.x.y, 192.168.x.y)
        if let Some(ip) = locals.iter().copied().find(|ip| {
            let o = ip.octets();
            ip.is_private() && o[0] == t[0] && o[1] == t[1]
        }) {
            return Some(ip);
        }
        // 3. Same RFC 1918 private block (10.0.0.0/8 or 172.16.0.0/12)
        if let Some(ip) = locals.iter().copied().find(|ip| {
            let o = ip.octets();
            if t[0] == 10 {
                o[0] == 10
            } else if t[0] == 172 && (16..=31).contains(&t[1]) {
                o[0] == 172 && (16..=31).contains(&o[1])
            } else {
                false
            }
        }) {
            return Some(ip);
        }
    }
    None
}

/// Picks the best routable primary Hub address from bound sockets using real OS adapter metadata
/// instead of guessing by IP prefix. Every custom internal subnet (`10.0.0.0/8` including `10.2.x`
/// and `10.8.x`, `172.16.0.0/12`, `192.168.0.0/16`, VLANs) gets #1 priority when backed by a real
/// physical NIC, while commercial VPN exit tunnels and VM virtual switches are deprioritized (never dropped).
pub fn pick_preferred_advertised_addr_with_interfaces(
    bound: &[SocketAddr],
    interfaces: &[LocalIpv4Interface],
    fallback: SocketAddr,
) -> String {
    if !fallback.ip().is_unspecified() {
        return fallback.to_string();
    }
    let is_virtual = |ip: Ipv4Addr| -> bool {
        interfaces
            .iter()
            .find(|i| i.ip == ip)
            .map(|i| i.is_virtual_or_vpn)
            .unwrap_or(false)
    };
    let v4s: Vec<SocketAddrV4> = bound
        .iter()
        .filter_map(|sa| match sa {
            SocketAddr::V4(v4) if !v4.ip().is_loopback() && !v4.ip().is_unspecified() => Some(*v4),
            _ => None,
        })
        .collect();
    // 1. Real physical RFC 1918 LAN NIC (ANY 10.x, 172.16-31.x, or 192.168.x subnet)
    if let Some(sa) = v4s
        .iter()
        .find(|sa| sa.ip().is_private() && !is_virtual(*sa.ip()))
    {
        return sa.to_string();
    }
    // 2. Real physical direct Ethernet link-local (169.254.x.x)
    if let Some(sa) = v4s
        .iter()
        .find(|sa| sa.ip().is_link_local() && !is_virtual(*sa.ip()))
    {
        return sa.to_string();
    }
    // 3. Real physical routable/custom non-CGNAT IPv4 (e.g. corporate/campus routed subnet)
    if let Some(sa) = v4s
        .iter()
        .find(|sa| !is_tailscale_cgnat_ip(*sa.ip()) && !is_virtual(*sa.ip()))
    {
        return sa.to_string();
    }
    // 4. Tailscale encrypted mesh overlay (100.64.0.0/10)
    if let Some(sa) = v4s.iter().find(|sa| is_tailscale_cgnat_ip(*sa.ip())) {
        return sa.to_string();
    }
    // 5. Fallback to any remaining private/virtual/link-local/routable bound socket
    if let Some(sa) = v4s.iter().find(|sa| sa.ip().is_private()) {
        return sa.to_string();
    }
    if let Some(sa) = v4s.first() {
        return sa.to_string();
    }
    fallback.to_string()
}

/// Picks the best routable primary Hub address from bound sockets when `RUSTMESH_MESH_ADVERTISE_ADDR`
/// is not set and the Hub was bound to `0.0.0.0:<port>`. Queries live OS network adapter metadata
/// so physical LAN interfaces across ANY custom subnet (`10.x`, `172.16-31.x`, `192.168.x`) are
/// prioritized ahead of VPN exit tunnels or VM virtual switches.
pub fn pick_preferred_advertised_addr(bound: &[SocketAddr], fallback: SocketAddr) -> String {
    if !fallback.ip().is_unspecified() {
        return fallback.to_string();
    }
    let interfaces = discover_local_ipv4_interfaces();
    pick_preferred_advertised_addr_with_interfaces(bound, &interfaces, fallback)
}

/// Adapter-aware local source IPv4 selector for dialing `target` without modifying OS routing
/// tables. Prefers physical (non-virtual, non-VPN) NICs first so virtual hypervisor switches
/// (VMware VMnet, Hyper-V vEthernet, Docker) or commercial VPN tunnels never hijack direct
/// Ethernet (`169.254.x.x`) or LAN (`10.x`, `172.16-31.x`, `192.168.x`) connections even when
/// their IP happens to sort numerically earlier. Falls back to all active NICs (including
/// Tailscale CGNAT and VM subnets) when the peer only exists on a virtual/overlay interface.
pub fn pick_matching_local_ipv4_with_interfaces(
    target: Ipv4Addr,
    interfaces: &[LocalIpv4Interface],
) -> Option<Ipv4Addr> {
    if target.is_loopback() {
        return None;
    }
    let all_non_loopback: Vec<Ipv4Addr> = interfaces
        .iter()
        .map(|i| i.ip)
        .filter(|ip| !ip.is_loopback() && !ip.is_unspecified())
        .collect();
    if is_tailscale_cgnat_ip(target) {
        return pick_matching_local_ipv4(target, &all_non_loopback);
    }
    let physical_ips: Vec<Ipv4Addr> = interfaces
        .iter()
        .filter(|i| !i.is_virtual_or_vpn && !i.ip.is_loopback() && !i.ip.is_unspecified())
        .map(|i| i.ip)
        .collect();
    if let Some(ip) = pick_matching_local_ipv4(target, &physical_ips) {
        return Some(ip);
    }
    pick_matching_local_ipv4(target, &all_non_loopback)
}

pub(crate) fn select_client_bind_addr(target: SocketAddr) -> SocketAddr {
    match target {
        SocketAddr::V6(_) => SocketAddr::from(([0u16; 8], 0)),
        SocketAddr::V4(v4) => {
            let tip = *v4.ip();
            if tip.is_link_local() || is_tailscale_cgnat_ip(tip) || tip.is_private() {
                let interfaces = discover_local_ipv4_interfaces();
                if let Some(local_ip) = pick_matching_local_ipv4_with_interfaces(tip, &interfaces) {
                    return SocketAddr::V4(SocketAddrV4::new(local_ip, 0));
                }
            }
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0))
        }
    }
}

