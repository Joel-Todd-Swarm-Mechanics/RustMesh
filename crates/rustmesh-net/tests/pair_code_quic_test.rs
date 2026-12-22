//! End-to-end TLS 1.3 cert-pinned QUIC 6-digit short pair code redemption test.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rustmesh_net::{MeshJoinTicket, MeshNodeIdentity, MeshQuicHub, MeshQuicPeerClient};

#[tokio::test]
async fn quic_pair_code_redemption_verifies_cert_pin_and_ed25519_ticket(
) -> Result<(), Box<dyn std::error::Error>> {
    let hub_id = MeshNodeIdentity::generate();
    let hub_bind: SocketAddr = "127.0.0.1:0".parse()?;
    let hub = MeshQuicHub::bind(hub_bind, hub_id.clone(), "pair-cluster")?;
    let hub_addr = hub.local_addr;
    let cert_hex = hub.cert_sha256_hex.clone();
    let pin16: String = cert_hex.chars().take(16).collect();

    let signed_ticket = MeshJoinTicket::issue(
        &hub_id,
        "pair-cluster",
        &hub_addr.to_string(),
        &cert_hex,
        300,
    )
    .encode()?;

    let used = Arc::new(Mutex::new(false));
    let used_c = Arc::clone(&used);
    let ticket_c = signed_ticket.clone();
    hub.registry
        .set_pair_code_redeemer(Arc::new(move |code, _ip| {
            let digits: String = code.chars().filter(|c| c.is_ascii_digit()).collect();
            let mut g = used_c.lock().unwrap_or_else(|p| p.into_inner());
            if digits == "482910" && !*g {
                *g = true;
                Ok((format!("{ticket_c}\n"), 82, true, true, true))
            } else {
                Err("invalid or already redeemed code".to_string())
            }
        }));

    // 1. Wrong TLS certificate pin prefix MUST fail closed at TLS 1.3 handshake
    let bad_pin = if let Some(rest) = pin16.strip_prefix("0000") {
        format!("ffff{rest}")
    } else {
        format!("0000{}", &pin16[4..])
    };
    let bad_pin_res = MeshQuicPeerClient::redeem_pair_code_over_quic(
        hub_addr,
        &bad_pin,
        "482-910",
        Duration::from_secs(4),
    )
    .await;
    assert!(
        bad_pin_res.is_err(),
        "mismatched TLS pin must fail handshake"
    );

    // 2. Valid 16-hex-char pin + formatted 6-digit code succeeds & returns verified ticket + settings
    let redeemed = MeshQuicPeerClient::redeem_pair_code_over_quic(
        hub_addr,
        &pin16,
        "482-910",
        Duration::from_secs(4),
    )
    .await?;
    assert_eq!(redeemed.all_tickets.len(), 1);
    assert_eq!(redeemed.max_vram_pct, 82);
    assert!(redeemed.start_rpc);
    assert!(redeemed.auto_openai);
    assert!(redeemed.install_autostart);
    assert_eq!(
        redeemed.primary_ticket.payload.hub_node_id,
        hub_id.node_id
    );

    // 3. Replaying the consumed one-time code MUST fail closed
    let replay_res = MeshQuicPeerClient::redeem_pair_code_over_quic(
        hub_addr,
        &pin16,
        "482-910",
        Duration::from_secs(4),
    )
    .await;
    assert!(
        replay_res.is_err(),
        "replayed one-time pair code must be rejected"
    );
    Ok(())
}
