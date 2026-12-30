//! Observability, Patrol, Autonomous Fleet Fixer, Operator Routes, and Proof Harness.

mod fixer_advisor;
mod fixer_closed_loop;
mod fixer_llm_client;
mod fixer_proof;
mod horizon_kv_routes;
mod kv_sessions;
mod mcp_http;
mod moe_plan_routes;
mod operator_inbox_and_bench;
mod operator_peers_and_oob;
mod operator_routes;
mod patrol;
mod peer_serve_and_diag;
mod smart_fit_api;
mod telemetry;

pub(crate) use fixer_llm_client::*;
pub(crate) use fixer_proof::*;
pub(crate) use horizon_kv_routes::*;
pub(crate) use kv_sessions::*;
pub(crate) use mcp_http::*;
pub(crate) use moe_plan_routes::*;
pub(crate) use operator_inbox_and_bench::*;
pub(crate) use operator_peers_and_oob::*;
pub(crate) use operator_routes::*;
pub(crate) use patrol::*;
pub(crate) use peer_serve_and_diag::*;
pub(crate) use smart_fit_api::*;
pub(crate) use telemetry::*;