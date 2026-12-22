//! Live real-Hub screenshot capture (`rustmesh-studio --capture-live <out_dir>`).
//!
//! Connects ONLY to a real running `rustmesh-daemon` WebSocket stream (`RUSTMESH_ENDPOINT`
//! or `http://127.0.0.1:11435`), waits until live frames arrive, and writes exact RGBA frames
//! of the real rendered UI to PPM files for verification. Zero synthetic or mock data exists here.

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::NavTab;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Links {
    #[default]
    All,
    Local,
    Wide,
}

impl Links {
    pub(crate) fn includes(self, route: &str) -> bool {
        match self {
            Self::All => true,
            Self::Local => matches!(route, "home_lan" | "lan" | "direct_ethernet"),
            Self::Wide => matches!(route, "wan_public" | "quic_wan" | "tailscale_encrypted_wan" | "tailscale"),
        }
    }
}

pub(crate) struct LiveCaptureScene {
    pub file_stem: String,
    pub tab: NavTab,
    pub page: crate::Page,
    pub scroll_y: f32,
}

pub(crate) struct LiveCaptureState {
    pub out_dir: PathBuf,
    pub scenes: Vec<LiveCaptureScene>,
    pub current_idx: usize,
    pub warmup_frames: u8,
    pub warmup_target: u8,
    pub requested_shot: bool,
    pub network: Option<Links>,
    pub next_at: std::time::Instant,
    pub frame_micros: u128,
}

impl LiveCaptureState {
    pub fn new(out_dir: PathBuf) -> Self {
        let mut state = Self {
            out_dir,
            scenes: NavTab::ALL.into_iter().flat_map(|tab| {
                tab.pages().iter().map(move |&(page, _)| {
                    let file_stem = match page {
                        crate::Page::Map => "live-topology".into(),
                        crate::Page::Health => "live-sentinel".into(),
                        crate::Page::Load => "live-hardware".into(),
                        crate::Page::Peers => "live-deploy".into(),
                        crate::Page::Hub => "live-config".into(),
                        _ => format!("live-{page:?}").to_lowercase(),
                    };
                    LiveCaptureScene { file_stem, tab, page, scroll_y: 0.0 }
                })
            }).collect(),
            current_idx: 0,
            warmup_frames: 0,
            warmup_target: 8,
            requested_shot: false,
            network: None,
            next_at: std::time::Instant::now(),
            frame_micros: 0,
        };
        if let Ok(view) = std::env::var("RUSTMESH_CAPTURE_VIEW") {
            let (links, page) = match view.as_str() {
                "network" => (Links::All, crate::Page::Map),
                "lan" => (Links::Local, crate::Page::Map),
                "wan" => (Links::Wide, crate::Page::Map),
                "health" => (Links::All, crate::Page::Health),
                _ => std::process::exit(2),
            };
            let count = std::env::var("RUSTMESH_CAPTURE_FRAMES").unwrap_or_else(|_| "1".into());
            let Ok(count @ 1..=120) = count.parse::<usize>() else { std::process::exit(2) };
            state.network = Some(links);
            state.scenes = (0..count).map(|i| LiveCaptureScene {
                file_stem: format!("{view}-{i:03}"),
                tab: if page == crate::Page::Health { NavTab::FleetOperator } else { NavTab::Topology },
                page,
                scroll_y: 0.0,
            }).collect();
        }
        state
    }

    pub fn current_scene(&self) -> Option<&LiveCaptureScene> {
        self.scenes.get(self.current_idx)
    }
}

pub(crate) fn write_color_image_ppm(path: &Path, img: &egui::ColorImage) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
    }
    let w = img.size[0];
    let h = img.size[1];
    let mut buf = Vec::with_capacity(64 + w * h * 3);
    buf.extend_from_slice(format!("P6\n{w} {h}\n255\n").as_bytes());
    for px in &img.pixels {
        buf.push(px.r());
        buf.push(px.g());
        buf.push(px.b());
    }
    let mut f = std::fs::File::create(path).map_err(|e| format!("create ppm failed: {e}"))?;
    f.write_all(&buf).map_err(|e| format!("write ppm failed: {e}"))?;
    Ok(())
}
