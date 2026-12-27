//! Integration tests for `export.keyframes` through the public `Session` API.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use filmcraft_engine::Session;
use filmcraft_media::{DemoScene, Generator, generators::GeneratorSource};
use filmcraft_project::{ItemId, Label};
use filmcraft_time::{FrameRate, TICKS_PER_SECOND, Tick};
use serde_json::json;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("filmcraft-keyframes-{tag}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn add_demo_clip(s: &mut Session, scene: DemoScene, name: &str, secs: i64) -> ItemId {
    filmcraft_engine::demo::add_generator(
        Arc::make_mut(&mut s.project),
        &s.media,
        GeneratorSource::new(Generator::Demo(scene), 128, 72, FrameRate::FPS_24, Tick(secs * TICKS_PER_SECOND)),
        name,
        Label::Iris,
        None,
    )
}

fn open_zip(path: &str) -> craft_zip::Archive<'static> {
    let bytes = fs::read(path).unwrap();
    craft_zip::Archive::open_owned(bytes, craft_zip::Limits { max_entries: 64, max_total_bytes: 16 << 20 }).unwrap()
}

#[test]
fn exports_three_jpeg_keyframes_per_clip_in_timeline_order() {
    let mut s = Session::default();
    s.execute("file.newSequence", json!({"name": "Ranking Demo", "width": 128, "height": 72, "fps": 24})).unwrap();
    let a = add_demo_clip(&mut s, DemoScene::Aurora, "First", 4);
    let b = add_demo_clip(&mut s, DemoScene::OceanSunset, "Second", 4);

    // Place second clip later, then first clip earlier, verifying output numbers follow timeline order.
    s.execute("timeline.place", json!({"item": b.0, "track": "V1", "time": 4 * TICKS_PER_SECOND})).unwrap();
    s.execute("timeline.place", json!({"item": a.0, "track": "V1", "time": 0})).unwrap();

    let dir = temp_dir("order");
    let out = dir.join("nested").join("frames.zip");
    let res = s.execute("export.keyframes", json!({"path": out.to_string_lossy()})).unwrap();

    assert_eq!(res["clipCount"], 2);
    assert_eq!(res["frameCount"], 6);
    assert_eq!(res["format"], "jpg");
    assert_eq!(res["scope"], "program");
    assert_eq!(res["clips"][0]["name"], "First");
    assert_eq!(res["clips"][1]["name"], "Second");

    // Sampled times stay strictly inside each clip's range and strictly advance across 15/50/85%.
    for clip in res["clips"].as_array().unwrap() {
        let start = clip["start"].as_i64().unwrap();
        let end = start + clip["duration"].as_i64().unwrap();
        let times: Vec<i64> = clip["frames"].as_array().unwrap().iter().map(|f| f["time"].as_i64().unwrap()).collect();
        assert_eq!(times.len(), 3);
        assert!(times.windows(2).all(|w| w[0] < w[1]), "expected strictly increasing sample times: {times:?}");
        assert!(times.iter().all(|&t| t >= start && t < end), "sample times escaped [{start}, {end}): {times:?}");
    }

    let mut archive = open_zip(res["path"].as_str().unwrap());
    let expected = ["clip 1/clip 1_1.jpg", "clip 1/clip 1_2.jpg", "clip 1/clip 1_3.jpg", "clip 2/clip 2_1.jpg", "clip 2/clip 2_2.jpg", "clip 2/clip 2_3.jpg"];
    assert_eq!(archive.len(), expected.len());
    for name in expected {
        assert_eq!(archive.is_stored(name), Some(true), "expected stored compression for JPEG entry {name}");
        let data = archive.read(name, 4 << 20).unwrap().unwrap();
        assert!(data.starts_with(&[0xFF, 0xD8, 0xFF]), "entry {name} is not a valid JPEG");
    }

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn skips_disabled_clips_by_default_and_supports_source_scope_and_scale() {
    let mut s = Session::default();
    s.execute("file.newSequence", json!({"name": "Filter Test", "width": 160, "height": 90, "fps": 24})).unwrap();
    let a = add_demo_clip(&mut s, DemoScene::Aurora, "Enabled", 3);
    let b = add_demo_clip(&mut s, DemoScene::OceanSunset, "Disabled", 3);
    s.execute("timeline.place", json!({"item": a.0, "track": "V1", "time": 0})).unwrap();
    let placed_b = s.execute("timeline.place", json!({"item": b.0, "track": "V1", "time": 3 * TICKS_PER_SECOND})).unwrap();
    let clip_b_id = placed_b["clips"][0].as_u64().unwrap();
    s.execute("clip.enable", json!({"clips": [clip_b_id]})).unwrap();

    let dir = temp_dir("disabled");
    let skipped_zip = dir.join("skipped.zip");
    let res = s
        .execute("export.keyframes", json!({"path": skipped_zip.to_string_lossy(), "positions": [0.0, 1.0], "format": "png", "scope": "source", "scale": 0.5}))
        .unwrap();
    assert_eq!(res["clipCount"], 1);
    assert_eq!(res["frameCount"], 2);
    assert_eq!(res["skipped"].as_array().unwrap().len(), 1);
    assert_eq!(res["clips"][0]["frames"][0]["width"], 64);
    assert_eq!(res["clips"][0]["frames"][0]["height"], 36);

    let mut archive = open_zip(&skipped_zip.to_string_lossy());
    let png = archive.read("clip 1/clip 1_1.png", 4 << 20).unwrap().unwrap();
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

    let included_zip = dir.join("included.zip");
    let res_all = s.execute("export.keyframes", json!({"path": included_zip.to_string_lossy(), "positions": [0.5], "includeDisabled": true})).unwrap();
    assert_eq!(res_all["clipCount"], 2);
    assert_eq!(res_all["frameCount"], 2);
    assert!(res_all["skipped"].as_array().unwrap().is_empty());

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn rejects_invalid_parameters_and_empty_tracks() {
    let mut s = Session::default();
    s.execute("file.newSequence", json!({"name": "Empty", "width": 128, "height": 72, "fps": 24})).unwrap();

    let dir = temp_dir("errors");
    let out = dir.join("bad.zip").to_string_lossy().into_owned();

    assert!(s.execute("export.keyframes", json!({"path": out})).is_err());
    assert!(s.execute("export.keyframes", json!({"path": out, "positions": []})).is_err());
    assert!(s.execute("export.keyframes", json!({"path": out, "positions": [1.5]})).is_err());
    assert!(s.execute("export.keyframes", json!({"path": out, "track": 99})).is_err());
    assert!(s.execute("export.keyframes", json!({"path": out, "scale": 0.0})).is_err());
    assert!(s.execute("export.keyframes", json!({"path": out, "scope": "invalid"})).is_err());
    assert!(!dir.join("bad.zip").exists());

    let _ = fs::remove_dir_all(dir);
}
