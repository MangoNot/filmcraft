//! Integration tests for `clip.autoLabel`, `clip.autoLabel.history`, and `clip.autoLabel.reset`.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use filmcraft_engine::auto_label::{ClipLabeler, LabelRequest, base64_encode, gemini_request_body, normalize_key, parse_gemini_response, sanitize_label};
use filmcraft_engine::{Result, Session};
use filmcraft_project::TrackKind;
use serde_json::json;

struct MockLabeler {
    responses: Mutex<Vec<String>>,
    calls: Mutex<Vec<RecordedCall>>,
}

struct RecordedCall {
    frame_count: usize,
    all_jpegs: bool,
    model: String,
    prompt: String,
    used_labels: Vec<String>,
}

impl MockLabeler {
    fn new(responses: Vec<&str>) -> Arc<Self> {
        Arc::new(Self { responses: Mutex::new(responses.into_iter().map(String::from).collect()), calls: Mutex::new(Vec::new()) })
    }
}

impl ClipLabeler for MockLabeler {
    fn label_clip(&self, req: &LabelRequest<'_>) -> Result<String> {
        let all_jpegs = req.frames_jpeg.iter().all(|b| b.len() > 2 && b[0] == 0xff && b[1] == 0xd8);
        self.calls.lock().unwrap().push(RecordedCall {
            frame_count: req.frames_jpeg.len(),
            all_jpegs,
            model: req.model.to_string(),
            prompt: req.prompt.to_string(),
            used_labels: req.used_labels.to_vec(),
        });
        let mut q = self.responses.lock().unwrap();
        if q.is_empty() { Ok("Fallback Seed".into()) } else { Ok(q.remove(0)) }
    }
}

fn demo_session() -> Session {
    let mut s = Session::default();
    s.execute("file.openDemoProject", json!({})).unwrap();
    s
}

fn video_clip_names(s: &Session) -> Vec<(u64, String)> {
    let seq = s.active_sequence().unwrap();
    let v1 = &seq.tracks(TrackKind::Video)[0];
    let mut out: Vec<_> = v1.items.iter().map(|it| (it.id.0, it.name.clone())).collect();
    out.sort_by_key(|(id, _)| {
        let pos = v1.items.iter().find(|c| c.id.0 == *id).unwrap().start;
        (pos, *id)
    });
    out
}

#[test]
fn auto_label_samples_three_frames_applies_names_and_undoes_in_one_step() {
    let mut s = demo_session();
    let before = video_clip_names(&s);
    assert!(before.len() >= 2, "demo sequence should have at least 2 video clips");

    let labeler = MockLabeler::new(vec!["\"snack thief!\" #viral", "jump fail extra words ignored"]);
    s.clip_labeler = Some(labeler.clone());

    let undo_before = s.history.undo.len();
    let target_ids: Vec<u64> = before.iter().take(2).map(|(id, _)| *id).collect();
    let res = s.execute("clip.autoLabel", json!({ "clips": target_ids, "scale": 0.25 })).unwrap();

    assert_eq!(res["clipCount"].as_u64(), Some(2));
    assert_eq!(res["labeledCount"].as_u64(), Some(2));
    assert_eq!(res["dryRun"].as_bool(), Some(false));
    assert_eq!(res["model"].as_str(), Some("gemini-3.5-flash-lite"));

    let results = res["results"].as_array().unwrap();
    assert_eq!(results[0]["label"].as_str(), Some("Snack Thief"));
    assert_eq!(results[1]["label"].as_str(), Some("Jump Fail"));
    for r in results {
        let frames = r["frames"].as_array().unwrap();
        assert_eq!(frames.len(), 3);
        let t0 = frames[0].as_i64().unwrap();
        let t1 = frames[1].as_i64().unwrap();
        let t2 = frames[2].as_i64().unwrap();
        assert!(t0 < t1 && t1 < t2, "sampled timestamps should increase: {frames:?}");
    }

    let calls = labeler.calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].frame_count, 3);
    assert!(calls[0].all_jpegs);
    assert_eq!(calls[0].model, "gemini-3.5-flash-lite");
    assert!(calls[1].used_labels.contains(&"snack thief".to_string()));
    assert!(calls[1].prompt.contains("snack thief"));
    drop(calls);

    let after = video_clip_names(&s);
    assert_eq!(after[0].1, "Snack Thief");
    assert_eq!(after[1].1, "Jump Fail");
    assert_eq!(s.history.undo.len(), undo_before + 1, "batch should record a single undo step");

    let hist = s.execute("clip.autoLabel.history", json!({})).unwrap();
    assert_eq!(hist["count"].as_u64(), Some(2));

    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(video_clip_names(&s), before);
}

#[test]
fn auto_label_deduplicates_retries_and_falls_back_across_session() {
    let mut s = demo_session();
    let clips = video_clip_names(&s);
    assert!(clips.len() >= 2);
    let ids: Vec<u64> = clips.iter().take(2).map(|(id, _)| *id).collect();

    let labeler = MockLabeler::new(vec!["Snack Thief", "snack thief", "SNACK   THIEF", "Snack Thief!"]);
    s.clip_labeler = Some(labeler);

    let res = s.execute("clip.autoLabel", json!({ "clips": ids, "maxRetries": 2, "scale": 0.25 })).unwrap();
    let results = res["results"].as_array().unwrap();
    let label0 = results[0]["label"].as_str().unwrap().to_string();
    let label1 = results[1]["label"].as_str().unwrap().to_string();

    assert_eq!(label0, "Snack Thief");
    assert_eq!(results[0]["attempts"].as_u64(), Some(1));
    assert_eq!(results[0]["usedFallback"].as_bool(), Some(false));

    assert_eq!(results[1]["attempts"].as_u64(), Some(3));
    assert_eq!(results[1]["usedFallback"].as_bool(), Some(true));
    assert_ne!(normalize_key(&label0), normalize_key(&label1));

    let unique: HashSet<_> = [normalize_key(&label0), normalize_key(&label1)].into_iter().collect();
    assert_eq!(unique.len(), 2);

    // dryRun must not alter names or session history
    let before_dry = video_clip_names(&s);
    let dry = s.execute("clip.autoLabel", json!({ "clips": [ids[0]], "dryRun": true, "scale": 0.25 })).unwrap();
    assert_eq!(dry["dryRun"].as_bool(), Some(true));
    assert_eq!(video_clip_names(&s), before_dry);

    let reset = s.execute("clip.autoLabel.reset", json!({})).unwrap();
    assert_eq!(reset["cleared"].as_u64(), Some(2));
    let hist = s.execute("clip.autoLabel.history", json!({})).unwrap();
    assert_eq!(hist["count"].as_u64(), Some(0));
}

#[test]
fn auto_label_validates_params_and_helpers() {
    let mut s = demo_session();
    let labeler = MockLabeler::new(vec!["Test Move"]);
    s.clip_labeler = Some(labeler);

    assert!(s.execute("clip.autoLabel", json!({ "positions": [] })).is_err());
    assert!(s.execute("clip.autoLabel", json!({ "positions": [1.5] })).is_err());
    assert!(s.execute("clip.autoLabel", json!({ "scale": 0.0 })).is_err());
    assert!(s.execute("clip.autoLabel", json!({ "scope": "invalid" })).is_err());
    assert!(s.execute("clip.autoLabel", json!({ "model": "bad/model?name" })).is_err());
    assert!(s.execute("clip.autoLabel", json!({ "maxRetries": 99 })).is_err());

    // Without a custom labeler (and without ai-label feature / API key), command fails honestly
    s.clip_labeler = None;
    assert!(s.execute("clip.autoLabel", json!({})).is_err());

    // Helper checks
    assert_eq!(sanitize_label("  #shorts \"Big   Splash!\" today "), "Big Splash");
    assert_eq!(normalize_key("Snack-Thief!"), "snackthief");
    assert_eq!(base64_encode(b"Man"), "TWFu");
    assert_eq!(base64_encode(b"Ma"), "TWE=");
    assert_eq!(base64_encode(b"M"), "TQ==");

    let body = gemini_request_body("Describe", &[vec![0xff, 0xd8, 0xff]]);
    let parts = body["contents"][0]["parts"].as_array().unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["text"].as_str(), Some("Describe"));
    assert_eq!(parts[1]["inline_data"]["mime_type"].as_str(), Some("image/jpeg"));

    let ok_json = br#"{"candidates":[{"content":{"parts":[{"text":"Snack Thief"}]}}]}"#;
    assert_eq!(parse_gemini_response(ok_json).unwrap(), "Snack Thief");
    assert!(parse_gemini_response(br#"{"candidates":[]}"#).is_err());
}
