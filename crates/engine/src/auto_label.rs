//! Auto AI clip labeling: samples keyframes from each timeline clip (default 15%, 50%, 85%),
//! requests a punchy 1–2 word action label from a [`ClipLabeler`] (default: Gemini Vision API
//! when built with the `ai-label` feature), deduplicates labels across the entire session, and
//! applies them to `TrackItem::name` in a single undoable edit.

use std::collections::HashSet;

use filmcraft_export::still::StillFormat;
use filmcraft_project::{ClipId, ItemId, TrackItem, TrackKind};
use filmcraft_render::{ExactSources, RenderOptions, render_item, render_sequence};
use filmcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, always, bad, bool_p, f64_p, has_seq, str_p, u64_p};
use crate::{EngineError, Result, Session};

pub const DEFAULT_MODEL: &str = "gemini-3.5-flash-lite";
pub const DEFAULT_POSITIONS: &[f64] = &[0.15, 0.5, 0.85];
pub const DEFAULT_SCALE: f64 = 0.5;
pub const DEFAULT_MAX_RETRIES: usize = 2;
const MAX_FRAMES: usize = 8;
const MAX_RETRIES: usize = 5;
const API_KEY_ENV: &str = "GEMINI_API_KEY";

#[cfg(all(feature = "ai-label", not(target_arch = "wasm32")))]
const MAX_RESPONSE_BYTES: u64 = 1024 * 1024;

/// A request to generate a short label for one timeline clip from sampled keyframes.
#[derive(Clone, Debug)]
pub struct LabelRequest<'a> {
    pub model: &'a str,
    pub prompt: &'a str,
    pub frames_jpeg: &'a [Vec<u8>],
    pub clip_name: &'a str,
    pub used_labels: &'a [String],
    pub api_key: &'a str,
}

/// Pluggable vision labeler backend for `clip.autoLabel`.
///
/// Hosts and tests may install one on [`Session::clip_labeler`]. When unset, `clip.autoLabel`
/// uses the Gemini Vision API if compiled with the `ai-label` feature.
pub trait ClipLabeler: Send + Sync {
    fn label_clip(&self, req: &LabelRequest<'_>) -> Result<String>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scope {
    Program,
    Source,
}

impl Scope {
    fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "program" => Some(Self::Program),
            "source" => Some(Self::Source),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Program => "program",
            Self::Source => "source",
        }
    }
}

struct Options {
    track: usize,
    clip_filter: Option<Vec<ClipId>>,
    positions: Vec<f64>,
    scope: Scope,
    scale: f64,
    model: String,
    api_key: String,
    max_retries: usize,
    include_disabled: bool,
    dry_run: bool,
    custom_prompt: Option<String>,
}

struct TargetClip {
    id: ClipId,
    item: ItemId,
    name: String,
    start: Tick,
    duration: Tick,
    enabled: bool,
}

impl TargetClip {
    fn from_track_item(it: &TrackItem) -> Self {
        Self { id: it.id, item: it.item, name: it.name.clone(), start: it.start, duration: it.duration, enabled: it.enabled }
    }
}

struct ClipResult {
    id: ClipId,
    previous_name: String,
    label: String,
    frames: Vec<i64>,
    attempts: usize,
    used_fallback: bool,
}

pub fn commands() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "clip.autoLabel",
            label: "Auto AI Label Clips",
            menu: &[],
            shortcut: None,
            params: r#"{"track":int=0,"clips":[id]?,"positions":[float]=[0.15,0.5,0.85],"scope":"program|source","scale":float=0.5,"model":str="gemini-3.5-flash-lite","apiKey":str?,"maxRetries":int=2,"includeDisabled":bool=false,"dryRun":bool=false,"prompt":str?}"#,
            enabled: has_seq,
            run: auto_label_clips,
            journal: true,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "clip.autoLabel.reset",
            label: "Reset Auto AI Label History",
            menu: &[],
            shortcut: None,
            params: "{}",
            enabled: always,
            run: reset_history,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
        CommandSpec {
            id: "clip.autoLabel.history",
            label: "List Used Auto AI Labels",
            menu: &[],
            shortcut: None,
            params: "{}",
            enabled: always,
            run: list_history,
            journal: false,
            named: crate::commands::NamedKeys::NONE,
        },
    ]
}

fn reset_history(s: &mut Session, _p: &Value) -> Result<Value> {
    let cleared = s.used_auto_labels.len();
    s.used_auto_labels.clear();
    Ok(json!({ "cleared": cleared }))
}

fn list_history(s: &mut Session, _p: &Value) -> Result<Value> {
    let mut labels: Vec<String> = s.used_auto_labels.iter().cloned().collect();
    labels.sort();
    Ok(json!({ "count": labels.len(), "labels": labels }))
}

fn parse_options(p: &Value, has_custom_labeler: bool) -> Result<Options> {
    let cmd = "clip.autoLabel";
    let track = match p.get("track") {
        None => 0usize,
        Some(_) => usize::try_from(u64_p(p, "track").ok_or_else(|| bad(cmd, "`track` must be a non-negative integer"))?)
            .map_err(|_| bad(cmd, "`track` is out of range"))?,
    };
    let clip_filter = match p.get("clips") {
        None => None,
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| bad(cmd, "`clips` must be an array of clip ids"))?;
            let ids: Vec<ClipId> =
                arr.iter().map(|e| e.as_u64().map(ClipId)).collect::<Option<_>>().ok_or_else(|| bad(cmd, "`clips` must contain clip ids"))?;
            Some(ids)
        }
    };
    let positions = parse_positions(p, cmd)?;
    let scope = match p.get("scope") {
        None => Scope::Program,
        Some(v) => v.as_str().and_then(Scope::parse).ok_or_else(|| bad(cmd, "`scope` must be \"program\" or \"source\""))?,
    };
    let scale = match p.get("scale") {
        None => DEFAULT_SCALE,
        Some(_) => {
            let v = f64_p(p, "scale").ok_or_else(|| bad(cmd, "`scale` must be a number in (0.0, 1.0]"))?;
            if !v.is_finite() || v <= 0.0 || v > 1.0 {
                return Err(bad(cmd, "`scale` must be in (0.0, 1.0]"));
            }
            v
        }
    };
    let model = str_p(p, "model").map(str::trim).filter(|m| !m.is_empty()).unwrap_or(DEFAULT_MODEL).to_string();
    if !valid_model_name(&model) {
        return Err(bad(cmd, "`model` contains invalid characters"));
    }
    let max_retries = match p.get("maxRetries") {
        None => DEFAULT_MAX_RETRIES,
        Some(_) => {
            let r = usize::try_from(u64_p(p, "maxRetries").ok_or_else(|| bad(cmd, "`maxRetries` must be a non-negative integer"))?)
                .map_err(|_| bad(cmd, "`maxRetries` is out of range"))?;
            if r > MAX_RETRIES {
                return Err(bad(cmd, format!("`maxRetries` must be at most {MAX_RETRIES}")));
            }
            r
        }
    };
    let include_disabled = bool_p(p, "includeDisabled").unwrap_or(false);
    let dry_run = bool_p(p, "dryRun").unwrap_or(false);
    let custom_prompt = str_p(p, "prompt").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);

    let api_key = resolve_api_key(p, has_custom_labeler)?;

    Ok(Options { track, clip_filter, positions, scope, scale, model, api_key, max_retries, include_disabled, dry_run, custom_prompt })
}

fn parse_positions(p: &Value, cmd: &str) -> Result<Vec<f64>> {
    match p.get("positions") {
        None => Ok(DEFAULT_POSITIONS.to_vec()),
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| bad(cmd, "`positions` must be an array of numbers in [0.0, 1.0]"))?;
            if arr.is_empty() || arr.len() > MAX_FRAMES {
                return Err(bad(cmd, format!("`positions` must have 1 to {MAX_FRAMES} entries")));
            }
            let mut out = Vec::with_capacity(arr.len());
            for elem in arr {
                let f = elem.as_f64().ok_or_else(|| bad(cmd, "`positions` entries must be numbers"))?;
                if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                    return Err(bad(cmd, "`positions` entries must be in [0.0, 1.0]"));
                }
                out.push(f);
            }
            Ok(out)
        }
    }
}

fn resolve_api_key(p: &Value, has_custom_labeler: bool) -> Result<String> {
    if let Some(k) = str_p(p, "apiKey").map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(k.to_string());
    }
    if let Ok(k) = std::env::var(API_KEY_ENV) {
        let trimmed = k.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
    }
    if has_custom_labeler {
        return Ok(String::new());
    }
    #[cfg(all(feature = "ai-label", not(target_arch = "wasm32")))]
    {
        Err(bad("clip.autoLabel", format!("missing API key: pass `apiKey` or set {API_KEY_ENV}")))
    }
    #[cfg(not(all(feature = "ai-label", not(target_arch = "wasm32"))))]
    {
        Err(EngineError::Other("auto AI labeling requires building with the `ai-label` feature or installing a ClipLabeler".into()))
    }
}

fn valid_model_name(model: &str) -> bool {
    !model.is_empty() && model.len() <= 128 && model.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn collect_targets(s: &Session, opts: &Options) -> Result<(filmcraft_project::ItemId, FrameRate, Vec<TargetClip>, usize)> {
    let seq_id = s.state.active_sequence.ok_or_else(|| bad("clip.autoLabel", "no active sequence"))?;
    let seq = s.project.sequence(seq_id).ok_or_else(|| bad("clip.autoLabel", "active sequence not found"))?;
    let rate = seq.settings.frame_rate;
    let video_tracks = seq.tracks(TrackKind::Video);
    let track = video_tracks.get(opts.track).ok_or_else(|| bad("clip.autoLabel", format!("video track {} does not exist", opts.track)))?;

    let mut targets: Vec<TargetClip> =
        track.items.iter().filter(|it| opts.clip_filter.as_ref().is_none_or(|ids| ids.contains(&it.id))).map(TargetClip::from_track_item).collect();
    targets.sort_by_key(|c| (c.start, c.id));

    let mut skipped = 0usize;
    let selected: Vec<TargetClip> = targets
        .into_iter()
        .filter(|c| {
            if (!c.enabled && !opts.include_disabled) || c.duration.0 <= 0 {
                skipped += 1;
                return false;
            }
            true
        })
        .collect();

    if selected.is_empty() {
        return Err(bad("clip.autoLabel", "no eligible video clips to label"));
    }
    Ok((seq_id, rate, selected, skipped))
}

fn sample_times(start: Tick, duration: Tick, rate: FrameRate, positions: &[f64]) -> Vec<Tick> {
    if duration.0 <= 0 {
        return Vec::new();
    }
    let last = Tick(start.0 + duration.0 - 1);
    let mut out = Vec::with_capacity(positions.len());
    for &pos in positions {
        let offset = (duration.0 as f64 * pos).round() as i64;
        let raw = Tick(start.0.saturating_add(offset)).clamp(start, last);
        let frame = rate.frame_at(raw);
        let snapped = rate.tick_of(frame).clamp(start, last);
        out.push(snapped);
    }
    out
}

fn sample_clip_jpegs(s: &Session, seq_id: ItemId, clip: &TargetClip, rate: FrameRate, opts: &Options) -> Result<(Vec<i64>, Vec<Vec<u8>>)> {
    let times = sample_times(clip.start, clip.duration, rate, &opts.positions);
    let provider = s.media.full_res_provider(s.project.clone(), s.services.clone());
    let provider = ExactSources(&provider);
    let mut frames_jpeg = Vec::with_capacity(times.len());
    let mut ticks = Vec::with_capacity(times.len());

    for t in times {
        let _ = filmcraft_media::pending::take();
        let img = match opts.scope {
            Scope::Program => {
                let render_opts = RenderOptions { scale: opts.scale as f32, captions: false, ..Default::default() };
                Some(render_sequence(&s.project, seq_id, t, render_opts, &provider))
            }
            Scope::Source => {
                let mt = s
                    .project
                    .sequence(seq_id)
                    .and_then(|seq| seq.find_item(clip.id))
                    .map(|(_, it)| it.source_time_at(t))
                    .ok_or_else(|| bad("clip.autoLabel", format!("clip {} not found in sequence", clip.id.0)))?;
                render_item(&s.project, clip.item, mt, opts.scale as f32, &provider)
            }
        };
        if filmcraft_media::pending::take() {
            return Err(EngineError::Other("a frame is still loading; try auto-labeling again in a moment".into()));
        }
        let img = img.ok_or_else(|| bad("clip.autoLabel", format!("cannot decode frame for clip {}", clip.id.0)))?;
        let jpeg = filmcraft_export::still::encode(&img, StillFormat::Jpeg, 8).map_err(|e| EngineError::Other(e.to_string()))?;
        frames_jpeg.push(jpeg);
        ticks.push(t.0);
    }
    Ok((ticks, frames_jpeg))
}

fn auto_label_clips(s: &mut Session, p: &Value) -> Result<Value> {
    let custom_labeler = s.clip_labeler.clone();
    let opts = parse_options(p, custom_labeler.is_some())?;
    let (seq_id, rate, targets, skipped) = collect_targets(s, &opts)?;

    #[cfg(all(feature = "ai-label", not(target_arch = "wasm32")))]
    let fallback_labeler: Option<std::sync::Arc<dyn ClipLabeler>> = if custom_labeler.is_none() { Some(std::sync::Arc::new(GeminiLabeler)) } else { None };
    #[cfg(not(all(feature = "ai-label", not(target_arch = "wasm32"))))]
    let fallback_labeler: Option<std::sync::Arc<dyn ClipLabeler>> = None;

    let labeler = custom_labeler
        .or(fallback_labeler)
        .ok_or_else(|| EngineError::Other("auto AI labeling requires building with the `ai-label` feature or installing a ClipLabeler".into()))?;

    let mut used_keys = s.used_auto_labels.clone();
    let mut used_display: Vec<String> = used_keys.iter().cloned().collect();
    used_display.sort();

    let mut results = Vec::with_capacity(targets.len());
    for (idx, clip) in targets.iter().enumerate() {
        let (frames, frames_jpeg) = sample_clip_jpegs(s, seq_id, clip, rate, &opts)?;
        let (label, attempts, used_fallback) =
            request_unique_label(labeler.as_ref(), &opts, clip, &frames_jpeg, &mut used_keys, &mut used_display, idx as u64 + 1)?;
        results.push(ClipResult { id: clip.id, previous_name: clip.name.clone(), label, frames, attempts, used_fallback });
    }

    if !opts.dry_run {
        let updates: Vec<(ClipId, String)> = results.iter().map(|r| (r.id, r.label.clone())).collect();
        s.edit("Auto AI Label Clips", |pr, _| {
            let seq = pr.sequence_mut(seq_id).ok_or_else(|| bad("clip.autoLabel", "active sequence not found"))?;
            for (clip_id, new_name) in updates {
                if let Some((_, item)) = seq.find_item_mut(clip_id) {
                    item.name = new_name;
                }
            }
            Ok(())
        })?;
        s.used_auto_labels = used_keys;
    }

    let json_results: Vec<Value> = results
        .iter()
        .map(|r| {
            json!({
                "clip": r.id.0,
                "previousName": r.previous_name,
                "label": r.label,
                "frames": r.frames,
                "attempts": r.attempts,
                "usedFallback": r.used_fallback,
            })
        })
        .collect();

    Ok(json!({
        "sequence": seq_id.0,
        "track": opts.track,
        "scope": opts.scope.as_str(),
        "model": opts.model,
        "dryRun": opts.dry_run,
        "clipCount": targets.len(),
        "labeledCount": results.len(),
        "skipped": skipped,
        "results": json_results,
    }))
}

fn request_unique_label(
    labeler: &dyn ClipLabeler,
    opts: &Options,
    clip: &TargetClip,
    frames_jpeg: &[Vec<u8>],
    used_keys: &mut HashSet<String>,
    used_display: &mut Vec<String>,
    seed: u64,
) -> Result<(String, usize, bool)> {
    let total_attempts = opts.max_retries.saturating_add(1);
    let mut attempts = 0usize;
    for _ in 0..total_attempts {
        attempts += 1;
        let prompt = build_prompt(opts.custom_prompt.as_deref(), used_display);
        let req = LabelRequest { model: &opts.model, prompt: &prompt, frames_jpeg, clip_name: &clip.name, used_labels: used_display, api_key: &opts.api_key };
        let raw = labeler.label_clip(&req)?;
        let candidate = sanitize_label(&raw);
        let key = normalize_key(&candidate);
        if !key.is_empty() && used_keys.insert(key.clone()) {
            used_display.push(key);
            return Ok((candidate, attempts, false));
        }
    }

    let fallback = unique_fallback_label(seed, used_keys);
    let key = normalize_key(&fallback);
    used_keys.insert(key.clone());
    used_display.push(key);
    Ok((fallback, attempts, true))
}

/// Build the constrained vision prompt requesting a punchy 1–2 word label while avoiding duplicates.
pub fn build_prompt(custom: Option<&str>, used_labels: &[String]) -> String {
    let base = custom.unwrap_or(
        "Look at these keyframes from a short video clip in chronological order. \
         Reply with ONLY a punchy 1 to 2 word action label describing what happens \
         (for example: \"Snack Thief\" or \"Jump Fail\"). \
         No punctuation, no quotes, no hashtags, no numbering, and no extra explanation.",
    );
    if used_labels.is_empty() {
        return base.to_string();
    }
    let tail_start = used_labels.len().saturating_sub(40);
    let avoid = used_labels[tail_start..].join(", ");
    format!("{base}\nDo NOT reuse any of these already-used labels: {avoid}.")
}

/// Clean a model response into a punchy 1–2 word Title Case label.
pub fn sanitize_label(raw: &str) -> String {
    let mut words: Vec<String> = Vec::new();
    for token in raw.split_whitespace() {
        if token.starts_with('#') {
            continue;
        }
        let cleaned: String = token.chars().filter(|c| c.is_alphanumeric() || *c == '-' || *c == '\'').collect();
        let trimmed = cleaned.trim_matches(|c: char| c == '-' || c == '\'');
        if trimmed.is_empty() {
            continue;
        }
        words.push(title_case(trimmed));
        if words.len() == 2 {
            break;
        }
    }
    words.join(" ")
}

fn title_case(word: &str) -> String {
    let mut chars = word.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::new();
    for c in first.to_uppercase() {
        out.push(c);
    }
    for c in chars {
        for lc in c.to_lowercase() {
            out.push(lc);
        }
    }
    out
}

/// Normalize a label into a case- and punctuation-insensitive deduplication key.
pub fn normalize_key(label: &str) -> String {
    let mut out = Vec::new();
    for token in label.split_whitespace() {
        let cleaned: String = token.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect();
        if !cleaned.is_empty() {
            out.push(cleaned);
        }
    }
    out.join(" ")
}

/// Deterministic unique 2-word fallback label when the model repeatedly collides or returns empty.
pub fn unique_fallback_label(seed: u64, used: &HashSet<String>) -> String {
    const ADJECTIVES: &[&str] = &["Wild", "Bold", "Quick", "Epic", "Sneaky", "Lucky", "Silly", "Sharp", "Bright", "Prime"];
    const NOUNS: &[&str] = &["Moment", "Move", "Twist", "Catch", "Flip", "Jump", "Spark", "Dash", "Save", "Clip"];

    let total = ADJECTIVES.len() * NOUNS.len();
    for step in 0..total {
        let idx = (seed as usize).wrapping_add(step) % total;
        let adj = ADJECTIVES[idx % ADJECTIVES.len()];
        let noun = NOUNS[(idx / ADJECTIVES.len()) % NOUNS.len()];
        let candidate = format!("{adj} {noun}");
        if !used.contains(&normalize_key(&candidate)) {
            return candidate;
        }
    }
    for n in 1u64.. {
        let candidate = format!("Clip {n}");
        if !used.contains(&normalize_key(&candidate)) {
            return candidate;
        }
    }
    "Unique Clip".to_string()
}

/// Build the Gemini `generateContent` JSON request body with inline base64 JPEG keyframes.
pub fn gemini_request_body(prompt: &str, frames_jpeg: &[Vec<u8>]) -> Value {
    let mut parts = Vec::with_capacity(frames_jpeg.len() + 1);
    parts.push(json!({ "text": prompt }));
    for bytes in frames_jpeg {
        parts.push(json!({
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": base64_encode(bytes),
            }
        }));
    }
    json!({
        "contents": [{ "parts": parts }],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 16,
        }
    })
}

/// Extract the generated label text from a Gemini `generateContent` JSON response.
pub fn parse_gemini_response(bytes: &[u8]) -> Result<String> {
    let v: Value = serde_json::from_slice(bytes).map_err(|e| EngineError::Other(format!("invalid Gemini response JSON: {e}")))?;
    let text = v
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array)
        .and_then(|parts| parts.iter().find_map(|p| p.get("text").and_then(Value::as_str)))
        .ok_or_else(|| EngineError::Other("Gemini response contained no text candidate".into()))?;
    Ok(text.to_string())
}

/// Standard RFC 4648 base64 encoding without line breaks.
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 { u32::from(chunk[1]) } else { 0 };
        let b2 = if chunk.len() > 2 { u32::from(chunk[2]) } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(char::from(TABLE[((triple >> 18) & 0x3f) as usize]));
        out.push(char::from(TABLE[((triple >> 12) & 0x3f) as usize]));
        if chunk.len() > 1 {
            out.push(char::from(TABLE[((triple >> 6) & 0x3f) as usize]));
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(char::from(TABLE[(triple & 0x3f) as usize]));
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(all(feature = "ai-label", not(target_arch = "wasm32")))]
struct GeminiLabeler;

#[cfg(all(feature = "ai-label", not(target_arch = "wasm32")))]
impl GeminiLabeler {
    fn agent() -> ureq::Agent {
        let provider = std::sync::Arc::new(rustls_rustcrypto::provider());
        ureq::Agent::config_builder()
            .tls_config(
                ureq::tls::TlsConfig::builder()
                    .provider(ureq::tls::TlsProvider::Rustls)
                    .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                    .unversioned_rustls_crypto_provider(provider)
                    .build(),
            )
            .timeout_connect(Some(std::time::Duration::from_secs(15)))
            .timeout_per_read(Some(std::time::Duration::from_secs(30)))
            .build()
            .into()
    }
}

#[cfg(all(feature = "ai-label", not(target_arch = "wasm32")))]
impl ClipLabeler for GeminiLabeler {
    fn label_clip(&self, req: &LabelRequest<'_>) -> Result<String> {
        use std::io::Read;

        let url = format!("https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent", req.model);
        let body = serde_json::to_vec(&gemini_request_body(req.prompt, req.frames_jpeg))
            .map_err(|e| EngineError::Other(format!("failed to encode Gemini request: {e}")))?;

        let resp = Self::agent()
            .post(&url)
            .header("Content-Type", "application/json")
            .header("x-goog-api-key", req.api_key)
            .send(body.as_slice())
            .map_err(|e| EngineError::Other(format!("Gemini API request failed: {e}")))?;

        let mut bytes = Vec::new();
        resp.into_body()
            .as_reader()
            .take(MAX_RESPONSE_BYTES)
            .read_to_end(&mut bytes)
            .map_err(|e| EngineError::Other(format!("failed to read Gemini response: {e}")))?;

        parse_gemini_response(&bytes)
    }
}
