//! Export sampled keyframes from a sequence's video clips into a ZIP archive.
//!
//! Command: `export.keyframes`. Produces `clip {i}/clip {i}_{k}.{ext}` entries inside a single
//! ZIP written via `craft-zip`, reusing `filmcraft_render` and `filmcraft_export::still`.

use std::path::Path;

use filmcraft_export::still::{self, StillFormat};
use filmcraft_project::{ItemId, TrackItem};
use filmcraft_render::{ExactSources, RenderOptions};
use filmcraft_time::{FrameRate, TICKS_PER_SECOND, Tick};
use serde_json::{Value, json};

use super::{Result, Session, bad, default_export_dir, expand_home, file_safe, sequence_param};
use crate::EngineError;

const COMMAND: &str = "export.keyframes";
const DEFAULT_POSITIONS: [f64; 3] = [0.15, 0.5, 0.85];
const MAX_POSITIONS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scope {
    Program,
    Source,
}

impl Scope {
    fn as_str(self) -> &'static str {
        match self {
            Self::Program => "program",
            Self::Source => "source",
        }
    }
}

fn parse_scope(params: &Value) -> Result<Scope> {
    match params.get("scope") {
        None | Some(Value::Null) => Ok(Scope::Program),
        Some(Value::String(v)) if v.eq_ignore_ascii_case("program") => Ok(Scope::Program),
        Some(Value::String(v)) if v.eq_ignore_ascii_case("source") => Ok(Scope::Source),
        _ => Err(bad(COMMAND, "scope must be \"program\" or \"source\"")),
    }
}

fn parse_format(params: &Value) -> Result<StillFormat> {
    match params.get("format") {
        None | Some(Value::Null) => Ok(StillFormat::Jpeg),
        Some(Value::String(v)) => StillFormat::parse(v).map_err(|e| bad(COMMAND, e.to_string())),
        _ => Err(bad(COMMAND, "format must be a string (jpg, png, tiff or bmp)")),
    }
}

fn parse_positions(params: &Value) -> Result<Vec<f64>> {
    let Some(val) = params.get("positions").filter(|v| !v.is_null()) else {
        return Ok(DEFAULT_POSITIONS.to_vec());
    };
    let arr = val.as_array().ok_or_else(|| bad(COMMAND, "positions must be an array of numbers in 0.0..=1.0"))?;
    if arr.is_empty() || arr.len() > MAX_POSITIONS {
        return Err(bad(COMMAND, format!("positions must contain between 1 and {MAX_POSITIONS} entries")));
    }
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        let pos = entry
            .as_f64()
            .filter(|p| p.is_finite() && (0.0..=1.0).contains(p))
            .ok_or_else(|| bad(COMMAND, "each position must be a finite number in 0.0..=1.0"))?;
        out.push(pos);
    }
    Ok(out)
}

fn parse_scale(params: &Value) -> Result<f32> {
    match params.get("scale") {
        None | Some(Value::Null) => Ok(1.0),
        Some(v) => v
            .as_f64()
            .filter(|s| s.is_finite() && *s > 0.0 && *s <= 1.0)
            .map(|s| s as f32)
            .ok_or_else(|| bad(COMMAND, "scale must be a finite number in (0.0, 1.0]")),
    }
}

fn parse_track(params: &Value) -> Result<usize> {
    match params.get("track") {
        None | Some(Value::Null) => Ok(0),
        Some(v) => v.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or_else(|| bad(COMMAND, "track must be a non-negative integer video track index")),
    }
}

fn parse_include_disabled(params: &Value) -> Result<bool> {
    match params.get("includeDisabled") {
        None | Some(Value::Null) => Ok(false),
        Some(v) => v.as_bool().ok_or_else(|| bad(COMMAND, "includeDisabled must be true or false")),
    }
}

fn output_path(s: &Session, params: &Value, seq_name: &str) -> Result<String> {
    match params.get("path") {
        None | Some(Value::Null) => {
            let dir = default_export_dir(s);
            let name = format!("{}.keyframes.zip", file_safe(seq_name));
            Ok(dir.join(name).to_string_lossy().into_owned())
        }
        Some(v) => {
            let raw = v.as_str().filter(|p| !p.trim().is_empty()).ok_or_else(|| bad(COMMAND, "path must be a non-empty string"))?;
            Ok(expand_home(raw))
        }
    }
}

/// Sample a frame time inside `[item.start, item.start + item.duration)` and snap it to the
/// sequence frame grid without spilling outside the clip.
fn sample_time(item: &TrackItem, position: f64, rate: FrameRate) -> Result<Tick> {
    if rate.num <= 0 || rate.den <= 0 {
        return Err(bad(COMMAND, "sequence frame rate must be positive"));
    }
    let last = item.start.0.saturating_add(item.duration.0.saturating_sub(1));
    let span = item.duration.0.saturating_sub(1).max(0) as f64;
    let offset = (span * position).round().clamp(0.0, span) as i64;
    let target = i128::from(item.start.0.saturating_add(offset));

    let unit = i128::from(TICKS_PER_SECOND).checked_mul(i128::from(rate.den)).ok_or_else(|| bad(COMMAND, "frame rate exceeds supported range"))?;
    let frame = target.checked_mul(i128::from(rate.num)).ok_or_else(|| bad(COMMAND, "clip timestamp exceeds supported range"))? / unit;
    let snapped = frame.checked_mul(unit).ok_or_else(|| bad(COMMAND, "clip timestamp exceeds supported range"))? / i128::from(rate.num);

    let clamped = snapped.clamp(i128::from(item.start.0), i128::from(last));
    Ok(Tick(i64::try_from(clamped).map_err(|_| bad(COMMAND, "clip timestamp exceeds supported range"))?))
}

struct KeyframesOptions {
    seq_id: ItemId,
    rate: FrameRate,
    positions: Vec<f64>,
    scope: Scope,
    format: StillFormat,
    scale: f32,
}

fn export_clip_frames(
    s: &Session,
    opts: &KeyframesOptions,
    clip: &TrackItem,
    clip_idx: usize,
    provider: &ExactSources<'_>,
    zip: &mut craft_zip::Writer,
) -> Result<Value> {
    let ext = opts.format.extension();
    let compression = match opts.format {
        StillFormat::Jpeg | StillFormat::Png => craft_zip::Compression::Stored,
        StillFormat::Tiff | StillFormat::Bmp => craft_zip::Compression::Deflated,
    };
    let render_opts = RenderOptions { scale: opts.scale, captions: true, ..Default::default() };
    let mut frames = Vec::with_capacity(opts.positions.len());

    for (frame_pos_idx, &pos) in opts.positions.iter().enumerate() {
        let timeline_time = sample_time(clip, pos, opts.rate)?;
        let render_time = match opts.scope {
            Scope::Program => timeline_time,
            Scope::Source => clip.source_time_at(timeline_time).max(Tick(0)),
        };

        // Match `file.exportFrame`: if a frame is still loading on web/async decoders, fail instead
        // of silently archiving a blank or partial picture.
        let _ = filmcraft_media::pending::take();
        let img = match opts.scope {
            Scope::Program => Some(filmcraft_render::render_sequence(&s.project, opts.seq_id, render_time, render_opts, provider)),
            Scope::Source => filmcraft_render::render_item(&s.project, clip.item, render_time, opts.scale, provider),
        };
        if filmcraft_media::pending::take() {
            return Err(EngineError::Other("a frame is still loading; export keyframes again in a moment".into()));
        }
        let img = img.ok_or_else(|| bad(COMMAND, format!("cannot decode frame for clip `{}`", clip.name)))?;
        let width = u32::try_from(img.w).map_err(|_| bad(COMMAND, "image width exceeds limits"))?;
        let height = u32::try_from(img.h).map_err(|_| bad(COMMAND, "image height exceeds limits"))?;
        let bytes = still::encode(&img, opts.format, 8).map_err(|e| EngineError::Other(e.to_string()))?;

        let entry = format!("clip {clip_idx}/clip {clip_idx}_{}.{ext}", frame_pos_idx + 1);
        zip.add(&entry, &bytes, compression).map_err(|e| EngineError::Other(e.to_string()))?;
        frames.push(json!({
            "entry": entry,
            "position": pos,
            "time": render_time.0,
            "timelineTime": timeline_time.0,
            "width": width,
            "height": height,
        }));
    }

    Ok(json!({
        "index": clip_idx,
        "clip": clip.id.0,
        "name": clip.name,
        "start": clip.start.0,
        "duration": clip.duration.0,
        "frames": frames,
    }))
}

/// Export sampled keyframes from each clip on a sequence video track as a ZIP archive.
pub(super) fn export_keyframes(s: &mut Session, params: &Value) -> Result<Value> {
    let seq_id = sequence_param(s, params, COMMAND)?;
    let seq_name = s.project.item(seq_id).map(|i| i.name.clone()).ok_or(EngineError::NoSequence)?;
    let seq = s.project.sequence(seq_id).ok_or(EngineError::NoSequence)?;

    let track_idx = parse_track(params)?;
    let track = seq.video_tracks.get(track_idx).ok_or_else(|| bad(COMMAND, format!("no video track V{} (index {track_idx})", track_idx + 1)))?;
    let positions = parse_positions(params)?;
    let format = parse_format(params)?;
    let scope = parse_scope(params)?;
    let scale = parse_scale(params)?;
    let include_disabled = parse_include_disabled(params)?;
    let path = output_path(s, params, &seq_name)?;
    let opts = KeyframesOptions { seq_id, rate: seq.settings.frame_rate, positions, scope, format, scale };

    let mut ordered: Vec<&TrackItem> = track.items.iter().collect();
    ordered.sort_by_key(|item| (item.start.0, item.id.0));

    let provider = s.media.full_res_provider(s.project.clone(), s.services.clone());
    let provider = ExactSources(&provider);
    let mut zip = craft_zip::Writer::new();

    let mut clips = Vec::new();
    let mut skipped = Vec::new();
    let mut frame_count = 0usize;

    for clip in ordered {
        if !clip.enabled && !include_disabled {
            skipped.push(json!({"clip": clip.id.0, "name": clip.name, "reason": "clip is disabled"}));
            continue;
        }
        if clip.duration.0 <= 0 {
            skipped.push(json!({"clip": clip.id.0, "name": clip.name, "reason": "clip has zero duration"}));
            continue;
        }
        if opts.scope == Scope::Source {
            match s.project.source_size(clip.item) {
                Some((w, h)) => {
                    if let Err(err) = filmcraft_project::validate_frame_size(w, h) {
                        skipped.push(json!({"clip": clip.id.0, "name": clip.name, "reason": err.to_string()}));
                        continue;
                    }
                }
                None => {
                    skipped.push(json!({"clip": clip.id.0, "name": clip.name, "reason": "clip has no source video"}));
                    continue;
                }
            }
        }
        let clip_idx = clips.len() + 1;
        let info = export_clip_frames(s, &opts, clip, clip_idx, &provider, &mut zip)?;
        frame_count += opts.positions.len();
        clips.push(info);
    }

    if clips.is_empty() {
        return Err(bad(COMMAND, format!("no exportable video clips on track V{}", track_idx + 1)));
    }

    let archive = zip.finish().map_err(|e| EngineError::Other(e.to_string()))?;
    if let Some(dir) = Path::new(&path).parent().filter(|d| !d.as_os_str().is_empty() && !s.services.export_in_memory()) {
        std::fs::create_dir_all(dir).map_err(|e| EngineError::Other(format!("{}: {e}", dir.display())))?;
    }
    s.services.write_file(&path, &archive).map_err(|e| EngineError::Other(format!("{path}: {e}")))?;
    s.toast(format!("Exported {frame_count} keyframes to {path}"));

    Ok(json!({
        "path": path,
        "sequence": seq_id.0,
        "track": track_idx,
        "scope": opts.scope.as_str(),
        "format": opts.format.extension(),
        "clipCount": clips.len(),
        "frameCount": frame_count,
        "skipped": skipped,
        "clips": clips,
    }))
}
