//! Batch import of TikTok video links into the Project panel (media pool).
//!
//! Command: `file.importTikTok`. Validates each URL, resolves a direct MP4 link through
//! `tikwm.com` (or a caller-supplied `proxy` prefix), downloads the video files into a local
//! folder, and imports them into the Project panel via `file.import`.

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::process::Command;

use serde_json::{Value, json};

use crate::commands::{CommandSpec, always, bad, str_p, u64_p};
use crate::{EngineError, Result, Session};

const COMMAND: &str = "file.importTikTok";
const MAX_URLS: usize = 50;
const MAX_TITLE_LEN: usize = 48;

pub(crate) fn commands() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: COMMAND,
        label: "Import TikTok Links…",
        menu: &["File"],
        shortcut: None,
        params: r#"{"urls":[str]?,"text":str?,"bin":id?,"dir":str?,"proxy":str?}"#,
        enabled: always,
        run: import_tiktok,
        journal: true,
        named: crate::commands::NamedKeys::NONE,
    }]
}

/// Returns `true` only for `https://` URLs targeting `tiktok.com` (or a subdomain such as
/// `www.tiktok.com`, `vm.tiktok.com`, `vt.tiktok.com`).
pub(crate) fn is_valid_tiktok_url(raw: &str) -> bool {
    let trimmed = raw.trim();
    let Some(rest) = trimmed.strip_prefix("https://") else {
        return false;
    };
    let host_and_port = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = host_and_port.split(':').next().unwrap_or("").to_ascii_lowercase();
    host == "tiktok.com" || host.ends_with(".tiktok.com")
}

/// RFC 3986 percent-encoding for URL query values.
pub(crate) fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 3 / 2);
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(hex_upper(b >> 4));
            out.push(hex_upper(b & 0x0F));
        }
    }
    out
}

fn hex_upper(n: u8) -> char {
    match n {
        0..=9 => (b'0' + n) as char,
        _ => (b'A' + (n - 10)) as char,
    }
}

fn normalize_media_url(raw: &str) -> Option<String> {
    let u = raw.trim();
    if u.is_empty() {
        return None;
    }
    if u.starts_with("//") { Some(format!("https:{u}")) } else { Some(u.to_string()) }
}

/// Extract `(play_url, optional_title)` from a `tikwm.com`-style JSON response.
pub(crate) fn extract_play_url(doc: &Value) -> Option<(String, Option<String>)> {
    let data = doc.get("data");
    let play = data
        .and_then(|d| d.get("hdplay"))
        .or_else(|| data.and_then(|d| d.get("play")))
        .or_else(|| doc.get("play"))
        .or_else(|| doc.get("url"))
        .and_then(Value::as_str)
        .and_then(normalize_media_url)?;
    let title = data.and_then(|d| d.get("title")).or_else(|| doc.get("title")).and_then(Value::as_str).map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    Some((play, title))
}

fn parse_urls(params: &Value) -> (Vec<String>, Vec<Value>) {
    let mut raw = Vec::new();
    if let Some(arr) = params.get("urls").and_then(Value::as_array) {
        for v in arr {
            if let Some(s) = v.as_str() {
                let s = s.trim();
                if !s.is_empty() {
                    raw.push(s.to_string());
                }
            }
        }
    }
    if let Some(text) = str_p(params, "text") {
        for line in text.lines() {
            let s = line.trim();
            if !s.is_empty() {
                raw.push(s.to_string());
            }
        }
    }

    let mut valid = Vec::new();
    let mut skipped = Vec::new();
    for url in raw {
        if is_valid_tiktok_url(&url) {
            valid.push(url);
        } else {
            skipped.push(json!({"url": url, "reason": "not a valid https:// TikTok URL"}));
        }
    }
    (valid, skipped)
}

#[cfg(not(target_arch = "wasm32"))]
fn default_download_dir(s: &Session) -> PathBuf {
    if let Some(parent) = s.path.as_deref().and_then(|p| Path::new(p).parent()).filter(|d| !d.as_os_str().is_empty()) {
        return parent.join("TikTok Imports");
    }
    crate::export_tools::default_export_dir(s).join("TikTok Imports")
}

#[cfg(not(target_arch = "wasm32"))]
fn unique_mp4_path(dir: &Path, title: Option<&str>, index: usize) -> PathBuf {
    let fallback = format!("tiktok-{index}");
    let base_raw = title.filter(|t| !t.trim().is_empty()).unwrap_or(&fallback);
    let truncated: String = base_raw.chars().take(MAX_TITLE_LEN).collect();
    let stem = crate::export_tools::file_safe(&truncated);
    let candidate = dir.join(format!("{stem}.mp4"));
    if !candidate.exists() {
        return candidate;
    }
    for n in 2..=9999 {
        let next = dir.join(format!("{stem}-{n}.mp4"));
        if !next.exists() {
            return next;
        }
    }
    dir.join(format!("tiktok-{index}-{}.mp4", std::process::id()))
}

#[cfg(not(target_arch = "wasm32"))]
fn fetch_json(url: &str) -> std::result::Result<Value, String> {
    let out = Command::new("curl")
        .args(["-sSL", "--fail-with-body", "--max-time", "20", "-A", "FilmCraft/1.0", url])
        .output()
        .map_err(|e| format!("failed to run curl: {e}"))?;
    if !out.status.success() {
        return Err(format!("metadata request failed (exit {:?})", out.status.code()));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| format!("invalid JSON response: {e}"))
}

#[cfg(not(target_arch = "wasm32"))]
fn download_mp4(url: &str, dest: &Path) -> std::result::Result<(), String> {
    let dest_str = dest.to_string_lossy();
    let out = Command::new("curl")
        .args(["-sSL", "--fail", "--max-time", "60", "-A", "FilmCraft/1.0", "-o", &dest_str, url])
        .output()
        .map_err(|e| format!("failed to run curl: {e}"))?;
    if !out.status.success() {
        let _ = std::fs::remove_file(dest);
        return Err(format!("MP4 download failed (exit {:?})", out.status.code()));
    }
    let meta = std::fs::metadata(dest).map_err(|e| format!("downloaded file missing: {e}"))?;
    if meta.len() == 0 {
        let _ = std::fs::remove_file(dest);
        return Err("downloaded MP4 is empty".into());
    }
    // Reject HTML error pages disguised as MP4 responses.
    if let Ok(bytes) = std::fs::read(dest)
        && bytes.first() == Some(&b'<')
    {
        let _ = std::fs::remove_file(dest);
        return Err("server returned HTML instead of MP4".into());
    }
    Ok(())
}

fn import_tiktok(s: &mut Session, params: &Value) -> Result<Value> {
    let (urls, skipped) = parse_urls(params);
    if urls.is_empty() {
        return Err(bad(COMMAND, "provide at least one valid https:// TikTok URL in `urls` or `text`"));
    }
    if urls.len() > MAX_URLS {
        return Err(bad(COMMAND, format!("at most {MAX_URLS} TikTok URLs can be imported per batch")));
    }

    #[cfg(target_arch = "wasm32")]
    {
        let _ = (s, skipped);
        Err(EngineError::Other("importing TikTok links is not supported in the web build; download the MP4 locally and import it".into()))
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let dir = match str_p(params, "dir").filter(|d| !d.trim().is_empty()) {
            Some(raw) => PathBuf::from(crate::export_tools::expand_home(raw)),
            None => default_download_dir(s),
        };
        std::fs::create_dir_all(&dir).map_err(|e| EngineError::Other(format!("{}: {e}", dir.display())))?;

        let proxy = str_p(params, "proxy").map(str::trim).filter(|p| !p.is_empty());
        let mut downloaded_paths = Vec::new();
        let mut results = Vec::with_capacity(urls.len());
        let mut failed = 0usize;

        for (i, url) in urls.iter().enumerate() {
            let api = match proxy {
                Some(prefix) => format!("{prefix}{}", percent_encode(url)),
                None => format!("https://tikwm.com/api/?url={}&hd=1", percent_encode(url)),
            };
            let fetched = fetch_json(&api).and_then(|doc| {
                let (play, title) = extract_play_url(&doc).ok_or_else(|| "API response contained no video URL".to_string())?;
                let dest = unique_mp4_path(&dir, title.as_deref(), i + 1);
                download_mp4(&play, &dest)?;
                Ok((dest, title))
            });
            match fetched {
                Ok((dest, title)) => {
                    let path_str = dest.to_string_lossy().into_owned();
                    downloaded_paths.push(path_str.clone());
                    results.push(json!({
                        "url": url,
                        "status": "downloaded",
                        "title": title,
                        "path": path_str,
                    }));
                }
                Err(err) => {
                    failed += 1;
                    results.push(json!({
                        "url": url,
                        "status": "failed",
                        "error": err,
                    }));
                }
            }
        }

        let mut import_result = Value::Null;
        if !downloaded_paths.is_empty() {
            let mut import_params = json!({"paths": downloaded_paths});
            if let Some(bin) = u64_p(params, "bin") {
                import_params["bin"] = json!(bin);
            }
            import_result = s.execute("file.import", import_params)?;
        }

        let imported = downloaded_paths.len();
        s.toast(format!("TikTok import: {imported} imported, {failed} failed, {} skipped", skipped.len()));
        Ok(json!({
            "dir": dir.to_string_lossy(),
            "imported": imported,
            "failed": failed,
            "skipped": skipped,
            "results": results,
            "import": import_result,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_tiktok_https_urls_only() {
        assert!(is_valid_tiktok_url("https://www.tiktok.com/@cat/video/1234567890"));
        assert!(is_valid_tiktok_url("https://tiktok.com/@cat/video/1"));
        assert!(is_valid_tiktok_url("https://vt.tiktok.com/ZS12345/"));
        assert!(is_valid_tiktok_url("https://vm.tiktok.com/ZM999/"));
        assert!(!is_valid_tiktok_url("http://www.tiktok.com/@cat/video/1"));
        assert!(!is_valid_tiktok_url("https://faketiktok.com/@cat/video/1"));
        assert!(!is_valid_tiktok_url("https://example.com/video.mp4"));
        assert!(!is_valid_tiktok_url("not a url"));
    }

    #[test]
    fn percent_encodes_query_reserved_characters() {
        assert_eq!(percent_encode("https://tiktok.com/@a/1?x=y&z=2"), "https%3A%2F%2Ftiktok.com%2F%40a%2F1%3Fx%3Dy%26z%3D2");
    }

    #[test]
    fn extracts_play_url_and_title_from_api_payloads() {
        let hd = json!({"data": {"hdplay": "//cdn.example/hd.mp4", "play": "https://cdn.example/sd.mp4", "title": "  Funny Cat  "}});
        assert_eq!(extract_play_url(&hd), Some(("https://cdn.example/hd.mp4".into(), Some("Funny Cat".into()))));

        let fallback = json!({"play": "https://cdn.example/plain.mp4"});
        assert_eq!(extract_play_url(&fallback), Some(("https://cdn.example/plain.mp4".into(), None)));

        assert_eq!(extract_play_url(&json!({"data": {}})), None);
    }

    #[test]
    fn parses_mixed_urls_and_text_separating_invalid_lines() {
        let params = json!({
            "urls": ["https://www.tiktok.com/@a/video/1", "https://example.com/bad"],
            "text": "\n  https://vt.tiktok.com/ABC/  \nnot-a-link\n"
        });
        let (valid, skipped) = parse_urls(&params);
        assert_eq!(valid, vec!["https://www.tiktok.com/@a/video/1", "https://vt.tiktok.com/ABC/"]);
        assert_eq!(skipped.len(), 2);
    }

    #[test]
    fn rejects_batch_with_no_valid_tiktok_urls() {
        let mut s = Session::default();
        let err = s.execute(COMMAND, json!({"text": "https://example.com/video.mp4\n"})).unwrap_err();
        assert!(err.to_string().contains("TikTok"), "unexpected error: {err}");
    }
}
