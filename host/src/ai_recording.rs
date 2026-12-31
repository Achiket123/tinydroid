//! Delta recording bundle: timeline evidence without continuous video.
//!
//! A run is recorded as keyframes only when the screen template changes,
//! changed/transient crops, OCR/tree/diff packets, storyboard images,
//! actions, checker evidence and replay lines. Unchanged watcher frames
//! are summarized, never appended one by one. The HTML player is
//! self-contained (relative artifact refs, no CDN) and MP4/WebM/GIF are
//! export-only through ffmpeg when the user asks for them.

use crate::ai_file;
use crate::ai_http;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Debug, Default)]
pub struct WatcherDelta {
    /// Milliseconds from capture start (watcher sample time).
    pub t_offset_ms: u64,
    pub kind: String,
    pub text: String,
    pub detail: String,
    pub rect: Option<(usize, usize, usize, usize)>,
    pub ocr_input: Option<(usize, usize)>,
    pub crop_jpeg: Option<Vec<u8>>,
    pub diff_pct: f64,
    pub changed_cells: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Event {
    pub seq: usize,
    pub t_ms: u64,
    pub kind: String,
    pub step: usize,
    pub task_idx: usize,
    pub task: String,
    pub title: String,
    pub detail: String,
    pub template: String,
    pub fingerprint: String,
    pub screen_kind: String,
    pub artifact: String,
    pub action: String,
    pub x: Option<f32>,
    pub y: Option<f32>,
    pub x2: Option<f32>,
    pub y2: Option<f32>,
    pub width: usize,
    pub height: usize,
    pub thinking: String,
    pub tool: String,
    pub checker: String,
    pub diff: String,
}

impl Event {
    pub fn new(kind: &str, detail: impl Into<String>) -> Self {
        Self { kind: kind.to_string(), detail: detail.into(), ..Default::default() }
    }
    fn json(&self) -> String {
        let num = |v: Option<f32>| v.map(|n| format!("{n:.1}")).unwrap_or_else(|| "null".into());
        format!(
            "{{\"seq\":{},\"t_ms\":{},\"kind\":{},\"step\":{},\"task_idx\":{},\"task\":{},\"title\":{},\"detail\":{},\"template\":{},\"fingerprint\":{},\"screen_kind\":{},\"artifact\":{},\"action\":{},\"x\":{},\"y\":{},\"x2\":{},\"y2\":{},\"width\":{},\"height\":{},\"thinking\":{},\"tool\":{},\"checker\":{},\"diff\":{}}}",
            self.seq, self.t_ms,
            ai_http::json_string(&self.kind), self.step, self.task_idx,
            ai_http::json_string(&self.task), ai_http::json_string(&self.title),
            ai_http::json_string(&self.detail), ai_http::json_string(&self.template),
            ai_http::json_string(&self.fingerprint), ai_http::json_string(&self.screen_kind),
            ai_http::json_string(&self.artifact), ai_http::json_string(&self.action),
            num(self.x), num(self.y), num(self.x2), num(self.y2), self.width, self.height,
            ai_http::json_string(&self.thinking), ai_http::json_string(&self.tool),
            ai_http::json_string(&self.checker), ai_http::json_string(&self.diff),
        )
    }
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub enabled: bool,
    pub dir: String,
    pub ocr_delta: bool,
    pub max_crops: usize,
    pub keyframe_quality: i32,
    pub keyframe_max_kb: usize,
    pub export: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            enabled: true,
            dir: "runs".into(),
            ocr_delta: true,
            max_crops: 3,
            keyframe_quality: 55,
            keyframe_max_kb: 96,
            export: "none".into(),
        }
    }
}

pub struct Recorder {
    pub settings: Settings,
    pub dir: PathBuf,
    pub run_id: String,
    pub goal: String,
    pub mode: String,
    started: Instant,
    base_ms: u64,
    events: Vec<Event>,
    replay: Vec<String>,
    keyframes: Vec<(u64, String)>,
    bytes: u64,
    crop_count: usize,
    keyframe_count: usize,
    packet_count: usize,
    no_change_frames: u64,
    status: String,
    summary: String,
    last_event_key: String,
    exported: String,
}

impl Recorder {
    pub fn create_at(settings: Settings, mode: &str, goal: &str, dir: PathBuf) -> Option<Self> {
        let dir_text = dir.to_string_lossy().into_owned();
        let mut settings = settings;
        settings.dir = dir.parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
        Self::create_inner(settings, mode, goal, Some(&dir_text), true)
    }

    pub fn create(settings: Settings, mode: &str, goal: &str, resumed_dir: Option<&str>) -> Option<Self> {
        Self::create_inner(settings, mode, goal, resumed_dir, false)
    }

    fn create_inner(settings: Settings, mode: &str, goal: &str, resumed_dir: Option<&str>, exact_dir: bool) -> Option<Self> {
        if !settings.enabled { return None; }
        let millis = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
        let (dir, run_id, resumed) = if let Some(existing) = resumed_dir.filter(|d| exact_dir || Path::new(d).join("recording.jsonl").exists()) {
            let path = PathBuf::from(existing);
            let id = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "resumed".into());
            let resumed = path.join("recording.jsonl").exists();
            (path, id, resumed)
        } else {
            let id = format!("{}-{millis}-{}", mode, std::process::id());
            (Path::new(&settings.dir).join(&id), id, false)
        };
        for sub in ["frames", "crops", "storyboards", "packets"] {
            if let Err(e) = std::fs::create_dir_all(dir.join(sub)) {
                eprintln!("AI recording: cannot create {}: {e}; recording disabled, run continues", dir.display());
                return None;
            }
        }
        let mut recorder = Self {
            settings, dir, run_id, goal: goal.to_string(), mode: mode.to_string(),
            started: Instant::now(), base_ms: 0, events: Vec::new(), replay: Vec::new(),
            keyframes: Vec::new(), bytes: 0, crop_count: 0, keyframe_count: 0,
            packet_count: 0, no_change_frames: 0, status: "running".into(),
            summary: String::new(), last_event_key: String::new(), exported: String::new(),
        };
        if resumed {
            // App-launch re-exec: keep the same bundle, continue seq/time.
            if let Ok(text) = std::fs::read_to_string(recorder.dir.join("recording.jsonl")) {
                let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
                recorder.base_ms = lines.last()
                    .and_then(|l| l.split("\"t_ms\":").nth(1))
                    .and_then(|v| v.split(',').next())
                    .and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
                // Events are re-read by the player from recording.jsonl;
                // keep placeholders so seq/manifest counts stay honest.
                recorder.events = lines.iter().enumerate().map(|(i, _)| Event {
                    seq: i + 1, kind: "resumed_history".into(), ..Default::default()
                }).collect();
                recorder.bytes = text.len() as u64;
            }
            if let Ok(text) = std::fs::read_to_string(recorder.dir.join("replay.jsonl")) {
                recorder.replay = text.lines().filter(|l| !l.trim().is_empty()).map(|l| l.to_string()).collect();
            }
            eprintln!("AI recording: resumed bundle {} events={} report={}",
                recorder.dir.display(), recorder.events.len(), recorder.report_path().display());
        } else {
            eprintln!("AI recording: bundle={} report={} format=delta(no-mp4) ocr_delta={} max_crops={} export={}",
                recorder.dir.display(), recorder.report_path().display(),
                recorder.settings.ocr_delta, recorder.settings.max_crops, recorder.settings.export);
        }
        recorder.persist();
        Some(recorder)
    }

    pub fn report_path(&self) -> PathBuf { self.dir.join("report.html") }
    pub fn elapsed_ms(&self) -> u64 { self.base_ms + self.started.elapsed().as_millis() as u64 }
    pub fn event_count(&self) -> usize { self.events.len() }
    pub fn size_bytes(&self) -> u64 { self.bytes }

    pub fn status_line(&self) -> String {
        format!("recording={} events={} keyframes={} crops={} packets={} no_change_frames={} size~{}KB report={}",
            self.dir.display(), self.events.len(), self.keyframe_count, self.crop_count,
            self.packet_count, self.no_change_frames, self.bytes.div_ceil(1024), self.report_path().display())
    }

    /// Append one delta event. Exact repeats of the previous event
    /// (same kind+step+detail) are deduped; no_change is summarized.
    pub fn event(&mut self, mut event: Event) {
        if event.kind == "no_change" {
            self.no_change_frames += event.detail.parse::<u64>().unwrap_or(1);
            self.persist();
            return;
        }
        let key = format!("{}|{}|{}|{}", event.kind, event.step, event.task_idx, event.detail);
        if key == self.last_event_key && event.kind != "action_executed" { return; }
        self.last_event_key = key;
        event.seq = self.events.len() + 1;
        if event.t_ms == 0 { event.t_ms = self.elapsed_ms(); }
        self.bytes += event.json().len() as u64 + 1;
        self.events.push(event);
        self.persist();
    }

    pub fn note_no_change(&mut self, frames: u64) {
        if frames == 0 { return; }
        self.no_change_frames += frames;
        self.persist();
    }

    pub fn save_keyframe(&mut self, step: usize, jpeg: &[u8]) -> String {
        if jpeg.is_empty() { return String::new(); }
        self.keyframe_count += 1;
        let rel = format!("frames/keyframe-{:04}-step-{step:03}.jpg", self.keyframe_count);
        if ai_file::write_bytes_nonfatal("AI recording keyframe", &self.dir.join(&rel), jpeg).saved {
            self.bytes += jpeg.len() as u64;
            self.keyframes.push((self.elapsed_ms(), rel.clone()));
            rel
        } else { String::new() }
    }

    pub fn save_crop(&mut self, step: usize, jpeg: &[u8]) -> String {
        if jpeg.is_empty() { return String::new(); }
        self.crop_count += 1;
        let rel = format!("crops/crop-{:04}-step-{step:03}.jpg", self.crop_count);
        if ai_file::write_bytes_nonfatal("AI recording crop", &self.dir.join(&rel), jpeg).saved {
            self.bytes += jpeg.len() as u64;
            rel
        } else { String::new() }
    }

    /// Reference an existing artifact (storyboard/packet/screenshot) by
    /// copying it into the bundle only when it is small; the original
    /// path stays the backward-compatible artifact.
    pub fn copy_artifact(&mut self, source: &Path, subdir: &str, name: &str) -> String {
        let Ok(bytes) = std::fs::read(source) else { return String::new() };
        if bytes.len() > 256 * 1024 { return String::new(); }
        let rel = format!("{subdir}/{name}");
        if ai_file::write_bytes_nonfatal("AI recording artifact", &self.dir.join(&rel), &bytes).saved {
            self.bytes += bytes.len() as u64;
            if subdir == "packets" { self.packet_count += 1; }
            rel
        } else { String::new() }
    }

    pub fn save_packet(&mut self, step: usize, text: &str) -> String {
        let rel = format!("packets/step-{step:03}.txt");
        if ai_file::write_text_nonfatal("AI recording packet", &self.dir.join(&rel), text).saved {
            self.bytes += text.len() as u64;
            self.packet_count += 1;
            rel
        } else { String::new() }
    }

    pub fn replay_line(&mut self, line: &str) {
        if line.trim().is_empty() { return; }
        self.replay.push(line.to_string());
        self.bytes += line.len() as u64 + 1;
        self.persist();
    }

    pub fn finish(&mut self, passed: bool, summary: &str) {
        self.status = if passed { "passed".into() } else if summary.contains("blocked_network") { "blocked_network".into() } else { "failed".into() };
        self.summary = summary.chars().take(600).collect();
        let mut event = Event::new(if passed { "run_passed" } else { "run_failed" }, summary);
        event.title = self.goal.clone();
        // Bypass dedupe for the terminal event.
        self.last_event_key.clear();
        self.event(event);
        self.export_if_requested();
        self.persist();
        eprintln!("AI recording: finished status={} {}", self.status, self.status_line());
    }

    fn manifest_json(&self) -> String {
        format!(
            "{{\"run_id\":{},\"mode\":{},\"goal\":{},\"status\":{},\"summary\":{},\"format\":\"delta-recording\",\"video\":\"none (export on demand)\",\"events\":{},\"keyframes\":{},\"crops\":{},\"packets\":{},\"no_change_frames\":{},\"size_bytes_est\":{},\"duration_ms\":{},\"report\":\"report.html\",\"timeline\":\"recording.jsonl\",\"replay\":\"replay.jsonl\",\"export\":{},\"exported\":{},\"layout\":{{\"frames\":\"frames/keyframe-*.jpg\",\"crops\":\"crops/crop-*.jpg\",\"storyboards\":\"storyboards/*.jpg\",\"packets\":\"packets/step-*.txt\"}}}}",
            ai_http::json_string(&self.run_id), ai_http::json_string(&self.mode),
            ai_http::json_string(&self.goal), ai_http::json_string(&self.status),
            ai_http::json_string(&self.summary), self.events.len(), self.keyframe_count,
            self.crop_count, self.packet_count, self.no_change_frames, self.bytes,
            self.elapsed_ms(), ai_http::json_string(&self.settings.export),
            ai_http::json_string(&self.exported),
        )
    }

    fn timeline_jsonl(&self) -> String {
        // Resumed history placeholders are not rewritten: the on-disk
        // jsonl already holds them; only append in memory is not possible
        // here, so persist() rewrites only when no placeholder exists.
        self.events.iter().filter(|e| e.kind != "resumed_history")
            .map(|e| e.json()).collect::<Vec<_>>().join("\n")
    }

    fn persist(&self) {
        let timeline = self.timeline_jsonl();
        let has_history = self.events.iter().any(|e| e.kind == "resumed_history");
        if has_history {
            // Append only new events after the resumed history.
            let existing = std::fs::read_to_string(self.dir.join("recording.jsonl")).unwrap_or_default();
            let existing_lines = existing.lines().filter(|l| !l.trim().is_empty()).count();
            let new_lines: Vec<String> = self.events.iter()
                .filter(|e| e.kind != "resumed_history" && e.seq > existing_lines)
                .map(|e| e.json()).collect();
            if !new_lines.is_empty() {
                let mut text = existing;
                if !text.ends_with('\n') && !text.is_empty() { text.push('\n'); }
                text.push_str(&new_lines.join("\n"));
                text.push('\n');
                ai_file::write_text_nonfatal("AI recording timeline", &self.dir.join("recording.jsonl"), &text);
            }
        } else {
            ai_file::write_text_nonfatal("AI recording timeline", &self.dir.join("recording.jsonl"),
                &(timeline + if self.events.is_empty() { "" } else { "\n" }));
        }
        ai_file::write_text_nonfatal("AI recording replay", &self.dir.join("replay.jsonl"),
            &(self.replay.join("\n") + if self.replay.is_empty() { "" } else { "\n" }));
        ai_file::write_text_nonfatal("AI recording manifest", &self.dir.join("manifest.json"), &self.manifest_json());
        ai_file::write_text_nonfatal("AI recording report", &self.report_path(), &self.report_html());
    }

    fn report_html(&self) -> String {
        let events_json = format!("[{}]",
            self.events.iter().filter(|e| e.kind != "resumed_history")
                .map(|e| e.json()).collect::<Vec<_>>().join(","));
        report_html(&self.run_id, &self.goal, &self.status, &events_json)
    }

    /// Export plan: ffmpeg concat of keyframes with per-frame durations.
    /// Returns (concat_file_text, argv) without running anything.
    pub fn export_plan(&self, format: &str) -> (String, Vec<String>) {
        let mut concat = String::new();
        let frames = if self.keyframes.is_empty() {
            vec![(0u64, "frames/keyframe-0001-step-001.jpg".to_string())]
        } else { self.keyframes.clone() };
        for (i, (t_ms, rel)) in frames.iter().enumerate() {
            let next = frames.get(i + 1).map(|(t, _)| *t).unwrap_or(t_ms + 1000);
            let duration = ((next.saturating_sub(*t_ms)).max(200) as f64) / 1000.0;
            concat.push_str(&format!("file '{}'\nduration {duration:.3}\n", rel.replace('\'', "'\\''")));
        }
        if let Some((_, rel)) = frames.last() {
            concat.push_str(&format!("file '{}'\n", rel.replace('\'', "'\\''")));
        }
        let out = format!("recording.{format}");
        let argv = match format {
            "webm" => vec!["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "export-frames.txt",
                "-vf", "scale=720:-2,fps=5,format=yuv420p", "-c:v", "libvpx-vp9", "-b:v", "600k", &out],
            "gif" => vec!["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "export-frames.txt",
                "-vf", "fps=5,scale=360:-2:flags=lanczos", &out],
            _ => vec!["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "export-frames.txt",
                "-vf", "scale=720:-2,fps=5,format=yuv420p", "-c:v", "libx264", "-pix_fmt", "yuv420p", &out],
        }.into_iter().map(|s| s.to_string()).collect();
        (concat, argv)
    }

    fn export_if_requested(&mut self) {
        let format = self.settings.export.trim().to_ascii_lowercase();
        if format.is_empty() || format == "none" { return; }
        if !matches!(format.as_str(), "mp4" | "webm" | "gif") {
            eprintln!("AI recording export: unknown format {format:?}; use mp4|webm|gif|none. Bundle kept at {}", self.dir.display());
            return;
        }
        let (concat, argv) = self.export_plan(&format);
        ai_file::write_text_nonfatal("AI recording export plan", &self.dir.join("export-frames.txt"), &concat);
        let command_line = argv.join(" ");
        ai_file::write_text_nonfatal("AI recording export command", &self.dir.join("export-command.txt"),
            &format!("cd {}\n{command_line}\n", self.dir.display()));
        match std::process::Command::new("ffmpeg").arg("-version").output() {
            Ok(out) if out.status.success() => {}
            _ => {
                eprintln!("AI recording export: ffmpeg not found; {format} not exported. Install ffmpeg, then run: cd {} && {command_line}", self.dir.display());
                self.exported = format!("not exported: ffmpeg missing; see export-command.txt");
                return;
            }
        }
        match std::process::Command::new(&argv[0]).args(&argv[1..]).current_dir(&self.dir).output() {
            Ok(out) if out.status.success() => {
                self.exported = format!("recording.{format}");
                eprintln!("AI recording export: wrote {}", self.dir.join(&self.exported).display());
            }
            Ok(out) => {
                let detail = String::from_utf8_lossy(&out.stderr).chars().take(400).collect::<String>();
                eprintln!("AI recording export: ffmpeg failed ({format}): {detail}; bundle kept, retry with export-command.txt");
                self.exported = format!("export failed; see export-command.txt");
            }
            Err(e) => {
                eprintln!("AI recording export: could not run ffmpeg: {e}; bundle kept, retry with export-command.txt");
                self.exported = "export failed; see export-command.txt".into();
            }
        }
    }
}

/// Meaningful word delta between two normalized screen texts. Pure
/// numbers, clock/status noise and one-letter fragments are filtered so
/// the timeline records text that matters, not OCR jitter.
pub fn text_delta(previous: &str, current: &str) -> (Vec<String>, Vec<String>) {
    let words = |text: &str| -> HashSet<String> {
        text.split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_ascii_lowercase())
            .filter(|w| w.len() >= 3 && !w.chars().all(|c| c.is_ascii_digit()))
            .filter(|w| !(w.chars().next().is_some_and(|c| c.is_ascii_digit())
                && w.trim_start_matches(|c: char| c.is_ascii_digit()).len() <= 2))
            .filter(|w| !matches!(w.as_str(), "mb" | "gb" | "kb" | "am" | "pm" | "usb" | "wifi"))
            .collect()
    };
    let prev = words(previous);
    let curr = words(current);
    let mut added: Vec<String> = curr.difference(&prev).cloned().collect();
    let mut gone: Vec<String> = prev.difference(&curr).cloned().collect();
    added.sort();
    gone.sort();
    added.truncate(16);
    gone.truncate(16);
    (added, gone)
}

pub fn html_escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
        .replace('"', "&quot;").replace('\'', "&#39;")
}

fn report_html(run_id: &str, goal: &str, status: &str, events_json: &str) -> String {
    // Events JSON is embedded for file:// playback; escape the script
    // terminator so goal/screen text can never break out of the script.
    let safe_json = events_json.replace("</", "<\\/");
    format!(r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TinyDroid recording {run}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:0;background:#111;color:#eee}}
header{{padding:12px 16px;background:#1b1b1b;border-bottom:1px solid #333}}
h1{{font-size:16px;margin:0 0 4px}} .sub{{color:#aaa;font-size:13px;word-break:break-word}}
main{{display:grid;grid-template-columns:minmax(280px,460px) 1fr;gap:14px;padding:14px}}
@media(max-width:820px){{main{{grid-template-columns:1fr}}}}
.stage{{position:relative;background:#000;border:1px solid #333;border-radius:10px;overflow:hidden;min-height:320px}}
.stage img{{width:100%;display:block}}
.marker{{position:absolute;width:26px;height:26px;margin:-13px;border:3px solid #ffcf3f;border-radius:50%;box-shadow:0 0 0 2px #0008;pointer-events:none}}
.marker.swipe{{border-radius:4px}}
.controls{{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:10px 0}}
button,select,input{{background:#242424;color:#eee;border:1px solid #444;border-radius:7px;padding:7px 10px}}
input[type=range]{{flex:1;min-width:140px}}
.panel{{background:#1b1b1b;border:1px solid #333;border-radius:10px;padding:12px}}
.panel h2{{font-size:14px;margin:0 0 8px}} pre{{white-space:pre-wrap;word-break:break-word;font-size:12.5px;line-height:1.45}}
.list{{max-height:46vh;overflow:auto}} .ev{{padding:7px 8px;border-bottom:1px solid #2c2c2c;cursor:pointer;font-size:12.5px}}
.ev.active{{background:#2b3a55}} .kind{{color:#8ecbff;font-weight:600}} .t{{color:#999}}
</style></head><body>
<header><h1>TinyDroid delta recording {run}</h1>
<div class="sub">status: {status} · goal: {goal}</div>
<div class="sub">Delta bundle, not MP4: keyframes + changed crops + OCR/tree/diff packets + actions + checker evidence. Export MP4/WebM/GIF on demand with export-command.txt.</div></header>
<main>
<section>
<div class="stage" id="stage"><img id="frame" alt="recorded keyframe"><div class="marker" id="marker" hidden></div></div>
<div class="controls">
<button id="play" type="button">Play</button>
<input id="scrub" type="range" min="0" max="0" value="0" aria-label="Scrub timeline">
<select id="speed" aria-label="Playback speed"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option><option value="4">4x</option></select>
</div>
<div class="controls">
<select id="filter-task" aria-label="Filter by task"><option value="">All tasks</option></select>
<select id="filter-kind" aria-label="Filter by event"><option value="">All events</option></select>
<input id="filter-text" type="search" placeholder="Filter screen/text" aria-label="Filter text">
</div>
<div class="panel"><h2>Timeline</h2><div class="list" id="list"></div></div>
</section>
<section class="panel"><h2 id="detail-title">Event</h2><pre id="detail">No events yet.</pre></section>
</main>
<script>
const EVENTS = {events};
let idx = 0, playing = false, timer = null, lastFrame = '';
const $ = id => document.getElementById(id);
function visible() {{
  const task = $('filter-task').value, kind = $('filter-kind').value, q = $('filter-text').value.toLowerCase();
  return EVENTS.map((e,i)=>[e,i]).filter(([e]) =>
    (!task || String(e.task_idx) === task) && (!kind || e.kind === kind) &&
    (!q || JSON.stringify(e).toLowerCase().includes(q)));
}}
function renderList() {{
  const rows = visible();
  $('list').innerHTML = rows.map(([e,i]) =>
    '<div class="ev' + (i===idx?' active':'') + '" data-i="' + i + '"><span class="t">' +
    (e.t_ms/1000).toFixed(1) + 's</span> <span class="kind"></span> <span class="d"></span></div>').join('')
    || '<div class="ev">No matching events.</div>';
  [...$('list').children].forEach((el,n) => {{
    const pair = rows[n]; if (!pair) return;
    el.querySelector('.kind').textContent = pair[0].kind;
    el.querySelector('.d').textContent = (pair[0].title || pair[0].detail || '').slice(0,110);
    el.onclick = () => show(pair[1]);
  }});
}}
function show(i) {{
  if (!EVENTS.length) return;
  idx = Math.max(0, Math.min(i, EVENTS.length - 1));
  const e = EVENTS[idx];
  $('scrub').max = EVENTS.length - 1; $('scrub').value = idx;
  if (e.artifact && /\.(jpg|jpeg|png)$/i.test(e.artifact)) {{ lastFrame = e.artifact; $('frame').src = e.artifact; }}
  else if (lastFrame) $('frame').src = lastFrame;
  const marker = $('marker');
  if (e.x != null && e.y != null && e.width > 0 && e.height > 0) {{
    marker.hidden = false;
    marker.className = 'marker' + (e.x2 != null ? ' swipe' : '');
    marker.style.left = (e.x / e.width * 100) + '%';
    marker.style.top = (e.y / e.height * 100) + '%';
  }} else marker.hidden = true;
  $('detail-title').textContent = e.kind + ' · step ' + e.step + ' · task ' + (e.task_idx + 1);
  $('detail').textContent = [
    'time: ' + (e.t_ms/1000).toFixed(2) + 's',
    e.task ? 'task: ' + e.task : '',
    e.title ? 'screen: ' + e.title + ' (' + e.screen_kind + ' ' + e.template + ')' : '',
    e.detail ? 'detail: ' + e.detail : '',
    e.action ? 'action: ' + e.action : '',
    e.tool ? 'tool: ' + e.tool : '',
    e.checker ? 'checker: ' + e.checker : '',
    e.thinking ? 'thinking: ' + e.thinking : '',
    e.diff ? 'ocr diff: ' + e.diff : '',
    e.artifact ? 'artifact: ' + e.artifact : '',
    e.fingerprint ? 'fingerprint: ' + e.fingerprint : ''
  ].filter(Boolean).join('\n');
  renderList();
}}
function stop() {{ playing = false; $('play').textContent = 'Play'; if (timer) clearTimeout(timer); }}
function tick() {{
  if (!playing) return;
  if (idx >= EVENTS.length - 1) {{ stop(); return; }}
  const gap = Math.max(120, Math.min(2500, (EVENTS[idx+1].t_ms - EVENTS[idx].t_ms) || 600));
  timer = setTimeout(() => {{ show(idx + 1); tick(); }}, gap / Number($('speed').value || 1));
}}
$('play').onclick = () => {{
  if (playing) {{ stop(); return; }}
  if (idx >= EVENTS.length - 1) show(0);
  playing = true; $('play').textContent = 'Pause'; tick();
}};
$('scrub').oninput = e => {{ stop(); show(Number(e.target.value)); }};
for (const id of ['filter-task','filter-kind','filter-text']) $(id).oninput = renderList;
for (const t of [...new Set(EVENTS.map(e => e.task_idx))].sort((a,b)=>a-b)) {{
  const o = document.createElement('option'); o.value = t; o.textContent = 'Task ' + (t+1); $('filter-task').append(o);
}}
for (const k of [...new Set(EVENTS.map(e => e.kind))].sort()) {{
  const o = document.createElement('option'); o.value = k; o.textContent = k; $('filter-kind').append(o);
}}
show(0);
</script></body></html>"#,
        run = html_escape(run_id), goal = html_escape(goal),
        status = html_escape(status), events = safe_json)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_recorder(name: &str) -> Recorder {
        let dir = std::env::temp_dir().join(format!("tinydroid-recording-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Recorder::create(Settings { dir: dir.to_string_lossy().into_owned(), ..Default::default() },
            "ai", "test <goal> & \"quoted\"", None).unwrap()
    }

    #[test]
    fn delta_dedupe_and_no_change_summary() {
        let mut r = temp_recorder("dedupe");
        r.event(Event::new("run_started", "goal"));
        r.event(Event::new("run_started", "goal"));
        r.event(Event::new("no_change", "12"));
        r.note_no_change(3);
        assert_eq!(r.event_count(), 1);
        assert_eq!(r.no_change_frames, 15);
        let timeline = std::fs::read_to_string(r.dir.join("recording.jsonl")).unwrap();
        assert_eq!(timeline.lines().count(), 1);
        assert!(!timeline.contains("no_change"));
        let manifest = std::fs::read_to_string(r.dir.join("manifest.json")).unwrap();
        assert!(manifest.contains("\"no_change_frames\":15"), "{manifest}");
        let _ = std::fs::remove_dir_all(&r.dir);
    }

    #[test]
    fn text_delta_filters_numeric_and_status_noise() {
        let (added, gone) = text_delta(
            "contacts 12 22mb pending total 1499",
            "contacts 13 21mb failed total 1999 created",
        );
        assert_eq!(added, vec!["created".to_string(), "failed".to_string()]);
        assert_eq!(gone, vec!["pending".to_string()]);
    }

    #[test]
    fn report_escapes_goal_and_embeds_player() {
        let mut r = temp_recorder("report");
        let mut e = Event::new("transient_text", "saved </script><b>now</b>");
        e.artifact = "crops/crop-0001-step-001.jpg".into();
        e.x = Some(360.0); e.y = Some(640.0); e.width = 720; e.height = 1280;
        r.event(e);
        let html = std::fs::read_to_string(r.report_path()).unwrap();
        assert!(html.contains("&lt;goal&gt;"), "goal escaped");
        assert!(!html.contains("</script><b>"), "script terminator escaped");
        assert!(html.contains("id=\"play\"") && html.contains("id=\"scrub\""));
        assert!(html.contains("filter-task") && html.contains("marker"));
        assert!(!html.contains("https://cdn"), "no external CDN");
        let _ = std::fs::remove_dir_all(&r.dir);
    }

    #[test]
    fn export_plan_is_concat_with_durations() {
        let mut r = temp_recorder("export");
        r.keyframes = vec![(0, "frames/keyframe-0001-step-001.jpg".into()),
            (2500, "frames/keyframe-0002-step-002.jpg".into())];
        let (concat, argv) = r.export_plan("mp4");
        assert!(concat.contains("duration 2.500"), "{concat}");
        assert!(argv.iter().any(|a| a == "libx264"));
        assert_eq!(argv.last().map(|s| s.as_str()), Some("recording.mp4"));
        let (_, gif) = r.export_plan("gif");
        assert_eq!(gif.last().map(|s| s.as_str()), Some("recording.gif"));
        let _ = std::fs::remove_dir_all(&r.dir);
    }
}
