//! config.yaml: every AI knob in one file, so a run is just
//! `tinydroid --serve 8080 --net ai "GOAL"` instead of a long flag list.
//!
//! Loaded before CLI parsing, so any --ai-* flag overrides the file.
//! Path: --config FILE / --ai-config FILE, else ./config.yaml if present.
//! A tiny YAML subset (no new dependency): `key: value` lines, optional
//! `ai:` / `screenshot:` sections, # comments, quoted strings. Unknown
//! keys are an error, so a typo cannot silently do nothing.
//!
//! The API key itself never goes in this file: `api_key_env` names the
//! environment variable (or .env entry) that holds it.

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FileConfig {
    pub endpoint: Option<String>,
    pub model: Option<String>,
    pub api_key_env: Option<String>,
    pub timeout_secs: Option<u64>,
    /// Total budget for one LLM step including retries.
    pub llm_timeout_secs: Option<u64>,
    /// Maximum LLM attempts inside llm_timeout_secs.
    pub llm_retries: Option<usize>,
    pub llm_network_retries: Option<usize>,
    pub llm_network_backoff_secs: Option<u64>,
    pub llm_network_max_wait_secs: Option<u64>,
    /// Output token cap per LLM reply (reasoning models need headroom).
    pub llm_max_tokens: Option<usize>,
    /// Optional reasoning_effort sent to the provider (minimal/low/medium/high).
    /// Unset = field omitted, so providers that reject it keep working.
    pub reasoning_effort: Option<String>,
    /// Full redacted LLM request/response bodies in logs (default summary only).
    pub llm_verbose: Option<bool>,
    pub max_steps: Option<usize>,
    pub settle_secs: Option<u64>,
    /// Minimum seconds between LLM requests (rate-limit pacing).
    pub min_interval_secs: Option<u64>,
    /// true = no token budget to protect: pacing is disabled entirely.
    pub unlimited_tokens: Option<bool>,
    pub vision: Option<bool>,
    pub consent_screenshots: Option<bool>,
    pub memory: Option<String>,
    pub screenshot_dir: Option<String>,
    pub screenshot_max_dim: Option<usize>,
    pub screenshot_quality: Option<i32>,
    pub screenshot_max_bytes: Option<usize>,
    pub watcher_enabled: Option<bool>,
    pub watcher_fps: Option<u32>,
    pub watcher_threshold_pct: Option<f64>,
    pub watcher_stable_ms: Option<u64>,
    pub watcher_max_wait_ms: Option<u64>,
    /// auto | on | off | required (external tesseract-compatible OCR).
    pub ocr_mode: Option<String>,
    pub ocr_command: Option<String>,
    pub ocr_language: Option<String>,
    pub ocr_timeout_ms: Option<u64>,
    /// Delta storyboard stitching of watcher intermediate frames.
    pub storyboard_enabled: Option<bool>,
    pub storyboard_max_crops: Option<usize>,
    pub storyboard_max_dim: Option<usize>,
    pub storyboard_quality: Option<i32>,
    pub storyboard_max_bytes: Option<usize>,
    /// auto | always | never (when the storyboard image is sent to the model).
    pub storyboard_send: Option<String>,
    /// preview | off | on. Preview (default) only shows the OCR/tree/diff
    /// text packet; it does not change model input.
    pub text_packet_mode: Option<String>,
    pub text_packet_max_elements: Option<usize>,
    pub text_packet_max_chars: Option<usize>,
    pub text_packet_log: Option<bool>,
    pub explore_max_depth: Option<usize>,
    pub explore_max_nodes: Option<usize>,
    pub explore_max_actions: Option<usize>,
    pub explore_timeout_secs: Option<u64>,
    pub explore_output_dir: Option<String>,
    pub explore_safe_mode: Option<bool>,
    pub explore_allow_destructive: Option<bool>,
    pub explore_allow_external: Option<bool>,
    pub explore_scroll_edges: Option<bool>,
    pub explore_launch_timeout_secs: Option<u64>,
    pub explore_loading_timeout_secs: Option<u64>,
    pub explore_no_new_node_limit: Option<usize>,
    pub explore_max_scroll_per_template: Option<usize>,
    pub explore_representative_rows: Option<usize>,
    pub explore_memory: Option<bool>,
    pub explore_fresh: Option<bool>,
    pub explore_recheck: Option<bool>,
    pub recording_enabled: Option<bool>,
    pub recording_dir: Option<String>,
    pub recording_ocr_delta: Option<bool>,
    pub recording_max_crops: Option<usize>,
    pub recording_keyframe_quality: Option<i32>,
    pub recording_keyframe_max_kb: Option<usize>,
    pub recording_export: Option<String>,
    pub launch_timeout_secs: Option<u64>,
    pub package: Option<String>,
    pub report: Option<String>,
    pub save: Option<String>,
    pub replay: Option<String>,
}

fn unquote(v: &str) -> String {
    let v = v.trim();
    if v.len() >= 2 && ((v.starts_with('"') && v.ends_with('"')) || (v.starts_with('\'') && v.ends_with('\''))) {
        v[1..v.len() - 1].to_string()
    } else {
        v.to_string()
    }
}

fn strip_comment(v: &str) -> &str {
    // A # starts a comment only outside quotes and after whitespace,
    // so URLs with fragments and values like "a#b" survive.
    let bytes = v.as_bytes();
    let mut quote = 0u8;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'"' | b'\'' if quote == 0 => quote = b,
            b if b == quote => quote = 0,
            b'#' if quote == 0 && (i == 0 || bytes[i - 1].is_ascii_whitespace()) => return v[..i].trim_end(),
            _ => {}
        }
    }
    v.trim_end()
}

fn parse_bool(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Some(true),
        "false" | "no" | "off" | "0" => Some(false),
        _ => None,
    }
}

pub fn parse(text: &str) -> Result<FileConfig, String> {
    let mut c = FileConfig::default();
    let mut section = String::new();
    for (n, raw) in text.lines().enumerate() {
        let line_no = n + 1;
        let line = strip_comment(raw);
        if line.trim().is_empty() || line.trim() == "---" { continue; }
        let indent = line.len() - line.trim_start().len();
        let Some((key, value)) = line.trim().split_once(':') else {
            return Err(format!("line {line_no}: expected `key: value`, got {:?}", line.trim()));
        };
        let key = key.trim().to_ascii_lowercase().replace('-', "_");
        let value = value.trim();
        if value.is_empty() && indent == 0 {
            // Section header: ai: / screenshot: (keys below may be nested).
            section = key;
            continue;
        }
        if indent == 0 { section.clear(); }
        // Nested screenshot/watcher/ocr keys get their section prefix; ai: is transparent.
        let key = if (section == "screenshot" || section == "watcher" || section == "ocr" || section == "explore" || section == "storyboard" || section == "text_packet" || section == "recording") && !key.starts_with(&format!("{section}_")) {
            format!("{section}_{key}")
        } else { key };
        let bad = |what: &str| format!("line {line_no}: {key} must be {what}, got {value:?}");
        let s = || unquote(value);
        let u = |c: &mut Option<u64>| -> Result<(), String> { *c = Some(value.parse().map_err(|_| bad("a whole number"))?); Ok(()) };
        let z = |c: &mut Option<usize>| -> Result<(), String> { *c = Some(value.parse().map_err(|_| bad("a whole number"))?); Ok(()) };
        let b = |c: &mut Option<bool>| -> Result<(), String> { *c = Some(parse_bool(value).ok_or_else(|| bad("true or false"))?); Ok(()) };
        match key.as_str() {
            "endpoint" | "ai_endpoint" | "base_url" | "url" => c.endpoint = Some(s()),
            "model" | "ai_model" => c.model = Some(s()),
            "api_key_env" | "key_env" | "ai_api_key_env" => c.api_key_env = Some(s()),
            "timeout" | "timeout_secs" | "ai_timeout" => u(&mut c.timeout_secs)?,
            "llm_timeout" | "llm_timeout_secs" | "ai_llm_timeout" | "ai_llm_timeout_secs" | "step_timeout_secs" => u(&mut c.llm_timeout_secs)?,
            "llm_retries" | "llm_max_attempts" | "ai_llm_retries" | "ai_llm_max_attempts" => z(&mut c.llm_retries)?,
            "llm_network_retries" | "ai_llm_network_retries" | "network_retries" => z(&mut c.llm_network_retries)?,
            "llm_network_backoff_secs" | "ai_llm_network_backoff_secs" | "network_backoff_secs" => u(&mut c.llm_network_backoff_secs)?,
            "llm_network_max_wait_secs" | "ai_llm_network_max_wait_secs" | "network_max_wait_secs" => u(&mut c.llm_network_max_wait_secs)?,
            "llm_max_tokens" | "max_tokens" | "ai_llm_max_tokens" | "ai_max_tokens" => z(&mut c.llm_max_tokens)?,
            "reasoning_effort" | "ai_reasoning_effort" => {
                let effort = unquote(value).to_ascii_lowercase();
                c.reasoning_effort = Some(match effort.as_str() {
                    "minimal" | "low" | "medium" | "high" => effort,
                    "none" | "off" | "" => String::new(),
                    _ => return Err(bad("minimal, low, medium, high or none")),
                });
            }
            "llm_verbose" | "ai_verbose" | "verbose_llm" | "ai_llm_verbose" => b(&mut c.llm_verbose)?,
            "max_steps" | "ai_max_steps" => z(&mut c.max_steps)?,
            "settle" | "settle_secs" | "ai_settle_secs" => u(&mut c.settle_secs)?,
            "min_interval_secs" | "pacing_secs" | "pacing" | "rate_limit_secs" | "ai_min_interval_secs" => u(&mut c.min_interval_secs)?,
            "unlimited_tokens" | "infinite_tokens" | "unlimited" => b(&mut c.unlimited_tokens)?,
            "vision" | "ai_vision" => b(&mut c.vision)?,
            "consent_screenshots" | "consent_remote_screenshots" | "ai_consent_screenshots" => b(&mut c.consent_screenshots)?,
            "memory" | "ai_memory" => c.memory = Some(s()),
            "screenshot_dir" | "ai_screenshot_dir" => c.screenshot_dir = Some(s()),
            "screenshot_max_dim" | "screenshot_size" | "screenshot_max_dimension" => z(&mut c.screenshot_max_dim)?,
            "screenshot_quality" => c.screenshot_quality = Some(value.parse().map_err(|_| bad("a whole number"))?),
            "screenshot_max_bytes" | "screenshot_max_kb" => {
                let v: usize = value.parse().map_err(|_| bad("a whole number"))?;
                c.screenshot_max_bytes = Some(if key.ends_with("_kb") { v * 1024 } else { v });
            }
            "watcher" | "watcher_enabled" | "ai_watcher" => b(&mut c.watcher_enabled)?,
            "watcher_fps" | "ai_watcher_fps" => c.watcher_fps = Some(value.parse().map_err(|_| bad("a whole number"))?),
            "watcher_threshold" | "watcher_threshold_pct" | "ai_watcher_threshold" => c.watcher_threshold_pct = Some(value.trim_end_matches('%').parse().map_err(|_| bad("a number (percent)"))?),
            "watcher_stable_ms" | "ai_watcher_stable_ms" => u(&mut c.watcher_stable_ms)?,
            "watcher_max_wait_ms" | "watcher_max_wait" | "ai_watcher_max_wait_ms" => u(&mut c.watcher_max_wait_ms)?,
            "ocr" | "ocr_mode" | "ocr_enabled" | "ai_ocr" => {
                let mode = unquote(value).to_ascii_lowercase();
                c.ocr_mode = Some(match mode.as_str() {
                    "auto" => "auto".into(),
                    "on" | "true" | "yes" | "enabled" | "enable" | "1" => "on".into(),
                    "off" | "false" | "no" | "disabled" | "disable" | "0" | "none" => "off".into(),
                    "required" | "require" => "required".into(),
                    _ => return Err(bad("auto, on, off or required")),
                });
            }
            "ocr_command" | "ai_ocr_command" => c.ocr_command = Some(s()),
            "ocr_language" | "ocr_lang" | "ai_ocr_language" => {
                let language = s();
                if language.is_empty() || language.len() > 64 || !language.chars().all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '+' | '-')) {
                    return Err(bad("a tesseract language such as eng or eng+hin"));
                }
                c.ocr_language = Some(language);
            }
            "ocr_timeout_ms" | "ai_ocr_timeout_ms" => u(&mut c.ocr_timeout_ms)?,
            "ocr_timeout_secs" | "ocr_timeout" => {
                let secs: u64 = value.parse().map_err(|_| bad("a whole number"))?;
                c.ocr_timeout_ms = Some(secs.saturating_mul(1000));
            }
            "storyboard" | "storyboard_enabled" | "ai_storyboard" => b(&mut c.storyboard_enabled)?,
            "storyboard_max_crops" | "storyboard_crops" | "ai_storyboard_max_crops" => z(&mut c.storyboard_max_crops)?,
            "storyboard_max_dim" | "storyboard_size" | "ai_storyboard_max_dim" => z(&mut c.storyboard_max_dim)?,
            "storyboard_quality" | "ai_storyboard_quality" => c.storyboard_quality = Some(value.parse().map_err(|_| bad("a whole number"))?),
            "storyboard_max_bytes" | "storyboard_max_kb" | "ai_storyboard_max_bytes" => {
                let v: usize = value.parse().map_err(|_| bad("a whole number"))?;
                c.storyboard_max_bytes = Some(if key.ends_with("_kb") { v * 1024 } else { v });
            }
            "storyboard_send" | "storyboard_send_policy" | "storyboard_policy" | "ai_storyboard_send" => {
                let policy = unquote(value).to_ascii_lowercase();
                c.storyboard_send = Some(match policy.as_str() {
                    "auto" | "always" | "never" => policy,
                    _ => return Err(bad("auto, always or never")),
                });
            }
            "text_packet" | "text_packet_mode" | "ai_text_packet" | "ai_text_packet_mode" => {
                let mode = unquote(value).to_ascii_lowercase();
                c.text_packet_mode = Some(match mode.as_str() {
                    "preview" | "shadow" => "preview".into(),
                    "off" | "false" | "no" | "disabled" | "disable" | "0" | "none" => "off".into(),
                    "on" | "true" | "yes" | "enabled" | "enable" | "1" => "on".into(),
                    _ => return Err(bad("preview, off or on")),
                });
            }
            "text_packet_max_elements" | "text_packet_elements" | "ai_text_packet_max_elements" => z(&mut c.text_packet_max_elements)?,
            "text_packet_max_chars" | "text_packet_chars" | "ai_text_packet_max_chars" => z(&mut c.text_packet_max_chars)?,
            "text_packet_log" | "ai_text_packet_log" => b(&mut c.text_packet_log)?,
            "explore_max_depth" | "ai_explore_max_depth" => z(&mut c.explore_max_depth)?,
            "explore_max_nodes" | "ai_explore_max_nodes" => z(&mut c.explore_max_nodes)?,
            "explore_max_actions" | "explore_max_edges" | "ai_explore_max_actions" => z(&mut c.explore_max_actions)?,
            "explore_timeout_secs" | "explore_timeout" | "ai_explore_timeout_secs" => u(&mut c.explore_timeout_secs)?,
            "explore_output_dir" | "explore_output" | "explore_dir" | "ai_explore_output_dir" => c.explore_output_dir = Some(s()),
            "explore_safe_mode" | "explore_safe" | "ai_explore_safe_mode" => b(&mut c.explore_safe_mode)?,
            "explore_allow_destructive" | "ai_explore_allow_destructive" => b(&mut c.explore_allow_destructive)?,
            "explore_allow_external" | "ai_explore_allow_external" => b(&mut c.explore_allow_external)?,
            "explore_scroll_edges" | "explore_scroll" | "ai_explore_scroll_edges" => b(&mut c.explore_scroll_edges)?,
            "explore_launch_timeout_secs" | "explore_launch_timeout" | "ai_explore_launch_timeout_secs" => u(&mut c.explore_launch_timeout_secs)?,
            "explore_loading_timeout_secs" | "explore_loading_timeout" | "ai_explore_loading_timeout_secs" => u(&mut c.explore_loading_timeout_secs)?,
            "explore_no_new_node_limit" | "explore_no_new_limit" | "ai_explore_no_new_node_limit" => z(&mut c.explore_no_new_node_limit)?,
            "explore_max_scroll_per_template" | "explore_scroll_limit" | "ai_explore_max_scroll_per_template" => z(&mut c.explore_max_scroll_per_template)?,
            "explore_representative_rows" | "explore_row_limit" | "ai_explore_representative_rows" => z(&mut c.explore_representative_rows)?,
            "explore_memory" | "ai_explore_memory" => b(&mut c.explore_memory)?,
            "explore_fresh" | "ai_explore_fresh" => b(&mut c.explore_fresh)?,
            "explore_recheck" | "ai_explore_recheck" => b(&mut c.explore_recheck)?,
            "recording" | "recording_enabled" | "ai_recording" => b(&mut c.recording_enabled)?,
            "recording_dir" | "ai_recording_dir" => c.recording_dir = Some(s()),
            "recording_ocr_delta" | "ai_recording_ocr_delta" => b(&mut c.recording_ocr_delta)?,
            "recording_max_crops" | "recording_crops" | "ai_recording_max_crops" => z(&mut c.recording_max_crops)?,
            "recording_keyframe_quality" | "ai_recording_keyframe_quality" => c.recording_keyframe_quality = Some(value.parse().map_err(|_| bad("a whole number"))?),
            "recording_keyframe_max_kb" | "recording_keyframe_kb" | "ai_recording_keyframe_max_kb" => z(&mut c.recording_keyframe_max_kb)?,
            "recording_export" | "ai_recording_export" => {
                let format = unquote(value).to_ascii_lowercase();
                c.recording_export = Some(match format.as_str() {
                    "none" | "off" | "" => "none".into(),
                    "mp4" | "webm" | "gif" => format,
                    _ => return Err(bad("none, mp4, webm or gif")),
                });
            }
            "launch_timeout_secs" | "launch_timeout" | "ai_launch_timeout_secs" | "first_frame_timeout_secs" => u(&mut c.launch_timeout_secs)?,
            "package" | "ai_package" => c.package = Some(s()),
            "report" | "ai_report" => c.report = Some(s()),
            "save" | "ai_save" => c.save = Some(s()),
            "replay" | "ai_replay" => c.replay = Some(s()),
            _ => return Err(format!("line {line_no}: unknown key {key:?} (see config.example.yaml)")),
        }
    }
    Ok(c)
}

/// Explicit --config path must exist; the default ./config.yaml is optional.
pub fn load(explicit: Option<&str>) -> Result<Option<(String, FileConfig)>, String> {
    let path = explicit.unwrap_or("config.yaml");
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some((path.to_string(), parse(&text).map_err(|e| format!("{path}: {e}"))?))),
        Err(e) if explicit.is_none() && e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("cannot read config {path}: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_flat_and_nested_config() {
        let c = parse("endpoint: https://api.groq.com/openai/v1/chat/completions # groq\nmodel: \"qwen/qwen3.8-27b\"\napi_key_env: GROQ_API_KEY\nunlimited_tokens: true\nvision: yes\nconsent_screenshots: true\nmemory: memory.jsonl\nscreenshot:\n  max_dim: 720\n  quality: 60\n  max_kb: 64\nai:\n  max_steps: 60\n  settle_secs: 2\n").unwrap();
        assert_eq!(c.endpoint.as_deref(), Some("https://api.groq.com/openai/v1/chat/completions"));
        assert_eq!(c.model.as_deref(), Some("qwen/qwen3.8-27b"));
        assert_eq!(c.api_key_env.as_deref(), Some("GROQ_API_KEY"));
        assert_eq!(c.unlimited_tokens, Some(true));
        assert_eq!(c.vision, Some(true));
        assert_eq!(c.screenshot_max_dim, Some(720));
        assert_eq!(c.screenshot_quality, Some(60));
        assert_eq!(c.screenshot_max_bytes, Some(64 * 1024));
        assert_eq!(c.max_steps, Some(60));
        assert_eq!(c.settle_secs, Some(2));
        let w = parse("watcher:\n  enabled: true\n  fps: 8\n  threshold: 2.5\n  stable_ms: 500\n  max_wait_ms: 6000\n").unwrap();
        assert_eq!(w.watcher_enabled, Some(true));
        assert_eq!(w.watcher_fps, Some(8));
        assert_eq!(w.watcher_threshold_pct, Some(2.5));
        assert_eq!(w.watcher_stable_ms, Some(500));
        assert_eq!(w.watcher_max_wait_ms, Some(6000));
        assert_eq!(parse("watcher_fps: 3\n").unwrap().watcher_fps, Some(3));
        let o = parse("ocr:\n  mode: auto\n  command: tesseract\n  language: eng+hin\n  timeout_ms: 4000\n").unwrap();
        assert_eq!(o.ocr_mode.as_deref(), Some("auto"));
        assert_eq!(o.ocr_command.as_deref(), Some("tesseract"));
        assert_eq!(o.ocr_language.as_deref(), Some("eng+hin"));
        assert_eq!(o.ocr_timeout_ms, Some(4000));
        assert_eq!(parse("ocr: off\n").unwrap().ocr_mode.as_deref(), Some("off"));
        assert_eq!(parse("ocr: true\n").unwrap().ocr_mode.as_deref(), Some("on"));
        let x = parse("explore:\n  max_depth: 3\n  max_nodes: 25\n  max_actions: 90\n  timeout_secs: 300\n  output_dir: runs\n  safe_mode: true\n  allow_destructive: false\n  allow_external: false\n  scroll_edges: yes\n  launch_timeout_secs: 45\n  loading_timeout_secs: 25\n  no_new_node_limit: 9\n  max_scroll_per_template: 1\n  representative_rows: 2\n  memory: true\n  fresh: false\n  recheck: yes\n").unwrap();
        assert_eq!(x.explore_max_depth, Some(3));
        assert_eq!(x.explore_max_nodes, Some(25));
        assert_eq!(x.explore_max_actions, Some(90));
        assert_eq!(x.explore_timeout_secs, Some(300));
        assert_eq!(x.explore_output_dir.as_deref(), Some("runs"));
        assert_eq!(x.explore_safe_mode, Some(true));
        assert_eq!(x.explore_scroll_edges, Some(true));
        assert_eq!(x.explore_launch_timeout_secs, Some(45));
        assert_eq!(x.explore_loading_timeout_secs, Some(25));
        assert_eq!(x.explore_no_new_node_limit, Some(9));
        assert_eq!(x.explore_max_scroll_per_template, Some(1));
        assert_eq!(x.explore_representative_rows, Some(2));
        assert_eq!(x.explore_memory, Some(true));
        assert_eq!(x.explore_fresh, Some(false));
        assert_eq!(x.explore_recheck, Some(true));
        assert_eq!(parse("launch_timeout_secs: 40\n").unwrap().launch_timeout_secs, Some(40));
        let l = parse("llm_timeout_secs: 45\nllm_retries: 2\nllm_network_retries: 3\nllm_network_backoff_secs: 15\nllm_network_max_wait_secs: 180\nllm_max_tokens: 4096\nreasoning_effort: low\n").unwrap();
        assert_eq!(l.llm_timeout_secs, Some(45));
        assert_eq!(l.llm_retries, Some(2)); assert_eq!(l.llm_network_retries, Some(3)); assert_eq!(l.llm_network_backoff_secs, Some(15)); assert_eq!(l.llm_network_max_wait_secs, Some(180));
        assert_eq!(l.llm_max_tokens, Some(4096));
        assert_eq!(l.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(parse("reasoning_effort: none\n").unwrap().reasoning_effort.as_deref(), Some(""));
        assert!(parse("reasoning_effort: extreme\n").is_err());
        assert_eq!(parse("llm_verbose: true\n").unwrap().llm_verbose, Some(true));
        assert_eq!(parse("ai_verbose: false\n").unwrap().llm_verbose, Some(false));
        assert_eq!(parse("model: m\n").unwrap().llm_verbose, None);
    }

    #[test]
    fn rejects_unknown_keys_and_bad_values() {
        assert!(parse("modle: x\n").is_err());
        assert!(parse("vision: maybe\n").is_err());
        assert!(parse("max_steps: many\n").is_err());
        assert!(parse("just words\n").is_err());
        assert!(parse("ocr: sometimes\n").is_err());
        let sb = parse("storyboard:\n  enabled: true\n  max_crops: 3\n  max_dim: 840\n  quality: 45\n  max_kb: 20\n  send: auto\n").unwrap();
        assert_eq!(sb.storyboard_enabled, Some(true));
        assert_eq!(sb.storyboard_max_crops, Some(3));
        assert_eq!(sb.storyboard_max_dim, Some(840));
        assert_eq!(sb.storyboard_quality, Some(45));
        assert_eq!(sb.storyboard_max_bytes, Some(20 * 1024));
        assert_eq!(sb.storyboard_send.as_deref(), Some("auto"));
        assert_eq!(parse("storyboard_send: never\n").unwrap().storyboard_send.as_deref(), Some("never"));
        assert!(parse("storyboard:\n  send: sometimes\n").is_err());
        assert!(parse("ocr:\n  language: eng;rm\n").is_err());
        let tp = parse("text_packet:\n  mode: preview\n  max_elements: 18\n  max_chars: 4500\n  log: false\n").unwrap();
        assert_eq!(tp.text_packet_mode.as_deref(), Some("preview"));
        assert_eq!(tp.text_packet_max_elements, Some(18));
        assert_eq!(tp.text_packet_max_chars, Some(4500));
        assert_eq!(tp.text_packet_log, Some(false));
        assert_eq!(parse("text_packet: on\n").unwrap().text_packet_mode.as_deref(), Some("on"));
        assert_eq!(parse("text_packet: shadow\n").unwrap().text_packet_mode.as_deref(), Some("preview"));
        assert_eq!(parse("model: m\n").unwrap().text_packet_mode, None);
        assert!(parse("text_packet: sometimes\n").is_err());
        let rec = parse("recording:\n  enabled: true\n  dir: runs\n  ocr_delta: true\n  max_crops: 3\n  keyframe_quality: 55\n  keyframe_max_kb: 96\n  export: none\n").unwrap();
        assert_eq!(rec.recording_enabled, Some(true));
        assert_eq!(rec.recording_dir.as_deref(), Some("runs"));
        assert_eq!(rec.recording_ocr_delta, Some(true));
        assert_eq!(rec.recording_max_crops, Some(3));
        assert_eq!(rec.recording_keyframe_quality, Some(55));
        assert_eq!(rec.recording_keyframe_max_kb, Some(96));
        assert_eq!(rec.recording_export.as_deref(), Some("none"));
        assert_eq!(parse("recording_export: mp4\n").unwrap().recording_export.as_deref(), Some("mp4"));
        assert!(parse("recording:\n  export: avi\n").is_err());
    }
}
