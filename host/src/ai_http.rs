use std::io::{BufRead, BufReader, Read, Write};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Total wall-clock budget for one LLM step, including every retry.
/// Previously one step could run 6 attempts x 120s inside a worker whose
/// parent kill cap was 900s, so a hung provider looked like a hung run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChatBudget {
    pub timeout: Duration,
    /// Maximum attempts inside the budget (not retries after the first).
    pub max_attempts: usize,
}
impl Default for ChatBudget {
    fn default() -> Self { Self { timeout: Duration::from_secs(60), max_attempts: 3 } }
}
impl ChatBudget {
    pub fn new(timeout_secs: u64, max_attempts: usize) -> Self {
        Self { timeout: Duration::from_secs(timeout_secs.clamp(5, 600)), max_attempts: max_attempts.clamp(1, 6) }
    }
    pub fn worker_deadline(self) -> Duration { self.timeout + Duration::from_secs(5) }
    fn remaining(self, started: Instant) -> Duration { self.timeout.saturating_sub(started.elapsed()) }
    fn attempt_timeouts(self, started: Instant) -> Option<(Duration, Duration, Duration, Duration)> {
        let remaining = self.remaining(started);
        if remaining < Duration::from_millis(250) { return None; }
        Some((
            Duration::from_secs(15).min(remaining),
            Duration::from_secs(30).min(remaining),
            Duration::from_secs(10).min(remaining),
            remaining,
        ))
    }
    fn bounded_delay(self, started: Instant, delay: Option<Duration>) -> Option<Duration> {
        let delay = delay?;
        let remaining = self.remaining(started);
        // Keep a small reserve for the next attempt; a server wait that
        // consumes the whole step budget ends the step instead of hanging.
        if delay + Duration::from_secs(2) >= remaining { None } else { Some(delay) }
    }
}

static LAST_WORKER_LOG: OnceLock<Mutex<String>> = OnceLock::new();
fn note_worker_log(line: &str) {
    let slot = LAST_WORKER_LOG.get_or_init(|| Mutex::new(String::new()));
    if let Ok(mut last) = slot.lock() { *last = line.chars().take(500).collect(); }
}
pub fn last_worker_log() -> String {
    LAST_WORKER_LOG.get().and_then(|m| m.lock().ok()).map(|v| v.clone()).unwrap_or_default()
}
fn worker_log(line: String) { note_worker_log(&line); eprintln!("{line}"); }


#[derive(Clone, Debug, PartialEq)]
pub enum ContentPart {
    Text(String),
    ImageJpegBase64(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: String,
    pub parts: Vec<ContentPart>,
}

impl Message {
    pub fn text(role: impl Into<String>, text: impl Into<String>) -> Self {
        Message { role: role.into(), parts: vec![ContentPart::Text(text.into())] }
    }

    pub fn with_image(role: impl Into<String>, text: impl Into<String>, jpeg_b64: String) -> Self {
        Message {
            role: role.into(),
            parts: vec![ContentPart::Text(text.into()), ContentPart::ImageJpegBase64(jpeg_b64)],
        }
    }

    pub fn has_image(&self) -> bool {
        self.parts.iter().any(|p| matches!(p, ContentPart::ImageJpegBase64(_)))
    }

    pub fn strip_images(&mut self) {
        self.parts.retain(|p| !matches!(p, ContentPart::ImageJpegBase64(_)));
    }
}

pub fn b64(d: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(d.len().div_ceil(3) * 4);
    for c in d.chunks(3) {
        let n = ((c[0] as u32) << 16)
            | ((*c.get(1).unwrap_or(&0) as u32) << 8)
            | (*c.get(2).unwrap_or(&0) as u32);
        for i in 0..4 {
            if i <= c.len() {
                out.push(A[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

pub fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn decode_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('"') => out.push('"'),
            Some('\\') => out.push('\\'),
            Some('/') => out.push('/'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('b') => out.push('\u{8}'),
            Some('f') => out.push('\u{c}'),
            Some('u') => {
                let h: String = chars.by_ref().take(4).collect();
                if h.len() == 4 {
                    if let Ok(v) = u32::from_str_radix(&h, 16) {
                        if let Some(ch) = char::from_u32(v) {
                            out.push(ch);
                        }
                    }
                }
            }
            Some(c) => out.push(c),
            None => {}
        }
    }
    out
}

/// Find the byte offset right after `"field" :` at the top level of `s` (skipping string contents).
fn find_field_value<'a>(s: &'a str, field: &str) -> Option<&'a str> {
    let needle = format!("\"{field}\"");
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let start = i;
            i += 1;
            let mut esc = false;
            while i < bytes.len() {
                if bytes[i] == b'"' && !esc {
                    i += 1;
                    break;
                }
                esc = bytes[i] == b'\\' && !esc;
                i += 1;
            }
            if &s[start..i] == needle {
                let rest = s[i..].trim_start();
                if let Some(after_colon) = rest.strip_prefix(':') {
                    return Some(after_colon.trim_start());
                }
            }
        } else {
            i += 1;
        }
    }
    None
}

pub fn json_field(s: &str, field: &str) -> Option<String> {
    let rest = find_field_value(s, field)?;
    if rest.starts_with('"') {
        let bytes = rest.as_bytes();
        let mut escaped = false;
        let mut end = 1;
        while end < bytes.len() {
            if bytes[end] == b'"' && !escaped {
                break;
            }
            escaped = bytes[end] == b'\\' && !escaped;
            end += 1;
        }
        if end == bytes.len() {
            return None;
        }
        return Some(decode_json_string(&rest[1..end]));
    }
    let token: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '-' || *c == '.')
        .collect();
    (!token.is_empty()).then_some(token)
}

pub fn json_bool(s: &str, field: &str) -> Option<bool> {
    let rest = find_field_value(s, field)?;
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

#[derive(Clone, Debug, Default)]
pub struct ChatReply { pub content: String, pub reasoning: String, pub finish_reason: String }

pub fn extract_reply(body: &str) -> Option<ChatReply> {
    let content = extract_content(body)?;
    let scope = find_field_value(body, "choices").and_then(|c| find_field_value(c, "message")).unwrap_or(body);
    let reasoning = json_field(scope, "reasoning_content").or_else(|| json_field(scope, "reasoning")).unwrap_or_default();
    let finish_reason = json_field(body, "finish_reason").unwrap_or_default();
    Some(ChatReply { content, reasoning, finish_reason })
}

pub fn extract_content(body: &str) -> Option<String> {
    // Prefer searching inside "message" inside "choices" so stray fields earlier don't shadow it.
    let scope = find_field_value(body, "choices")
        .and_then(|c| find_field_value(c, "message"))
        .unwrap_or(body);
    let rest = find_field_value(scope, "content")?;
    if !rest.starts_with('"') {
        return None;
    }
    json_field(scope, "content")
}

pub fn is_loopback(endpoint: &str) -> bool {
    let rest = endpoint
        .strip_prefix("http://")
        .or_else(|| endpoint.strip_prefix("https://"));
    let Some(authority) = rest.and_then(|s| s.split('/').next()) else {
        return false;
    };
    let authority = authority.split('?').next().unwrap_or(authority);
    let host = if let Some(ipv6) = authority.strip_prefix('[') {
        ipv6.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

pub fn validate_endpoint(
    endpoint: &str,
    has_key: bool,
    vision: bool,
    consent_remote_screenshots: bool,
) -> Result<(), String> {
    if !(endpoint.starts_with("http://") || endpoint.starts_with("https://")) {
        return Err("LLM endpoint must use http:// or https://".into());
    }
    let local = is_loopback(endpoint);
    if has_key && endpoint.starts_with("http://") && !local {
        return Err("refusing to send TINYDROID_AI_KEY to a non-local HTTP endpoint; use HTTPS".into());
    }
    if vision && !local && !consent_remote_screenshots {
        return Err(
            "refusing to send screenshots to a remote endpoint without explicit consent; pass --ai-consent-screenshots or --no-ai-vision".into(),
        );
    }
    Ok(())
}

/// Server-stated wait for a 429: `Retry-After` header (seconds) or Groq's
/// "Please try again in 31.3s" / "in 1m2.5s" in the error body.
fn rate_limit_wait(header: Option<&str>, body: &str) -> Option<Duration> {
    if let Some(secs) = header.and_then(|h| h.trim().parse::<f64>().ok()) {
        if secs.is_finite() && secs >= 0. { return Some(Duration::from_secs_f64(secs)); }
    }
    let rest = body.split("try again in ").nth(1)?;
    let token: String = rest.chars().take_while(|c| c.is_ascii_digit() || *c == '.' || *c == 'm' || *c == 's').collect();
    if let Some((mins, secs)) = token.split_once('m') {
        let m: f64 = mins.parse().ok()?;
        let sec: f64 = secs.trim_end_matches(['s', '.']).parse().unwrap_or(0.);
        return Some(Duration::from_secs_f64(m * 60. + sec));
    }
    token.trim_end_matches(['s', '.']).parse::<f64>().ok().map(Duration::from_secs_f64)
}

fn retry_delay(status: u16, attempt: usize) -> Option<Duration> {
    retry_delay_with_wait(status, attempt, None)
}

fn retry_delay_with_wait(status: u16, attempt: usize, server_wait: Option<Duration>) -> Option<Duration> {
    if status == 429 {
        // Respect the provider window (e.g. Groq 7000 TPM): wait at least
        // as long as the server asks, and allow enough attempts to span it.
        if attempt >= 5 { return None; }
        let backoff = Duration::from_secs(5 * (attempt as u64 + 1));
        let wait = server_wait.map(|w| w + Duration::from_secs(1)).unwrap_or(backoff);
        return Some(wait.max(backoff).min(Duration::from_secs(70)));
    }
    if attempt >= 5 {
        return None;
    }
    if status >= 500 {
        Some(Duration::from_secs((1 << attempt).min(16)))
    } else {
        None
    }
}

fn transport_retry_delay(attempt: usize) -> Option<Duration> {
    // 6 attempts total (attempt 0..=5), backoff 1/2/4/8/16s between them.
    if attempt >= 5 {
        None
    } else {
        Some(Duration::from_secs((1 << attempt).min(16)))
    }
}

fn retry_delay_bounded(status: u16, attempt: usize, server_wait: Option<Duration>, max_attempts: usize) -> Option<Duration> {
    if attempt + 1 >= max_attempts { return None; }
    // Reuse the old delay shapes, but the attempt cap is now the step budget's.
    if status == 429 {
        let backoff = Duration::from_secs(5 * (attempt as u64 + 1));
        let wait = server_wait.map(|w| w + Duration::from_secs(1)).unwrap_or(backoff);
        return Some(wait.max(backoff).min(Duration::from_secs(70)));
    }
    if status >= 500 { Some(Duration::from_secs((1 << attempt).min(16))) } else { None }
}
fn transport_retry_delay_bounded(attempt: usize, max_attempts: usize) -> Option<Duration> {
    if attempt + 1 >= max_attempts { None } else { Some(Duration::from_secs((1 << attempt).min(16))) }
}

/// One-line, key-redacted detail for logs/errors: never leak the API key,
/// never let a provider body break the log into many lines.
fn sanitize_detail(text: &str, api_key: Option<&str>) -> String {
    let mut out = text.replace(['\n', '\r'], " ");
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        out = out.replace(key, "[redacted]");
    }
    out.chars().take(1000).collect()
}

/// Full transport error detail: ureq Display, kind, message, url, and the
/// underlying io/TLS source chain (e.g. "Connection reset", DNS, timeout).
/// Previously only `kind` was logged, so every failure read "Network Error".
fn transport_detail(error: &ureq::Transport, api_key: Option<&str>) -> String {
    use std::error::Error as _;
    let mut detail = format!("kind={} display={error}", error.kind());
    if let Some(message) = error.message() {
        detail.push_str(&format!(" message={message}"));
    }
    if let Some(url) = error.url() {
        detail.push_str(&format!(" url={url}"));
    }
    let mut source = error.source();
    while let Some(err) = source {
        detail.push_str(&format!(" source={err}"));
        if let Some(io) = err.downcast_ref::<std::io::Error>() {
            detail.push_str(&format!(" io_kind={:?}", io.kind()));
            if let Some(code) = io.raw_os_error() {
                detail.push_str(&format!(" os_error={code}"));
            }
        }
        source = err.source();
    }
    sanitize_detail(&detail, api_key)
}

pub fn build_request_body(model: &str, messages: &[Message]) -> String {
    let msgs = messages
        .iter()
        .map(|m| {
            let content = if !m.has_image() && m.parts.len() == 1 {
                match &m.parts[0] {
                    ContentPart::Text(t) => json_string(t),
                    ContentPart::ImageJpegBase64(_) => unreachable!(),
                }
            } else {
                let parts = m
                    .parts
                    .iter()
                    .map(|p| match p {
                        ContentPart::Text(t) => {
                            format!("{{\"type\":\"text\",\"text\":{}}}", json_string(t))
                        }
                        ContentPart::ImageJpegBase64(b) => format!(
                            "{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/jpeg;base64,{b}\"}}}}"
                        ),
                    })
                    .collect::<Vec<_>>()
                    .join(",");
                format!("[{parts}]")
            };
            format!("{{\"role\":{},\"content\":{content}}}", json_string(&m.role))
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"model\":{},\"messages\":[{msgs}],\"temperature\":0.1,\"max_tokens\":1024,\"stream\":false}}",
        json_string(model)
    )
}

fn error_snippet_redacted(body: &str, api_key: Option<&str>) -> String {
    let msg = json_field(body, "message").unwrap_or_else(|| body.to_string());
    sanitize_detail(&msg, api_key)
}


/// Log-safe request body: API key never appears in the body, but redact it
/// anyway; replace screenshot base64 with its size so logs stay readable.
fn loggable_request(body: &str, api_key: Option<&str>) -> String {
    let mut out = String::with_capacity(body.len().min(4096));
    let mut rest = body;
    loop {
        match rest.find("data:image/jpeg;base64,") {
            Some(i) => {
                out.push_str(&rest[..i]);
                let after = &rest[i + "data:image/jpeg;base64,".len()..];
                let end = after.find('"').unwrap_or(after.len());
                out.push_str(&format!("[image jpeg base64 {} chars]", end));
                rest = &after[end..];
            }
            None => { out.push_str(rest); break; }
        }
    }
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        out = out.replace(key, "[redacted]");
    }
    truncate_log(&out, 4000)
}

fn truncate_log(text: &str, max_chars: usize) -> String {
    let flat = text.replace(['\n', '\r'], " ");
    if flat.chars().count() <= max_chars { return flat; }
    let head: String = flat.chars().take(max_chars).collect();
    format!("{head}...[truncated {} chars]", flat.chars().count() - max_chars)
}

fn loggable_response(body: &str, api_key: Option<&str>) -> String {
    let mut out = body.to_string();
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        out = out.replace(key, "[redacted]");
    }
    truncate_log(&out, 4000)
}

/// Read a response body in small chunks through a stack buffer.
/// `read_to_string` grows a heap Vec and hands Winsock a large heap buffer;
/// on Windows under TinyDroid (which packs/decommits heap pages while the
/// AI worker blocks in recv) that intermittently faults with WSAEFAULT
/// (os error 10014, invalid pointer). Small stack-buffer reads plus
/// retrying the whole request on a read error avoid the dead end.
/// Returns partial bytes alongside the error so they can be logged.
fn read_body<R: Read>(mut reader: R, limit: usize) -> Result<Vec<u8>, (Vec<u8>, std::io::Error)> {
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        if out.len() >= limit { break; }
        let want = buf.len().min(limit - out.len());
        match reader.read(&mut buf[..want]) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err((out, e)),
        }
    }
    Ok(out)
}

/// Worker protocol: the parent sends the already-built request JSON on the
/// child's stdin; endpoint/model/key/flags ride the environment (never argv,
/// so the key stays out of process listings); the child prints exactly one
/// JSON line on stdout. All human logs stay on stderr, inherited by parent.
fn encode_worker_result(result: &Result<ChatReply, String>) -> String {
    match result {
        Ok(r) => format!("{{\"ok\":true,\"content\":{},\"reasoning\":{},\"finish_reason\":{}}}", json_string(&r.content), json_string(&r.reasoning), json_string(&r.finish_reason)),
        Err(e) => format!("{{\"ok\":false,\"error\":{}}}", json_string(e)),
    }
}

fn decode_worker_result(line: &str) -> Result<ChatReply, String> {
    match json_bool(line, "ok") {
        Some(true) => Ok(ChatReply {
            content: json_field(line, "content").ok_or("AI HTTP worker reply missing content")?,
            reasoning: json_field(line, "reasoning").unwrap_or_default(),
            finish_reason: json_field(line, "finish_reason").unwrap_or_default(),
        }),
        Some(false) => Err(json_field(line, "error").unwrap_or_else(|| "AI HTTP worker failed".into())),
        None => Err(format!("AI HTTP worker sent unparseable reply: {}", truncate_log(line, 300))),
    }
}

fn use_worker() -> bool {
    std::env::var("TINYDROID_AI_HTTP_IN_PROCESS").map_or(true, |v| v != "1")
        && std::env::var("TINYDROID_AI_HTTP_WORKER").map_or(true, |v| v != "1")
}

/// Entry for `--ai-http-worker`: a fresh copy of this exe that never starts
/// the emulator, so TinyDroid's heap packing cannot decommit/corrupt the
/// buffers under the TLS socket (Windows 10014 / "cannot decrypt peer").
/// Must be called before any emulator/heap init in main().
pub fn run_worker() -> i32 {
    let endpoint = std::env::var("TINYDROID_AI_WORKER_ENDPOINT").unwrap_or_default();
    let model = std::env::var("TINYDROID_AI_WORKER_MODEL").unwrap_or_default();
    let key = std::env::var("TINYDROID_AI_WORKER_KEY").ok().filter(|k| !k.is_empty());
    let vision = std::env::var("TINYDROID_AI_WORKER_VISION").map_or(false, |v| v == "1");
    let consent = std::env::var("TINYDROID_AI_WORKER_CONSENT").map_or(false, |v| v == "1");
    let budget = ChatBudget::new(
        std::env::var("TINYDROID_AI_WORKER_TIMEOUT_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(60),
        std::env::var("TINYDROID_AI_WORKER_MAX_ATTEMPTS").ok().and_then(|v| v.parse().ok()).unwrap_or(3),
    );
    let mut body = String::new();
    let result = std::io::stdin().read_to_string(&mut body)
        .map_err(|e| format!("AI HTTP worker cannot read request stdin: {e}"))
        .and_then(|_| validate_endpoint(&endpoint, key.is_some(), vision, consent))
        .and_then(|_| chat_direct(&endpoint, &model, key.as_deref(), &body, vision, budget));
    let line = encode_worker_result(&result);
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
    0
}

fn chat_via_worker(endpoint: &str, model: &str, api_key: Option<&str>, body: &str, sends_image: bool, consent: bool, budget: ChatBudget) -> Result<ChatReply, String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find own exe for AI HTTP worker: {e}"))?;
    worker_log(format!("AI LLM worker: spawning isolated child process {} --ai-http-worker budget={}s max_attempts={} (heap packing cannot touch its TLS buffers)", exe.display(), budget.timeout.as_secs(), budget.max_attempts));
    let mut cmd = std::process::Command::new(&exe);
    cmd.arg("--ai-http-worker")
        .env("TINYDROID_AI_HTTP_WORKER", "1")
        .env("TINYDROID_AI_WORKER_ENDPOINT", endpoint)
        .env("TINYDROID_AI_WORKER_MODEL", model)
        .env("TINYDROID_AI_WORKER_VISION", if sends_image { "1" } else { "0" })
        .env("TINYDROID_AI_WORKER_CONSENT", if consent { "1" } else { "0" })
        .env("TINYDROID_AI_WORKER_TIMEOUT_SECS", budget.timeout.as_secs().to_string())
        .env("TINYDROID_AI_WORKER_MAX_ATTEMPTS", budget.max_attempts.to_string())
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    match api_key {
        Some(key) => { cmd.env("TINYDROID_AI_WORKER_KEY", key); }
        None => { cmd.env_remove("TINYDROID_AI_WORKER_KEY"); }
    }
    let mut child = cmd.spawn().map_err(|e| format!("cannot spawn AI HTTP worker {}: {e}", exe.display()))?;
    let pid = child.id();
    worker_log(format!("AI LLM worker: pid={pid} started budget={}s max_attempts={}", budget.timeout.as_secs(), budget.max_attempts));
    // Forward worker stderr live: request/attempt/response logs must be
    // visible in the parent console while the step is waiting, not only
    // after the child exits. The last line feeds the panel heartbeat.
    if let Some(stderr) = child.stderr.take() {
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines() {
                match line { Ok(line) => worker_log(line), Err(_) => break }
            }
        });
    }
    // Write the body on a side thread so a large request cannot deadlock
    // against the child's stdout pipe.
    let mut stdin = child.stdin.take().ok_or("AI HTTP worker stdin unavailable")?;
    let owned = body.to_string();
    let writer = std::thread::spawn(move || { let _ = stdin.write_all(owned.as_bytes()); let _ = stdin.flush(); });
    let mut stdout = child.stdout.take().ok_or("AI HTTP worker stdout unavailable")?;
    let started = std::time::Instant::now();
    // Kill at the step budget plus a small grace for the child to print
    // its result line. Never the old 900s cap.
    let deadline = budget.worker_deadline();
    let mut last_heartbeat = 0u64;
    let mut out: Vec<u8> = Vec::new();
    let mut buf = [0u8; 8192];
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if started.elapsed() > deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = writer.join();
                    return Err(format!("LLM step timed out after {}s budget (worker pid={pid} killed at {}s, max_attempts={}, last_worker_log={:?})", budget.timeout.as_secs(), deadline.as_secs(), budget.max_attempts, last_worker_log()));
                }
                // Drain what is available without blocking the deadline check
                // on platforms where the pipe read would wait: the reply is
                // one small line, so a short sleep-poll is enough; final
                // drain below reads to EOF after exit.
                let elapsed = started.elapsed().as_secs();
                if elapsed >= last_heartbeat + 5 {
                    last_heartbeat = elapsed;
                    worker_log(format!("AI LLM worker: pid={pid} waiting elapsed={elapsed}s/{}s budget last={:?}", budget.timeout.as_secs(), last_worker_log()));
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return Err(format!("AI HTTP worker pid={pid} wait failed: {e}")),
        }
    };
    let _ = writer.join();
    loop {
        match stdout.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("AI HTTP worker pid={pid} stdout read failed: {e}")),
        }
    }
    let text = String::from_utf8_lossy(&out);
    let line = text.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("");
    worker_log(format!("AI LLM worker: pid={pid} exited status={status} elapsed={}s/{}s reply_bytes={}", started.elapsed().as_secs(), budget.timeout.as_secs(), out.len()));
    if line.is_empty() {
        return Err(format!("AI HTTP worker pid={pid} exited {status} with no reply on stdout (see its stderr logs above)"));
    }
    decode_worker_result(line)
}

pub fn chat(
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    messages: &[Message],
    vision: bool,
    consent_remote_screenshots: bool,
) -> Result<ChatReply, String> {
    chat_with_budget(endpoint, model, api_key, messages, vision, consent_remote_screenshots, ChatBudget::default())
}

pub fn chat_with_budget(
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    messages: &[Message],
    vision: bool,
    consent_remote_screenshots: bool,
    budget: ChatBudget,
) -> Result<ChatReply, String> {
    let sends_image = messages.iter().any(|m| m.has_image());
    validate_endpoint(
        endpoint,
        api_key.is_some(),
        vision || sends_image,
        consent_remote_screenshots,
    )?;
    let body = build_request_body(model, messages);
    if use_worker() {
        return chat_via_worker(endpoint, model, api_key, &body, sends_image, consent_remote_screenshots, budget);
    }
    eprintln!("AI LLM worker: disabled (TINYDROID_AI_HTTP_IN_PROCESS=1), HTTP runs in-process");
    chat_direct(endpoint, model, api_key, &body, sends_image, budget)
}

fn chat_direct(
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    body: &str,
    sends_image: bool,
    budget: ChatBudget,
) -> Result<ChatReply, String> {
    let body = body.to_string();
    worker_log(format!("AI LLM request: model={model} endpoint={endpoint} vision={sends_image} body_bytes={} key={} budget={}s max_attempts={} per_attempt_timeouts=connect<=15s/read<=30s/write<=10s/overall<=remaining", body.len(), if api_key.is_some() { "present" } else { "missing" }, budget.timeout.as_secs(), budget.max_attempts));
    worker_log(format!("AI LLM request headers: Content-Type=application/json Accept=application/json Accept-Encoding=identity Connection=close Authorization={}", if api_key.is_some() { "Bearer [redacted]" } else { "none" }));
    worker_log(format!("AI LLM request body: {}", loggable_request(&body, api_key)));
    let started = std::time::Instant::now();
    for attempt in 0..budget.max_attempts {
        // Fresh agent (no pooled connection reuse) and Connection: close on
        // every attempt: a stale/reused socket is a prime suspect for the
        // Windows WSAEFAULT (10014) response-read failures, and identity
        // encoding keeps chunked/gzip handling out of the path entirely.
        let Some((connect, read, write, overall)) = budget.attempt_timeouts(started) else {
            return Err(format!("LLM step timed out after {}s budget before attempt {}/{} (model={model} endpoint={endpoint})", budget.timeout.as_secs(), attempt + 1, budget.max_attempts));
        };
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(connect)
            .timeout_read(read)
            .timeout_write(write)
            .timeout(overall)
            .build();
        let mut request = agent
            .post(endpoint)
            .set("Content-Type", "application/json")
            .set("Accept", "application/json")
            .set("Accept-Encoding", "identity")
            .set("Connection", "close");
        if let Some(key) = api_key {
            request = request.set("Authorization", &format!("Bearer {key}"));
        }
        worker_log(format!("AI LLM attempt {}/{} elapsed={}s/{}s request_sent=true", attempt + 1, budget.max_attempts, started.elapsed().as_secs(), budget.timeout.as_secs()));
        match request.send_string(&body) {
            Ok(response) => {
                let status = response.status();
                let content_type = response.header("Content-Type").unwrap_or("none").to_string();
                let content_length = response.header("Content-Length").unwrap_or("none").to_string();
                let transfer_encoding = response.header("Transfer-Encoding").unwrap_or("none").to_string();
                match read_body(response.into_reader(), 4 * 1024 * 1024) {
                    Ok(bytes) => {
                        let text = String::from_utf8_lossy(&bytes).into_owned();
                        worker_log(format!("AI LLM response: status={status} attempt={}/{} elapsed={}s/{}s bytes={} content_type={content_type} content_length={content_length} transfer_encoding={transfer_encoding}", attempt + 1, budget.max_attempts, started.elapsed().as_secs(), budget.timeout.as_secs(), text.len()));
                        worker_log(format!("AI LLM response body: {}", loggable_response(&text, api_key)));
                        return extract_reply(&text).ok_or_else(|| format!("LLM response did not contain message.content: {}", error_snippet_redacted(&text, api_key)));
                    }
                    Err((partial, e)) => {
                        let detail = sanitize_detail(&format!("{e} io_kind={:?} os_error={:?}", e.kind(), e.raw_os_error()), api_key);
                        let partial_text = String::from_utf8_lossy(&partial).into_owned();
                        eprintln!("AI LLM response read error: status={status} attempt={}/{} elapsed={}s partial_bytes={} content_type={content_type} content_length={content_length} transfer_encoding={transfer_encoding} detail={detail}", attempt + 1, budget.max_attempts, started.elapsed().as_secs(), partial.len());
                        eprintln!("AI LLM response partial body: {}", loggable_response(&partial_text, api_key));
                        if let Some(delay) = budget.bounded_delay(started, transport_retry_delay_bounded(attempt, budget.max_attempts)) {
                            worker_log(format!("AI LLM retrying in {}s (response read error, budget {}s)", delay.as_secs(), budget.timeout.as_secs()));
                            std::thread::sleep(delay);
                            continue;
                        }
                        return Err(format!("LLM response read failed after {}s/{}s budget ({} attempts): {detail}", started.elapsed().as_secs(), budget.timeout.as_secs(), attempt + 1));
                    }
                }
            }
            Err(ureq::Error::Status(status, response)) => {
                let retry_after = response.header("Retry-After").map(|h| h.to_string());
                let status_text = response.status_text().to_string();
                let (bytes, read_error) = match read_body(response.into_reader(), 64 * 1024) {
                    Ok(b) => (b, None),
                    Err((partial, e)) => (partial, Some(e)),
                };
                let text = String::from_utf8_lossy(&bytes).into_owned();
                let snippet = error_snippet_redacted(&text, api_key);
                eprintln!("AI LLM HTTP error: status={status} status_text={status_text} attempt={}/{} elapsed={}s retry_after={} detail={snippet}{}", attempt + 1, budget.max_attempts, started.elapsed().as_secs(), retry_after.as_deref().unwrap_or("none"), read_error.map(|e| format!(" body_read_error={e} io_kind={:?} os_error={:?}", e.kind(), e.raw_os_error())).unwrap_or_default());
                worker_log(format!("AI LLM response body: {}", loggable_response(&text, api_key)));
                let server_wait = if status == 429 { rate_limit_wait(retry_after.as_deref(), &text) } else { None };
                if let Some(delay) = budget.bounded_delay(started, retry_delay_bounded(status, attempt, server_wait, budget.max_attempts)) {
                    worker_log(format!("AI LLM retrying in {:.1}s{} (budget {}s)", delay.as_secs_f64(), if server_wait.is_some() { " (server rate-limit wait)" } else { "" }, budget.timeout.as_secs()));
                    std::thread::sleep(delay);
                    continue;
                }
                return Err(format!("LLM HTTP error {status} after {}s/{}s budget attempt {}/{}: {snippet}", started.elapsed().as_secs(), budget.timeout.as_secs(), attempt + 1, budget.max_attempts));
            }
            Err(ureq::Error::Transport(error)) => {
                let detail = transport_detail(&error, api_key);
                worker_log(format!("AI LLM transport error: attempt={}/{} elapsed={}s/{}s detail={detail}", attempt + 1, budget.max_attempts, started.elapsed().as_secs(), budget.timeout.as_secs()));
                if let Some(delay) = budget.bounded_delay(started, transport_retry_delay_bounded(attempt, budget.max_attempts)) {
                    worker_log(format!("AI LLM retrying in {}s (budget {}s)", delay.as_secs(), budget.timeout.as_secs()));
                    std::thread::sleep(delay);
                    continue;
                }
                return Err(format!("LLM request failed after {}s/{}s budget ({} attempts): {detail} (check endpoint, model, key, network)", started.elapsed().as_secs(), budget.timeout.as_secs(), attempt + 1));
            }
        }
    }
    Err(format!("LLM step timed out after {}s budget ({} attempts exhausted, model={model} endpoint={endpoint})", budget.timeout.as_secs(), budget.max_attempts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_and_decodes_json_strings() {
        let value = "quotes: \" slash: \\ newline:\n tab:\t";
        let enc = json_string(value);
        assert_eq!(decode_json_string(&enc[1..enc.len() - 1]), value);
    }

    #[test]
    fn extracts_openai_message_content_and_ignores_other_fields() {
        let response = r#"{"meta":{"content":"wrong"},"choices":[{"message":{"role":"assistant","reasoning_content":"thinking","content":"{\"tool\":\"done\",\"summary\":\"ok\"}"}}]}"#;
        assert_eq!(
            extract_content(response).as_deref(),
            Some(r#"{"tool":"done","summary":"ok"}"#)
        );
        let reply = extract_reply(response).unwrap();
        assert_eq!(reply.reasoning, "thinking");
        assert!(build_request_body("m", &[]).contains(r#""max_tokens":1024"#));
        let null_content = r#"{"choices":[{"message":{"role":"assistant","content":null}}]}"#;
        assert_eq!(extract_content(null_content), None);
    }

    #[test]
    fn builds_text_and_vision_request_bodies() {
        let text_only = vec![Message::text("system", "hello")];
        let b1 = build_request_body("m", &text_only);
        assert!(b1.contains(r#""content":"hello""#));
        assert!(!b1.contains("image_url"));

        let vision = vec![Message::with_image("user", "look", "AAAA".into())];
        let b2 = build_request_body("m", &vision);
        assert!(b2.contains(r#""type":"image_url""#));
        assert!(b2.contains("data:image/jpeg;base64,AAAA"));
    }

    #[test]
    fn rejects_non_http_and_enforces_key_and_screenshot_consent() {
        assert!(validate_endpoint("ftp://localhost/chat", false, false, false).is_err());
        assert!(
            validate_endpoint("http://example.com/v1/chat/completions", true, false, false)
                .unwrap_err()
                .contains("use HTTPS")
        );
        assert!(
            validate_endpoint("https://example.com/v1/chat/completions", true, true, false)
                .unwrap_err()
                .contains("consent")
        );
        assert!(validate_endpoint("https://example.com/v1/chat/completions", true, true, true).is_ok());
        assert!(validate_endpoint("https://example.com/v1/chat/completions", true, false, false).is_ok());
        assert!(validate_endpoint("http://127.0.0.1:11434/v1/chat/completions", true, true, false).is_ok());
        assert!(validate_endpoint("http://[::1]:11434/v1/chat/completions", false, true, false).is_ok());
        assert!(validate_endpoint("https://localhost:8443/v1/chat/completions", true, true, false).is_ok());
        assert!(!is_loopback("http://127.0.0.2/v1/chat/completions"));
    }

    #[test]
    fn base64_encodes_properly() {
        assert_eq!(b64(b""), "");
        assert_eq!(b64(b"f"), "Zg==");
        assert_eq!(b64(b"fo"), "Zm8=");
        assert_eq!(b64(b"foo"), "Zm9v");
        assert_eq!(b64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn retries_rate_limits_with_backoff() {
        assert_eq!(retry_delay(429, 0), Some(Duration::from_secs(5)));
        assert_eq!(retry_delay(429, 1), Some(Duration::from_secs(10)));
        assert_eq!(retry_delay(429, 5), None);
        // Server wait wins over backoff (Groq: "try again in 31.302857142s").
        let wait = rate_limit_wait(None, "Rate limit reached ... Please try again in 31.302857142s. Need more");
        assert!(wait.unwrap() > Duration::from_secs(31));
        let delay = retry_delay_with_wait(429, 0, wait).unwrap();
        assert!(delay > Duration::from_secs(32) && delay <= Duration::from_secs(70));
        assert_eq!(rate_limit_wait(Some("12"), ""), Some(Duration::from_secs(12)));
        assert!(rate_limit_wait(None, "try again in 1m2.5s").unwrap() > Duration::from_secs(62));
        assert_eq!(retry_delay(503, 1), Some(Duration::from_secs(2)));
        assert_eq!(retry_delay(503, 4), Some(Duration::from_secs(16)));
        assert_eq!(retry_delay(503, 5), None);
        assert_eq!(retry_delay(400, 0), None);
        // 6 transport attempts, backoff 1/2/4/8/16s.
        assert_eq!(transport_retry_delay(0), Some(Duration::from_secs(1)));
        assert_eq!(transport_retry_delay(1), Some(Duration::from_secs(2)));
        assert_eq!(transport_retry_delay(2), Some(Duration::from_secs(4)));
        assert_eq!(transport_retry_delay(3), Some(Duration::from_secs(8)));
        assert_eq!(transport_retry_delay(4), Some(Duration::from_secs(16)));
        assert_eq!(transport_retry_delay(5), None);
    }

    #[test]
    fn sanitize_detail_redacts_key_and_flattens() {
        let out = sanitize_detail("line1\nkey=secret123\rline2", Some("secret123"));
        assert_eq!(out, "line1 key=[redacted] line2");
        assert_eq!(error_snippet_redacted(r#"{"error":{"message":"bad secret123"}}"#, Some("secret123")), "bad [redacted]");
    }

    #[test]
    fn loggable_request_redacts_key_and_image_and_truncates() {
        let body = build_request_body("m", &[Message::with_image("user", "look secret123", "QUJD".repeat(100))]);
        let logged = loggable_request(&body, Some("secret123"));
        assert!(!logged.contains("secret123"));
        assert!(logged.contains("[redacted]"));
        assert!(logged.contains("[image jpeg base64 400 chars]"));
        assert!(!logged.contains("QUJDQUJD"));
        let long = "x".repeat(5000);
        let truncated = loggable_response(&long, None);
        assert!(truncated.contains("[truncated 1000 chars]"));
        assert_eq!(loggable_response("bad secret123", Some("secret123")), "bad [redacted]");
    }

    #[test]
    fn chat_budget_caps_attempts_timeouts_and_waits() {
        let budget = ChatBudget::new(60, 3);
        assert_eq!(budget.worker_deadline(), Duration::from_secs(65));
        let started = Instant::now() - Duration::from_secs(45);
        let (_, read, _, overall) = budget.attempt_timeouts(started).unwrap();
        assert!(read <= Duration::from_secs(15));
        assert!(overall <= Duration::from_secs(15));
        assert_eq!(transport_retry_delay_bounded(2, 3), None);
        assert_eq!(retry_delay_bounded(429, 2, Some(Duration::from_secs(30)), 3), None);
        assert_eq!(budget.bounded_delay(started, Some(Duration::from_secs(30))), None);
        assert!(budget.bounded_delay(Instant::now(), Some(Duration::from_secs(5))).is_some());
        assert_eq!(ChatBudget::new(1, 99), ChatBudget { timeout: Duration::from_secs(5), max_attempts: 6 });
    }

    #[test]
    fn worker_result_round_trips() {
        let ok = Ok(ChatReply { content: "{\"tool\":\"tap\",\"x\":1}".into(), reasoning: "think\nstep".into(), finish_reason: "stop".into() });
        let back = decode_worker_result(&encode_worker_result(&ok)).unwrap();
        assert_eq!(back.content, ok.as_ref().unwrap().content);
        assert_eq!(back.reasoning, "think\nstep");
        assert_eq!(back.finish_reason, "stop");
        let err: Result<ChatReply, String> = Err("LLM HTTP error 429: slow down".into());
        assert_eq!(decode_worker_result(&encode_worker_result(&err)).unwrap_err(), "LLM HTTP error 429: slow down");
        assert!(decode_worker_result("not json").is_err());
        assert!(decode_worker_result("").is_err());
    }

    #[test]
    fn read_body_chunks_limits_and_returns_partial_on_error() {
        assert_eq!(read_body(std::io::Cursor::new(b"hello world".to_vec()), 5).unwrap(), b"hello");
        struct Flaky { sent: bool }
        impl Read for Flaky {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if !self.sent { self.sent = true; buf[..3].copy_from_slice(b"abc"); return Ok(3); }
                Err(std::io::Error::from_raw_os_error(10014))
            }
        }
        let (partial, err) = read_body(Flaky { sent: false }, 1024).unwrap_err();
        assert_eq!(partial, b"abc");
        assert_eq!(err.raw_os_error(), Some(10014));
    }
}
