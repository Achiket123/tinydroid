use std::io::Read;
use std::time::Duration;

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
        "{{\"model\":{},\"messages\":[{msgs}],\"temperature\":0.1,\"max_tokens\":160,\"stream\":false}}",
        json_string(model)
    )
}

fn error_snippet_redacted(body: &str, api_key: Option<&str>) -> String {
    let msg = json_field(body, "message").unwrap_or_else(|| body.to_string());
    sanitize_detail(&msg, api_key)
}

pub fn chat(
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    messages: &[Message],
    vision: bool,
    consent_remote_screenshots: bool,
) -> Result<String, String> {
    let sends_image = messages.iter().any(|m| m.has_image());
    validate_endpoint(
        endpoint,
        api_key.is_some(),
        vision || sends_image,
        consent_remote_screenshots,
    )?;
    let body = build_request_body(model, messages);
    eprintln!("AI LLM request: model={model} endpoint={endpoint} vision={sends_image} body_bytes={} key={} timeouts=connect15s/read90s/write30s/overall120s retries=6", body.len(), if api_key.is_some() { "present" } else { "missing" });
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(90))
        .timeout_write(Duration::from_secs(30))
        .timeout(Duration::from_secs(120))
        .build();
    let mut request = agent
        .post(endpoint)
        .set("Content-Type", "application/json")
        .set("Accept", "application/json");
    if let Some(key) = api_key {
        request = request.set("Authorization", &format!("Bearer {key}"));
    }
    let started = std::time::Instant::now();
    for attempt in 0..6 {
        eprintln!("AI LLM attempt {}/6 elapsed={}s", attempt + 1, started.elapsed().as_secs());
        match request.clone().send_string(&body) {
            Ok(response) => {
                let status = response.status();
                let mut text = String::new();
                response.into_reader().take(4 * 1024 * 1024).read_to_string(&mut text)
                    .map_err(|e| {
                        let detail = sanitize_detail(&format!("{e} io_kind={:?} os_error={:?}", e.kind(), e.raw_os_error()), api_key);
                        eprintln!("AI LLM response read error: status={status} attempt={} elapsed={}s detail={detail}", attempt + 1, started.elapsed().as_secs());
                        format!("LLM response read failed after {}s: {detail}", started.elapsed().as_secs())
                    })?;
                eprintln!("AI LLM response: status={status} elapsed={}s bytes={}", started.elapsed().as_secs(), text.len());
                return extract_content(&text).ok_or_else(|| format!("LLM response did not contain message.content: {}", error_snippet_redacted(&text, api_key)));
            }
            Err(ureq::Error::Status(status, response)) => {
                let retry_after = response.header("Retry-After").map(|h| h.to_string());
                let status_text = response.status_text().to_string();
                let mut text = String::new();
                let read_result = response.into_reader().take(8192).read_to_string(&mut text);
                let snippet = error_snippet_redacted(&text, api_key);
                let body_detail = sanitize_detail(&text, api_key);
                eprintln!("AI LLM HTTP error: status={status} status_text={status_text} attempt={}/6 elapsed={}s retry_after={} detail={snippet} body={body_detail}{}", attempt + 1, started.elapsed().as_secs(), retry_after.as_deref().unwrap_or("none"), read_result.map(|_| String::new()).unwrap_or_else(|e| format!(" body_read_error={e} io_kind={:?}", e.kind())));
                let server_wait = if status == 429 { rate_limit_wait(retry_after.as_deref(), &text) } else { None };
                if let Some(delay) = retry_delay_with_wait(status, attempt, server_wait) {
                    eprintln!("AI LLM retrying in {:.1}s{}", delay.as_secs_f64(), if server_wait.is_some() { " (server rate-limit wait)" } else { "" });
                    std::thread::sleep(delay);
                    continue;
                }
                return Err(format!("LLM HTTP error {status}: {snippet}"));
            }
            Err(ureq::Error::Transport(error)) => {
                let detail = transport_detail(&error, api_key);
                eprintln!("AI LLM transport error: attempt={}/6 elapsed={}s detail={detail}", attempt + 1, started.elapsed().as_secs());
                if let Some(delay) = transport_retry_delay(attempt) {
                    eprintln!("AI LLM retrying in {}s", delay.as_secs());
                    std::thread::sleep(delay);
                    continue;
                }
                return Err(format!("LLM request failed after {}s (6 attempts): {detail} (check endpoint, model, key, network)", started.elapsed().as_secs()));
            }
        }
    }
    Err("LLM request failed: retries exhausted".into())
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
}
