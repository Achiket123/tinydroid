use std::io::Read;
use std::time::Duration;

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn decode_json_string(s: &str) -> String {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' { out.push(c); continue; }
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
                        if let Some(c) = char::from_u32(v) { out.push(c); }
                    }
                }
            }
            Some(c) => out.push(c),
            None => {}
        }
    }
    out
}

fn find_string_field(body: &str, field: &str) -> Option<String> {
    let needle = format!("\"{field}\"");
    let mut at = body.find(&needle)?;
    at += needle.len();
    at += body[at..].find(':')? + 1;
    let rest = body[at..].trim_start();
    if !rest.starts_with('"') { return None; }
    let bytes = rest.as_bytes();
    let mut escaped = false;
    let mut end = 1;
    while end < bytes.len() {
        if bytes[end] == b'"' && !escaped { break; }
        if bytes[end] == b'\\' && !escaped { escaped = true; } else { escaped = false; }
        end += 1;
    }
    if end == bytes.len() { return None; }
    Some(decode_json_string(&rest[1..end]))
}

pub fn chat(endpoint: &str, model: &str, api_key: Option<&str>, messages: &[(String, String)]) -> Result<String, String> {
    if !(endpoint.starts_with("http://") || endpoint.starts_with("https://")) {
        return Err("LLM endpoint must use http:// or https://".into());
    }
    if api_key.is_some() && endpoint.starts_with("http://") && !is_loopback(endpoint) {
        return Err("refusing to send TINYDROID_AI_KEY to a non-local HTTP endpoint; use HTTPS".into());
    }
    let msg = messages.iter().map(|(role, content)| format!("{{\"role\":{},\"content\":{}}}", json_string(role), json_string(content))).collect::<Vec<_>>().join(",");
    let body = format!("{{\"model\":{},\"messages\":[{}],\"temperature\":0.1,\"stream\":false}}", json_string(model), msg);
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(120))
        .timeout_write(Duration::from_secs(10))
        .build();
    let mut request = agent.post(endpoint)
        .set("Content-Type", "application/json")
        .set("Accept", "application/json");
    if let Some(key) = api_key { request = request.set("Authorization", &format!("Bearer {key}")); }
    let response = request.send_string(&body).map_err(|e| match e {
        ureq::Error::Status(status, _) => format!("LLM HTTP error: {status}"),
        ureq::Error::Transport(error) => format!("LLM request failed: {error}"),
    })?;
    let mut text = String::new();
    response.into_reader().take(4 * 1024 * 1024).read_to_string(&mut text).map_err(|e| format!("LLM response read failed: {e}"))?;
    find_string_field(&text, "content").ok_or_else(|| "LLM response did not contain message.content".into())
}

fn is_loopback(endpoint: &str) -> bool {
    let Some(authority) = endpoint.strip_prefix("http://").and_then(|s| s.split('/').next()) else { return false };
    let host = if let Some(ipv6) = authority.strip_prefix('[') { ipv6.split(']').next().unwrap_or("") } else { authority.split(':').next().unwrap_or("") };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_and_decodes_json_strings() {
        let value = "quotes: \" slash: \\ newline:\n";
        assert_eq!(decode_json_string(&json_string(value)[1..json_string(value).len() - 1]), value);
    }

    #[test]
    fn extracts_openai_message_content() {
        let response = r#"{"choices":[{"message":{"role":"assistant","content":"{\"tool\":\"done\",\"summary\":\"ok\"}"}}]}"#;
        assert_eq!(find_string_field(response, "content").as_deref(), Some(r#"{"tool":"done","summary":"ok"}"#));
    }

    #[test]
    fn rejects_non_http_endpoints() {
        assert!(chat("ftp://localhost/chat", "model", None, &[]).is_err());
    }

    #[test]
    fn refuses_credentials_over_remote_http() {
        assert!(chat("http://example.com/v1/chat/completions", "model", Some("not-a-real-key"), &[]).unwrap_err().contains("use HTTPS"));
        assert!(is_loopback("http://127.0.0.1:11434/v1/chat/completions"));
        assert!(is_loopback("http://[::1]:11434/v1/chat/completions"));
        assert!(!is_loopback("http://127.0.0.2/v1/chat/completions"));
    }
}
