//! Generic OCR fallback for the AI watcher.
//!
//! This is deliberately framework-agnostic: it reads pixels from the stable
//! keyframe, never a framework widget tree. The default engine is an
//! external `tesseract` executable auto-detected on PATH. It is optional:
//! when it is absent the watcher still uses view-tree text, tile hashes and
//! the vision screenshot. No shell is involved, output is bounded, the child
//! has a timeout, and API-key environment variables are removed from it.

use crate::ai_agent::hash_text;
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OcrMode {
    /// OCR stable keyframes when tree text is missing/sparse, or when a
    /// small local tile change could be text. Missing tesseract is not fatal.
    #[default]
    Auto,
    /// OCR every stable keyframe. Missing tesseract is not fatal.
    On,
    /// Never OCR.
    Off,
    /// OCR every stable keyframe and fail the run if OCR cannot run.
    Required,
}

impl OcrMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "on" | "true" | "yes" | "enabled" | "enable" | "1" => Some(Self::On),
            "off" | "false" | "no" | "disabled" | "disable" | "0" | "none" => Some(Self::Off),
            "required" | "require" => Some(Self::Required),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
            Self::Required => "required",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct OcrWord {
    pub text: String,
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
    pub confidence: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct OcrResult {
    /// Human/model readable lines, with coarse boxes in original pixels.
    pub text: String,
    /// Case/whitespace/punctuation-normalized text for matching.
    pub normalized: String,
    /// Hash of normalized words plus coarse word positions.
    pub hash: String,
    pub words: Vec<OcrWord>,
}

impl OcrResult {
    pub fn is_empty(&self) -> bool { self.normalized.is_empty() }
    pub fn contains(&self, needle: &str) -> bool { text_contains(&self.normalized, needle) }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OcrError {
    Unavailable(String),
    Failed(String),
}

impl std::fmt::Display for OcrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(message) | Self::Failed(message) => write!(f, "{message}"),
        }
    }
}

/// Normalize text for hashing/matching only. Display text stays as OCR/tree
/// produced it. Case and whitespace do not matter; digits and words do, so
/// "Rs 1,499" and "Rs 1,999" stay different while "Rs 1,499" matches
/// "rs 1499" from OCR.
pub fn normalize_text(value: &str) -> String {
    let chars: Vec<char> = value.chars().collect();
    let mut cleaned = String::with_capacity(value.len());
    for (i, ch) in chars.iter().enumerate() {
        let prev_digit = i > 0 && chars[i - 1].is_ascii_digit();
        let next_digit = chars.get(i + 1).is_some_and(|c| c.is_ascii_digit());
        if (*ch == ',' || *ch == '_') && prev_digit && next_digit {
            continue;
        }
        if *ch == '\'' || *ch == '\u{2019}' {
            continue;
        }
        if ch.is_alphanumeric() {
            cleaned.extend(ch.to_lowercase());
        } else {
            cleaned.push(' ');
        }
    }
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn text_contains(normalized_haystack: &str, needle: &str) -> bool {
    let needle = normalize_text(needle);
    !needle.is_empty() && normalized_haystack.contains(&needle)
}

fn result_from_words(words: Vec<OcrWord>) -> OcrResult {
    // Lines are rebuilt in parse_tsv; this constructor is for plain text.
    let text = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
    finish_result(text, words)
}

fn finish_result(text: String, words: Vec<OcrWord>) -> OcrResult {
    let normalized = normalize_text(&words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" "));
    let fingerprint = words.iter().map(|w| {
        format!("{}@{},{}", normalize_text(&w.text), w.left.div_euclid(16), w.top.div_euclid(16))
    }).collect::<Vec<_>>().join("|");
    OcrResult {
        text,
        normalized,
        hash: hash_text(&fingerprint),
        words,
    }
}

/// Parse tesseract TSV output. Plain text is accepted as a fallback for a
/// compatible external OCR command that does not emit TSV.
pub fn parse_ocr_output(output: &str) -> OcrResult {
    let mut lines = output.lines();
    let Some(first) = lines.next() else { return finish_result(String::new(), Vec::new()) };
    if !first.starts_with("level\t") {
        let words = output.split_whitespace().map(|text| OcrWord {
            text: text.to_string(), left: 0, top: 0, width: 0, height: 0, confidence: 100.0,
        }).collect::<Vec<_>>();
        let mut result = result_from_words(words);
        result.text = output.trim().chars().take(4000).collect();
        return result;
    }

    #[derive(Clone)]
    struct LineWords { key: (String, String, String), words: Vec<OcrWord> }
    let mut grouped: Vec<LineWords> = Vec::new();
    for line in lines {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() < 12 || fields[0] != "5" { continue; }
        let text = fields[11..].join(" ").trim().to_string();
        if text.is_empty() { continue; }
        let confidence = fields[10].parse::<f32>().unwrap_or(-1.0);
        // Very low-confidence fragments are mostly icons/noise and would
        // make the OCR hash flap between otherwise identical screens.
        if confidence < 25.0 { continue; }
        let word = OcrWord {
            text,
            left: fields[6].parse().unwrap_or(0),
            top: fields[7].parse().unwrap_or(0),
            width: fields[8].parse().unwrap_or(0),
            height: fields[9].parse().unwrap_or(0),
            confidence,
        };
        let key = (fields[2].to_string(), fields[3].to_string(), fields[4].to_string());
        if let Some(group) = grouped.iter_mut().find(|g| g.key == key) {
            group.words.push(word);
        } else {
            grouped.push(LineWords { key, words: vec![word] });
        }
    }

    let mut all_words = Vec::new();
    let mut display_lines = Vec::new();
    for group in grouped {
        let left = group.words.iter().map(|w| w.left).min().unwrap_or(0);
        let top = group.words.iter().map(|w| w.top).min().unwrap_or(0);
        let right = group.words.iter().map(|w| w.left + w.width).max().unwrap_or(left);
        let bottom = group.words.iter().map(|w| w.top + w.height).max().unwrap_or(top);
        let line_text = group.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
        display_lines.push(format!("[{left},{top},{},{}] {line_text}", right - left, bottom - top));
        all_words.extend(group.words);
        if display_lines.iter().map(|l| l.len()).sum::<usize>() > 4000 { break; }
    }
    finish_result(display_lines.join("\n"), all_words)
}

fn valid_language(language: &str) -> bool {
    !language.is_empty()
        && language.len() <= 64
        && language.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '+' | '-'))
}

/// Binary PGM for tesseract stdin. Pixels are 0xAABBGGRR. Dark-mode screens
/// are inverted because tesseract expects dark text on a light background.
fn pgm_image(pixels: &[u32], width: usize, height: usize) -> Vec<u8> {
    let count = width.saturating_mul(height).min(pixels.len());
    let mut gray = Vec::with_capacity(count);
    let mut total = 0u64;
    for px in &pixels[..count] {
        let (r, g, b) = ((px & 0xff) as u32, ((px >> 8) & 0xff) as u32, ((px >> 16) & 0xff) as u32);
        let y = ((r * 299 + g * 587 + b * 114) / 1000) as u8;
        total += y as u64;
        gray.push(y);
    }
    if count > 0 && total / count as u64 <= 110 {
        for y in &mut gray { *y = 255 - *y; }
    }
    let mut image = format!("P5\n{width} {height}\n255\n").into_bytes();
    image.extend_from_slice(&gray);
    image
}

fn read_capped(mut reader: impl Read + Send + 'static, cap: usize) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut kept = Vec::new();
        let mut buffer = [0u8; 8192];
        loop {
            match reader.read(&mut buffer) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if kept.len() < cap {
                        let take = (cap - kept.len()).min(n);
                        kept.extend_from_slice(&buffer[..take]);
                    }
                    // Keep draining past the cap so the child cannot block.
                }
            }
        }
        kept
    })
}

/// Run a tesseract-compatible OCR executable without a shell:
/// `COMMAND stdin stdout -l LANGUAGE --psm 6 tsv`.
/// `command` is one executable name/path, never a shell command line.
pub fn run_ocr(
    command: &str,
    language: &str,
    timeout_ms: u64,
    pixels: &[u32],
    width: usize,
    height: usize,
    remove_env: &[String],
) -> Result<OcrResult, OcrError> {
    let command = command.trim();
    if command.is_empty() || command.contains('\0') {
        return Err(OcrError::Unavailable("OCR command is empty".into()));
    }
    if !valid_language(language) {
        return Err(OcrError::Failed(format!("invalid OCR language {language:?}")));
    }
    if width == 0 || height == 0 || pixels.len() < width.saturating_mul(height) {
        return Err(OcrError::Failed("OCR frame is empty".into()));
    }

    let mut process = Command::new(command);
    process
        .args(["stdin", "stdout", "-l", language, "--psm", "6", "tsv"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for name in remove_env {
        if !name.is_empty() { process.env_remove(name); }
    }
    let mut child = process.spawn().map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            OcrError::Unavailable(format!("OCR executable {command:?} was not found on PATH"))
        } else {
            OcrError::Unavailable(format!("could not start OCR executable {command:?}: {e}"))
        }
    })?;

    let image = pgm_image(pixels, width, height);
    let mut stdin = child.stdin.take().expect("piped stdin");
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&image);
        let _ = stdin.flush();
    });
    let stdout = read_capped(child.stdout.take().expect("piped stdout"), 256 * 1024);
    let stderr = read_capped(child.stderr.take().expect("piped stderr"), 8 * 1024);

    let started = Instant::now();
    let timeout = Duration::from_millis(timeout_ms.clamp(250, 30_000));
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() >= timeout => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = writer.join();
                let _ = stdout.join();
                let _ = stderr.join();
                return Err(OcrError::Failed(format!(
                    "OCR executable {command:?} timed out after {}ms", timeout.as_millis()
                )));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(15)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(OcrError::Failed(format!("could not wait for OCR executable {command:?}: {e}")));
            }
        }
    };
    let _ = writer.join();
    let stdout = stdout.join().unwrap_or_default();
    let stderr = stderr.join().unwrap_or_default();
    if !status.success() {
        let detail = String::from_utf8_lossy(&stderr).split_whitespace().collect::<Vec<_>>().join(" ");
        let detail: String = detail.chars().take(300).collect();
        return Err(OcrError::Failed(format!(
            "OCR executable {command:?} exited with {status}{}",
            if detail.is_empty() { String::new() } else { format!(": {detail}") }
        )));
    }
    Ok(parse_ocr_output(&String::from_utf8_lossy(&stdout)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tsv_words_boxes_and_lines() {
        let tsv = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n\
5\t1\t1\t1\t1\t1\t10\t20\t30\t12\t96\tContacts\n\
5\t1\t1\t1\t1\t2\t45\t20\t20\t12\t91\tManager\n\
5\t1\t1\t1\t2\t1\t10\t50\t40\t12\t88\tRs\n\
5\t1\t1\t1\t2\t2\t55\t50\t45\t12\t93\t1,499\n\
5\t1\t1\t1\t2\t3\t110\t50\t10\t12\t5\tnoise\n";
        let result = parse_ocr_output(tsv);
        assert_eq!(result.words.len(), 4);
        assert_eq!(result.normalized, "contacts manager rs 1499");
        assert!(result.text.contains("[10,20,55,12] Contacts Manager"));
        assert!(result.contains("contacts manager"));
        assert!(result.contains("Rs 1,499"));
    }

    #[test]
    fn ocr_hash_changes_for_one_digit_or_word() {
        let a = parse_ocr_output("Total Rs 1,499 Pending");
        let b = parse_ocr_output("Total Rs 1,999 Pending");
        let c = parse_ocr_output("Total Rs 1,499 Failed");
        let same = parse_ocr_output(" total   rs 1499 pending ");
        assert_ne!(a.hash, b.hash);
        assert_ne!(a.hash, c.hash);
        assert_eq!(a.normalized, same.normalized);
        assert_eq!(normalize_text("TinyTest@Example.COM"), "tinytest example com");
    }

    #[test]
    fn pgm_inverts_dark_screens_for_tesseract() {
        let dark = vec![0xff10_1010; 4];
        let image = pgm_image(&dark, 2, 2);
        assert!(image.starts_with(b"P5\n2 2\n255\n"));
        assert!(image.ends_with(&[239, 239, 239, 239]));
        let light = vec![0xfff0_f0f0; 4];
        assert!(pgm_image(&light, 2, 2).ends_with(&[240, 240, 240, 240]));
    }

    #[test]
    fn ocr_modes_and_language_are_validated() {
        assert_eq!(OcrMode::parse("auto"), Some(OcrMode::Auto));
        assert_eq!(OcrMode::parse("true"), Some(OcrMode::On));
        assert_eq!(OcrMode::parse("off"), Some(OcrMode::Off));
        assert_eq!(OcrMode::parse("required"), Some(OcrMode::Required));
        assert_eq!(OcrMode::parse("sometimes"), None);
        assert!(valid_language("eng+hin"));
        assert!(!valid_language("eng;rm"));
    }
    #[test]
    fn missing_ocr_executable_is_unavailable_not_a_panic() {
        let pixels = vec![0xffff_ffff; 4];
        let error = run_ocr("tinydroid-definitely-missing-ocr-command", "eng", 1000, &pixels, 2, 2, &[]).unwrap_err();
        assert!(matches!(error, OcrError::Unavailable(_)));
    }

    #[cfg(unix)]
    #[test]
    fn external_ocr_command_receives_pgm_and_tsv_is_parsed() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("tinydroid-ocr-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("fake-tesseract");
        std::fs::write(&script, "#!/bin/sh\ncat >/dev/null\nprintf 'level\\tpage_num\\tblock_num\\tpar_num\\tline_num\\tword_num\\tleft\\ttop\\twidth\\theight\\tconf\\ttext\\n5\\t1\\t1\\t1\\t1\\t1\\t3\\t4\\t50\\t12\\t95\\tHello\\n'\n").unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let pixels = vec![0xffff_ffff; 100];
        let result = run_ocr(script.to_str().unwrap(), "eng", 2000, &pixels, 10, 10, &[]).unwrap();
        assert_eq!(result.normalized, "hello");
        assert_eq!(result.words[0].left, 3);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
