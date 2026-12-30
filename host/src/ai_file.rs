//! Non-fatal, heap-packing-resistant file writes for AI/explore artifacts.
//!
//! On Windows the emulator's heap packing can invalidate a host heap buffer
//! while a syscall is using it (os error 1784 "supplied user buffer is not
//! valid", previously also 10014 on socket reads). Screenshot/report/state
//! files are evidence, not the test itself: a failed save must warn and let
//! the run continue with the in-memory bytes.
//!
//! Writes therefore copy each chunk into a stack buffer before write_all,
//! retry transient buffer errors with a fresh copy, and prefer a temp file
//! plus rename so a failed attempt does not leave a torn artifact behind.

use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const CHUNK: usize = 4096;
const ATTEMPTS: usize = 4;
static WARNINGS: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteOutcome {
    pub saved: bool,
    pub attempts: usize,
    pub bytes: usize,
    pub error: Option<String>,
}

/// Windows buffer-invalidation errors seen under heap packing:
/// 1784 ERROR_INVALID_USER_BUFFER, 10014 WSAEFAULT.
pub fn is_buffer_invalid(error: &io::Error) -> bool {
    matches!(error.raw_os_error(), Some(1784) | Some(10014))
        || error.to_string().to_ascii_lowercase().contains("user buffer is not valid")
}

fn retryable(error: &io::Error) -> bool {
    is_buffer_invalid(error)
        || matches!(
            error.kind(),
            io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        )
}

fn write_chunked(file: &mut std::fs::File, bytes: &[u8]) -> io::Result<()> {
    // Copy into a stack buffer per chunk: the syscall never points into the
    // (possibly packed/invalidated) heap allocation that holds `bytes`.
    let mut stack = [0u8; CHUNK];
    for chunk in bytes.chunks(CHUNK) {
        stack[..chunk.len()].copy_from_slice(chunk);
        file.write_all(&stack[..chunk.len()])?;
    }
    file.flush()?;
    // Sync is best-effort evidence durability; a sync buffer error must not
    // turn an otherwise written file into a failure.
    let _ = file.sync_all();
    Ok(())
}

fn temp_path(path: &Path, attempt: usize) -> PathBuf {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "artifact".into());
    path.with_file_name(format!(".{name}.tmp-{}-{attempt}", std::process::id()))
}

fn write_once(path: &Path, bytes: &[u8], attempt: usize) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    if attempt % 2 == 1 {
        // Alternate attempts write directly, in case rename is the problem.
        let mut file = OpenOptions::new().create(true).write(true).truncate(true).open(path)?;
        return write_chunked(&mut file, bytes);
    }
    let tmp = temp_path(path, attempt);
    let result = (|| {
        let mut file = OpenOptions::new().create(true).write(true).truncate(true).open(&tmp)?;
        write_chunked(&mut file, bytes)?;
        drop(file);
        match std::fs::rename(&tmp, path) {
            Ok(()) => Ok(()),
            Err(e) if path.exists() => {
                // Windows rename does not replace an existing destination.
                std::fs::remove_file(path)?;
                std::fs::rename(&tmp, path).map_err(|_| e)
            }
            Err(e) => Err(e),
        }
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Robust write with retries. Returns the last error only after all attempts.
pub fn write_bytes_robust(path: &Path, bytes: &[u8]) -> io::Result<usize> {
    let mut last: Option<io::Error> = None;
    for attempt in 0..ATTEMPTS {
        match write_once(path, bytes, attempt) {
            Ok(()) => return Ok(attempt + 1),
            Err(e) => {
                let again = retryable(&e) && attempt + 1 < ATTEMPTS;
                last = Some(e);
                if !again {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10 * (attempt as u64 + 1)));
            }
        }
    }
    Err(last.unwrap_or_else(|| io::Error::new(io::ErrorKind::Other, "write failed")))
}

fn warn_rate_limited(label: &str, path: &Path, error: &io::Error) {
    let n = WARNINGS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 3 || n % 20 == 0 {
        eprintln!(
            "AI warning: cannot save {label} {}: {error}; screenshot_saved=false, continuing run (warning {n})",
            path.display()
        );
    }
}

/// Write an artifact without ever failing the caller. Logs a rate-limited
/// warning and reports saved=false so callers can surface it in logs/report.
pub fn write_bytes_nonfatal(label: &str, path: &Path, bytes: &[u8]) -> WriteOutcome {
    match write_bytes_robust(path, bytes) {
        Ok(attempts) => WriteOutcome { saved: true, attempts, bytes: bytes.len(), error: None },
        Err(e) => {
            warn_rate_limited(label, path, &e);
            WriteOutcome { saved: false, attempts: ATTEMPTS, bytes: bytes.len(), error: Some(e.to_string()) }
        }
    }
}

pub fn write_text_nonfatal(label: &str, path: &Path, text: &str) -> WriteOutcome {
    write_bytes_nonfatal(label, path, text.as_bytes())
}

/// Append one line through a stack chunk; non-fatal like write_bytes_nonfatal.
/// Used for replay/event streams kept open by the caller.
pub fn append_line_nonfatal(label: &str, path: &Path, file: &mut std::fs::File, line: &str) -> bool {
    let mut bytes = line.as_bytes().to_vec();
    bytes.push(b'\n');
    match write_chunked(file, &bytes) {
        Ok(()) => true,
        Err(e) => {
            warn_rate_limited(label, path, &e);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("tinydroid-ai-file-{tag}-{}-{unique}", std::process::id()))
    }

    #[test]
    fn writes_and_creates_parent_dirs() {
        let dir = temp_dir("parents");
        let path = dir.join("nested/deeper/step-003.jpg");
        let bytes: Vec<u8> = (0..20_000u32).map(|i| (i % 251) as u8).collect();
        let outcome = write_bytes_nonfatal("AI screenshot", &path, &bytes);
        assert!(outcome.saved, "{outcome:?}");
        assert_eq!(outcome.bytes, bytes.len());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        // Overwrite through the rename path also works.
        assert!(write_bytes_nonfatal("AI screenshot", &path, b"small").saved);
        assert_eq!(std::fs::read(&path).unwrap(), b"small");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn chunking_preserves_large_payload() {
        let dir = temp_dir("chunks");
        let path = dir.join("report.html");
        let bytes = vec![b'x'; CHUNK * 3 + 17];
        assert!(write_bytes_robust(&path, &bytes).is_ok());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn simulated_failure_is_nonfatal() {
        // Parent path is a regular file, so create_dir_all/open must fail.
        let dir = temp_dir("blocked");
        std::fs::create_dir_all(&dir).unwrap();
        let blocker = dir.join("blocker");
        std::fs::write(&blocker, b"file").unwrap();
        let outcome = write_bytes_nonfatal("AI screenshot", &blocker.join("step.jpg"), b"jpeg");
        assert!(!outcome.saved);
        assert!(outcome.error.is_some());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn classifies_windows_buffer_errors() {
        assert!(is_buffer_invalid(&io::Error::from_raw_os_error(1784)));
        assert!(is_buffer_invalid(&io::Error::from_raw_os_error(10014)));
        assert!(!is_buffer_invalid(&io::Error::from_raw_os_error(2)));
        assert!(retryable(&io::Error::from_raw_os_error(1784)));
        assert!(!retryable(&io::Error::from_raw_os_error(13)));
    }

    #[test]
    fn append_line_writes_through_stack_chunk() {
        let dir = temp_dir("append");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("replay.jsonl");
        let mut file = OpenOptions::new().create(true).append(true).open(&path).unwrap();
        assert!(append_line_nonfatal("AI replay", &path, &mut file, "{\"tool\":\"wait\"}"));
        drop(file);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"tool\":\"wait\"}\n");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
