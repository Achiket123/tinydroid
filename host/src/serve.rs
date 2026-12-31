//! The screen in browser windows on this computer. One listener, up to
//! [`MAX_VIEWERS`] viewers: frames, sound and AI panel events are broadcast to
//! every viewer, input is accepted from any viewer, and a slow viewer skips
//! frames (then gets a full expose) instead of blocking or evicting the
//! others. Nothing blocks for long, and the listener plus every viewer socket
//! whose output has flushed survive the switch to another app (`keep` /
//! `resume`), so duplicate tabs no longer steal the single client slot from
//! each other in a reconnect ping-pong.
use tinydroid_core::gfx::geom::IRect;
use tinydroid_core::machine::*;
use tinydroid_core::{lang, tr};
use std::io::Write;
use std::net::*;
#[cfg(unix)]
use std::os::fd::*;
#[cfg(windows)]
use std::os::windows::io::*;
use std::time::{Duration, Instant};
use crate::os::sock::{self, Sock};
#[cfg(unix)]
pub fn raw(s: &impl AsRawFd) -> Sock { s.as_raw_fd() }
#[cfg(windows)]
pub fn raw(s: &impl AsRawSocket) -> Sock { s.as_raw_socket() as Sock }
/// A socket that came from the process before
#[cfg(unix)]
pub unsafe fn back<T: FromRawFd>(s: &str) -> Option<T> { Some(T::from_raw_fd(s.parse().ok()?)) }
#[cfg(windows)]
pub unsafe fn back<T: FromRawSocket>(s: &str) -> Option<T> { Some(T::from_raw_socket(crate::os::sock::adopt(s.parse().ok()?) as _)) }

/// Duplicate tabs are viewers, not rivals; the cap only stops a reconnect
/// storm or a stray script from accumulating sockets forever.
const MAX_VIEWERS: usize = 8;
/// Largest client message accepted (file pieces are 32 KiB; text is tiny).
const MAX_FRAME: usize = 16 << 20;
/// Protocol heartbeat: browsers answer ping with pong automatically.
const PING_EVERY: Duration = Duration::from_secs(20);
const PONG_TIMEOUT: Duration = Duration::from_secs(60);
/// How long `keep` waits for viewer output to flush before a re-exec.
const KEEP_FLUSH: Duration = Duration::from_millis(500);

/// Why a connection ended, for the close log. Never carries headers or keys.
#[derive(Debug, Clone, PartialEq)]
enum Close {
    PeerClose(Option<u16>, String),
    RecvEof,
    RecvError(i32),
    SendEof,
    SendError(i32),
    Protocol(String),
    HelloReject(String),
    HttpDone,
    HelloTimeout,
    ViewerLimit,
    HeartbeatTimeout,
    ReexecNotKept(String),
}
impl Close {
    fn describe(&self) -> String {
        match self {
            Close::PeerClose(code, reason) => format!("peer-close code={} reason={reason:?}", code.map_or("none".into(), |c| c.to_string())),
            Close::RecvEof => "recv-eof".into(),
            Close::RecvError(e) => format!("recv-error errno={e}"),
            Close::SendEof => "send-eof".into(),
            Close::SendError(e) => format!("send-error errno={e}"),
            Close::Protocol(why) => format!("protocol-error {why}"),
            Close::HelloReject(why) => format!("hello-reject {why}"),
            Close::HttpDone => "http-done".into(),
            Close::HelloTimeout => "hello-timeout".into(),
            Close::ViewerLimit => "viewer-limit".into(),
            Close::HeartbeatTimeout => "heartbeat-timeout".into(),
            Close::ReexecNotKept(why) => format!("re-exec-not-kept {why}"),
        }
    }
}

/// May another viewer join, or is the cap reached?
fn admit(viewers: usize) -> bool { viewers < MAX_VIEWERS }

/// May this viewer socket be handed to the next process? Only a fully
/// flushed stream is safe: bytes still queued here would be lost, and a
/// half-sent frame would corrupt the stream for the browser.
fn keep_decision(up: bool, out_pending: usize, in_pending: usize, fragmented: bool) -> Result<(), Close> {
    if !up { return Err(Close::ReexecNotKept("not-upgraded".into())); }
    if out_pending > 0 { return Err(Close::ReexecNotKept(format!("out-pending bytes={out_pending}"))); }
    // A half-read client frame buffered here would desync the next process.
    if in_pending > 0 || fragmented { return Err(Close::ReexecNotKept(format!("in-pending bytes={in_pending} fragmented={fragmented}"))); }
    Ok(())
}

/// `data`: the storage folder, for files that are dropped on the page. `open`: an app that came that way.
pub struct Serve {
    l: TcpListener,
    clients: Vec<Client>,
    pending: Vec<Client>,
    next_id: u64,
    pub data: String,
    pub open: Option<String>,
    ai_status: String,
    /// Last AI panel lines worth replaying to a viewer that joins late.
    ai_cache: Vec<(String, String)>,
    last_frame_at: Option<Instant>,
    frames_sent: u64,
}
/// A file on its way in: what is there so far, where it goes, and how many bytes are missing
struct Gift { f: std::fs::File, part: String, dir: String, name: String, left: u64 }
/// `busy`: frames sent but not yet acknowledged by this viewer; `new`: it has
/// not got a full picture yet; `in_frame`: it receives the frame now being
/// shown part by part; `needs_full`: it skipped a frame and wants an expose.
struct Client {
    id: u64,
    gift: Option<Gift>,
    s: TcpStream,
    up: bool,
    sound: bool,
    inp: Vec<u8>,
    out: Vec<u8>,
    busy: u32,
    new: bool,
    in_frame: bool,
    needs_full: bool,
    responded: bool,
    close_after: Option<Close>,
    frag: Option<(u8, Vec<u8>)>,
    born: Instant,
    last_seen: Instant,
    last_ping: Instant,
    frames: u64,
}
fn sha1(d: &[u8]) -> Vec<u8> { let mut h = tinydroid_core::crypto::Hash::new(tinydroid_core::crypto::SHA1); h.update(d); h.finish() }
fn b64(d: &[u8]) -> String { let a = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"; d.chunks(3).map(|c| { let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32; (0..4).map(|i| if i <= c.len() { a[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' }).collect::<String>() }).collect() }

/// One parsed client frame, or why the stream is not usable.
#[derive(Debug, PartialEq)]
enum Parsed {
    Incomplete,
    Frame { fin: bool, op: u8, payload: Vec<u8>, consumed: usize },
    Bad(String),
}
/// Parse one masked client frame from the front of `b`. Pure, so the framing
/// rules (masking, 16/64-bit lengths, control-frame limits) are unit-tested.
fn parse_frame(b: &[u8]) -> Parsed {
    if b.len() < 2 { return Parsed::Incomplete; }
    let (fin, rsv, op) = (b[0] & 0x80 != 0, b[0] & 0x70, b[0] & 0x0f);
    if rsv != 0 { return Parsed::Bad(format!("rsv bits set op={op}")); }
    if b[1] & 0x80 == 0 { return Parsed::Bad(format!("unmasked client frame op={op}")); }
    let (n, h) = match b[1] & 127 {
        126 => { if b.len() < 4 { return Parsed::Incomplete; } (u16::from_be_bytes([b[2], b[3]]) as usize, 4) }
        127 => {
            if b.len() < 10 { return Parsed::Incomplete; }
            let n = u64::from_be_bytes(b[2..10].try_into().unwrap());
            if n > MAX_FRAME as u64 { return Parsed::Bad(format!("frame too large bytes={n}")); }
            (n as usize, 10)
        }
        n => (n as usize, 2),
    };
    if n > MAX_FRAME { return Parsed::Bad(format!("frame too large bytes={n}")); }
    if op >= 8 && (!fin || n > 125) { return Parsed::Bad(format!("bad control frame op={op} fin={fin} bytes={n}")); }
    if b.len() < h + 4 + n { return Parsed::Incomplete; }
    let k: [u8; 4] = b[h..h + 4].try_into().unwrap();
    let payload = b[h + 4..h + 4 + n].iter().enumerate().map(|(i, x)| x ^ k[i % 4]).collect();
    Parsed::Frame { fin, op, payload, consumed: h + 4 + n }
}
/// Close code and reason out of a close frame payload.
fn close_payload(d: &[u8]) -> (Option<u16>, String) {
    if d.len() < 2 { return (None, String::new()); }
    (Some(u16::from_be_bytes([d[0], d[1]])), String::from_utf8_lossy(&d[2..]).chars().take(80).collect())
}

/// A whole client message, with control frames already classified.
enum Msg {
    Data(u8, Vec<u8>),
    Ping(Vec<u8>),
    Pong,
    Close(Option<u16>, String),
}

impl Client {
    fn new(id: u64, s: TcpStream, up: bool) -> Client {
        let _ = s.set_nonblocking(true);
        let _ = s.set_nodelay(true);
        let now = Instant::now();
        Client { id, gift: None, s, up, sound: false, inp: vec![], out: vec![], busy: 0, new: true, in_frame: false, needs_full: up, responded: up, close_after: None, frag: None, born: now, last_seen: now, last_ping: now, frames: 0 }
    }
    fn send(&mut self, op: u8, d: &[u8]) { self.piece(op, d, true) }
    /// A message can come in pieces: the first one says what it is, the others are 0.
    fn piece(&mut self, op: u8, d: &[u8], last: bool) {
        self.out.push(if last { 0x80 } else { 0 } | op);
        match d.len() { n if n < 126 => self.out.push(n as u8), n if n < 65536 => { self.out.push(126); self.out.extend((n as u16).to_be_bytes()); } n => { self.out.push(127); self.out.extend((n as u64).to_be_bytes()); } }
        self.out.extend_from_slice(d);
    }
    fn send_close(&mut self, code: u16, reason: &str) {
        let mut d = code.to_be_bytes().to_vec();
        d.extend(reason.bytes().take(100));
        self.send(8, &d);
    }
    /// Move bytes both ways. Err says why the connection is over.
    fn flow(&mut self) -> Result<(), Close> {
        let mut b = [0u8; 16384];
        // not through `std`: what waits in `out` may be locked by cold.rs, and the system does not open it
        let h = raw(&self.s);
        loop {
            match sock::recv(h, &mut b, false) {
                Ok((0, _)) => return Err(Close::RecvEof),
                Ok((n, _)) => { self.inp.extend_from_slice(&b[..n]); self.last_seen = Instant::now(); }
                Err(11) => break,
                Err(4) => {}
                Err(e) => return Err(Close::RecvError(e)),
            }
        }
        while !self.out.is_empty() {
            match sock::send(h, &self.out) {
                Ok(0) => return Err(Close::SendEof),
                Ok(n) => { self.out.drain(..n); }
                Err(11) => break,
                Err(4) => {}
                Err(e) => return Err(Close::SendError(e)),
            }
        }
        Ok(())
    }
    /// Answers plain requests and turns one into a web socket. A plain answer
    /// is queued and the connection closes once it has flushed (`close_after`).
    fn hello(&mut self) -> Result<(), Close> {
        if self.responded { return Ok(()); }
        let e = match self.inp.windows(4).position(|w| w == b"\r\n\r\n") {
            Some(e) => e,
            None => return if self.inp.len() < 16384 { Ok(()) } else { Err(Close::Protocol("request headers too large".into())) },
        };
        let q = String::from_utf8_lossy(&self.inp[..e]).into_owned();
        self.inp.drain(..e + 4);
        self.responded = true;
        let get = |k: &str| q.lines().find_map(|l| { let (n, v) = l.split_once(':')?; if n.eq_ignore_ascii_case(k) { Some(v.trim().to_string()) } else { None } }).unwrap_or_default();
        let host = get("Host");
        // only pages of this very server may look at the screen
        let local = matches!(host.rsplit_once(':').map_or(host.as_str(), |x| x.0), "localhost" | "127.0.0.1" | "[::1]");
        if local && q.starts_with("GET /ws ") && get("Origin") == format!("http://{host}") {
            let k = b64(&sha1(format!("{}258EAFA5-E914-47DA-95CA-C5AB0DC85B11", get("Sec-WebSocket-Key")).as_bytes()));
            self.out.extend(format!("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {k}\r\n\r\n").bytes());
            self.up = true;
        } else {
            let page = local && q.starts_with("GET / ");
            let (st, b) = if page { ("200 OK", lang::page(include_str!("serve.html"))) } else { ("404 Not Found", String::new()) };
            self.out.extend(format!("HTTP/1.1 {st}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{b}", b.len()).bytes());
            self.close_after = Some(if page { Close::HttpDone } else { Close::HelloReject(format!("local={local} ws={}", q.starts_with("GET /ws "))) });
        }
        Ok(())
    }
    /// Next whole message, reassembling fragments; control frames may
    /// interleave and are returned as themselves.
    fn next(&mut self) -> Result<Option<Msg>, Close> {
        loop {
            let (fin, op, payload, consumed) = match parse_frame(&self.inp) {
                Parsed::Incomplete => return Ok(None),
                Parsed::Bad(why) => return Err(Close::Protocol(why)),
                Parsed::Frame { fin, op, payload, consumed } => (fin, op, payload, consumed),
            };
            self.inp.drain(..consumed);
            self.last_seen = Instant::now();
            match op {
                8 => { let (code, reason) = close_payload(&payload); return Ok(Some(Msg::Close(code, reason))); }
                9 => return Ok(Some(Msg::Ping(payload))),
                10 => return Ok(Some(Msg::Pong)),
                0 => {
                    let Some((first_op, mut data)) = self.frag.take() else { return Err(Close::Protocol("continuation without start".into())); };
                    data.extend(payload);
                    if data.len() > MAX_FRAME { return Err(Close::Protocol("message too large".into())); }
                    if fin { return Ok(Some(Msg::Data(first_op, data))); }
                    self.frag = Some((first_op, data));
                }
                1 | 2 => {
                    if self.frag.is_some() { return Err(Close::Protocol("new message inside fragment".into())); }
                    if fin { return Ok(Some(Msg::Data(op, payload))); }
                    self.frag = Some((op, payload));
                }
                _ => return Err(Close::Protocol(format!("unknown opcode {op}"))),
            }
        }
    }
    fn log_close(&self, why: &Close, viewers_left: usize) {
        eprintln!("serve ws: client #{} closed reason={} duration_ms={} frames={} viewers_left={viewers_left}", self.id, why.describe(), self.born.elapsed().as_millis(), self.frames);
    }
}
impl Gift {
    fn new(data: &str, size: u64, name: &str) -> Option<Gift> {
        let n: String = name.chars().map(|c| if c < ' ' || "/\\:*?\"<>|".contains(c) { '_' } else { c }).collect();
        let n = n.trim().trim_start_matches('.').to_string();
        if n.is_empty() { return None; }
        let dir = format!("{data}/{}", if [".apk", ".xapk", ".apks", ".apkm"].iter().any(|x| n.to_lowercase().ends_with(x)) { "data/app" } else { "storage/emulated/0/Download" });
        let _ = std::fs::create_dir_all(&dir);
        let part = format!("{dir}/.{n}.part");
        Some(Gift { f: std::fs::File::create(&part).ok()?, part, dir, name: n, left: size })
    }
    /// All of it is there: give it its name. Returns that, and whether it is an app.
    fn done(self) -> Option<(String, bool)> {
        let Gift { f, part, dir, name, left } = self;
        drop(f);
        let app = dir.ends_with("/app");
        if left != 0 { let _ = std::fs::remove_file(part); return None; }
        let (a, z) = name.rsplit_once('.').map_or((name.clone(), String::new()), |x| (x.0.into(), format!(".{}", x.1)));
        let (mut n, mut k) = (name.clone(), 1);
        while !app && std::path::Path::new(&format!("{dir}/{n}")).exists() { n = format!("{a} ({k}){z}"); k += 1; }
        std::fs::rename(part, format!("{dir}/{n}")).ok()?;
        Some((n, app))
    }
}
/// One panel control message -> ack line to broadcast to every viewer.
/// Extracted from `pump` so the click->ack path is unit-testable without
/// a Machine; pump queues the returned line for broadcast.
fn handle_ai_control(s: &str) -> Option<String> {
    let (cmd, rest) = s.split_once(' ').unwrap_or((s, ""));
    let ack = match cmd {
        "ai-stop" => crate::ai::request_stop(crate::ai::shared_controls()),
        "ai-pause" => crate::ai::request_pause(crate::ai::shared_controls()),
        "ai-resume" => crate::ai::request_resume(crate::ai::shared_controls()),
        "ai-retry" => crate::ai::request_retry(crate::ai::shared_controls()),
        "ai-answer" => crate::ai::request_answer(crate::ai::shared_controls(), rest),
        _ => return None,
    };
    Some(format!("ai-control-ack {ack}"))
}

impl Serve {
    pub fn new(port: u16) -> Result<Serve, String> {
        let l = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).map_err(|e| format!("port {port}: {e}"))?;
        let _ = l.set_nonblocking(true);
        Ok(Serve { l, clients: vec![], pending: vec![], next_id: 1, data: String::new(), open: None, ai_status: String::new(), ai_cache: vec![], last_frame_at: None, frames_sent: 0 })
    }
    fn alloc_id(&mut self) -> u64 { let id = self.next_id; self.next_id += 1; id }
    /// Descriptors for `resume`, which keep the windows connected over the
    /// change to another app. Viewer output is flushed first (briefly);
    /// a viewer that still has bytes queued is closed and logged rather
    /// than handed over with a corrupt stream, and its page reconnects
    /// with backoff to the kept listener.
    pub fn keep(&mut self) -> Option<String> {
        let deadline = Instant::now() + KEEP_FLUSH;
        let mut kept: Vec<Client> = vec![];
        for mut c in std::mem::take(&mut self.clients) {
            let mut flow_err = None;
            while !c.out.is_empty() && Instant::now() < deadline {
                match c.flow() {
                    Ok(()) => { if !c.out.is_empty() { sock::wait(&[(raw(&c.s), true)], 5_000_000); } }
                    Err(e) => { flow_err = Some(e); break; }
                }
            }
            match flow_err {
                Some(e) => c.log_close(&e, kept.len()),
                None => match keep_decision(c.up, c.out.len(), c.inp.len(), c.frag.is_some()) {
                    Ok(()) => kept.push(c),
                    Err(why) => c.log_close(&why, kept.len()),
                },
            }
        }
        for c in std::mem::take(&mut self.pending) { c.log_close(&Close::ReexecNotKept("pending-hello".into()), kept.len()); }
        let f = |s: Sock| { crate::os::inherit(s); s.to_string() };
        let mut s = format!("v2;{};{}", f(raw(&self.l)), self.next_id);
        for c in &kept { s += &format!(";{},{},{}", f(raw(&c.s)), c.sound as i32, c.id); }
        eprintln!("serve ws: re-exec keep viewers={} listener kept", kept.len());
        // The sockets live on in the next process; do not close them here.
        for c in kept { std::mem::forget(c.s); }
        Some(s)
    }
    pub fn resume(s: &str) -> Option<Serve> {
        let mut serve = Serve { l: TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).ok()?, clients: vec![], pending: vec![], next_id: 1, data: String::new(), open: None, ai_status: String::new(), ai_cache: vec![], last_frame_at: None, frames_sent: 0 };
        unsafe {
            if let Some(rest) = s.strip_prefix("v2;") {
                let mut parts = rest.split(';');
                let l: TcpListener = back(parts.next()?)?;
                let _ = l.set_nonblocking(true);
                crate::os::sock::alone(raw(&l));
                serve.l = l;
                serve.next_id = parts.next().and_then(|x| x.parse().ok()).unwrap_or(1);
                for part in parts {
                    let mut f = part.split(',');
                    let Some(stream) = f.next().and_then(|x| back::<TcpStream>(x)) else { continue };
                    crate::os::sock::alone(raw(&stream));
                    let sound = f.next() == Some("1");
                    let id = f.next().and_then(|x| x.parse().ok()).unwrap_or_else(|| serve.alloc_id());
                    let mut c = Client::new(id, stream, true);
                    c.sound = sound;
                    serve.clients.push(c);
                }
            } else {
                // Old format: listener,client,sound
                let v: Vec<&str> = s.split(',').collect();
                let l: TcpListener = back(v.first()?)?;
                let _ = l.set_nonblocking(true);
                crate::os::sock::alone(raw(&l));
                serve.l = l;
                if let Some(stream) = v.get(1).and_then(|f| back::<TcpStream>(f)) {
                    crate::os::sock::alone(raw(&stream));
                    let id = serve.alloc_id();
                    let mut c = Client::new(id, stream, true);
                    c.sound = v.get(2) == Some(&"1");
                    serve.clients.push(c);
                }
            }
        }
        if !serve.clients.is_empty() { eprintln!("serve ws: resumed viewers={} (full expose and AI status resent)", serve.clients.len()); }
        Some(serve)
    }
    /// Sleep until something happens on a socket, at most `ns`.
    pub fn sleep(&self, ns: u64, more: Vec<(crate::os::sock::Sock, bool)>) {
        let mut l = more;
        l.push((raw(&self.l), false));
        for c in self.clients.iter().chain(&self.pending) { l.push((raw(&c.s), !c.out.is_empty())); }
        crate::os::sock::wait(&l, ns);
    }
    fn cache_ai(&mut self, line: &str) {
        let Some((kind, _)) = line.split_once(' ') else { return };
        if !matches!(kind, "ai-goal" | "ai-status" | "ai-harness" | "ai-harness-json" | "ai-tasks" | "ai-tool" | "ai-graph" | "ai-report" | "ai-explore" | "ai-control" | "ai-question" | "ai-text-packet" | "ai-recording") { return; }
        match self.ai_cache.iter_mut().find(|(k, _)| k == kind) {
            Some(slot) => slot.1 = line.to_string(),
            None => self.ai_cache.push((kind.to_string(), line.to_string())),
        }
    }
    /// Broadcast a text line to every viewer; dead ones are logged and dropped.
    fn broadcast(&mut self, line: &str) {
        self.cache_ai(line);
        let mut alive = vec![];
        for mut c in std::mem::take(&mut self.clients) {
            if c.up { c.send(1, line.as_bytes()); }
            match c.flow() {
                Ok(()) => alive.push(c),
                Err(why) => c.log_close(&why, alive.len()),
            }
        }
        self.clients = alive;
    }
    pub fn tell(&mut self, s: &str) { self.broadcast(s); }
    /// Does somebody want to hear it? Browsers make no sound before the first click.
    pub fn listening(&self) -> bool { self.clients.iter().any(|c| c.up && c.sound) }
    /// 48 kHz stereo. Pictures start with their width, sound starts with 0.
    pub fn hear(&mut self, pcm: &[i16]) {
        let mut o = vec![0u8; 4];
        o.extend(pcm.iter().flat_map(|v| v.to_le_bytes()));
        let mut alive = vec![];
        for mut c in std::mem::take(&mut self.clients) {
            let mut dead = None;
            if c.up && c.sound && c.out.len() < 400_000 {
                c.send(2, &o);
                if let Err(why) = c.flow() { dead = Some(why); }
            }
            match dead {
                None => alive.push(c),
                Some(why) => c.log_close(&why, alive.len()),
            }
        }
        self.clients = alive;
    }
    /// Accept new connections without blocking: they wait in `pending`
    /// until their request is read, then join as viewers or get a page.
    fn accept(&mut self) {
        while sock::knock(raw(&self.l)) {
            match self.l.accept() {
                Ok((s, _)) => { let id = self.alloc_id(); self.pending.push(Client::new(id, s, false)); }
                Err(_) => break,
            }
        }
    }
    fn pump_pending(&mut self) {
        let mut i = 0;
        while i < self.pending.len() {
            let mut c = self.pending.remove(i);
            let mut dead: Option<Close> = None;
            if let Err(why) = c.flow() { dead = Some(why); }
            if dead.is_none() {
                if let Err(why) = c.hello() { dead = Some(why); }
            }
            if dead.is_none() {
                if let Err(why) = c.flow() { dead = Some(why); }
            }
            if dead.is_none() && !c.up && c.born.elapsed() > Duration::from_secs(5) { dead = Some(Close::HelloTimeout); }
            match dead {
                Some(why) => c.log_close(&why, self.clients.len()),
                None if c.up => {
                    if admit(self.clients.len()) {
                        eprintln!("serve ws: client #{} connected viewers={}", c.id, self.clients.len() + 1);
                        self.clients.push(c);
                    } else {
                        c.send_close(1013, "viewer limit");
                        let _ = c.flow();
                        c.log_close(&Close::ViewerLimit, self.clients.len());
                    }
                }
                None if c.responded && c.out.is_empty() => {
                    let why = c.close_after.clone().unwrap_or(Close::HttpDone);
                    // Page loads are routine; only rejects are worth a line.
                    if why != Close::HttpDone { c.log_close(&why, self.clients.len()); }
                }
                None => { self.pending.insert(i, c); i += 1; }
            }
        }
    }
    /// Input in, pixels out.
    pub fn pump(&mut self, m: &mut Machine) {
        self.accept();
        self.pump_pending();
        for event in crate::ai::drain_events(crate::ai::shared_controls()) {
            self.broadcast(&format!("ai-{event}"));
            // Transcript is the activity timeline only. Checklist/control/
            // goal lines have their own sidebar sections; duplicating them
            // here was the unreadable raw dump in the old panel.
            let kind = event.split(' ').next().unwrap_or("");
            if matches!(kind, "thinking" | "tool" | "explore" | "report" | "graph" | "question" | "text-watcher") {
                self.broadcast(&format!("ai-transcript {event}"));
            }
        }
        let ai_status = crate::ai::status(crate::ai::shared_controls());
        if ai_status != self.ai_status && !ai_status.is_empty() {
            self.ai_status = ai_status.clone();
            self.broadcast(&format!("ai-status {ai_status}"));
        }
        let mut expose = false;
        // Control acks / viewer-count lines queued during input handling,
        // broadcast after the client loop so every tab sees the same state.
        let mut queued: Vec<String> = vec![];
        let viewers_before = self.clients.len();
        let mut i = 0;
        while i < self.clients.len() {
            let mut c = self.clients.remove(i);
            let mut dead: Option<Close> = None;
            if c.new {
                c.new = false;
                c.needs_full = false;
                // Hello first: the page must show Connected immediately,
                // not sit on "Connecting" until a mem line that only the
                // interactive loop sends (never during an AI run).
                c.send(1, format!("hello {{\"viewers\":{},\"client\":{}}}", self.clients.len(), c.id).as_bytes());
                c.send(1, format!("fps {}", m.vm.ext.fw.pulse.rate).as_bytes());
                c.send(1, format!("ai-control {}", crate::ai::control_snapshot(crate::ai::shared_controls())).as_bytes());
                for (_, line) in &self.ai_cache { c.send(1, line.as_bytes()); }
                if !self.ai_status.is_empty() { c.send(1, format!("ai-status {}", self.ai_status).as_bytes()); }
                queued.push(format!("viewers {}", self.clients.len()));
                expose = true;
            }
            // Heartbeat: ping on a timer, drop a viewer that says nothing back.
            if c.last_seen.elapsed() > PONG_TIMEOUT {
                dead = Some(Close::HeartbeatTimeout);
            } else if c.last_ping.elapsed() >= PING_EVERY {
                c.last_ping = Instant::now();
                c.send(9, b"tinydroid");
            }
            if dead.is_none() {
                if let Err(why) = c.flow() { dead = Some(why); }
            }
            while dead.is_none() {
                match c.next() {
                    Err(why) => {
                        if let Close::Protocol(_) = why { c.send_close(1002, "protocol error"); let _ = c.flow(); }
                        dead = Some(why);
                    }
                    Ok(None) => break,
                    Ok(Some(Msg::Ping(d))) => { c.send(10, &d); if let Err(why) = c.flow() { dead = Some(why); } }
                    Ok(Some(Msg::Pong)) => {}
                    Ok(Some(Msg::Close(code, reason))) => {
                        c.send_close(code.unwrap_or(1000), "");
                        let _ = c.flow();
                        dead = Some(Close::PeerClose(code, reason));
                    }
                    Ok(Some(Msg::Data(op, d))) => {
                        if op == 2 {
                            // a piece of a file; the page sends the next one when this one is written
                            if let Some(g) = &mut c.gift { if d.len() as u64 <= g.left && g.f.write_all(&d).is_ok() { g.left -= d.len() as u64; } }
                            c.send(1, b"more");
                            continue;
                        }
                        let s = String::from_utf8_lossy(&d).into_owned();
                        let w: Vec<&str> = s.splitn(2, ' ').collect();
                        let v: Vec<f32> = w.get(1).map_or(vec![], |x| x.split(' ').filter_map(|n| n.parse().ok()).collect());
                        match (w[0], v.len()) {
                            ("ai-stop" | "ai-pause" | "ai-resume" | "ai-retry" | "ai-answer", _) => { if let Some(line) = handle_ai_control(&s) { queued.push(line); } }
                            ("file", _) => { let (n, name) = w.get(1).and_then(|x| x.split_once(' ')).unwrap_or(("", "")); c.gift = n.parse().ok().and_then(|n| Gift::new(&self.data, n, name)); }
                            ("done", _) => { let r = c.gift.take().and_then(|g| g.done()); match r { Some((n, true)) => self.open = Some(format!("/data/app/{n}")), r => { tinydroid_core::fw::sysui::toast(&mut m.vm, &r.map_or(tr!("The file can't be copied").into(), |x| tr!("Copied to Downloads: {0}", x.0)), 5000); } } }
                            ("ok", _) => {
                                c.busy = c.busy.saturating_sub(1);
                                if c.needs_full && c.busy == 0 { c.needs_full = false; expose = true; }
                            }
                            ("sound", _) => c.sound = true,
                            ("turn", _) => { m.turn(""); c.send(1, b"input-ack Rotate"); }
                            ("meter", _) => m.tell("Ltinydroid/Setelan;", "meter(Ljava/lang/String;)V", ""),
                            ("fps", 1) => { m.fps(v[0] as u32); queued.push(format!("fps {}", v[0] as u32)); c.send(1, format!("input-ack FPS {}", if v[0] == 0. { "dynamic".to_string() } else { format!("{}", v[0] as u32) }).as_bytes()); }
                            ("t", 3) => m.touch(v[0] as i32, v[1], v[2]),
                            ("w", 5) => m.wheel(v[0], v[1], v[2], v[3], v[4] != 0.),
                            ("k", 3) => { m.key(v[0] as i32, v[1] as i32, v[2] as i32); if v[0] == 1. { c.send(1, format!("input-ack key {}", v[1] as i32).as_bytes()); } }
                            ("x", _) => m.text(w.get(1).unwrap_or(&"")),
                            ("c", _) => m.compose(w.get(1).unwrap_or(&"")),
                            _ => {} }
                    }
                }
            }
            match dead {
                Some(why) => c.log_close(&why, self.clients.len()),
                None => { self.clients.insert(i, c); i += 1; }
            }
        }
        if expose { m.expose(IRect::new(0, 0, i32::MAX >> 1, i32::MAX >> 1)); }
        if self.clients.len() < viewers_before { queued.push(format!("viewers {}", self.clients.len())); }
        for line in queued { self.broadcast(&line); }
        // Drain control events produced by the ack handlers above in the
        // same pump, so state and ack arrive together, not a frame later.
        for event in crate::ai::drain_events(crate::ai::shared_controls()) {
            self.broadcast(&format!("ai-{event}"));
        }
    }
    /// One picture on its way at a time per viewer: a slow window skips and
    /// gets a full expose later, it does not lag the others. Nobody there:
    /// nothing is drawn.
    pub fn ready(&self) -> bool { self.clients.iter().any(|c| c.up && c.busy == 0 && !c.new && c.out.is_empty()) }
    pub fn frame_age_ms(&self) -> Option<u64> { self.last_frame_at.map(|t| t.elapsed().as_millis() as u64) }
    pub fn frames_sent(&self) -> u64 { self.frames_sent }
    pub fn ready_reason(&self) -> &'static str {
        if self.clients.is_empty() { return "no-client"; }
        if self.ready() { return "ready"; }
        if self.clients.iter().all(|c| c.new) { return "new-client"; }
        if self.clients.iter().any(|c| c.busy != 0) { return "busy-awaiting-ack"; }
        if self.clients.iter().any(|c| !c.out.is_empty()) { return "out-pending"; }
        "not-upgraded"
    }
    /// New lines, as runs of equal pixels and of others, broadcast to every
    /// viewer that acknowledged the last frame.
    pub fn show(&mut self, screen: (i32, i32), all: &IRect, part: &IRect, px: &[u8], stride: usize) {
        let first = part.t == all.t;
        let last = part.b == all.b;
        if first {
            let mut any = false;
            for c in &mut self.clients {
                c.in_frame = c.up && !c.new && c.busy == 0 && c.out.is_empty();
                if c.in_frame { any = true; } else if c.up && !c.new { c.needs_full = true; }
            }
            if !any { return; }
        } else if !self.clients.iter().any(|c| c.in_frame) {
            return;
        }
        let w = part.w() as usize;
        let short = stride < w * 4;
        let mut o: Vec<u8> = Vec::with_capacity(64 << 10);
        if first { for v in [screen.0, screen.1, all.l, all.t, all.w(), all.h()] { o.extend((v as u16).to_le_bytes()); } }
        let mut row = vec![0u32; w];
        for l in px.chunks_exact(stride) {
            for (x, v) in row.iter_mut().enumerate() { *v = if short { tinydroid_core::gfx::paint::from565(l[x * 2] as u32 | (l[x * 2 + 1] as u32) << 8) } else { u32::from_le_bytes(l[x * 4..x * 4 + 4].try_into().unwrap()) | 0xff00_0000 }; }
            let mut i = 0;
            while i < row.len() {
                let run = |i: usize| row[i..].iter().take_while(|v| **v == row[i]).count();
                let k = run(i);
                if k >= 3 { o.extend((k as u32).to_le_bytes()); o.extend(row[i].to_le_bytes()); i += k; continue; }
                let a = i;
                while i < row.len() && i - a < 0xffff { let k = run(i); if k >= 3 { break; } i += k; }
                o.extend((0x8000_0000 | (i - a) as u32).to_le_bytes());
                for v in &row[a..i] { o.extend(v.to_le_bytes()); }
            }
        }
        for c in &mut self.clients {
            if c.in_frame {
                c.piece(if first { 2 } else { 0 }, &o, last);
                if last { c.busy += 1; c.frames += 1; c.in_frame = false; }
            }
        }
        if last { self.last_frame_at = Some(Instant::now()); self.frames_sent += 1; }
        // what the system does not take at once would have to stay here: rather wait a moment
        let mut dead: Vec<(u64, Close)> = vec![];
        for _ in 0..50 {
            let mut pending = false;
            for c in &mut self.clients {
                if c.out.is_empty() || dead.iter().any(|(id, _)| *id == c.id) { continue; }
                match c.flow() {
                    Ok(()) => pending |= !c.out.is_empty(),
                    Err(why) => dead.push((c.id, why)),
                }
            }
            if !pending { break; }
            let socks: Vec<(Sock, bool)> = self.clients.iter().filter(|c| !c.out.is_empty()).map(|c| (raw(&c.s), true)).collect();
            if socks.is_empty() { break; }
            sock::wait(&socks, 4_000_000);
        }
        if !dead.is_empty() {
            let mut alive = vec![];
            for c in std::mem::take(&mut self.clients) {
                match dead.iter().find(|(id, _)| *id == c.id) {
                    Some((_, why)) => c.log_close(why, alive.len()),
                    None => alive.push(c),
                }
            }
            self.clients = alive;
        }
        for c in &mut self.clients { if c.out.is_empty() { c.out = vec![]; } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn masked(fin: bool, op: u8, payload: &[u8]) -> Vec<u8> {
        let mut b = vec![(if fin { 0x80 } else { 0 }) | op];
        match payload.len() {
            n if n < 126 => b.push(0x80 | n as u8),
            n if n < 65536 => { b.push(0x80 | 126); b.extend((n as u16).to_be_bytes()); }
            n => { b.push(0x80 | 127); b.extend((n as u64).to_be_bytes()); }
        }
        let k = [1u8, 2, 3, 4];
        b.extend(k);
        b.extend(payload.iter().enumerate().map(|(i, x)| x ^ k[i % 4]));
        b
    }

    #[test]
    fn parses_masked_frames_all_length_forms() {
        for payload in [b"ok".to_vec(), vec![7u8; 300], vec![9u8; 70_000]] {
            let wire = masked(true, 2, &payload);
            match parse_frame(&wire) {
                Parsed::Frame { fin, op, payload: got, consumed } => {
                    assert!(fin && op == 2 && got == payload && consumed == wire.len());
                }
                other => panic!("{other:?}"),
            }
        }
        assert_eq!(parse_frame(&masked(true, 1, b"hi")[..3]), Parsed::Incomplete);
    }

    #[test]
    fn rejects_unmasked_rsv_and_bad_control_frames() {
        assert!(matches!(parse_frame(&[0x81, 2, b'h', b'i']), Parsed::Bad(_)));
        let mut rsv = masked(true, 1, b"hi");
        rsv[0] |= 0x40;
        assert!(matches!(parse_frame(&rsv), Parsed::Bad(_)));
        // Fragmented ping and oversized ping are protocol errors.
        assert!(matches!(parse_frame(&masked(false, 9, b"x")), Parsed::Bad(_)));
        assert!(matches!(parse_frame(&masked(true, 9, &[0u8; 126])), Parsed::Bad(_)));
        // A 64-bit length over the cap is rejected from the header alone.
        let mut huge = vec![0x82, 0xff];
        huge.extend((MAX_FRAME as u64 + 1).to_be_bytes());
        assert!(matches!(parse_frame(&huge), Parsed::Bad(_)));
    }

    #[test]
    fn ping_pong_and_close_payloads_classify() {
        match parse_frame(&masked(true, 9, b"tinydroid")) {
            Parsed::Frame { op, payload, .. } => assert!(op == 9 && payload == b"tinydroid"),
            other => panic!("{other:?}"),
        }
        assert_eq!(close_payload(&[0x03, 0xe8, b'b', b'y', b'e']), (Some(1000), "bye".to_string()));
        assert_eq!(close_payload(&[]), (None, String::new()));
        assert_eq!(Close::PeerClose(Some(1001), "going away".into()).describe(), "peer-close code=1001 reason=\"going away\"");
        assert_eq!(Close::RecvError(104).describe(), "recv-error errno=104");
    }

    #[test]
    fn viewer_cap_admits_duplicate_tabs_but_not_a_storm() {
        assert!(admit(0));
        assert!(admit(1)); // second tab joins, first is not evicted
        assert!(admit(MAX_VIEWERS - 1));
        assert!(!admit(MAX_VIEWERS));
    }

    #[test]
    fn keep_decision_requires_flushed_upgraded_socket() {
        assert!(keep_decision(true, 0, 0, false).is_ok());
        assert!(matches!(keep_decision(true, 12, 0, false), Err(Close::ReexecNotKept(_))));
        assert!(matches!(keep_decision(true, 0, 3, false), Err(Close::ReexecNotKept(_))));
        assert!(matches!(keep_decision(true, 0, 0, true), Err(Close::ReexecNotKept(_))));
        assert!(matches!(keep_decision(false, 0, 0, false), Err(Close::ReexecNotKept(_))));
    }

    #[test]
    fn duplicate_tabs_both_stay_and_broadcast_reaches_both() {
        use std::io::{Read, Write};
        let mut serve = Serve::new(0).unwrap();
        let port = serve.l.local_addr().unwrap().port();
        let connect = |serve: &mut Serve| {
            let mut s = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            s.write_all(format!("GET /ws HTTP/1.1\r\nHost: localhost:{port}\r\nOrigin: http://localhost:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n").as_bytes()).unwrap();
            for _ in 0..100 {
                serve.accept();
                serve.pump_pending();
                if serve.pending.is_empty() { break; }
                std::thread::sleep(Duration::from_millis(5));
            }
            let mut head = vec![];
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") { s.read_exact(&mut byte).unwrap(); head.push(byte[0]); }
            assert!(String::from_utf8_lossy(&head).contains("101 Switching Protocols"), "{}", String::from_utf8_lossy(&head));
            s
        };
        let mut a = connect(&mut serve);
        let mut b = connect(&mut serve);
        // The second tab joins as another viewer; the first is not evicted.
        assert_eq!(serve.clients.len(), 2);
        serve.broadcast("ai-status hello viewers");
        for s in [&mut a, &mut b] {
            let mut frame = [0u8; 2 + 23];
            s.read_exact(&mut frame).unwrap();
            assert_eq!(frame[0], 0x81);
            assert_eq!(&frame[2..], b"ai-status hello viewers");
        }
        // Fill to the cap; the next viewer is closed cleanly, others stay.
        let mut extra = vec![];
        while serve.clients.len() < MAX_VIEWERS { extra.push(connect(&mut serve)); }
        let mut ninth = connect(&mut serve);
        assert_eq!(serve.clients.len(), MAX_VIEWERS);
        let mut frame = [0u8; 4];
        ninth.read_exact(&mut frame).unwrap();
        assert_eq!(frame[0], 0x88);
        assert_eq!(u16::from_be_bytes([frame[2], frame[3]]), 1013);
    }

    #[test]
    fn sidebar_layout_controls_and_ack_wiring_present() {
        let html = include_str!("serve.html");
        for needle in [
            "grid-template-columns:minmax(0,1fr) 408px", // phone + wide sidebar, not fixed tiny overlay
            "id=\"hide-sidebar\"", "id=\"show-sidebar\"", // collapsible
            "@media (max-width:900px)", // mobile overlay
            "id=\"aipause\"", "id=\"airesume\"", "id=\"aistop\"", "id=\"aisend\"",
            "ai-control-ack", "ai-control", "ai-harness-json", "hello", "viewers",
            "input-ack", "Not connected yet", // say() is never silent
            "data-tab=\"activity\"", "data-tab=\"harness\"", "data-tab=\"explore\"",
            "data-tab=\"memory\"", "data-tab=\"report\"", "data-tab=\"text-packet\"", "data-tab=\"recording\"",
            "id=\"ai-text-packet\"", "id=\"copy-text-packet\"", "id=\"text-packet-badge\"",
            "ai-text-packet", "renderTextPacket", "latestTextPacket",
            "inForm", // sidebar typing is not hijacked as device keys
            "type=\"button\"",
        ] {
            assert!(html.contains(needle), "serve.html missing {needle}");
        }
        // Pump must route clicks through the ack handler, not the old
        // fire-and-forget wrappers, and phone controls must ack.
        let src = include_str!("serve.rs");
        assert!(src.contains("handle_ai_control(&s)"));
        assert!(src.contains("input-ack Rotate"));
        assert!(src.contains("\"ai-text-packet\"")); // cached for late viewers
        assert!(src.contains("\"ai-recording\""));
        assert!(!src.contains(concat!("ai::stop(crate::ai::", "shared_controls())")));
        // Old garbage panel markers are gone.
        assert!(!html.contains("position:fixed;right:12px;top:12px;width:280px"));
        assert!(!html.contains("max-height:160px;overflow:auto;font-size:11px"));
    }

    #[test]
    fn control_click_acks_broadcast_to_both_viewers() {
        use std::io::{Read, Write};
        // Shared controls are global; set a known run and clean up after.
        crate::ai::begin_run(crate::ai::shared_controls(), "ws control test", false);
        let _ = crate::ai::drain_events(crate::ai::shared_controls());
        let mut serve = Serve::new(0).unwrap();
        let port = serve.l.local_addr().unwrap().port();
        let connect = |serve: &mut Serve| {
            let mut s = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            s.write_all(format!("GET /ws HTTP/1.1\r\nHost: localhost:{port}\r\nOrigin: http://localhost:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n").as_bytes()).unwrap();
            for _ in 0..100 {
                serve.accept(); serve.pump_pending();
                if serve.pending.is_empty() { break; }
                std::thread::sleep(Duration::from_millis(5));
            }
            let mut head = vec![]; let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") { s.read_exact(&mut byte).unwrap(); head.push(byte[0]); }
            s
        };
        fn read_text(s: &mut TcpStream) -> String {
            let mut h = [0u8; 2]; s.read_exact(&mut h).unwrap();
            let n = match h[1] & 127 {
                126 => { let mut b = [0u8; 2]; s.read_exact(&mut b).unwrap(); u16::from_be_bytes(b) as usize }
                127 => { let mut b = [0u8; 8]; s.read_exact(&mut b).unwrap(); u64::from_be_bytes(b) as usize }
                n => n as usize,
            };
            let mut payload = vec![0u8; n]; s.read_exact(&mut payload).unwrap();
            String::from_utf8_lossy(&payload).into_owned()
        }
        let mut a = connect(&mut serve);
        let mut b = connect(&mut serve);
        // Same handler pump() calls for a click, then the same broadcast
        // pump() queues: both viewers must receive the ack.
        let line = handle_ai_control("ai-pause").expect("pause handled");
        serve.broadcast(&line);
        let mut machineless = 0;
        for s in [&mut a, &mut b] {
            let line = read_text(s);
            assert!(line.starts_with("ai-control-ack {"), "{line}");
            assert!(line.contains("\"accepted\":true") && line.contains("pausing"), "{line}");
            machineless += 1;
        }
        assert_eq!(machineless, 2);
        crate::ai::finish_run(crate::ai::shared_controls(), false, "AI run stopped");
        let _ = crate::ai::drain_events(crate::ai::shared_controls());
    }

    #[test]
    fn browser_reconnect_uses_capped_backoff_with_jitter() {
        let html = include_str!("serve.html");
        // Exponential backoff from 400ms, capped, jittered, reset only after
        // a stable connection, and never two sockets/timers at once.
        assert!(html.contains("Math.min(10000, 400 * 2 ** retry)"));
        assert!(html.contains("Math.random() * 250"));
        assert!(html.contains("stableTimer"));
        assert!(html.contains("readyState === 0 || ws.readyState === 1"));
        assert!(!html.contains("setTimeout(open, 400)"));
    }
}
