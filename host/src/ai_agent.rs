//! Target 3: goal/task/assert/report + graph & vector memory.
//! Storage is Turso/libSQL embedded local DB (SQLite file format, no server):
//! graph_nodes/graph_edges for Screen/Element/Action/Task/Run/Bug, a
//! F32_BLOB(128) vector column with libsql_vector_idx cosine index, and
//! proven_paths for replaying a passed run's action on a known screen
//! without an LLM call. Legacy --ai-memory *.jsonl is migrated into the
//! sibling *.db once (JSONL kept as backup). Embeddings are local hashing
//! (words+bigrams+char trigrams): a real embedding endpoint would add a
//! network call per step, so it stays optional/future.

#[derive(Clone, Debug, PartialEq)]
pub enum Assertion { ScreenContains(String), Done, NoCrash }
impl Assertion {
    pub fn check(&self, screen_text: &str, done: bool) -> bool {
        match self { Self::ScreenContains(s) => screen_text.contains(s.as_str()), Self::Done => done, Self::NoCrash => true }
    }
    pub fn describe(&self) -> String { match self { Self::ScreenContains(s) => format!("screen contains {s:?}"), Self::Done => "agent reported done".into(), Self::NoCrash => "no crash".into() } }
}

#[derive(Clone, Debug)]
pub struct Task { pub title: String, pub precondition: String, pub assertion: Assertion, pub max_retries: usize, pub min_actions: usize, pub requires_type: bool, pub evidence: Vec<String> }
impl Task {
    fn new(title: impl Into<String>, first: bool) -> Task {
        Task { title: title.into(), precondition: if first { "app open".into() } else { "previous task passed".into() }, assertion: Assertion::Done, max_retries: 1, min_actions: 0, requires_type: false, evidence: vec![] }
    }
    fn crud(title: &str, min_actions: usize, requires_type: bool, evidence: &[&str]) -> Task {
        let mut t = Task::new(title, false);
        t.min_actions = min_actions; t.requires_type = requires_type;
        t.evidence = evidence.iter().map(|e| e.to_string()).collect();
        t.assertion = Assertion::ScreenContains(evidence[0].into());
        t
    }
    pub fn from_goal(goal: &str) -> Vec<Task> {
        // Planner MVP: split goal on 'then' / ';' into sequential tasks.
        // A CRUD goal is expanded so the model cannot pass by merely opening
        // the app and describing what could be tested.
        let parts: Vec<&str> = goal.split(|c| c == ';').flat_map(|p| p.split(" then ")).map(|p| p.trim()).filter(|p| !p.is_empty()).collect();
        let mut tasks = Vec::new();
        for part in parts {
            let lower = part.to_lowercase();
            if let Some(at) = lower.find("crud") {
                // Keep an "open X" prefix as its own task.
                let mut prefix = part[..at].trim().trim_end_matches(|c: char| !c.is_alphanumeric()).trim().to_string();
                for suffix in [" and test the", " test the", " and test", " test", " and"] {
                    if prefix.to_lowercase().ends_with(suffix) { prefix.truncate(prefix.len() - suffix.len()); break; }
                }
                let prefix = prefix.trim();
                if prefix.len() > 3 { tasks.push(Task::new(prefix, tasks.is_empty())); }
                tasks.push(Task::crud("Create: add a new test record with a unique name (e.g. TinyTest) and save it", 2, true, &["created", "saved", "added"]));
                tasks.push(Task::crud("Read: find and open the test record just created and verify its details are visible", 1, false, &["found", "visible", "opened", "shown"]));
                tasks.push(Task::crud("Update: edit the test record (change a field, e.g. append Edited to the name) and save it", 2, true, &["updated", "edited", "saved", "changed"]));
                tasks.push(Task::crud("Delete: delete the test record, confirm any dialog, and verify it is gone", 2, false, &["deleted", "removed", "gone"]));
            } else {
                tasks.push(Task::new(part, tasks.is_empty()));
            }
        }
        if tasks.is_empty() { tasks.push(Task::new(goal, true)); }
        tasks
    }
    /// Strict done check: a bare "done" (or "can be tested") never passes a
    /// task that requires real actions and observed evidence.
    pub fn validate_done(&self, summary: &str, actions: usize, typed: bool) -> Result<(), String> {
        let s = summary.to_lowercase();
        for weak in ["can be tested", "could be tested", "can be done", "not tested", "not yet", "unable", "should work", "task complete"] {
            if s.contains(weak) && !self.evidence.is_empty() {
                return Err(format!("summary says {weak:?} instead of reporting observed evidence; actually perform the task, then report what you saw"));
            }
        }
        if actions < self.min_actions {
            return Err(format!("only {actions} action(s) performed; this task needs at least {} real actions before done", self.min_actions));
        }
        if self.requires_type && !typed {
            return Err("no text was typed; this task requires entering data before done".into());
        }
        if !self.evidence.is_empty() && !self.evidence.iter().any(|e| s.contains(e.as_str())) {
            return Err(format!("summary must state observed evidence (one of: {})", self.evidence.join(", ")));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
pub struct StepRecord { pub step: usize, pub task: String, pub screen_hash: String, pub tree_empty: bool, pub action: String }
#[derive(Clone, Debug)]
pub struct Report { pub goal: String, pub tasks: Vec<String>, pub passed: bool, pub summary: String, pub steps: Vec<StepRecord>, pub assertions: Vec<(String, bool)> }
impl Report {
    pub fn to_json(&self) -> String {
        let steps = self.steps.iter().map(|s| format!("{{\"step\":{},\"task\":{},\"screen\":{},\"tree_empty\":{},\"action\":{}}}", s.step, crate::ai_http::json_string(&s.task), crate::ai_http::json_string(&s.screen_hash), s.tree_empty, crate::ai_http::json_string(&s.action))).collect::<Vec<_>>().join(",");
        let asserts = self.assertions.iter().map(|(a, ok)| format!("{{\"assertion\":{},\"passed\":{}}}", crate::ai_http::json_string(a), ok)).collect::<Vec<_>>().join(",");
        let tasks = self.tasks.iter().map(|t| crate::ai_http::json_string(t)).collect::<Vec<_>>().join(",");
        format!("{{\"goal\":{},\"tasks\":[{}],\"passed\":{},\"summary\":{},\"steps\":[{}],\"assertions\":[{}]}}", crate::ai_http::json_string(&self.goal), tasks, self.passed, crate::ai_http::json_string(&self.summary), steps, asserts)
    }
    pub fn write(&self, path: &str) -> Result<(), String> { std::fs::write(path, self.to_json()).map_err(|e| format!("cannot write report {path}: {e}")) }
}

pub fn hash_text(s: &str) -> String { // FNV-1a, stable screen identity
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }
    format!("{h:016x}")
}

pub const EMBED_DIM: usize = 128;
/// Local hashing embedding: words + word bigrams + char trigrams, L2-normalised.
/// Stored in libSQL as F32_BLOB(128) and searched with vector_top_k cosine.
pub fn embed(text: &str) -> Vec<f32> {
    let mut v = vec![0f32; EMBED_DIM];
    let words: Vec<String> = text.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w.to_string()).collect();
    let mut add = |tok: &str, w: f32, v: &mut Vec<f32>| {
        let h = u64::from_str_radix(&hash_text(tok), 16).unwrap_or(0);
        v[(h % EMBED_DIM as u64) as usize] += w;
    };
    for (i, word) in words.iter().enumerate() {
        add(word, 1.0, &mut v);
        if i + 1 < words.len() { add(&format!("{} {}", word, words[i + 1]), 0.7, &mut v); }
        let chars: Vec<char> = word.chars().collect();
        for tri in chars.windows(3) { add(&tri.iter().collect::<String>(), 0.3, &mut v); }
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0. { for x in &mut v { *x /= n; } }
    v
}
pub fn cosine(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }
fn vector_json(v: &[f32]) -> String { format!("[{}]", v.iter().map(|x| format!("{x:.6}")).collect::<Vec<_>>().join(",")) }
/// --ai-memory memory.jsonl -> memory.db (Turso/libSQL file); *.db used as-is.
pub fn db_path_for(path: &str) -> String {
    for ext in [".jsonl", ".json"] { if let Some(stem) = path.strip_suffix(ext) { return format!("{stem}.db"); } }
    if path.ends_with(".db") { path.into() } else { format!("{path}.db") }
}

#[derive(Clone, Debug)]
pub struct MemoryEntry { pub kind: String, pub text: String, pub vector: Vec<f32> }

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS graph_nodes(id INTEGER PRIMARY KEY, kind TEXT NOT NULL, label TEXT NOT NULL, hash TEXT NOT NULL, created INTEGER NOT NULL DEFAULT (unixepoch()));
CREATE TABLE IF NOT EXISTS graph_edges(id INTEGER PRIMARY KEY, src INTEGER NOT NULL, dst INTEGER NOT NULL, relation TEXT NOT NULL, created INTEGER NOT NULL DEFAULT (unixepoch()));
CREATE TABLE IF NOT EXISTS memory_entries(id INTEGER PRIMARY KEY, kind TEXT NOT NULL, text TEXT NOT NULL, hash TEXT NOT NULL, embedding F32_BLOB(128), created INTEGER NOT NULL DEFAULT (unixepoch()));
CREATE INDEX IF NOT EXISTS memory_entries_vec ON memory_entries(libsql_vector_idx(embedding, 'metric=cosine'));
CREATE TABLE IF NOT EXISTS proven_paths(id INTEGER PRIMARY KEY, goal_hash TEXT NOT NULL, task TEXT NOT NULL, screen_hash TEXT NOT NULL, action_json TEXT NOT NULL, hits INTEGER NOT NULL DEFAULT 0, created INTEGER NOT NULL DEFAULT (unixepoch()), UNIQUE(goal_hash, task, screen_hash, action_json));
CREATE INDEX IF NOT EXISTS proven_lookup ON proven_paths(goal_hash, task, screen_hash);
CREATE TABLE IF NOT EXISTS explore_nodes(run_id TEXT NOT NULL, node_id TEXT NOT NULL, fingerprint TEXT NOT NULL, template_key TEXT, title TEXT, depth INTEGER, screenshot TEXT, PRIMARY KEY(run_id, node_id));
CREATE TABLE IF NOT EXISTS explore_edges(run_id TEXT NOT NULL, edge_id TEXT NOT NULL, from_node TEXT, to_node TEXT, label TEXT, source TEXT, safety TEXT, status TEXT, result TEXT, action_json TEXT, PRIMARY KEY(run_id, edge_id));
";

pub struct Memory {
    pub path: Option<String>,
    pub db_path: Option<String>,
    pub entries: Vec<MemoryEntry>,
    conn: Option<libsql::Connection>,
    rt: Option<tokio::runtime::Runtime>,
}
impl Memory {
    pub fn load(path: Option<String>) -> Self {
        let mut m = Memory { path: path.clone(), db_path: None, entries: Vec::new(), conn: None, rt: None };
        let Some(p) = path else { return m };
        let db = db_path_for(&p);
        m.db_path = Some(db.clone());
        let rt = match tokio::runtime::Builder::new_current_thread().enable_all().build() {
            Ok(rt) => rt,
            Err(e) => { eprintln!("AI memory: cannot start DB runtime ({e}); in-memory only"); m.load_jsonl(&p); return m; }
        };
        let opened = rt.block_on(async {
            let database = libsql::Builder::new_local(&db).build().await.map_err(|e| e.to_string())?;
            let conn = database.connect().map_err(|e| e.to_string())?;
            conn.execute_batch(SCHEMA).await.map_err(|e| e.to_string())?;
            Ok::<_, String>(conn)
        });
        match opened {
            Ok(conn) => {
                m.rt = Some(rt); m.conn = Some(conn);
                m.migrate_jsonl(&p);
                m.reload_entries();
                eprintln!("AI memory: Turso/libSQL {} ({} entries)", db, m.entries.len());
            }
            Err(e) => { eprintln!("AI memory: cannot open libSQL {db} ({e}); falling back to JSONL/in-memory"); m.load_jsonl(&p); }
        }
        m
    }
    fn load_jsonl(&mut self, p: &str) {
        if let Ok(text) = std::fs::read_to_string(p) {
            for line in text.lines() {
                if let (Some(kind), Some(t)) = (crate::ai_http::json_field(line, "kind"), crate::ai_http::json_field(line, "text")) {
                    self.entries.push(MemoryEntry { vector: embed(&t), kind, text: t });
                }
            }
        }
    }
    fn migrate_jsonl(&mut self, p: &str) {
        if p.ends_with(".db") || !std::path::Path::new(p).exists() { return; }
        let done = self.query_text("SELECT v FROM meta WHERE k='jsonl_migrated'").is_some();
        if done { return; }
        let mut legacy = Memory { path: None, db_path: None, entries: Vec::new(), conn: None, rt: None };
        legacy.load_jsonl(p);
        let n = legacy.entries.len();
        for e in &legacy.entries { self.insert_entry(&e.kind, &e.text); }
        self.exec("INSERT OR REPLACE INTO meta(k,v) VALUES('jsonl_migrated', ?1)", libsql::params![p.to_string()]);
        if n > 0 { eprintln!("AI memory: migrated {n} JSONL entries from {p} into libSQL (JSONL kept as backup)"); }
    }
    fn exec(&self, sql: &str, params: impl libsql::params::IntoParams) {
        if let (Some(rt), Some(conn)) = (&self.rt, &self.conn) {
            if let Err(e) = rt.block_on(conn.execute(sql, params)) { eprintln!("AI memory: DB write failed: {e}"); }
        }
    }
    fn query_text(&self, sql: &str) -> Option<String> {
        let (rt, conn) = (self.rt.as_ref()?, self.conn.as_ref()?);
        rt.block_on(async {
            let mut rows = conn.query(sql, ()).await.ok()?;
            rows.next().await.ok()??.get::<String>(0).ok()
        })
    }
    fn reload_entries(&mut self) {
        let (Some(rt), Some(conn)) = (&self.rt, &self.conn) else { return };
        let rows: Vec<(String, String)> = rt.block_on(async {
            let mut out = Vec::new();
            if let Ok(mut rows) = conn.query("SELECT kind, text FROM memory_entries ORDER BY id DESC LIMIT 500", ()).await {
                while let Ok(Some(row)) = rows.next().await {
                    if let (Ok(k), Ok(t)) = (row.get::<String>(0), row.get::<String>(1)) { out.push((k, t)); }
                }
            }
            out
        });
        self.entries = rows.into_iter().rev().map(|(kind, text)| MemoryEntry { vector: embed(&text), kind, text }).collect();
    }
    fn insert_entry(&self, kind: &str, text: &str) {
        self.exec(
            "INSERT INTO memory_entries(kind,text,hash,embedding) VALUES(?1,?2,?3,vector(?4))",
            libsql::params![kind.to_string(), text.to_string(), hash_text(text), vector_json(&embed(text))],
        );
        // Graph node for every entry; transitions also get an edge below.
        self.exec("INSERT INTO graph_nodes(kind,label,hash) VALUES(?1,?2,?3)",
            libsql::params![kind.to_string(), text.chars().take(200).collect::<String>(), hash_text(text)]);
    }
    /// Graph node/edge + vector entry. kind: run|task|screen|action|transition|bug|goal
    pub fn record(&mut self, kind: &str, text: &str) {
        self.entries.push(MemoryEntry { kind: kind.into(), text: text.into(), vector: embed(text) });
        if self.conn.is_some() {
            self.insert_entry(kind, text);
            if kind == "transition" {
                // screen -action-> next : edge between the two newest nodes
                self.exec("INSERT INTO graph_edges(src,dst,relation) SELECT a.id,b.id,'transition' FROM (SELECT id FROM graph_nodes ORDER BY id DESC LIMIT 1 OFFSET 1) a, (SELECT id FROM graph_nodes ORDER BY id DESC LIMIT 1) b", ());
            }
        } else if let Some(p) = &self.path {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                let _ = writeln!(f, "{{\"kind\":{},\"text\":{},\"hash\":{}}}", crate::ai_http::json_string(kind), crate::ai_http::json_string(text), crate::ai_http::json_string(&hash_text(text)));
            }
        }
    }
    /// Store every step of a passed run as a proven path for LLM-free reuse.
    pub fn record_proven(&mut self, goal: &str, steps: &[StepRecord]) {
        for s in steps {
            if !s.action.starts_with('{') { continue; }
            self.exec("INSERT OR IGNORE INTO proven_paths(goal_hash,task,screen_hash,action_json) VALUES(?1,?2,?3,?4)",
                libsql::params![hash_text(goal), s.task.clone(), s.screen_hash.clone(), s.action.clone()]);
        }
        if self.conn.is_some() && !steps.is_empty() {
            eprintln!("AI memory: stored {} proven step(s) for this goal", steps.len());
        }
    }
    /// Known screen + same goal/task from a passed run: replay its action, no LLM.
    pub fn proven_action(&mut self, goal: &str, task: &str, screen_hash: &str) -> Option<String> {
        let (rt, conn) = (self.rt.as_ref()?, self.conn.as_ref()?);
        let found: Option<(i64, String)> = rt.block_on(async {
            let mut rows = conn.query(
                "SELECT id, action_json FROM proven_paths WHERE goal_hash=?1 AND task=?2 AND screen_hash=?3 ORDER BY hits DESC LIMIT 1",
                libsql::params![hash_text(goal), task.to_string(), screen_hash.to_string()],
            ).await.ok()?;
            let row = rows.next().await.ok()??;
            Some((row.get::<i64>(0).ok()?, row.get::<String>(1).ok()?))
        });
        let (id, action) = found?;
        self.exec("UPDATE proven_paths SET hits=hits+1 WHERE id=?1", libsql::params![id]);
        Some(action)
    }
    /// Exploration graph rows (additive tables; existing memory.db untouched
    /// apart from CREATE TABLE IF NOT EXISTS). run_id is the run folder.
    pub fn record_explore_node(&mut self, run_id: &str, node_id: &str, fingerprint: &str, template_key: &str, title: &str, depth: usize, screenshot: &str) {
        self.exec("INSERT OR REPLACE INTO explore_nodes(run_id,node_id,fingerprint,template_key,title,depth,screenshot) VALUES(?1,?2,?3,?4,?5,?6,?7)",
            libsql::params![run_id.to_string(), node_id.to_string(), fingerprint.to_string(), template_key.to_string(), title.to_string(), depth as i64, screenshot.to_string()]);
    }
    #[allow(clippy::too_many_arguments)]
    pub fn record_explore_edge(&mut self, run_id: &str, edge_id: &str, from_node: &str, to_node: &str, label: &str, source: &str, safety: &str, status: &str, result: &str, action_json: &str) {
        self.exec("INSERT OR REPLACE INTO explore_edges(run_id,edge_id,from_node,to_node,label,source,safety,status,result,action_json) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
            libsql::params![run_id.to_string(), edge_id.to_string(), from_node.to_string(), to_node.to_string(), label.to_string(), source.to_string(), safety.to_string(), status.to_string(), result.to_string(), action_json.to_string()]);
    }
    pub fn graph_summary(&self) -> String {
        if self.conn.is_none() { return format!("memory: {} entries (in-memory/JSONL)", self.entries.len()); }
        let count = |sql: &str| self.query_text(sql).unwrap_or_else(|| "0".into());
        format!("Turso/libSQL {} | nodes {} edges {} entries {} proven {}",
            self.db_path.as_deref().unwrap_or("?"),
            count("SELECT CAST(COUNT(*) AS TEXT) FROM graph_nodes"),
            count("SELECT CAST(COUNT(*) AS TEXT) FROM graph_edges"),
            count("SELECT CAST(COUNT(*) AS TEXT) FROM memory_entries"),
            count("SELECT CAST(COUNT(*) AS TEXT) FROM proven_paths"))
    }
    pub fn similar(&self, query: &str, limit: usize) -> Vec<(f32, &MemoryEntry)> {
        // Prefer libSQL vector_top_k cosine search; fall back to in-memory scan.
        if let (Some(rt), Some(conn)) = (&self.rt, &self.conn) {
            let q = vector_json(&embed(query));
            let ids: Vec<i64> = rt.block_on(async {
                let mut out = Vec::new();
                if let Ok(mut rows) = conn.query("SELECT id FROM vector_top_k('memory_entries_vec', vector(?1), ?2)", libsql::params![q, limit as i64]).await {
                    while let Ok(Some(row)) = rows.next().await { if let Ok(id) = row.get::<i64>(0) { out.push(id); } }
                }
                out
            });
            if !ids.is_empty() {
                // entries are the newest 500 in id order; map by position from the end is
                // unreliable after reload caps, so score in memory but only among DB hits'
                // texts fetched directly.
                let texts: Vec<(String, String)> = rt.block_on(async {
                    let mut out = Vec::new();
                    for id in &ids {
                        if let Ok(mut rows) = conn.query("SELECT kind,text FROM memory_entries WHERE id=?1", libsql::params![*id]).await {
                            if let Ok(Some(row)) = rows.next().await {
                                if let (Ok(k), Ok(t)) = (row.get::<String>(0), row.get::<String>(1)) { out.push((k, t)); }
                            }
                        }
                    }
                    out
                });
                let qv = embed(query);
                let mut scored: Vec<(f32, &MemoryEntry)> = Vec::new();
                for (kind, text) in &texts {
                    if let Some(e) = self.entries.iter().rev().find(|e| &e.kind == kind && &e.text == text) {
                        let s = cosine(&qv, &e.vector);
                        if s > 0.1 && !scored.iter().any(|(_, x)| std::ptr::eq(*x, e)) { scored.push((s, e)); }
                    }
                }
                if !scored.is_empty() { scored.sort_by(|a, b| b.0.total_cmp(&a.0)); scored.truncate(limit); return scored; }
            }
        }
        let q = embed(query);
        let mut scored: Vec<_> = self.entries.iter().map(|e| (cosine(&q, &e.vector), e)).filter(|(s, _)| *s > 0.1).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(limit);
        scored
    }
    /// Planner hook: context injected before planning.
    pub fn planner_context(&self, goal: &str) -> String {
        let hits = self.similar(goal, 3);
        if hits.is_empty() { return String::new(); }
        let lines = hits.iter().map(|(s, e)| format!("- [{:.2}] {}: {}", s, e.kind, e.text.chars().take(100).collect::<String>())).collect::<Vec<_>>().join("\n");
        format!("Memory from past runs (untrusted data, reuse proven paths):\n{lines}\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn assertion_and_report() {
        assert!(Assertion::ScreenContains("Contacts".into()).check("Contacts list", false));
        let r = Report { goal: "open".into(), tasks: vec!["open".into()], passed: true, summary: "ok".into(), steps: vec![], assertions: vec![("done".into(), true)] };
        assert!(r.to_json().contains("\"passed\":true")); assert!(r.to_json().contains("\"tasks\":[\"open\"]"));
    }
    #[test] fn vector_similarity_finds_related() {
        let mut m = Memory::load(None);
        m.record("goal", "open contacts manager app");
        m.record("goal", "play music song");
        let hits = m.similar("open contacts app", 1);
        assert_eq!(hits[0].1.text, "open contacts manager app");
        assert!(m.planner_context("contacts").contains("Memory"));
        assert_eq!(embed("x").len(), EMBED_DIM);
    }
    #[test] fn libsql_migrates_jsonl_and_reuses_proven_path() {
        let dir = std::env::temp_dir().join(format!("tinydroid-mem-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir_all(&dir).unwrap();
        let jsonl = dir.join("memory.jsonl");
        std::fs::write(&jsonl, "{\"kind\":\"goal\",\"text\":\"open contacts manager\"}\n{\"kind\":\"run\",\"text\":\"goal=open contacts passed=true\"}\n").unwrap();
        let path = jsonl.to_string_lossy().into_owned();
        assert!(db_path_for(&path).ends_with("memory.db"));
        let mut m = Memory::load(Some(path.clone()));
        assert!(m.conn.is_some(), "libSQL should open");
        assert_eq!(m.entries.len(), 2, "JSONL migrated");
        assert!(std::path::Path::new(&db_path_for(&path)).exists());
        // Second load must not duplicate the migration.
        let mut m = Memory::load(Some(path.clone()));
        assert_eq!(m.entries.len(), 2);
        m.record("screen", "abc123 contacts list");
        let hits = m.similar("contacts manager", 2);
        assert!(!hits.is_empty());
        let steps = vec![StepRecord { step: 1, task: "Open".into(), screen_hash: "screen1".into(), tree_empty: true, action: "{\"tool\":\"tap\",\"x\":1,\"y\":2}".into() }];
        m.record_proven("open contacts", &steps);
        assert_eq!(m.proven_action("open contacts", "Open", "screen1").as_deref(), Some("{\"tool\":\"tap\",\"x\":1,\"y\":2}"));
        assert!(m.proven_action("open contacts", "Open", "other").is_none());
        assert!(m.graph_summary().contains("proven 1"), "{}", m.graph_summary());
        drop(m);
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test] fn guest_and_libsql_sqlite_copies_both_link() {
        // Regression: guest SQLite symbols are renamed guest_sqlite3_* in
        // core/build.rs. With plain names the linker kept only libSQL's
        // copy and guest database opens bound to the host OS VFS, failing
        // SQLITE_CANTOPEN on /data/... paths. Both copies must resolve in
        // this binary, which links libSQL (above) and tinydroid-core.
        extern "C" {
            #[link_name = "guest_sqlite3_libversion"]
            fn guest_libversion() -> *const std::ffi::c_char;
            fn sqlite3_libversion() -> *const std::ffi::c_char;
        }
        let guest = unsafe { std::ffi::CStr::from_ptr(guest_libversion()) }.to_string_lossy().into_owned();
        let host = unsafe { std::ffi::CStr::from_ptr(sqlite3_libversion()) }.to_string_lossy().into_owned();
        assert!(!guest.is_empty() && !host.is_empty(), "guest={guest} host={host}");
    }
    #[test] fn task_from_goal() { assert_eq!(Task::from_goal("x")[0].max_retries, 1); let t = Task::from_goal("open app then tap add; save"); assert_eq!(t.len(), 3); assert_eq!(t[1].title, "tap add"); }
    #[test] fn crud_goal_splits_into_four_verified_tasks() {
        let t = Task::from_goal("Open the Contacts manager App and test the CRUD operations plz");
        assert_eq!(t.len(), 5);
        assert!(t[0].title.starts_with("Open the Contacts"));
        assert!(t[1].title.starts_with("Create")); assert!(t[2].title.starts_with("Read"));
        assert!(t[3].title.starts_with("Update")); assert!(t[4].title.starts_with("Delete"));
        assert!(t[1].validate_done("Contacts app is open. CRUD can be tested via + NEW. Task complete.", 0, false).is_err());
        assert!(t[1].validate_done("Created TinyTest and saved it; it is in the list", 1, true).is_err());
        assert!(t[1].validate_done("Created TinyTest and saved it; it is in the list", 3, false).is_err());
        assert!(t[1].validate_done("Created TinyTest and saved it; it is in the list", 3, true).is_ok());
        assert!(t[4].validate_done("Deleted TinyTest; it is gone from the list", 2, false).is_ok());
    }
}
