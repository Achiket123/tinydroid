//! Target 3: goal/task/assert/report + graph & vector memory (MVP, no external DB).
//! Graph is append-only JSONL nodes/edges (schema mirrors planned SQLite tables:
//! runs, tasks, screens, actions, transitions, bugs). Vector index is a hashing
//! embedding stub with cosine search, replaceable by a real embedding model.
use std::fs::OpenOptions;
use std::io::Write;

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
pub struct StepRecord { pub step: usize, pub screen_hash: String, pub tree_empty: bool, pub action: String }
#[derive(Clone, Debug)]
pub struct Report { pub goal: String, pub tasks: Vec<String>, pub passed: bool, pub summary: String, pub steps: Vec<StepRecord>, pub assertions: Vec<(String, bool)> }
impl Report {
    pub fn to_json(&self) -> String {
        let steps = self.steps.iter().map(|s| format!("{{\"step\":{},\"screen\":{},\"tree_empty\":{},\"action\":{}}}", s.step, crate::ai_http::json_string(&s.screen_hash), s.tree_empty, crate::ai_http::json_string(&s.action))).collect::<Vec<_>>().join(",");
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

/// Hashing embedding stub: 64-dim bag-of-words. Swap for model embeddings later.
pub fn embed(text: &str) -> Vec<f32> {
    let mut v = vec![0f32; 64];
    for word in text.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
        let h = u64::from_str_radix(&hash_text(word), 16).unwrap_or(0);
        v[(h % 64) as usize] += 1.0;
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0. { for x in &mut v { *x /= n; } }
    v
}
pub fn cosine(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }

#[derive(Clone, Debug)]
pub struct MemoryEntry { pub kind: String, pub text: String, pub vector: Vec<f32> }

pub struct Memory { pub path: Option<String>, pub entries: Vec<MemoryEntry> }
impl Memory {
    pub fn load(path: Option<String>) -> Self {
        let mut entries = Vec::new();
        if let Some(p) = &path {
            if let Ok(text) = std::fs::read_to_string(p) {
                for line in text.lines() {
                    if let (Some(kind), Some(t)) = (crate::ai_http::json_field(line, "kind"), crate::ai_http::json_field(line, "text")) {
                        entries.push(MemoryEntry { vector: embed(&t), kind, text: t });
                    }
                }
            }
        }
        Memory { path, entries }
    }
    /// Graph node/edge append + vector entry. kind: run|task|screen|action|transition|bug|goal
    pub fn record(&mut self, kind: &str, text: &str) {
        self.entries.push(MemoryEntry { kind: kind.into(), text: text.into(), vector: embed(text) });
        if let Some(p) = &self.path {
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(p) {
                let _ = writeln!(f, "{{\"kind\":{},\"text\":{},\"hash\":{}}}", crate::ai_http::json_string(kind), crate::ai_http::json_string(text), crate::ai_http::json_string(&hash_text(text)));
            }
        }
    }
    pub fn similar(&self, query: &str, limit: usize) -> Vec<(f32, &MemoryEntry)> {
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
    }
    #[test] fn task_from_goal() { assert_eq!(Task::from_goal("x")[0].max_retries, 1); let t = Task::from_goal("open app then tap add; save"); assert_eq!(t.len(), 3); assert_eq!(t[1].title, "tap add"); }
    #[test] fn crud_goal_splits_into_four_verified_tasks() {
        let t = Task::from_goal("Open the Contacts manager App and test the CRUD operations plz");
        assert_eq!(t.len(), 5);
        assert!(t[0].title.starts_with("Open the Contacts"));
        assert!(t[1].title.starts_with("Create")); assert!(t[2].title.starts_with("Read"));
        assert!(t[3].title.starts_with("Update")); assert!(t[4].title.starts_with("Delete"));
        // The exact premature summary from the field must be rejected.
        assert!(t[1].validate_done("Contacts app is open. CRUD can be tested via + NEW. Task complete.", 0, false).is_err());
        assert!(t[1].validate_done("Created TinyTest and saved it; it is in the list", 1, true).is_err()); // too few actions
        assert!(t[1].validate_done("Created TinyTest and saved it; it is in the list", 3, false).is_err()); // never typed
        assert!(t[1].validate_done("Created TinyTest and saved it; it is in the list", 3, true).is_ok());
        assert!(t[4].validate_done("Deleted TinyTest; it is gone from the list", 2, false).is_ok());
    }
}
