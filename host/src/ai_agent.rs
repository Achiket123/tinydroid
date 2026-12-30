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
pub struct Task { pub title: String, pub precondition: String, pub assertion: Assertion, pub max_retries: usize }
impl Task {
    pub fn from_goal(goal: &str) -> Vec<Task> {
        // Planner MVP: split goal on 'then' / ';' into sequential tasks.
        let parts: Vec<&str> = goal.split(|c| c == ';').flat_map(|p| p.split(" then ")).map(|p| p.trim()).filter(|p| !p.is_empty()).collect();
        if parts.len() <= 1 { return vec![Task { title: goal.to_string(), precondition: "app open".into(), assertion: Assertion::Done, max_retries: 1 }]; }
        parts.into_iter().enumerate().map(|(i, p)| Task { title: p.to_string(), precondition: if i == 0 { "app open".into() } else { "previous task passed".into() }, assertion: Assertion::Done, max_retries: 1 }).collect()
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
        let hits = self.similar(goal, 5);
        if hits.is_empty() { return String::new(); }
        let lines = hits.iter().map(|(s, e)| format!("- [{:.2}] {}: {}", s, e.kind, e.text)).collect::<Vec<_>>().join("\n");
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
}
