//! Deterministic app graph exploration: screen = node, button = edge.
//!
//! This module is the pure graph/recording layer. It discovers actionable
//! edges from the generic Android view/accessibility tree and from OCR
//! words/boxes, classifies safety, dedupes screens/edges, plans traversal,
//! and renders graph.json / report.html. Capturing frames and executing
//! actions lives in ai.rs, reusing the watcher, OCR and robot paths.
//! No framework-specific code: canvas apps (empty tree) are explored from
//! OCR edges, native/Compose/WebView apps from tree edges, both merged.

use crate::ai_agent::{cosine, embed, hash_text};
use crate::ai_http::json_string;
use crate::ai_ocr::{normalize_text, OcrResult, OcrWord};
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Clone, Debug, PartialEq)]
pub struct ExploreSettings {
    pub max_depth: usize,
    pub max_nodes: usize,
    pub max_actions: usize,
    pub timeout_secs: u64,
    pub output_dir: String,
    pub safe_mode: bool,
    pub allow_destructive: bool,
    pub allow_external: bool,
    pub scroll_edges: bool,
    pub launch_timeout_secs: u64,
    pub loading_timeout_secs: u64,
    pub no_new_node_limit: usize,
    pub max_scroll_per_template: usize,
    pub representative_rows: usize,
    /// Persistent Turso app memory: load known pages/buttons and skip
    /// terminal buttons instead of repeating the same operations.
    pub memory: bool,
    /// Ignore loaded memory for this run (does not delete the DB).
    pub fresh: bool,
    /// Re-traverse known explored/no-op buttons instead of skipping them.
    pub recheck: bool,
}
impl Default for ExploreSettings {
    fn default() -> Self {
        Self {
            max_depth: 4,
            max_nodes: 30,
            max_actions: 60,
            timeout_secs: 300,
            output_dir: "runs".into(),
            safe_mode: true,
            allow_destructive: false,
            allow_external: false,
            scroll_edges: true,
            launch_timeout_secs: 30,
            loading_timeout_secs: 20,
            no_new_node_limit: 12,
            max_scroll_per_template: 2,
            representative_rows: 3,
            memory: true,
            fresh: false,
            recheck: false,
        }
    }
}
impl ExploreSettings {
    pub fn clamped(mut self) -> Self {
        self.max_depth = self.max_depth.min(12);
        self.max_nodes = self.max_nodes.clamp(1, 500);
        self.max_actions = self.max_actions.clamp(1, 2000);
        self.timeout_secs = self.timeout_secs.clamp(30, 3600);
        self.launch_timeout_secs = self.launch_timeout_secs.clamp(5, 180);
        self.loading_timeout_secs = self.loading_timeout_secs.clamp(1, 180);
        self.no_new_node_limit = self.no_new_node_limit.clamp(1, 500);
        self.max_scroll_per_template = self.max_scroll_per_template.min(20);
        self.representative_rows = self.representative_rows.clamp(1, 20);
        if self.output_dir.trim().is_empty() { self.output_dir = "runs".into(); }
        self
    }
    /// May an edge with this safety class be traversed under these settings?
    pub fn allows(&self, safety: Safety) -> bool {
        match safety {
            Safety::Safe => true,
            Safety::Caution => !self.safe_mode,
            Safety::Destructive => self.allow_destructive && !self.safe_mode,
            Safety::External => self.allow_external,
            Safety::NeedsInput => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Safety { Safe, Caution, Destructive, External, NeedsInput }
impl Safety {
    pub fn as_str(self) -> &'static str {
        match self {
            Safety::Safe => "safe",
            Safety::Caution => "caution",
            Safety::Destructive => "destructive",
            Safety::External => "external",
            Safety::NeedsInput => "needs_input",
        }
    }
    pub fn parse(s: &str) -> Safety {
        match s {
            "caution" => Safety::Caution,
            "destructive" => Safety::Destructive,
            "external" => Safety::External,
            "needs_input" => Safety::NeedsInput,
            _ => Safety::Safe,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeStatus { Unexplored, Traversing, Explored, Blocked, NoOp, Crash, External, NeedsInput, DoneFromMemory }
impl EdgeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            EdgeStatus::Unexplored => "unexplored",
            EdgeStatus::Traversing => "traversing",
            EdgeStatus::Explored => "explored",
            EdgeStatus::Blocked => "blocked",
            EdgeStatus::NoOp => "no_op",
            EdgeStatus::Crash => "crash",
            EdgeStatus::External => "external",
            EdgeStatus::NeedsInput => "needs_input",
            EdgeStatus::DoneFromMemory => "done_from_memory",
        }
    }
    pub fn parse(s: &str) -> EdgeStatus {
        match s {
            "traversing" => EdgeStatus::Traversing,
            "explored" => EdgeStatus::Explored,
            "blocked" => EdgeStatus::Blocked,
            "no_op" => EdgeStatus::NoOp,
            "crash" => EdgeStatus::Crash,
            "external" => EdgeStatus::External,
            "needs_input" => EdgeStatus::NeedsInput,
            "done_from_memory" => EdgeStatus::DoneFromMemory,
            _ => EdgeStatus::Unexplored,
        }
    }
    pub fn terminal(self) -> bool { self != EdgeStatus::Unexplored && self != EdgeStatus::Traversing }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    FrontierEmpty,
    Saturated,
    NoNewNodeStreak,
    MaxActions,
    MaxNodes,
    MaxDepthOnly,
    Timeout,
    StoppedPanel,
    LoadingTimeout,
    RecoveryExhausted,
}
impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            StopReason::FrontierEmpty => "frontier_empty",
            StopReason::Saturated => "saturated",
            StopReason::NoNewNodeStreak => "no_new_node_streak",
            StopReason::MaxActions => "max_actions",
            StopReason::MaxNodes => "max_nodes",
            StopReason::MaxDepthOnly => "max_depth_only",
            StopReason::Timeout => "timeout",
            StopReason::StoppedPanel => "stopped_panel",
            StopReason::LoadingTimeout => "loading_timeout",
            StopReason::RecoveryExhausted => "recovery_exhausted",
        }
    }
    pub fn parse(s: &str) -> Option<StopReason> {
        Some(match s {
            "frontier_empty" => StopReason::FrontierEmpty,
            "saturated" => StopReason::Saturated,
            "no_new_node_streak" => StopReason::NoNewNodeStreak,
            "max_actions" => StopReason::MaxActions,
            "max_nodes" => StopReason::MaxNodes,
            "max_depth_only" => StopReason::MaxDepthOnly,
            "timeout" => StopReason::Timeout,
            "stopped_panel" => StopReason::StoppedPanel,
            "loading_timeout" => StopReason::LoadingTimeout,
            "recovery_exhausted" => StopReason::RecoveryExhausted,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bounds { pub left: f32, pub top: f32, pub right: f32, pub bottom: f32 }
impl Bounds {
    pub fn center(&self) -> (f32, f32) { ((self.left + self.right) / 2., (self.top + self.bottom) / 2.) }
    pub fn width(&self) -> f32 { (self.right - self.left).max(0.) }
    pub fn height(&self) -> f32 { (self.bottom - self.top).max(0.) }
    pub fn overlaps(&self, other: &Bounds) -> bool {
        let x = self.right.min(other.right) - self.left.max(other.left);
        let y = self.bottom.min(other.bottom) - self.top.max(other.top);
        if x <= 0. || y <= 0. { return false; }
        let inter = x * y;
        let smaller = (self.width() * self.height()).min(other.width() * other.height()).max(1.);
        inter / smaller > 0.35
    }
    pub fn contains_point(&self, x: f32, y: f32) -> bool {
        x >= self.left && x <= self.right && y >= self.top && y <= self.bottom
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Selector {
    pub element_id: String,
    pub tree_text: String,
    pub ocr_text: String,
    pub bounds: Bounds,
    pub relative: (f32, f32),
}

#[derive(Clone, Debug, PartialEq)]
pub struct NodeRecord {
    pub id: String,
    pub fingerprint: String,
    pub template_key: String,
    pub title: String,
    pub package: String,
    pub activity: String,
    pub depth: usize,
    pub screenshot: String,
    pub tree_empty: bool,
    pub tree_text: String,
    pub ocr_text: String,
    pub first_seen_step: usize,
    pub visit_count: usize,
    pub edges_discovered: bool,
    pub external: bool,
    pub loading_timeout: bool,
    /// Normalized candidate edge labels seen on this screen, for
    /// template/label-similarity matching when volatile pixels/text move.
    pub labels: String,
    pub from_memory: bool,
    pub memory_verified: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EdgeRecord {
    pub id: String,
    pub from: String,
    pub to: Option<String>,
    pub label: String,
    pub source: String, // tree | ocr | scroll
    pub action_json: String,
    pub selector: Selector,
    pub safety: Safety,
    pub status: EdgeStatus,
    pub result: String,
    pub before_frame: String,
    pub after_frame: String,
    pub attempts: usize,
    pub edge_key: String,
    pub from_memory: bool,
    pub known_result: String,
    pub known_to_template: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Coverage {
    pub nodes: usize,
    pub edges: usize,
    pub explored: usize,
    pub blocked: usize,
    pub needs_input: usize,
    pub no_op: usize,
    pub crash: usize,
    pub external: usize,
    pub unexplored: usize,
    pub max_depth: usize,
    pub actions: usize,
    pub templates: usize,
    pub no_new_node_streak: usize,
    pub stop_reason: String,
    pub pages_done: usize,
    pub pages_total_known: usize,
    pub buttons_done: usize,
    pub buttons_total_known: usize,
    pub skipped_from_memory: usize,
    pub new_discoveries: usize,
    pub memory_screens_loaded: usize,
    pub memory_edges_loaded: usize,
}
impl Coverage {
    pub fn pages_percent(&self) -> usize { if self.pages_total_known == 0 { 0 } else { self.pages_done * 100 / self.pages_total_known } }
    pub fn buttons_percent(&self) -> usize { if self.buttons_total_known == 0 { 0 } else { self.buttons_done * 100 / self.buttons_total_known } }
    pub fn summary(&self) -> String {
        let stop = if self.stop_reason.is_empty() { String::new() } else { format!(" stop_reason={}", self.stop_reason) };
        format!(
            "nodes={} templates={} edges={} explored={} blocked={} needs_input={} no_op={} crash={} external={} unexplored={} max_depth={} actions={} no_new_streak={} pages_done={}/{} ({}%) buttons_done={}/{} ({}%) skipped_from_memory={} new_discoveries={} memory_loaded=screens:{} edges:{}{}",
            self.nodes, self.templates, self.edges, self.explored, self.blocked, self.needs_input,
            self.no_op, self.crash, self.external, self.unexplored, self.max_depth, self.actions,
            self.no_new_node_streak, self.pages_done, self.pages_total_known, self.pages_percent(),
            self.buttons_done, self.buttons_total_known, self.buttons_percent(),
            self.skipped_from_memory, self.new_discoveries,
            self.memory_screens_loaded, self.memory_edges_loaded, stop
        )
    }
}

#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub label: String,
    pub package: String,
    pub nodes: Vec<NodeRecord>,
    pub edges: Vec<EdgeRecord>,
    pub events: Vec<String>,
    pub replay: Vec<String>,
    pub actions: usize,
    pub current_node: String,
    pub pending_edge: String,
    pub root_pending: bool,
    pub recovery_target: String,
    pub started_ms: u128,
    pub finished: bool,
    pub summary: String,
    pub stop_reason: String,
    pub no_new_node_streak: usize,
    pub recovery_failures: usize,
    pub skipped_from_memory: usize,
    pub new_discoveries: usize,
    pub memory_screens_loaded: usize,
    pub memory_edges_loaded: usize,
    /// template|edge_key pairs already traversed this run: never repeat.
    pub traversed_keys: HashSet<String>,
    /// template|edge_key|destination outcomes already seen (cycle guard).
    pub outcome_keys: HashSet<String>,
}
impl Graph {
    pub fn node(&self, id: &str) -> Option<&NodeRecord> { self.nodes.iter().find(|n| n.id == id) }
    pub fn node_mut(&mut self, id: &str) -> Option<&mut NodeRecord> { self.nodes.iter_mut().find(|n| n.id == id) }
    pub fn edge(&self, id: &str) -> Option<&EdgeRecord> { self.edges.iter().find(|e| e.id == id) }
    pub fn edge_mut(&mut self, id: &str) -> Option<&mut EdgeRecord> { self.edges.iter_mut().find(|e| e.id == id) }
    pub fn node_by_fingerprint(&self, fingerprint: &str) -> Option<&NodeRecord> {
        self.nodes.iter().find(|n| n.fingerprint == fingerprint)
    }
    pub fn matching_node(&self, fingerprint: &str, template_key: &str, labels: &[String]) -> Option<&NodeRecord> {
        self.matching_node_scored(fingerprint, template_key, labels, "").map(|(n, _, _)| n)
    }
    /// Match order: exact fingerprint, template+labels, then vector
    /// similarity over title/labels/OCR/tree text (near-duplicate page
    /// whose fingerprint moved slightly). Returns (node, match kind, score).
    pub fn matching_node_scored(&self, fingerprint: &str, template_key: &str, labels: &[String], text: &str) -> Option<(&NodeRecord, &'static str, f32)> {
        if let Some(n) = self.node_by_fingerprint(fingerprint) { return Some((n, "fingerprint", 1.0)); }
        if let Some((sim, n)) = self.nodes.iter()
            .filter(|n| n.template_key == template_key)
            .map(|n| (label_similarity(&n.labels, labels), n))
            .filter(|(sim, _)| *sim >= 0.5)
            .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)) {
            return Some((n, "template", sim));
        }
        let query = format!("{} {}", labels.join(" "), text);
        if meaningful_text(&query).is_empty() { return None; }
        let qv = embed(&mask_all_numbers(&query));
        self.nodes.iter()
            .filter(|n| !n.external)
            .map(|n| {
                let stored = format!("{} {} {} {}", n.title, n.labels.replace('|', " "), n.ocr_text, n.tree_text);
                let vector = cosine(&qv, &embed(&mask_all_numbers(&stored)));
                let label_sim = label_similarity(&n.labels, labels);
                (vector, label_sim, n)
            })
            .filter(|(vector, label_sim, _)| *vector >= 0.82 && *label_sim >= 0.3)
            .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(vector, _, n)| (n, "vector", vector))
    }
    /// This page is done when every discovered button on it is terminal
    /// (explored / no-op / blocked / needs-input / crash / external /
    /// done-from-memory). Returns (done buttons, total buttons).
    pub fn page_coverage(&self, node_id: &str) -> (usize, usize) {
        let edges: Vec<&EdgeRecord> = self.edges.iter().filter(|e| e.from == node_id).collect();
        (edges.iter().filter(|e| e.status.terminal()).count(), edges.len())
    }
    pub fn page_done(&self, node_id: &str) -> bool {
        let Some(node) = self.node(node_id) else { return false };
        if node.external || node.loading_timeout { return true; }
        if !node.edges_discovered && !node.memory_verified { return false; }
        let (done, total) = self.page_coverage(node_id);
        total > 0 && done == total
    }
    pub fn next_node_id(&self) -> String { format!("screen_{:04}", self.nodes.len() + 1) }
    pub fn next_edge_id(&self) -> String { format!("edge_{:04}", self.edges.len() + 1) }
    pub fn coverage(&self) -> Coverage {
        let mut c = Coverage {
            nodes: self.nodes.len(),
            edges: self.edges.len(),
            actions: self.actions,
            max_depth: self.nodes.iter().map(|n| n.depth).max().unwrap_or(0),
            templates: self.template_count(),
            no_new_node_streak: self.no_new_node_streak,
            stop_reason: self.stop_reason.clone(),
            skipped_from_memory: self.skipped_from_memory,
            new_discoveries: self.new_discoveries,
            memory_screens_loaded: self.memory_screens_loaded,
            memory_edges_loaded: self.memory_edges_loaded,
            ..Default::default()
        };
        for e in &self.edges {
            match e.status {
                EdgeStatus::Explored => c.explored += 1,
                EdgeStatus::Blocked => c.blocked += 1,
                EdgeStatus::NeedsInput => c.needs_input += 1,
                EdgeStatus::NoOp => c.no_op += 1,
                EdgeStatus::Crash => c.crash += 1,
                EdgeStatus::External => c.external += 1,
                EdgeStatus::DoneFromMemory => c.explored += 1,
                EdgeStatus::Unexplored | EdgeStatus::Traversing => c.unexplored += 1,
            }
        }
        c.pages_total_known = self.nodes.iter().filter(|n| !n.external).count();
        c.pages_done = self.nodes.iter().filter(|n| !n.external && self.page_done(&n.id)).count();
        c.buttons_total_known = self.edges.len();
        c.buttons_done = self.edges.iter().filter(|e| e.status.terminal()).count();
        c
    }
    pub fn template_count(&self) -> usize {
        self.nodes.iter().map(|n| n.template_key.as_str()).collect::<HashSet<_>>().len()
    }
    pub fn templates(&self) -> HashSet<String> {
        self.nodes.iter().map(|n| n.template_key.clone()).collect()
    }
    fn scroll_traversed_for_template(&self, template_key: &str) -> usize {
        self.edges.iter().filter(|e| {
            e.source == "scroll" && e.status.terminal()
                && self.node(&e.from).is_some_and(|n| n.template_key == template_key)
        }).count()
    }
    pub fn scroll_discovered_for_template(&self, template_key: &str) -> usize {
        self.edges.iter().filter(|e| {
            e.source == "scroll"
                && self.node(&e.from).is_some_and(|n| n.template_key == template_key)
        }).count()
    }
    fn edge_allowed(&self, e: &EdgeRecord, settings: &ExploreSettings) -> bool {
        if e.status != EdgeStatus::Unexplored || !settings.allows(e.safety) { return false; }
        let Some(node) = self.node(&e.from) else { return false };
        if !settings.recheck && !e.edge_key.is_empty()
            && self.traversed_keys.contains(&format!("{}|{}", node.template_key, e.edge_key)) {
            return false;
        }
        if node.depth >= settings.max_depth || node.external || node.loading_timeout { return false; }
        if e.source == "scroll"
            && self.scroll_traversed_for_template(&node.template_key) >= settings.max_scroll_per_template {
            return false;
        }
        true
    }
    /// Next edge to traverse: current node's likely actions first (DFS),
    /// then the shallowest frontier node. Scroll/generic OCR text goes last.
    pub fn next_edge(&self, settings: &ExploreSettings) -> Option<String> {
        let mut current: Vec<&EdgeRecord> = self.edges.iter()
            .filter(|e| e.from == self.current_node && self.edge_allowed(e, settings)).collect();
        current.sort_by_key(|e| (edge_priority(&e.label, &e.source, e.safety), e.id.clone()));
        if let Some(e) = current.first() { return Some(e.id.clone()); }
        let mut frontier: Vec<&EdgeRecord> = self.edges.iter()
            .filter(|e| self.edge_allowed(e, settings)).collect();
        frontier.sort_by_key(|e| (
            self.node(&e.from).map(|n| n.depth).unwrap_or(usize::MAX),
            edge_priority(&e.label, &e.source, e.safety),
            e.id.clone(),
        ));
        frontier.first().map(|e| e.id.clone())
    }
    /// Intelligent completion, separate from hard caps in the caller.
    /// Saturation = at least 80% of allowed-safety edges are terminal and
    /// every remaining allowed edge is low value (scroll or generic OCR
    /// content), after enough work to have seen the app's main templates.
    pub fn stop_decision(&self, settings: &ExploreSettings) -> Option<StopReason> {
        if !self.stop_reason.is_empty() { return StopReason::parse(&self.stop_reason); }
        if self.recovery_failures >= 3 { return Some(StopReason::RecoveryExhausted); }
        let frontier: Vec<&EdgeRecord> = self.edges.iter()
            .filter(|e| self.edge_allowed(e, settings)).collect();
        if frontier.is_empty() {
            let depth_only = self.edges.iter().any(|e| {
                e.status == EdgeStatus::Unexplored && settings.allows(e.safety)
                    && self.node(&e.from).is_some_and(|n| n.depth >= settings.max_depth && !n.external)
            });
            if depth_only { return Some(StopReason::MaxDepthOnly); }
            if self.nodes.iter().any(|n| n.loading_timeout) { return Some(StopReason::LoadingTimeout); }
            return Some(StopReason::FrontierEmpty);
        }
        if self.no_new_node_streak >= settings.no_new_node_limit {
            return Some(StopReason::NoNewNodeStreak);
        }
        let allowed_total = self.edges.iter().filter(|e| settings.allows(e.safety)).count();
        let allowed_terminal = self.edges.iter()
            .filter(|e| settings.allows(e.safety) && e.status.terminal()).count();
        let ratio = if allowed_total == 0 { 0.0 } else { allowed_terminal as f32 / allowed_total as f32 };
        let remaining_low_value = frontier.iter().all(|e| low_value_edge(e));
        if self.actions >= 8 && self.template_count() >= 2 && ratio >= 0.8 && remaining_low_value {
            return Some(StopReason::Saturated);
        }
        None
    }
    /// After a no-op, identical labels on the same template are almost
    /// certainly the same dead text; do not spend actions proving it again.
    pub fn suppress_similar_noop(&mut self, edge_id: &str) -> usize {
        let Some(edge) = self.edge(edge_id).cloned() else { return 0 };
        let Some(template) = self.node(&edge.from).map(|n| n.template_key.clone()) else { return 0 };
        let label = normalize_text(&edge.label);
        let mut suppressed = 0;
        for e in self.edges.iter_mut() {
            if e.id != edge_id && e.status == EdgeStatus::Unexplored
                && normalize_text(&e.label) == label && e.source == edge.source
                && self.nodes.iter().any(|n| n.id == e.from && n.template_key == template) {
                e.status = EdgeStatus::Blocked;
                e.result = format!("blocked: suppressed similar no-op {edge_id} on same template");
                suppressed += 1;
            }
        }
        suppressed
    }
    /// Known route of explored edges from one node to another (BFS), used
    /// to navigate back to a frontier node's screen without the LLM.
    pub fn route(&self, from: &str, to: &str) -> Option<Vec<String>> {
        if from == to { return Some(Vec::new()); }
        let mut prev: HashMap<String, (String, String)> = HashMap::new(); // node -> (via edge, parent)
        let mut seen: HashSet<String> = HashSet::from([from.to_string()]);
        let mut queue: VecDeque<String> = VecDeque::from([from.to_string()]);
        while let Some(node) = queue.pop_front() {
            for e in self.edges.iter().filter(|e| e.from == node && matches!(e.status, EdgeStatus::Explored | EdgeStatus::DoneFromMemory)) {
                let Some(dst) = &e.to else { continue };
                if seen.insert(dst.clone()) {
                    prev.insert(dst.clone(), (e.id.clone(), node.clone()));
                    if dst == to {
                        let mut path = Vec::new();
                        let mut cur = dst.clone();
                        while cur != from {
                            let (edge, parent) = prev.get(&cur)?.clone();
                            path.push(edge);
                            cur = parent;
                        }
                        path.reverse();
                        return Some(path);
                    }
                    queue.push_back(dst.clone());
                }
            }
        }
        None
    }
    /// Recorded path of explored edges from the root to a node, for replay
    /// recovery after Back fails or the app relaunches.
    pub fn path_from_root(&self, to: &str) -> Option<Vec<String>> {
        let root = self.nodes.first()?.id.clone();
        self.route(&root, to)
    }
}

// ---------- safety ----------

const DESTRUCTIVE: &[&str] = &[
    "delete", "remove", "logout", "log out", "sign out", "clear data", "clear all",
    "erase", "pay", "payment", "checkout", "buy now", "place order", "unsubscribe",
    "deactivate", "factory reset", "discard", "confirm delete", "yes delete",
];
const CAUTION: &[&str] = &[
    "save", "submit", "send", "share", "upload", "post", "publish", "confirm",
    "apply", "book", "reserve", "transfer", "withdraw", "deposit", "follow",
    "subscribe", "join", "accept", "allow", "grant", "install", "download",
];
const EXTERNAL_WORDS: &[&str] = &[
    "open link", "website", "browser", "call", "dial", "whatsapp", "telegram",
    "youtube", "instagram", "facebook", "twitter", "maps", "directions", "email us",
];
const INPUT_WORDS: &[&str] = &[
    "password", "otp", "pin", "login", "log in", "sign in", "username", "email",
    "phone number", "mobile number", "enter", "type here", "message", "comment",
    "first name", "last name", "full name", "address", "amount",
];

fn contains_phrase(normalized: &str, phrases: &[&str]) -> bool {
    let padded = format!(" {normalized} ");
    phrases.iter().any(|p| padded.contains(&format!(" {} ", normalize_text(p))))
}

/// Classify an edge label. Search fields are safe to open (typing is a
/// separate needs-input step); other editable/input labels are needs_input.
pub fn classify_safety(label: &str, editable: bool) -> Safety {
    let n = normalize_text(label);
    if n.is_empty() { return if editable { Safety::NeedsInput } else { Safety::Safe }; }
    if contains_phrase(&n, DESTRUCTIVE) { return Safety::Destructive; }
    // Opening/focusing search is safe; typing into it is a later step.
    if search_placeholder_like(label) {
        return Safety::Safe;
    }
    if contains_phrase(&n, &["password", "otp", "pin"]) { return Safety::NeedsInput; }
    if contains_phrase(&n, CAUTION) { return Safety::Caution; }
    if editable || contains_phrase(&n, INPUT_WORDS) { return Safety::NeedsInput; }
    if contains_phrase(&n, EXTERNAL_WORDS) { return Safety::External; }
    Safety::Safe
}

pub fn crash_like(text: &str) -> bool {
    let n = normalize_text(text);
    [
        "has stopped", "keeps stopping", "app crashed", "fatal exception",
        "could not load", "something went wrong", "unfortunately",
        "sqlite cantopen", "databaseexception", "open failed",
    ].iter().any(|p| n.contains(&normalize_text(p)))
}

pub fn dialog_like(text: &str) -> bool {
    let n = normalize_text(text);
    let has_choice = ["cancel", "ok", "yes", "no", "allow", "deny", "retry", "dismiss"]
        .iter().any(|w| format!(" {n} ").contains(&format!(" {w} ")));
    has_choice && (n.contains("are you sure") || n.contains("confirm") || n.contains("delete")
        || n.contains("permission") || n.contains("could not") || n.contains("error")
        || n.contains("failed") || n.contains("retry"))
}

pub fn keyboard_like(ocr_text: &str) -> bool {
    let n = normalize_text(ocr_text);
    // A visible QWERTY row OCRs as a run of single letters.
    n.contains("q w e r t y") || n.contains("a s d f g h") || n.contains("z x c v b n")
}

/// Generic loading state. Gerunds/status phrases only: a "Sync" or
/// "Refresh" button is an action, "Syncing..." is a loading screen.
pub fn loading_like(text: &str) -> bool {
    let n = normalize_text(text);
    if n.is_empty() { return false; }
    let padded = format!(" {n} ");
    [
        "loading", "please wait", "fetching", "syncing", "refreshing",
        "connecting", "initializing", "initialising", "preparing",
        "just a moment", "working on it", "getting things ready",
        "loading data", "loading content",
    ].iter().any(|p| padded.contains(&format!(" {} ", normalize_text(p))))
        || n.contains("loading") && (text.contains("...") || text.contains('…'))
}

pub fn search_placeholder_like(label: &str) -> bool {
    let raw = label.trim();
    let n = normalize_text(raw);
    if n == "search" || n.starts_with("search ")
        || n.contains("search here") || n.contains("search by") {
        return true;
    }
    // OCR often drops the word Search and leaves a placeholder tail of
    // generic field words separated by commas/ellipsis.
    let fields = ["name", "title", "description", "notes", "message", "subject", "label", "value"]
        .iter().filter(|w| format!(" {n} ").contains(&format!(" {w} "))).count();
    // Structural tail: several short comma-separated words ending in an
    // ellipsis is a search placeholder whatever the field names are.
    let comma_tail = (raw.contains("...") || raw.contains('…'))
        && raw.matches(',').count() >= 2
        && n.split_whitespace().count() <= 8;
    comma_tail || ((raw.contains("...") || raw.contains('…') || raw.contains(','))
        && fields >= 2)
}

fn placeholder_like(label: &str) -> bool {
    let raw = label.trim();
    let n = normalize_text(raw);
    if search_placeholder_like(raw) { return false; }
    raw.contains("...") || raw.contains('…')
        || n.starts_with("enter ") || n.starts_with("type ")
        || (raw.ends_with(',') && n.split_whitespace().count() <= 2)
}

/// Lower is more likely to be a real navigation/action edge.
pub fn edge_priority(label: &str, source: &str, safety: Safety) -> usize {
    let n = normalize_text(label);
    if source == "scroll" { return 90; }
    if search_placeholder_like(label) || n == "search" { return 10; }
    let first = n.split_whitespace().next().unwrap_or("");
    if matches!(first, "new" | "add" | "create" | "+" | "plus") || n == "new" { return 0; }
    if matches!(first,
        "filter" | "sort" | "menu" | "settings" | "home" | "profile" | "account"
        | "orders" | "messages" | "notifications" | "back" | "next" | "done"
        | "cancel" | "edit" | "details" | "continue" | "retry" | "ok" | "yes" | "no"
        | "login" | "register" | "share" | "list" | "inbox" | "cart" | "checkout") {
        return 20;
    }
    if matches!(safety, Safety::Destructive | Safety::Caution | Safety::External | Safety::NeedsInput) {
        return 25;
    }
    if source == "tree" { return 30; }
    50
}

pub fn low_value_edge(edge: &EdgeRecord) -> bool {
    edge.source == "scroll" || edge_priority(&edge.label, &edge.source, edge.safety) >= 50
}


// ---------- volatile text / launcher identity ----------

const WEEKDAYS: &[&str] = &["monday","tuesday","wednesday","thursday","friday","saturday","sunday","mon","tue","tues","wed","thu","thur","thurs","fri","sat","sun"];
const MONTHS: &[&str] = &["january","february","march","april","may","june","july","august","september","october","november","december","jan","feb","mar","apr","jun","jul","aug","sep","sept","oct","nov","dec"];
const VOLATILE_UNITS: &[&str] = &["mb","gb","kb","tb","cache","ram","battery","percent","fps","ms"];

fn is_number_token(t: &str) -> bool { !t.is_empty() && t.chars().all(|c| c.is_ascii_digit()) }
fn is_year_token(t: &str) -> bool { t.len() == 4 && is_number_token(t) && t.parse::<u32>().is_ok_and(|y| (1990..=2100).contains(&y)) }

/// Mask clock/date/RAM/cache/battery/status values so the same screen does
/// not mint a new node every minute. Meaningful numbers (prices, counts in
/// app content) survive unless they sit next to a volatile unit/date word.
pub fn mask_volatile_text(text: &str) -> String {
    let n = normalize_text(text);
    let toks: Vec<&str> = n.split_whitespace().collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        let t = toks[i];
        let next = toks.get(i + 1).copied().unwrap_or("");
        let prev = if i == 0 { "" } else { toks[i - 1] };
        if WEEKDAYS.contains(&t) || MONTHS.contains(&t) {
            // Date phrase: weekday/month plus nearby day/year numbers.
            out.push("#date".into());
            i += 1;
            while i < toks.len() && (is_number_token(toks[i]) || MONTHS.contains(&toks[i]) || WEEKDAYS.contains(&toks[i])) { i += 1; }
            continue;
        }
        if is_year_token(t) && (MONTHS.contains(&prev) || WEEKDAYS.contains(&prev) || is_number_token(prev)) {
            i += 1; continue;
        }
        // Clock HH MM (normalize_text split 22:38 into two numbers) at a
        // plausible hour/minute, only when adjacent numbers look like time
        // and no app word separates them: mask both.
        if is_number_token(t) && is_number_token(next)
            && t.parse::<u32>().is_ok_and(|h| h <= 23)
            && next.parse::<u32>().is_ok_and(|m| m <= 59)
            && next.len() == 2
            && (i == 0 || VOLATILE_UNITS.contains(&prev) || WEEKDAYS.contains(&prev) || MONTHS.contains(&prev))
        {
            out.push("#time".into());
            i += 2;
            continue;
        }
        if is_number_token(t) && VOLATILE_UNITS.contains(&next) {
            out.push("#volatile".into());
            out.push(next.to_string());
            i += 2;
            continue;
        }
        if VOLATILE_UNITS.contains(&t) && is_number_token(prev) {
            i += 1; continue;
        }
        if t == "cache" || t == "ram" {
            out.push("#volatile".into());
            i += 1;
            continue;
        }
        out.push(t.to_string());
        i += 1;
    }
    out.join(" ")
}

/// Template-level masking: every number is volatile there.
pub fn mask_all_numbers(text: &str) -> String {
    mask_volatile_text(text).split_whitespace()
        .map(|t| if is_number_token(t) { "#" } else { t })
        .collect::<Vec<_>>().join(" ")
}

pub fn volatile_label(label: &str) -> bool {
    let n = normalize_text(label);
    if n.is_empty() { return true; }
    let toks: Vec<&str> = n.split_whitespace().collect();
    if toks.iter().any(|t| WEEKDAYS.contains(t) || MONTHS.contains(t)) { return true; }
    if toks.iter().any(|t| VOLATILE_UNITS.contains(t)) && toks.iter().any(|t| is_number_token(t)) { return true; }
    if toks.contains(&"cache") || toks.contains(&"ram") { return true; }
    // Clock / date / pure numbers / status fragments.
    if toks.iter().all(|t| is_number_token(t) || VOLATILE_UNITS.contains(t)) { return true; }
    if n.contains("ram of the whole system") || n.contains("limit") && n.contains("mb") { return true; }
    false
}

pub fn launcher_like(text: &str, foreground: &str) -> bool {
    let fg = foreground.to_ascii_lowercase();
    if fg.contains("id.tinydroid.home") || fg.contains("tinydroid.home") { return true; }
    let n = normalize_text(text);
    n.contains("open apk") && (n.contains("files") || n.contains("settings"))
        || n.contains("ram of the whole system")
}

pub fn meaningful_text(text: &str) -> String {
    mask_volatile_text(text).split_whitespace()
        .filter(|t| t.len() >= 2 && !t.starts_with('#') && !VOLATILE_UNITS.contains(t))
        .collect::<Vec<_>>().join(" ")
}

pub fn label_similarity(stored: &str, labels: &[String]) -> f32 {
    let a: HashSet<String> = stored.split('|').map(|x| mask_all_numbers(x)).filter(|x| !x.is_empty() && !volatile_label(x)).collect();
    let b: HashSet<String> = labels.iter().map(|x| mask_all_numbers(x)).filter(|x| !x.is_empty() && !volatile_label(x)).collect();
    if a.is_empty() || b.is_empty() { return 0.0; }
    let inter = a.intersection(&b).count() as f32;
    let union = a.union(&b).count() as f32;
    inter / union.max(1.0)
}

pub fn package_of(foreground: &str) -> String {
    let f = foreground.trim();
    if let Some(rest) = f.split("component=").nth(1) {
        let comp = rest.split([';', ' ', '}']).next().unwrap_or("");
        return comp.split('/').next().unwrap_or("").to_string();
    }
    if let Some((pkg, _)) = f.split_once('/') {
        if pkg.contains('.') { return pkg.trim().to_string(); }
    }
    if f.contains('.') && !f.contains(' ') { return f.to_string(); }
    String::new()
}

pub fn foreground_is_target(foreground: &str, package: &str) -> bool {
    !package.is_empty() && package_of(foreground) == package
}
pub fn foreground_is_other(foreground: &str, package: &str) -> bool {
    let seen = package_of(foreground);
    !seen.is_empty() && !package.is_empty() && seen != package
}

// ---------- screen identity ----------

/// Volatile values (counts, dates, money, names in list rows) should not
/// mint a new template; structural labels should. The exact state node is
/// still keyed by the full fingerprint, so dialogs/search/keyboard states
/// are never merged away, only grouped under a template.
pub fn template_key(title: &str, edge_labels: &[String], tree_empty: bool) -> String {
    const STRUCTURAL: &[&str] = &[
        "new", "add", "search", "save", "cancel", "edit", "delete", "back", "next",
        "done", "settings", "home", "profile", "menu", "filter", "sort", "share",
        "retry", "ok", "yes", "no", "login", "sign in", "submit", "create", "update",
        "details", "list", "notes", "tasks", "items", "messages", "notifications", "account",
    ];
    let mut structural: Vec<String> = edge_labels.iter()
        .map(|l| mask_all_numbers(l))
        .filter(|l| !volatile_label(l))
        .filter(|l| STRUCTURAL.iter().any(|s| l == s || l.starts_with(&format!("{s} "))))
        .collect();
    structural.sort();
    structural.dedup();
    let title_key: String = mask_all_numbers(title).split_whitespace()
        .filter(|w| *w != "#" && !w.starts_with('#'))
        .take(4).collect::<Vec<_>>().join(" ");
    hash_text(&format!("template|{title_key}|{}|tree_empty={tree_empty}", structural.join(",")))
}

pub fn title_guess(tree_labels: &[String], ocr: Option<&OcrResult>, label: &str) -> String {
    for candidate in tree_labels.iter().chain(ocr.map(|o| o.text.lines().map(|l| {
        // OCR display lines are "[x,y,w,h] text".
        l.splitn(2, "] ").nth(1).unwrap_or(l).to_string()
    }).collect::<Vec<_>>()).unwrap_or_default().iter()) {
        let t = candidate.trim();
        let n = normalize_text(t);
        if t.len() < 2 || t.len() > 48 { continue; }
        if n.chars().all(|c| c.is_ascii_digit() || c == ' ') { continue; }
        if volatile_label(t) || launcher_like(t, "") { continue; }
        if ["search", "new", "add", "cancel", "save", "back"].contains(&n.as_str()) { continue; }
        return t.chars().take(48).collect();
    }
    if label.trim().is_empty() { "Screen".into() } else { label.trim().chars().take(48).collect() }
}

pub fn slug(text: &str) -> String {
    let s: String = normalize_text(text).replace(' ', "-").chars().take(40).collect();
    let s = s.trim_matches('-').to_string();
    if s.is_empty() { "app".into() } else { s }
}

// ---------- edge discovery ----------

#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub label: String,
    pub source: String,
    pub action_json: String,
    pub selector: Selector,
    pub safety: Safety,
    pub priority: usize,
}

fn tap_json(x: f32, y: f32) -> String { format!("{{\"tool\":\"tap\",\"x\":{},\"y\":{}}}", x.round() as i64, y.round() as i64) }
fn long_press_json(x: f32, y: f32) -> String { format!("{{\"tool\":\"long_press\",\"x\":{},\"y\":{},\"ms\":600}}", x.round() as i64, y.round() as i64) }

fn relative(bounds: Bounds, width: usize, height: usize) -> (f32, f32) {
    let (x, y) = bounds.center();
    (if width > 0 { x / width as f32 } else { 0. }, if height > 0 { y / height as f32 } else { 0. })
}

/// Tree edges from Look.aiViews lines: id, bounds, flags(e/c/l/f/s), role, label.
pub fn tree_candidates(tree: &str, width: usize, height: usize) -> Vec<Candidate> {
    let mut out = Vec::new();
    for line in tree.lines() {
        let f: Vec<&str> = line.splitn(8, '\t').collect();
        if f.len() < 8 { continue; }
        let (id, flags, role, label) = (f[0].trim(), f[5], f[6].trim(), f[7].trim());
        let nums: Vec<f32> = f[1..5].iter().map(|v| v.parse().unwrap_or(0.)).collect();
        let bounds = Bounds { left: nums[0], top: nums[1], right: nums[2], bottom: nums[3] };
        if bounds.width() < 8. || bounds.height() < 8. { continue; }
        let enabled = flags.contains('e');
        let clickable = flags.contains('c');
        let long_clickable = flags.contains('l');
        let focusable = flags.contains('f');
        let role_l = role.to_ascii_lowercase();
        let editable = role_l.contains("edittext") || role_l.contains("textfield")
            || role_l.contains("textinput") || role_l.contains("searchview");
        if !enabled || !(clickable || long_clickable || editable) { continue; }
        if label == "[redacted]" { continue; }
        if bounds.top < height as f32 * 0.035 { continue; }
        if !label.is_empty() && (volatile_label(label) || loading_like(label)) { continue; }
        let display = if search_placeholder_like(label) {
            "Search".to_string()
        } else if label.is_empty() {
            // Unlabelled icon button: name it by role + position so the
            // graph still shows an edge the user can recognise.
            let (rx, ry) = relative(bounds, width, height);
            let corner = match (rx < 0.25, rx > 0.75, ry < 0.2, ry > 0.8) {
                (true, _, true, _) => "top-left",
                (_, true, true, _) => "top-right",
                (true, _, _, true) => "bottom-left",
                (_, true, _, true) => "bottom-right",
                _ => "icon",
            };
            format!("{corner} button")
        } else {
            label.chars().take(64).collect::<String>()
        };
        let (x, y) = bounds.center();
        let action_json = if editable && !clickable {
            tap_json(x, y)
        } else if long_clickable && !clickable {
            long_press_json(x, y)
        } else {
            tap_json(x, y)
        };
        let safety = classify_safety(&display, editable || (focusable && role_l.contains("edit")));
        out.push(Candidate {
            label: display.clone(),
            source: "tree".into(),
            action_json,
            selector: Selector {
                element_id: id.to_string(),
                tree_text: display.clone(),
                ocr_text: String::new(),
                bounds,
                relative: relative(bounds, width, height),
            },
            safety,
            priority: edge_priority(&display, "tree", safety),
        });
    }
    out
}

fn ocr_word_ok(w: &OcrWord, width: usize, height: usize) -> bool {
    if w.confidence < 40.0 || w.width < 14 || w.height < 10 { return false; }
    // Status bar / gesture bar noise.
    if (w.top as f32) < height as f32 * 0.045 { return false; }
    if (w.top + w.height) as f32 > height as f32 * 0.985 { return false; }
    if w.left < 0 || w.top < 0 || w.left as usize >= width.max(1) { return false; }
    let n = normalize_text(&w.text);
    if n.len() < 2 { return false; }
    // Clock / battery / pure numbers are not buttons.
    if n.chars().all(|c| c.is_ascii_digit() || c == ' ') { return false; }
    true
}

/// Group OCR words into same-line phrases (button labels, list rows, tabs).
pub fn ocr_phrases(ocr: &OcrResult, width: usize, height: usize) -> Vec<(String, Bounds, f32)> {
    let mut words: Vec<&OcrWord> = ocr.words.iter().filter(|w| ocr_word_ok(w, width, height)).collect();
    words.sort_by_key(|w| (w.top, w.left));
    let mut phrases: Vec<Vec<&OcrWord>> = Vec::new();
    for w in words {
        let joined = phrases.iter_mut().rev().take(4).find(|group| {
            let last = group.last().unwrap();
            let same_line = (w.top - last.top).abs() <= (w.height.max(last.height) as f32 * 0.6) as i32;
            let gap = w.left - (last.left + last.width);
            same_line && gap >= -8 && gap <= 36
        });
        match joined {
            Some(group) => group.push(w),
            None => phrases.push(vec![w]),
        }
    }
    phrases.into_iter().filter_map(|group| {
        let label = group.iter().map(|w| w.text.trim()).collect::<Vec<_>>().join(" ");
        let label = label.trim().to_string();
        if label.len() < 2 || label.len() > 64 || label.split_whitespace().count() > 7 { return None; }
        if volatile_label(&label) || loading_like(&label) { return None; }
        let bounds = Bounds {
            left: group.iter().map(|w| w.left).min().unwrap_or(0) as f32,
            top: group.iter().map(|w| w.top).min().unwrap_or(0) as f32,
            right: group.iter().map(|w| w.left + w.width).max().unwrap_or(0) as f32,
            bottom: group.iter().map(|w| w.top + w.height).max().unwrap_or(0) as f32,
        };
        // Expand tap target a little: OCR boxes hug the glyphs, buttons don't.
        let bounds = Bounds {
            left: (bounds.left - 14.).max(0.),
            top: (bounds.top - 10.).max(0.),
            right: (bounds.right + 14.).min(width as f32),
            bottom: (bounds.bottom + 10.).min(height as f32),
        };
        let confidence = group.iter().map(|w| w.confidence).sum::<f32>() / group.len() as f32;
        Some((label, bounds, confidence))
    }).collect()
}

pub fn ocr_candidates(ocr: &OcrResult, width: usize, height: usize) -> Vec<Candidate> {
    ocr_phrases(ocr, width, height).into_iter().filter_map(|(raw_label, bounds, _conf)| {
        if loading_like(&raw_label) || placeholder_like(&raw_label) { return None; }
        let label = if search_placeholder_like(&raw_label) {
            "Search".to_string()
        } else {
            raw_label.clone()
        };
        let (x, y) = bounds.center();
        let safety = classify_safety(&raw_label, false);
        Some(Candidate {
            safety,
            priority: edge_priority(&label, "ocr", safety),
            label: label.clone(),
            source: "ocr".into(),
            action_json: tap_json(x, y),
            selector: Selector {
                element_id: String::new(),
                tree_text: String::new(),
                ocr_text: raw_label,
                bounds,
                relative: relative(bounds, width, height),
            },
        })
    }).collect()
}

pub fn scroll_candidates(width: usize, height: usize) -> Vec<Candidate> {
    let (cx, top, bottom) = (width as f32 / 2., height as f32 * 0.72, height as f32 * 0.30);
    vec![
        Candidate {
            label: "Scroll down".into(),
            source: "scroll".into(),
            action_json: format!("{{\"tool\":\"swipe\",\"x1\":{},\"y1\":{},\"x2\":{},\"y2\":{},\"ms\":350}}",
                cx.round() as i64, top.round() as i64, cx.round() as i64, bottom.round() as i64),
            selector: Selector { bounds: Bounds { left: cx - 40., top: bottom, right: cx + 40., bottom: top }, relative: (0.5, 0.5), ..Default::default() },
            safety: Safety::Safe,
            priority: 90,
        },
        Candidate {
            label: "Scroll up".into(),
            source: "scroll".into(),
            action_json: format!("{{\"tool\":\"swipe\",\"x1\":{},\"y1\":{},\"x2\":{},\"y2\":{},\"ms\":350}}",
                cx.round() as i64, bottom.round() as i64, cx.round() as i64, top.round() as i64),
            selector: Selector { bounds: Bounds { left: cx - 40., top: bottom, right: cx + 40., bottom: top }, relative: (0.5, 0.5), ..Default::default() },
            safety: Safety::Safe,
            priority: 91,
        },
    ]
}

/// Merge tree + OCR (+ scroll) candidates: tree wins overlaps, OCR fills
/// canvas screens, repeated list rows are capped to representatives.
/// The screen title/header and loading/status text are not tap edges
/// unless the tree explicitly says the element is clickable/editable.
pub fn discover_edges(tree: &str, ocr: Option<&OcrResult>, width: usize, height: usize, settings: &ExploreSettings, title: &str) -> Vec<Candidate> {
    let title_n = normalize_text(title);
    let mut out = tree_candidates(tree, width, height);
    if let Some(ocr) = ocr {
        for cand in ocr_candidates(ocr, width, height) {
            let label_n = normalize_text(&cand.label);
            let top = cand.selector.bounds.top;
            let header_zone = top < height as f32 * 0.18;
            let title_match = !title_n.is_empty()
                && (label_n == title_n || title_n.starts_with(&format!("{label_n} ")));
            let all_caps_header = header_zone
                && cand.label.chars().any(|c| c.is_ascii_alphabetic())
                && cand.label == cand.label.to_ascii_uppercase()
                && cand.priority >= 50;
            if loading_like(&cand.label) || placeholder_like(&cand.selector.ocr_text) { continue; }
            if header_zone && title_match && cand.priority >= 50 { continue; }
            if all_caps_header { continue; }
            // Same label at a different place is usually a different row;
            // overlap, same-row search fragments, or near-identical centre dedupe.
            let (cx, cy) = cand.selector.bounds.center();
            let duplicate = out.iter().any(|e| {
                let (ex, ey) = e.selector.bounds.center();
                e.selector.bounds.overlaps(&cand.selector.bounds)
                    || e.selector.bounds.contains_point(cx, cy)
                    || (normalize_text(&e.label) == label_n
                        && (ex - cx).abs() < 40. && (ey - cy).abs() < 40.)
                    || (label_n == "search" && normalize_text(&e.label) == "search"
                        && (ey - cy).abs() < 70.)
            });
            if !duplicate { out.push(cand); }
        }
    }
    // Launcher chrome is never an app edge. (Exploring the launcher itself
    // still gets app-icon labels; date/RAM/Open-APK chrome is filtered.)
    let launcher = out.iter().any(|c| normalize_text(&c.label) == "open apk");
    if launcher {
        out.retain(|c| !matches!(normalize_text(&c.label).as_str(), "open apk" | "files" | "settings"));
    }
    out.retain(|c| c.source == "scroll"
        || (!volatile_label(&c.label) && !loading_like(&c.label)
            && !(c.source == "ocr" && placeholder_like(&c.selector.ocr_text))));
    // Likely actions first, generic OCR content/rows next, scroll last.
    out.sort_by(|a, b| {
        a.priority.cmp(&b.priority)
            .then(a.selector.bounds.top.partial_cmp(&b.selector.bounds.top).unwrap_or(std::cmp::Ordering::Equal))
            .then(a.selector.bounds.left.partial_cmp(&b.selector.bounds.left).unwrap_or(std::cmp::Ordering::Equal))
    });
    // Cap repeated rows: same label shape (digits stripped) keeps only
    // representative samples, and generic OCR row/content candidates are
    // capped per screen so every row/detail field is not traversed.
    let row_limit = settings.representative_rows.max(1);
    let mut shape_counts: HashMap<String, usize> = HashMap::new();
    let mut generic_rows = 0usize;
    out.retain(|c| {
        if c.source == "scroll" { return true; }
        let shape: String = normalize_text(&c.label).chars()
            .map(|ch| if ch.is_ascii_digit() { '#' } else { ch }).collect();
        let count = shape_counts.entry(shape).or_insert(0);
        *count += 1;
        if *count > row_limit { return false; }
        if c.priority >= 50 {
            generic_rows += 1;
            if generic_rows > row_limit { return false; }
        }
        true
    });
    if settings.scroll_edges {
        for cand in scroll_candidates(width, height) {
            if !out.iter().any(|e| e.label == cand.label) { out.push(cand); }
        }
    }
    out.truncate(80);
    out
}

/// Stable button identity across runs: page template + normalized label
/// + source + selector identity + coarse position bucket. Coordinates may
/// shift a few pixels; the bucket (5% of screen) absorbs that, while a
/// genuinely different button keeps a different key.
pub fn edge_key(template_key: &str, label: &str, source: &str, selector: &Selector) -> String {
    let identity = if !selector.element_id.is_empty() {
        format!("id:{}", selector.element_id)
    } else if !selector.tree_text.is_empty() {
        format!("tree:{}", mask_all_numbers(&selector.tree_text))
    } else if !selector.ocr_text.is_empty() {
        format!("ocr:{}", mask_all_numbers(&selector.ocr_text))
    } else {
        "pos".to_string()
    };
    let bucket = |v: f32| (v.clamp(0., 1.) * 20.).round() as i64;
    hash_text(&format!(
        "edge|{template_key}|{}|{source}|{identity}|{},{}",
        mask_all_numbers(label), bucket(selector.relative.0), bucket(selector.relative.1),
    ))
}

pub fn selector_json(selector: &Selector) -> String {
    format!(
        "{{\"element_id\":{},\"tree_text\":{},\"ocr_text\":{},\"bounds\":{},\"relative\":[{:.4},{:.4}]}}",
        json_string(&selector.element_id), json_string(&selector.tree_text),
        json_string(&selector.ocr_text), bounds_json(&selector.bounds),
        selector.relative.0, selector.relative.1,
    )
}

/// Text embedded for vector screen matching / Turso storage.
pub fn screen_memory_text(title: &str, labels: &[String], tree_text: &str, ocr_text: &str) -> String {
    mask_all_numbers(&format!("{title} {} {tree_text} {ocr_text}", labels.join(" ")))
        .chars().take(1200).collect()
}

// ---------- rendering ----------

pub fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
        .replace('"', "&quot;").replace('\'', "&#39;")
}

fn bounds_json(b: &Bounds) -> String {
    format!("[{},{},{},{}]", b.left.round() as i64, b.top.round() as i64, b.right.round() as i64, b.bottom.round() as i64)
}

pub fn graph_json(graph: &Graph, settings: &ExploreSettings) -> String {
    let cov = graph.coverage();
    let nodes = graph.nodes.iter().map(|n| format!(
        "{{\"id\":{},\"fingerprint\":{},\"template_key\":{},\"title\":{},\"package\":{},\"activity\":{},\"depth\":{},\"screenshot\":{},\"tree_empty\":{},\"tree_text\":{},\"ocr_text\":{},\"first_seen_step\":{},\"visit_count\":{},\"external\":{},\"loading_timeout\":{},\"labels\":{},\"from_memory\":{},\"memory_verified\":{}}}",
        json_string(&n.id), json_string(&n.fingerprint), json_string(&n.template_key),
        json_string(&n.title), json_string(&n.package), json_string(&n.activity),
        n.depth, json_string(&n.screenshot), n.tree_empty,
        json_string(&n.tree_text), json_string(&n.ocr_text),
        n.first_seen_step, n.visit_count, n.external, n.loading_timeout, json_string(&n.labels), n.from_memory, n.memory_verified,
    )).collect::<Vec<_>>().join(",");
    let edges = graph.edges.iter().map(|e| format!(
        "{{\"id\":{},\"from\":{},\"to\":{},\"label\":{},\"source\":{},\"action\":{},\"selector\":{{\"element_id\":{},\"tree_text\":{},\"ocr_text\":{},\"bounds\":{},\"relative\":[{:.4},{:.4}]}},\"safety\":{},\"status\":{},\"result\":{},\"before_frame\":{},\"after_frame\":{},\"attempts\":{},\"edge_key\":{},\"from_memory\":{},\"known_result\":{},\"known_to_template\":{}}}",
        json_string(&e.id), json_string(&e.from),
        e.to.as_ref().map(|t| json_string(t)).unwrap_or_else(|| "null".into()),
        json_string(&e.label), json_string(&e.source), e.action_json,
        json_string(&e.selector.element_id), json_string(&e.selector.tree_text),
        json_string(&e.selector.ocr_text), bounds_json(&e.selector.bounds),
        e.selector.relative.0, e.selector.relative.1,
        json_string(e.safety.as_str()), json_string(e.status.as_str()),
        json_string(&e.result), json_string(&e.before_frame), json_string(&e.after_frame),
        e.attempts, json_string(&e.edge_key), e.from_memory,
        json_string(&e.known_result), json_string(&e.known_to_template),
    )).collect::<Vec<_>>().join(",");
    format!(
        "{{\"label\":{},\"package\":{},\"finished\":{},\"summary\":{},\"stop_reason\":{},\"settings\":{{\"max_depth\":{},\"max_nodes\":{},\"max_actions\":{},\"timeout_secs\":{},\"safe_mode\":{},\"allow_destructive\":{},\"allow_external\":{},\"scroll_edges\":{},\"launch_timeout_secs\":{},\"loading_timeout_secs\":{},\"no_new_node_limit\":{},\"max_scroll_per_template\":{},\"representative_rows\":{},\"memory\":{},\"fresh\":{},\"recheck\":{}}},\"coverage\":{{\"nodes\":{},\"templates\":{},\"edges\":{},\"explored\":{},\"blocked\":{},\"needs_input\":{},\"no_op\":{},\"crash\":{},\"external\":{},\"unexplored\":{},\"max_depth\":{},\"actions\":{},\"no_new_node_streak\":{},\"stop_reason\":{},\"pages_done\":{},\"pages_total_known\":{},\"pages_percent\":{},\"buttons_done\":{},\"buttons_total_known\":{},\"buttons_percent\":{},\"skipped_from_memory\":{},\"new_discoveries\":{},\"memory_screens_loaded\":{},\"memory_edges_loaded\":{}}},\"nodes\":[{}],\"edges\":[{}]}}",
        json_string(&graph.label), json_string(&graph.package), graph.finished,
        json_string(&graph.summary), json_string(&graph.stop_reason),
        settings.max_depth, settings.max_nodes, settings.max_actions, settings.timeout_secs,
        settings.safe_mode, settings.allow_destructive, settings.allow_external, settings.scroll_edges, settings.launch_timeout_secs, settings.loading_timeout_secs, settings.no_new_node_limit, settings.max_scroll_per_template, settings.representative_rows, settings.memory, settings.fresh, settings.recheck,
        cov.nodes, cov.templates, cov.edges, cov.explored, cov.blocked, cov.needs_input, cov.no_op,
        cov.crash, cov.external, cov.unexplored, cov.max_depth, cov.actions, cov.no_new_node_streak, json_string(&cov.stop_reason), cov.pages_done, cov.pages_total_known, cov.pages_percent(), cov.buttons_done, cov.buttons_total_known, cov.buttons_percent(), cov.skipped_from_memory, cov.new_discoveries, cov.memory_screens_loaded, cov.memory_edges_loaded,
        nodes, edges,
    )
}

pub fn manifest_json(graph: &Graph, settings: &ExploreSettings, output_dir: &str) -> String {
    let cov = graph.coverage();
    format!(
        "{{\"kind\":\"tinydroid-explore\",\"label\":{},\"package\":{},\"output_dir\":{},\"started_ms\":{},\"finished\":{},\"summary\":{},\"stop_reason\":{},\"coverage\":{},\"files\":{{\"graph\":\"graph.json\",\"events\":\"events.jsonl\",\"report\":\"report.html\",\"replay\":\"replay.jsonl\",\"nodes\":\"nodes/\",\"edges\":\"edges/\"}},\"settings\":{{\"max_depth\":{},\"max_nodes\":{},\"max_actions\":{},\"timeout_secs\":{},\"safe_mode\":{},\"allow_destructive\":{},\"allow_external\":{},\"scroll_edges\":{},\"launch_timeout_secs\":{},\"loading_timeout_secs\":{},\"no_new_node_limit\":{},\"max_scroll_per_template\":{},\"representative_rows\":{},\"memory\":{},\"fresh\":{},\"recheck\":{}}}}}",
        json_string(&graph.label), json_string(&graph.package), json_string(output_dir),
        graph.started_ms, graph.finished, json_string(&graph.summary), json_string(&graph.stop_reason),
        json_string(&cov.summary()),
        settings.max_depth, settings.max_nodes, settings.max_actions, settings.timeout_secs,
        settings.safe_mode, settings.allow_destructive, settings.allow_external, settings.scroll_edges, settings.launch_timeout_secs, settings.loading_timeout_secs, settings.no_new_node_limit, settings.max_scroll_per_template, settings.representative_rows, settings.memory, settings.fresh, settings.recheck,
    )
}

pub fn report_html(graph: &Graph, settings: &ExploreSettings) -> String {
    let cov = graph.coverage();
    let mut h = String::new();
    h.push_str("<!doctype html><html><head><meta charset=\"utf-8\"><title>TinyDroid exploration: ");
    h.push_str(&html_escape(&graph.label));
    h.push_str("</title><style>body{font-family:system-ui,sans-serif;background:#0d1526;color:#e6eefc;margin:24px}h1{font-size:22px}.cov{display:flex;gap:10px;flex-wrap:wrap}.cov div{background:#16233f;border:1px solid #2b4470;border-radius:10px;padding:10px 14px}.nodes{display:flex;gap:14px;flex-wrap:wrap}.node{background:#16233f;border:1px solid #2b4470;border-radius:12px;padding:10px;width:230px}.node img{width:100%;border-radius:8px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #2b4470;padding:6px;text-align:left;vertical-align:top}.explored,.done_from_memory{color:#7ee2a0}.blocked,.needs_input{color:#ffd479}.crash,.external{color:#ff9a9a}.no_op{color:#9ab}.unexplored{color:#cfe0fb}code{color:#b0ffd0;word-break:break-all}small{color:#9db4d8}</style></head><body>");
    h.push_str(&format!("<h1>Exploration: {}</h1><p>{}</p>", html_escape(&graph.label), html_escape(&graph.summary)));
    h.push_str("<div class=\"cov\">");
    for (k, v) in [("Nodes", cov.nodes), ("Templates", cov.templates), ("Edges", cov.edges), ("Explored", cov.explored),
        ("Blocked", cov.blocked), ("Needs input", cov.needs_input), ("No-op", cov.no_op),
        ("Crash", cov.crash), ("External", cov.external), ("Unexplored", cov.unexplored),
        ("Max depth", cov.max_depth), ("Actions", cov.actions), ("No-new streak", cov.no_new_node_streak),
        ("Pages done %", cov.pages_percent()), ("Buttons done %", cov.buttons_percent()),
        ("Skipped from memory", cov.skipped_from_memory), ("New discoveries", cov.new_discoveries)] {
        h.push_str(&format!("<div><b>{v}</b><br><small>{k}</small></div>"));
    }
    h.push_str(&format!("</div><p><small>stop_reason={} pages_done={}/{} ({}%) buttons_done={}/{} ({}%) skipped_from_memory={} new_discoveries={} memory_loaded=screens:{} edges:{} memory={} fresh={} recheck={} safe_mode={} allow_destructive={} allow_external={} max_depth={} max_nodes={} max_actions={} no_new_node_limit={} loading_timeout={}s</small></p>",
        html_escape(if graph.stop_reason.is_empty() { "running" } else { &graph.stop_reason }),
        cov.pages_done, cov.pages_total_known, cov.pages_percent(),
        cov.buttons_done, cov.buttons_total_known, cov.buttons_percent(),
        cov.skipped_from_memory, cov.new_discoveries, cov.memory_screens_loaded, cov.memory_edges_loaded,
        settings.memory, settings.fresh, settings.recheck,
        settings.safe_mode, settings.allow_destructive, settings.allow_external,
        settings.max_depth, settings.max_nodes, settings.max_actions, settings.no_new_node_limit, settings.loading_timeout_secs));
    h.push_str("<h2>Screens (nodes)</h2><div class=\"nodes\">");
    for n in &graph.nodes {
        h.push_str(&format!(
            "<div class=\"node\"><b>{} {}</b><br><small>depth {} visits {} tree_empty={} external={} loading_timeout={}</small><br><img src=\"{}\" alt=\"{}\"><br><small>{}</small></div>",
            html_escape(&n.id), html_escape(&n.title), n.depth, n.visit_count, n.tree_empty, n.external, n.loading_timeout,
            html_escape(&n.screenshot), html_escape(&n.title),
            html_escape(&n.ocr_text.chars().take(220).collect::<String>()),
        ));
    }
    h.push_str("</div><h2>Buttons / actions (edges)</h2><table><tr><th>Edge</th><th>From</th><th>Label</th><th>Source</th><th>Safety</th><th>Status</th><th>To</th><th>Result</th><th>Frames</th></tr>");
    for e in &graph.edges {
        let frames = match (e.before_frame.is_empty(), e.after_frame.is_empty()) {
            (false, false) => format!("<a href=\"{}\">before</a> <a href=\"{}\">after</a>", html_escape(&e.before_frame), html_escape(&e.after_frame)),
            (false, true) => format!("<a href=\"{}\">before</a>", html_escape(&e.before_frame)),
            _ => String::new(),
        };
        h.push_str(&format!(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td class=\"{}\">{}</td><td>{}</td><td>{}<br><code>{}</code></td><td>{}</td></tr>",
            html_escape(&e.id), html_escape(&e.from), html_escape(&e.label),
            html_escape(&e.source), e.safety.as_str(), e.status.as_str(), e.status.as_str(),
            html_escape(e.to.as_deref().unwrap_or("-")), html_escape(&e.result),
            html_escape(&e.action_json), frames,
        ));
    }
    h.push_str("</table><h2>Blocked / needs input / crash</h2><ul>");
    for e in graph.edges.iter().filter(|e| matches!(e.status, EdgeStatus::Blocked | EdgeStatus::NeedsInput | EdgeStatus::Crash | EdgeStatus::External)) {
        h.push_str(&format!("<li class=\"{}\">{} {} ({}) {}</li>",
            e.status.as_str(), html_escape(&e.id), html_escape(&e.label),
            e.status.as_str(), html_escape(&e.result)));
    }
    h.push_str("</ul></body></html>");
    h
}

// ---------- resume state (survives app-launch re-exec) ----------

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\t', "\\t").replace('\n', "\\n").replace('\r', "\\r")
}
fn unesc(s: &str) -> String {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' { out.push(c); continue; }
        match chars.next() {
            Some('t') => out.push('\t'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some(other) => out.push(other),
            None => {}
        }
    }
    out
}

/// Line-based state file inside the run folder. Written after every node,
/// edge and action, so the process re-exec on app Open (or an external app
/// taking over) resumes the same graph instead of restarting exploration.
pub fn encode_state(graph: &Graph, output_dir: &str) -> String {
    let mut out = String::new();
    out.push_str(&format!("meta\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
        esc(&graph.label), esc(&graph.package), esc(output_dir),
        graph.actions, esc(&graph.current_node), esc(&graph.pending_edge), graph.started_ms));
    for n in &graph.nodes {
        out.push_str(&format!("node\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            esc(&n.id), esc(&n.fingerprint), esc(&n.template_key), esc(&n.title),
            esc(&n.package), esc(&n.activity), n.depth, esc(&n.screenshot),
            n.tree_empty as u8, esc(&n.tree_text), esc(&n.ocr_text),
            n.first_seen_step, n.visit_count, n.edges_discovered as u8));
        // external flag rides in a second line to keep old readers simple
        out.push_str(&format!("nodex\t{}\t{}\t{}\t{}\t{}\t{}\n", esc(&n.id), n.external as u8, esc(&n.labels), n.loading_timeout as u8, n.from_memory as u8, n.memory_verified as u8));
    }
    for e in &graph.edges {
        out.push_str(&format!("edge\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            esc(&e.id), esc(&e.from), esc(e.to.as_deref().unwrap_or("")), esc(&e.label),
            esc(&e.source), esc(&e.action_json), esc(&e.selector.element_id),
            esc(&e.selector.tree_text), esc(&e.selector.ocr_text),
            format!("{},{},{},{}", e.selector.bounds.left, e.selector.bounds.top, e.selector.bounds.right, e.selector.bounds.bottom),
            format!("{},{}", e.selector.relative.0, e.selector.relative.1),
            e.safety.as_str(), e.status.as_str(), esc(&e.result),
            esc(&e.before_frame), esc(&e.after_frame), e.attempts));
    }
    for e in &graph.edges {
        out.push_str(&format!("edgex\t{}\t{}\t{}\t{}\t{}\n", esc(&e.id), esc(&e.edge_key), e.from_memory as u8, esc(&e.known_result), esc(&e.known_to_template)));
    }
    out.push_str(&format!("meta2\t{}\t{}\t{}\t{}\t{}\n", graph.root_pending as u8, esc(&graph.recovery_target), esc(&graph.stop_reason), graph.no_new_node_streak, graph.recovery_failures));
    out.push_str(&format!("meta3\t{}\t{}\t{}\t{}\t{}\t{}\n", graph.skipped_from_memory, graph.new_discoveries, graph.memory_screens_loaded, graph.memory_edges_loaded,
        esc(&graph.traversed_keys.iter().cloned().collect::<Vec<_>>().join(",")),
        esc(&graph.outcome_keys.iter().cloned().collect::<Vec<_>>().join(","))));
    for event in &graph.events { out.push_str(&format!("event\t{}\n", esc(event))); }
    for line in &graph.replay { out.push_str(&format!("replay\t{}\n", esc(line))); }
    out
}

pub fn decode_state(text: &str) -> Option<(Graph, String)> {
    let mut graph = Graph::default();
    let mut output_dir = String::new();
    let mut external: HashMap<String, bool> = HashMap::new();
    let mut labels: HashMap<String, String> = HashMap::new();
    let mut loading_timeouts: HashMap<String, bool> = HashMap::new();
    let mut node_memory: HashMap<String, (bool, bool)> = HashMap::new();
    let mut edge_memory: HashMap<String, (String, bool, String, String)> = HashMap::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f.first().copied() {
            Some("meta") if f.len() >= 8 => {
                graph.label = unesc(f[1]);
                graph.package = unesc(f[2]);
                output_dir = unesc(f[3]);
                graph.actions = f[4].parse().unwrap_or(0);
                graph.current_node = unesc(f[5]);
                graph.pending_edge = unesc(f[6]);
                graph.started_ms = f[7].parse().unwrap_or(0);
            }
            Some("node") if f.len() >= 15 => {
                graph.nodes.push(NodeRecord {
                    id: unesc(f[1]), fingerprint: unesc(f[2]), template_key: unesc(f[3]),
                    title: unesc(f[4]), package: unesc(f[5]), activity: unesc(f[6]),
                    depth: f[7].parse().unwrap_or(0), screenshot: unesc(f[8]),
                    tree_empty: f[9] == "1", tree_text: unesc(f[10]), ocr_text: unesc(f[11]),
                    first_seen_step: f[12].parse().unwrap_or(0),
                    visit_count: f[13].parse().unwrap_or(0),
                    edges_discovered: f[14] == "1", external: false, loading_timeout: false, labels: String::new(), from_memory: false, memory_verified: false,
                });
            }
            Some("nodex") if f.len() >= 3 => { external.insert(unesc(f[1]), f[2] == "1"); if f.len() >= 4 { labels.insert(unesc(f[1]), unesc(f[3])); } if f.len() >= 5 { loading_timeouts.insert(unesc(f[1]), f[4] == "1"); } if f.len() >= 7 { node_memory.insert(unesc(f[1]), (f[5] == "1", f[6] == "1")); } }
            Some("edgex") if f.len() >= 6 => { edge_memory.insert(unesc(f[1]), (unesc(f[2]), f[3] == "1", unesc(f[4]), unesc(f[5]))); }
            Some("meta3") if f.len() >= 7 => {
                graph.skipped_from_memory = f[1].parse().unwrap_or(0);
                graph.new_discoveries = f[2].parse().unwrap_or(0);
                graph.memory_screens_loaded = f[3].parse().unwrap_or(0);
                graph.memory_edges_loaded = f[4].parse().unwrap_or(0);
                graph.traversed_keys = unesc(f[5]).split(',').filter(|x| !x.is_empty()).map(|x| x.to_string()).collect();
                graph.outcome_keys = unesc(f[6]).split(',').filter(|x| !x.is_empty()).map(|x| x.to_string()).collect();
            }
            Some("meta2") if f.len() >= 3 => { graph.root_pending = f[1] == "1"; graph.recovery_target = unesc(f[2]); if f.len() >= 6 { graph.stop_reason = unesc(f[3]); graph.no_new_node_streak = f[4].parse().unwrap_or(0); graph.recovery_failures = f[5].parse().unwrap_or(0); } }
            Some("edge") if f.len() >= 18 => {
                let b: Vec<f32> = f[10].split(',').map(|v| v.parse().unwrap_or(0.)).collect();
                let r: Vec<f32> = f[11].split(',').map(|v| v.parse().unwrap_or(0.)).collect();
                graph.edges.push(EdgeRecord {
                    id: unesc(f[1]), from: unesc(f[2]),
                    to: { let t = unesc(f[3]); if t.is_empty() { None } else { Some(t) } },
                    label: unesc(f[4]), source: unesc(f[5]), action_json: unesc(f[6]),
                    selector: Selector {
                        element_id: unesc(f[7]), tree_text: unesc(f[8]), ocr_text: unesc(f[9]),
                        bounds: Bounds {
                            left: b.first().copied().unwrap_or(0.), top: b.get(1).copied().unwrap_or(0.),
                            right: b.get(2).copied().unwrap_or(0.), bottom: b.get(3).copied().unwrap_or(0.),
                        },
                        relative: (r.first().copied().unwrap_or(0.), r.get(1).copied().unwrap_or(0.)),
                    },
                    safety: Safety::parse(f[12]), status: EdgeStatus::parse(f[13]),
                    result: unesc(f[14]), before_frame: unesc(f[15]),
                    after_frame: unesc(f[16]), attempts: f[17].parse().unwrap_or(0),
                    edge_key: String::new(), from_memory: false,
                    known_result: String::new(), known_to_template: String::new(),
                });
            }
            Some("event") if f.len() >= 2 => graph.events.push(unesc(f[1])),
            Some("replay") if f.len() >= 2 => graph.replay.push(unesc(f[1])),
            _ => {}
        }
    }
    for node in graph.nodes.iter_mut() {
        if let Some(v) = external.get(&node.id) { node.external = *v; }
        if let Some(v) = labels.get(&node.id) { node.labels = v.clone(); }
        if let Some(v) = loading_timeouts.get(&node.id) { node.loading_timeout = *v; }
        if let Some((from_memory, verified)) = node_memory.get(&node.id) {
            node.from_memory = *from_memory;
            node.memory_verified = *verified;
        }
    }
    for edge in graph.edges.iter_mut() {
        if let Some((key, from_memory, known_result, known_to)) = edge_memory.get(&edge.id) {
            edge.edge_key = key.clone();
            edge.from_memory = *from_memory;
            edge.known_result = known_result.clone();
            edge.known_to_template = known_to.clone();
        }
        if edge.edge_key.is_empty() {
            if let Some(node) = graph.nodes.iter().find(|n| n.id == edge.from) {
                edge.edge_key = edge_key(&node.template_key, &edge.label, &edge.source, &edge.selector);
            }
        }
    }
    if graph.label.is_empty() && graph.nodes.is_empty() { return None; }
    Some((graph, output_dir))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_ocr::parse_ocr_output;

    #[test]
    fn safety_classification_blocks_destructive_and_input() {
        assert_eq!(classify_safety("Delete contact", false), Safety::Destructive);
        assert_eq!(classify_safety("Log out", false), Safety::Destructive);
        assert_eq!(classify_safety("Pay now", false), Safety::Destructive);
        assert_eq!(classify_safety("Save", false), Safety::Caution);
        assert_eq!(classify_safety("Send message", false), Safety::Caution);
        assert_eq!(classify_safety("Password", true), Safety::NeedsInput);
        assert_eq!(classify_safety("Email", true), Safety::NeedsInput);
        assert_eq!(classify_safety("Search contacts", true), Safety::Safe);
        assert_eq!(classify_safety("NEW", false), Safety::Safe);
        assert_eq!(classify_safety("Settings", false), Safety::Safe);
        assert_eq!(classify_safety("Call", false), Safety::External);
        let s = ExploreSettings::default();
        assert!(s.allows(Safety::Safe));
        assert!(!s.allows(Safety::Caution));
        assert!(!s.allows(Safety::Destructive));
        assert!(!s.allows(Safety::NeedsInput));
    }

    #[test]
    fn tree_edges_discovered_with_flags_and_editable() {
        let tree = "0\t0\t0\t720\t80\te--\tandroid.widget.TextView\tContacts\n\
1\t560\t80\t680\t160\tec--\tandroid.widget.Button\tNEW\n\
2\t40\t200\t680\t280\tec-f\tandroid.widget.EditText\tSearch contacts\n\
3\t40\t320\t680\t400\te-l-\tandroid.view.View\tAlexander Jones\n\
4\t40\t440\t680\t520\t----\tandroid.widget.Button\tDisabled\n\
5\t600\t70\t700\t150\tec--\tandroid.widget.ImageButton\t";
        let edges = tree_candidates(tree, 720, 1280);
        assert_eq!(edges.len(), 4, "{edges:?}");
        assert_eq!(edges[0].label, "NEW");
        assert_eq!(edges[0].selector.element_id, "1");
        assert_eq!(edges[1].safety, Safety::Safe); // search opens safely
        assert!(edges[2].action_json.contains("long_press"));
        assert!(edges[3].label.contains("button"));
    }

    #[test]
    fn ocr_phrases_group_and_filter_noise() {
        let tsv = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n\
5\t1\t1\t1\t1\t1\t40\t60\t120\t28\t96\tContacts\n\
5\t1\t1\t1\t1\t2\t580\t60\t60\t28\t95\tNEW\n\
5\t1\t1\t2\t1\t1\t40\t160\t90\t24\t94\tSearch\n\
5\t1\t1\t2\t1\t2\t140\t160\t110\t24\t93\tcontacts\n\
5\t1\t1\t3\t1\t1\t40\t260\t140\t26\t92\tAlexander\n\
5\t1\t1\t3\t1\t2\t190\t260\t80\t26\t91\tJones\n\
5\t1\t1\t4\t1\t1\t40\t8\t60\t16\t99\t9:41\n\
5\t1\t1\t5\t1\t1\t40\t1240\t80\t20\t30\tnoise";
        let ocr = parse_ocr_output(tsv);
        let phrases = ocr_phrases(&ocr, 720, 1280);
        let labels: Vec<&str> = phrases.iter().map(|p| p.0.as_str()).collect();
        assert!(labels.contains(&"Contacts"), "{labels:?}");
        assert!(labels.contains(&"NEW"), "{labels:?}");
        assert!(labels.contains(&"Search contacts"), "{labels:?}");
        assert!(labels.contains(&"Alexander Jones"), "{labels:?}");
        assert!(!labels.iter().any(|l| l.contains("9")), "{labels:?}");
    }

    #[test]
    fn discover_merges_tree_ocr_scroll_and_caps_rows() {
        let tree = "1\t560\t80\t680\t160\tec--\tandroid.widget.Button\tNEW";
        let ocr = parse_ocr_output("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n\
5\t1\t1\t1\t1\t1\t575\t95\t50\t24\t95\tNEW\n\
5\t1\t1\t2\t1\t1\t40\t260\t140\t26\t92\tContact\n\
5\t1\t1\t2\t1\t2\t190\t260\t30\t26\t92\t1\n\
5\t1\t1\t3\t1\t1\t40\t360\t140\t26\t92\tContact\n\
5\t1\t1\t3\t1\t2\t190\t360\t30\t26\t92\t2\n\
5\t1\t1\t4\t1\t1\t40\t460\t140\t26\t92\tContact\n\
5\t1\t1\t4\t1\t2\t190\t460\t30\t26\t92\t3\n\
5\t1\t1\t5\t1\t1\t40\t560\t140\t26\t92\tContact\n\
5\t1\t1\t5\t1\t2\t190\t560\t30\t26\t92\t4");
        let edges = discover_edges(tree, Some(&ocr), 720, 1280, &ExploreSettings::default(), "Contacts");
        assert_eq!(edges.iter().filter(|e| e.label == "NEW").count(), 1);
        assert_eq!(edges.iter().filter(|e| e.label.starts_with("Contact")).count(), 3, "{edges:?}");
        assert!(edges.iter().any(|e| e.label == "Scroll down"));
        assert!(edges.iter().any(|e| e.label == "Scroll up"));
    }

    fn node(id: &str, depth: usize) -> NodeRecord {
        NodeRecord {
            id: id.into(), fingerprint: format!("fp-{id}"), template_key: format!("tpl-{id}"),
            title: id.into(), package: String::new(), activity: String::new(), depth,
            screenshot: format!("nodes/{id}.jpg"), tree_empty: true,
            tree_text: String::new(), ocr_text: String::new(),
            first_seen_step: 0, visit_count: 1, edges_discovered: true, external: false, loading_timeout: false, labels: String::new(), from_memory: false, memory_verified: false,
        }
    }
    fn edge(id: &str, from: &str, to: Option<&str>, status: EdgeStatus) -> EdgeRecord {
        EdgeRecord {
            id: id.into(), from: from.into(), to: to.map(|t| t.into()),
            label: id.into(), source: "ocr".into(),
            action_json: "{\"tool\":\"tap\",\"x\":1,\"y\":2}".into(),
            selector: Selector::default(), safety: Safety::Safe, status,
            result: String::new(), before_frame: String::new(), after_frame: String::new(),
            attempts: 0, edge_key: String::new(), from_memory: false,
            known_result: String::new(), known_to_template: String::new(),
        }
    }

    #[test]
    fn traversal_frontier_route_and_caps() {
        let mut g = Graph { label: "Contacts".into(), current_node: "screen_0002".into(), ..Default::default() };
        g.nodes = vec![node("screen_0001", 0), node("screen_0002", 1), node("screen_0003", 2)];
        g.edges = vec![
            edge("edge_0001", "screen_0001", Some("screen_0002"), EdgeStatus::Explored),
            edge("edge_0002", "screen_0002", Some("screen_0003"), EdgeStatus::Explored),
            edge("edge_0003", "screen_0003", None, EdgeStatus::Unexplored),
            edge("edge_0004", "screen_0001", None, EdgeStatus::Unexplored),
        ];
        let s = ExploreSettings::default();
        // DFS: current node has no unexplored edge, shallowest frontier wins.
        assert_eq!(g.next_edge(&s).as_deref(), Some("edge_0004"));
        assert_eq!(g.route("screen_0001", "screen_0003"), Some(vec!["edge_0001".into(), "edge_0002".into()]));
        assert_eq!(g.path_from_root("screen_0002"), Some(vec!["edge_0001".into()]));
        // Depth cap: edges from depth>=max_depth are not traversed.
        let shallow = ExploreSettings { max_depth: 1, ..Default::default() };
        g.current_node = "screen_0003".into();
        assert_eq!(g.next_edge(&shallow).as_deref(), Some("edge_0004"));
        let cov = g.coverage();
        assert_eq!((cov.nodes, cov.edges, cov.explored, cov.unexplored), (3, 4, 2, 2));
    }

    #[test]
    fn template_key_ignores_volatile_values() {
        let a = template_key("Contacts 12", &["NEW".into(), "Search".into(), "Alexander Jones".into()], true);
        let b = template_key("Contacts 13", &["Search".into(), "NEW".into(), "Maria Garcia".into()], true);
        assert_eq!(a, b);
        let dialog = template_key("Delete contact?", &["Cancel".into(), "Delete".into()], true);
        assert_ne!(a, dialog);
    }

    #[test]
    fn graph_json_html_escape_and_state_round_trip() {
        let mut g = Graph { label: "Contacts <script>".into(), package: "com.example.contacts_manager".into(), current_node: "screen_0001".into(), ..Default::default() };
        let mut n = node("screen_0001", 0);
        n.title = "Contacts <b>".into();
        n.ocr_text = "Contacts \"NEW\"".into();
        g.nodes = vec![n];
        let mut e = edge("edge_0001", "screen_0001", None, EdgeStatus::Blocked);
        e.label = "Delete <now>".into();
        e.safety = Safety::Destructive;
        e.result = "blocked: destructive".into();
        g.edges = vec![e];
        g.events = vec!["{\"type\":\"node\"}".into()];
        g.replay = vec!["{\"tool\":\"tap\",\"x\":1,\"y\":2}".into()];
        let s = ExploreSettings::default();
        let json = graph_json(&g, &s);
        assert!(json.contains("\\\"NEW\\\""), "{json}");
        assert!(json.contains("\"blocked\":1"));
        let html = report_html(&g, &s);
        assert!(html.contains("&lt;script&gt;"));
        assert!(!html.contains("<script>"));
        g.root_pending = true;
        g.recovery_target = "screen_0001".into();
        g.nodes[0].labels = "new|search contacts".into();
        let (back, dir) = decode_state(&encode_state(&g, "runs/explore-x")).unwrap();
        assert!(back.root_pending);
        assert_eq!(back.recovery_target, "screen_0001");
        assert_eq!(back.nodes[0].labels, "new|search contacts");
        assert_eq!(dir, "runs/explore-x");
        assert_eq!(back.nodes.len(), 1);
        assert_eq!(back.edges[0].label, "Delete <now>");
        assert_eq!(back.edges[0].status, EdgeStatus::Blocked);
        assert_eq!(back.replay.len(), 1);
    }
}

#[cfg(test)]
mod volatile_tests {
    use super::*;
    use crate::ai_ocr::parse_ocr_output;

    #[test]
    fn volatile_masking_keeps_same_launcher_identity() {
        let a = mask_volatile_text("22:38 Wednesday, 30 December, 2026 11 MB + cache 17 MB Files Settings Open APK");
        let b = mask_volatile_text("22:41 Wednesday, 30 December, 2026 8 MB + cache 20 MB Files Settings Open APK");
        assert_eq!(a, b, "{a} vs {b}");
        assert!(volatile_label("Wednesday, December,"));
        assert!(volatile_label("8 MB RAM of the whole system, limit 50 MB"));
        assert!(!volatile_label("Search contacts"));
        assert!(launcher_like("Files Settings Open APK", ""));
        assert!(launcher_like("", "id.tinydroid.home/id.tinydroid.home.Home"));
        assert_eq!(package_of("com.example.contacts_manager/com.example.contacts_manager.MainActivity"), "com.example.contacts_manager");
        assert!(foreground_is_target("com.example.contacts_manager/.MainActivity", "com.example.contacts_manager"));
        assert!(foreground_is_other("id.tinydroid.home/.Home", "com.example.contacts_manager"));
    }

    #[test]
    fn template_and_matching_ignore_volatile_changes() {
        let labels_a = vec!["NEW".into(), "Search contacts".into(), "Alexander Jones".into()];
        let labels_b = vec!["Search contacts".into(), "NEW".into(), "Alexander Jones".into()];
        let tpl_a = template_key("Wednesday, 30 December, 2026", &labels_a, true);
        let tpl_b = template_key("Wednesday, 31 December, 2026", &labels_b, true);
        assert_eq!(tpl_a, tpl_b);
        let mut g = Graph::default();
        let mut n = NodeRecord {
            id: "screen_0001".into(), fingerprint: "fp-a".into(), template_key: tpl_a.clone(),
            title: "Contacts".into(), package: String::new(), activity: String::new(), depth: 0,
            screenshot: String::new(), tree_empty: true, tree_text: String::new(), ocr_text: String::new(),
            first_seen_step: 0, visit_count: 1, edges_discovered: true, external: false, loading_timeout: false,
            labels: "new|search contacts|alexander jones".into(), from_memory: false, memory_verified: false,
        };
        g.nodes.push(n.clone());
        n.id = "screen_0002".into();
        assert_eq!(g.matching_node("fp-b", &tpl_b, &labels_b).map(|x| x.id.as_str()), Some("screen_0001"));
    }

    #[test]
    fn ocr_edges_exclude_date_status_and_launcher_chrome() {
        let ocr = parse_ocr_output("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n\
5\t1\t1\t1\t1\t1\t40\t20\t60\t20\t96\t22:38\n\
5\t1\t1\t2\t1\t1\t40\t300\t150\t30\t96\tWednesday,\n\
5\t1\t1\t2\t1\t2\t200\t300\t120\t30\t96\tDecember,\n\
5\t1\t1\t3\t1\t1\t40\t430\t30\t30\t96\t8\n\
5\t1\t1\t3\t1\t2\t80\t430\t50\t30\t96\tMB\n\
5\t1\t1\t3\t1\t3\t140\t430\t80\t30\t96\tcache\n\
5\t1\t1\t4\t1\t1\t40\t560\t80\t26\t96\tFiles\n\
5\t1\t1\t5\t1\t1\t200\t560\t100\t26\t96\tSettings\n\
5\t1\t1\t6\t1\t1\t360\t560\t60\t26\t96\tOpen\n\
5\t1\t1\t6\t1\t2\t430\t560\t50\t26\t96\tAPK\n\
5\t1\t1\t7\t1\t1\t40\t700\t140\t26\t96\tcontacts_m");
        let edges = discover_edges("", Some(&ocr), 720, 1280, &ExploreSettings::default(), "Wednesday");
        let labels: Vec<&str> = edges.iter().map(|e| e.label.as_str()).collect();
        assert!(!labels.iter().any(|l| l.contains("Wednesday") || l.contains("MB") || *l == "Files" || *l == "Settings" || l.contains("Open")), "{labels:?}");
        assert!(labels.contains(&"contacts_m"), "{labels:?}");
    }
}


#[cfg(test)]
mod stopping_tests {
    use super::*;
    use crate::ai_ocr::parse_ocr_output;

    fn ocr_tsv(rows: &[(i32, i32, i32, &str)]) -> crate::ai_ocr::OcrResult {
        let mut tsv = String::from("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n");
        for (i, (left, top, width, text)) in rows.iter().enumerate() {
            tsv.push_str(&format!("5\t1\t{}\t1\t1\t1\t{}\t{}\t{}\t26\t96\t{}\n", i + 1, left, top, width, text));
        }
        parse_ocr_output(&tsv)
    }

    #[test]
    fn loading_detection_is_generic_not_action_labels() {
        assert!(loading_like("CONTACTS LOADING CONTACTS..."));
        assert!(loading_like("Please wait"));
        assert!(loading_like("Fetching data"));
        assert!(loading_like("Syncing"));
        assert!(!loading_like("Sync now"));
        assert!(!loading_like("Refresh"));
        assert!(!loading_like("Contacts NEW Search"));
    }

    #[test]
    fn header_loading_and_search_placeholder_edges() {
        // Live Contacts loading root: header + fragmented search placeholder
        // + loading text. Header/loading must not be edges; search opens safe.
        let ocr = ocr_tsv(&[
            (40, 90, 170, "CONTACTS"),
            (580, 90, 60, "NEW"),
            (40, 180, 70, "name,"),
            (130, 180, 260, "email,"),
            (40, 300, 220, "LOADING"),
        ]);
        // The fragmented placeholder words above do not form one phrase in
        // this synthetic TSV, so also check the direct classifier path.
        assert!(search_placeholder_like("email, phone, city..."));
        assert_eq!(classify_safety("email, phone, city...", false), Safety::Safe);
        assert_eq!(classify_safety("Enter email...", false), Safety::NeedsInput);
        let edges = discover_edges("", Some(&ocr), 720, 1280, &ExploreSettings::default(), "CONTACTS");
        let labels: Vec<&str> = edges.iter().map(|e| e.label.as_str()).collect();
        assert!(!labels.contains(&"CONTACTS"), "{labels:?}");
        assert!(!labels.iter().any(|l| loading_like(l)), "{labels:?}");
        assert_eq!(labels.first().copied(), Some("NEW"), "{labels:?}");

        let search_ocr = parse_ocr_output("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n\
5\t1\t1\t1\t1\t1\t40\t180\t90\t26\t96\tSearch\n\
5\t1\t1\t1\t1\t2\t140\t180\t40\t26\t96\tby\n\
5\t1\t1\t1\t1\t3\t190\t180\t70\t26\t96\tname,\n\
5\t1\t1\t1\t1\t4\t270\t180\t80\t26\t96\temail,");
        let edges = discover_edges("", Some(&search_ocr), 720, 1280, &ExploreSettings::default(), "Contacts");
        let search = edges.iter().find(|e| e.label == "Search").expect("search edge");
        assert_eq!(search.safety, Safety::Safe);
        assert!(search.priority < edge_priority("Alexander Jones", "ocr", Safety::Safe));
    }

    #[test]
    fn representative_row_cap_and_priority_order() {
        let ocr = ocr_tsv(&[
            (40, 300, 180, "Alexander"),
            (40, 400, 160, "Ava"),
            (40, 500, 170, "Emma"),
            (40, 600, 180, "Liam"),
            (580, 90, 60, "NEW"),
        ]);
        let settings = ExploreSettings { representative_rows: 2, ..Default::default() };
        let edges = discover_edges("", Some(&ocr), 720, 1280, &settings, "Contacts");
        let labels: Vec<&str> = edges.iter().map(|e| e.label.as_str()).collect();
        assert_eq!(labels.first().copied(), Some("NEW"), "{labels:?}");
        assert_eq!(edges.iter().filter(|e| e.source == "ocr" && e.priority >= 50).count(), 2, "{labels:?}");
        assert_eq!(labels.last().copied(), Some("Scroll up"), "{labels:?}");
    }

    fn stop_node(id: &str, template: &str, depth: usize) -> NodeRecord {
        NodeRecord {
            id: id.into(), fingerprint: format!("fp-{id}"), template_key: template.into(),
            title: id.into(), package: String::new(), activity: String::new(), depth,
            screenshot: String::new(), tree_empty: true, tree_text: String::new(),
            ocr_text: String::new(), first_seen_step: 0, visit_count: 1,
            edges_discovered: true, external: false, loading_timeout: false, labels: String::new(), from_memory: false, memory_verified: false,
        }
    }
    fn stop_edge(id: &str, from: &str, label: &str, source: &str, status: EdgeStatus) -> EdgeRecord {
        EdgeRecord {
            id: id.into(), from: from.into(), to: None, label: label.into(),
            source: source.into(), action_json: "{\"tool\":\"tap\",\"x\":1,\"y\":2}".into(),
            selector: Selector::default(), safety: Safety::Safe, status,
            result: String::new(), before_frame: String::new(), after_frame: String::new(),
            attempts: 0, edge_key: String::new(), from_memory: false,
            known_result: String::new(), known_to_template: String::new(),
        }
    }

    #[test]
    fn memory_edge_key_page_done_vector_match_and_no_repeat() {
        let selector = Selector {
            element_id: String::new(), tree_text: String::new(), ocr_text: "NEW".into(),
            bounds: Bounds { left: 560., top: 80., right: 680., bottom: 160. },
            relative: (0.86, 0.09),
        };
        let key_a = edge_key("tpl-list", "NEW", "ocr", &selector);
        let mut shifted = selector.clone();
        shifted.bounds.left += 4.; shifted.bounds.right += 4.; shifted.relative.0 += 0.01;
        assert_eq!(key_a, edge_key("tpl-list", "NEW", "ocr", &shifted), "small layout shift keeps key");
        assert_ne!(key_a, edge_key("tpl-list", "Search", "ocr", &selector));
        assert_ne!(key_a, edge_key("tpl-other", "NEW", "ocr", &selector));

        // Known page + done button: page done, coverage 100%, and the
        // traversed guard keeps the same button out of the frontier.
        let mut g = Graph { label: "Contacts".into(), current_node: "screen_0001".into(),
            skipped_from_memory: 1, memory_screens_loaded: 1, memory_edges_loaded: 1,
            ..Default::default() };
        let mut page = stop_node("screen_0001", "tpl-list", 0);
        page.title = "CONTACTS".into();
        page.labels = "NEW|Search|Alexander Jones".into();
        page.ocr_text = "contacts new search alexander jones".into();
        page.from_memory = true;
        g.nodes.push(page);
        let mut done_edge = stop_edge("edge_0001", "screen_0001", "NEW", "ocr", EdgeStatus::DoneFromMemory);
        done_edge.edge_key = key_a.clone();
        done_edge.from_memory = true;
        done_edge.known_result = "new_screen: Add Contact".into();
        g.edges.push(done_edge);
        assert!(g.page_done("screen_0001"));
        assert_eq!(g.page_coverage("screen_0001"), (1, 1));
        let cov = g.coverage();
        assert_eq!((cov.pages_done, cov.pages_total_known, cov.pages_percent()), (1, 1, 100));
        assert_eq!((cov.buttons_done, cov.buttons_total_known, cov.buttons_percent()), (1, 1, 100));
        assert_eq!(cov.skipped_from_memory, 1);
        assert!(cov.summary().contains("pages_done=1/1 (100%)"), "{}", cov.summary());
        assert_eq!(g.stop_decision(&ExploreSettings::default()), Some(StopReason::FrontierEmpty));

        // Vector match: fingerprint and template both moved, text is near.
        let labels = vec!["NEW".into(), "Search".into(), "Alexander Jones".into()];
        let (node, kind, score) = g.matching_node_scored("fp-changed", "tpl-changed", &labels,
            "contacts new search alexander jones").expect("vector match");
        assert_eq!(node.id, "screen_0001");
        assert_eq!(kind, "vector");
        assert!(score >= 0.82, "score {score}");
        // Materially different page does not match.
        assert!(g.matching_node_scored("fp-x", "tpl-x",
            &["Checkout".into(), "Payment".into()], "checkout payment card billing").is_none());

        // No-repeat: an unexplored duplicate of a traversed button on the
        // same template is not offered again unless recheck is on.
        let mut dup = stop_edge("edge_0002", "screen_0001", "NEW", "ocr", EdgeStatus::Unexplored);
        dup.edge_key = key_a.clone();
        g.edges.push(dup);
        g.traversed_keys.insert(format!("tpl-list|{key_a}"));
        assert_eq!(g.next_edge(&ExploreSettings::default()), None);
        let recheck = ExploreSettings { recheck: true, ..Default::default() };
        assert_eq!(g.next_edge(&recheck).as_deref(), Some("edge_0002"));

        // State round-trip keeps memory counts and traversed keys.
        let (back, _) = decode_state(&encode_state(&g, "runs/x")).unwrap();
        assert_eq!(back.skipped_from_memory, 1);
        assert_eq!(back.memory_screens_loaded, 1);
        assert!(back.traversed_keys.contains(&format!("tpl-list|{key_a}")));
        assert!(back.edges[0].from_memory);
        assert_eq!(back.edges[0].known_result, "new_screen: Add Contact");
        let json = graph_json(&g, &ExploreSettings::default());
        assert!(json.contains("\"skipped_from_memory\":1"), "{json}");
        assert!(json.contains("\"buttons_percent\":50"), "{json}");
        assert!(report_html(&g, &ExploreSettings::default()).contains("Skipped from memory"));
    }

    #[test]
    fn no_new_streak_saturation_scroll_cap_and_stop_reasons() {
        let settings = ExploreSettings::default();
        assert_eq!((settings.max_nodes, settings.max_actions, settings.timeout_secs), (30, 60, 300));
        assert_eq!(StopReason::parse("saturated"), Some(StopReason::Saturated));
        assert_eq!(StopReason::LoadingTimeout.as_str(), "loading_timeout");

        // No-new-template streak stops even with frontier left.
        let mut g = Graph { current_node: "screen_0001".into(), actions: 12, no_new_node_streak: 12, ..Default::default() };
        g.nodes = vec![stop_node("screen_0001", "tpl-a", 0)];
        g.edges = vec![stop_edge("edge_0001", "screen_0001", "NEW", "ocr", EdgeStatus::Unexplored)];
        assert_eq!(g.stop_decision(&settings), Some(StopReason::NoNewNodeStreak));

        // Saturation: most safe edges terminal, remaining only scroll/generic.
        let mut g = Graph { current_node: "screen_0001".into(), actions: 10, no_new_node_streak: 2, ..Default::default() };
        g.nodes = vec![stop_node("screen_0001", "tpl-a", 0), stop_node("screen_0002", "tpl-b", 1)];
        g.edges = (1..=8).map(|i| stop_edge(&format!("edge_{i:04}"), "screen_0001", "NEW", "ocr", EdgeStatus::Explored)).collect();
        g.edges.push(stop_edge("edge_0009", "screen_0001", "Scroll down", "scroll", EdgeStatus::Unexplored));
        g.edges.push(stop_edge("edge_0010", "screen_0001", "Alexander Jones", "ocr", EdgeStatus::Unexplored));
        assert_eq!(g.stop_decision(&settings), Some(StopReason::Saturated));

        // Scroll cap per template: two traversed scrolls block the third.
        let mut g = Graph { current_node: "screen_0001".into(), ..Default::default() };
        g.nodes = vec![stop_node("screen_0001", "tpl-a", 0), stop_node("screen_0002", "tpl-a", 0)];
        g.edges = vec![
            stop_edge("edge_0001", "screen_0001", "Scroll down", "scroll", EdgeStatus::Explored),
            stop_edge("edge_0002", "screen_0002", "Scroll up", "scroll", EdgeStatus::NoOp),
            stop_edge("edge_0003", "screen_0002", "Scroll down", "scroll", EdgeStatus::Unexplored),
        ];
        assert_eq!(g.next_edge(&settings), None);
        assert_eq!(g.stop_decision(&settings), Some(StopReason::FrontierEmpty));

        // Frontier empty vs max-depth-only.
        let mut g = Graph::default();
        g.nodes = vec![stop_node("screen_0001", "tpl-a", 4)];
        g.edges = vec![stop_edge("edge_0001", "screen_0001", "NEW", "ocr", EdgeStatus::Unexplored)];
        assert_eq!(g.stop_decision(&settings), Some(StopReason::MaxDepthOnly));
    }

    #[test]
    fn stop_state_round_trip() {
        let mut g = Graph { label: "Contacts".into(), stop_reason: "saturated".into(), no_new_node_streak: 7, recovery_failures: 2, ..Default::default() };
        let mut n = stop_node("screen_0001", "tpl-a", 0);
        n.loading_timeout = true;
        g.nodes = vec![n];
        let (back, _) = decode_state(&encode_state(&g, "runs/x")).unwrap();
        assert_eq!(back.stop_reason, "saturated");
        assert_eq!(back.no_new_node_streak, 7);
        assert_eq!(back.recovery_failures, 2);
        assert!(back.nodes[0].loading_timeout);
        let json = graph_json(&back, &ExploreSettings::default());
        assert!(json.contains("\"stop_reason\":\"saturated\""), "{json}");
        assert!(json.contains("\"loading_timeout\":true"), "{json}");
        assert!(manifest_json(&back, &ExploreSettings::default(), "runs/x").contains("\"stop_reason\":\"saturated\""));
        assert!(report_html(&back, &ExploreSettings::default()).contains("stop_reason=saturated"));
    }
}
