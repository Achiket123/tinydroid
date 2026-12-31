//! Generic sequential agent harness (TARGET-4).
//!
//! The host owns goal/task state, evidence, checks, and the step ledger.
//! The model only chooses the next action for the one active task. Nothing
//! here knows about a particular app: planner templates produce generic
//! tasks/checks, screen kinds come from structural signals (editable
//! fields, repeated rows, search field, primary button, dialog buttons),
//! and action roles come from common verbs + position + transition.

use crate::ai_agent::{normalize_words, ActionEvidence};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TaskStatus { #[default] Pending, Active, Passed, Failed, Blocked }
impl TaskStatus {
    pub fn as_str(self) -> &'static str {
        match self { Self::Pending => "pending", Self::Active => "active", Self::Passed => "passed", Self::Failed => "failed", Self::Blocked => "blocked" }
    }
    fn from_str(s: &str) -> Self {
        match s { "active" => Self::Active, "passed" => Self::Passed, "failed" => Self::Failed, "blocked" => Self::Blocked, _ => Self::Pending }
    }
    fn mark(self) -> &'static str {
        match self { Self::Passed => "[x]", Self::Active => "[>]", Self::Failed => "[!]", Self::Blocked => "[?]", Self::Pending => "[ ]" }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScreenKind { List, Form, Detail, Dialog, SearchEmpty, #[default] Unknown }
impl ScreenKind {
    pub fn as_str(self) -> &'static str {
        match self { Self::List => "list", Self::Form => "form", Self::Detail => "detail", Self::Dialog => "dialog", Self::SearchEmpty => "search_empty", Self::Unknown => "unknown" }
    }
    fn from_str(s: &str) -> Self {
        match s { "list" => Self::List, "form" => Self::Form, "detail" => Self::Detail, "dialog" => Self::Dialog, "search_empty" => Self::SearchEmpty, _ => Self::Unknown }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum ActionRole { Entry, PrimarySubmit, Destructive, Confirm, Search, Item, Back, Tab, Toggle, #[default] Other }
impl ActionRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Entry => "entry", Self::PrimarySubmit => "primary_submit", Self::Destructive => "destructive",
            Self::Confirm => "confirm", Self::Search => "search", Self::Item => "item", Self::Back => "back",
            Self::Tab => "tab", Self::Toggle => "toggle", Self::Other => "other",
        }
    }
    fn from_str(s: &str) -> Self {
        match s {
            "entry" => Self::Entry, "primary_submit" => Self::PrimarySubmit, "destructive" => Self::Destructive,
            "confirm" => Self::Confirm, "search" => Self::Search, "item" => Self::Item, "back" => Self::Back,
            "tab" => Self::Tab, "toggle" => Self::Toggle, _ => Self::Other,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckKind {
    TextVisible(String),
    TextGone(String),
    TypedValueVisible(String),
    TypedValueGone(String),
    ScreenChanged,
    ScreenTemplateIs(String),
    ScreenTemplateNot(String),
    DialogOpen,
    DialogClosed,
    AssertionPassed,
    NoErrorText,
    ActionPerformed(ActionRole),
    CountIncreased,
    CountDecreased,
    DetailVisible(String),
    SuccessText,
    SearchEmpty,
    /// Login outcome: an authenticated-area marker is visible and the
    /// login form is gone. Markers are generic area words, not app labels.
    AuthenticatedMarker,
    /// Search outcome: after a search action, the query value is visible
    /// in results or an empty state is shown.
    SearchOutcome(String),
    /// Toggle/state outcome: the visible state text changed from baseline
    /// (on/off, enabled/disabled, checked, count, fingerprint).
    StateChanged,
    ModelDoneWithEvidence,
}
impl CheckKind {
    pub fn describe(&self) -> String {
        match self {
            Self::TextVisible(v) => format!("text_visible({v:?})"),
            Self::TextGone(v) => format!("text_gone({v:?})"),
            Self::TypedValueVisible(v) => format!("typed_value_visible({v:?})"),
            Self::TypedValueGone(v) => format!("typed_value_gone({v:?})"),
            Self::ScreenChanged => "screen_changed".into(),
            Self::ScreenTemplateIs(v) => format!("screen_template_is({v})"),
            Self::ScreenTemplateNot(v) => format!("screen_template_not({v})"),
            Self::DialogOpen => "dialog_open".into(),
            Self::DialogClosed => "dialog_closed".into(),
            Self::AssertionPassed => "assertion_passed".into(),
            Self::NoErrorText => "no_error_text".into(),
            Self::ActionPerformed(r) => format!("action_performed({})", r.as_str()),
            Self::CountIncreased => "count_increased".into(),
            Self::CountDecreased => "count_decreased".into(),
            Self::DetailVisible(v) => format!("detail_visible({v:?})"),
            Self::SuccessText => "success_text".into(),
            Self::SearchEmpty => "search_empty".into(),
            Self::AuthenticatedMarker => "authenticated_marker".into(),
            Self::SearchOutcome(v) => format!("search_outcome({v:?})"),
            Self::StateChanged => "state_changed".into(),
            Self::ModelDoneWithEvidence => "model_done_with_evidence".into(),
        }
    }
    fn encode(&self) -> String {
        match self {
            Self::TextVisible(v) => format!("text_visible\t{v}"),
            Self::TextGone(v) => format!("text_gone\t{v}"),
            Self::TypedValueVisible(v) => format!("typed_value_visible\t{v}"),
            Self::TypedValueGone(v) => format!("typed_value_gone\t{v}"),
            Self::ScreenChanged => "screen_changed".into(),
            Self::ScreenTemplateIs(v) => format!("screen_template_is\t{v}"),
            Self::ScreenTemplateNot(v) => format!("screen_template_not\t{v}"),
            Self::DialogOpen => "dialog_open".into(),
            Self::DialogClosed => "dialog_closed".into(),
            Self::AssertionPassed => "assertion_passed".into(),
            Self::NoErrorText => "no_error_text".into(),
            Self::ActionPerformed(r) => format!("action_performed\t{}", r.as_str()),
            Self::CountIncreased => "count_increased".into(),
            Self::CountDecreased => "count_decreased".into(),
            Self::DetailVisible(v) => format!("detail_visible\t{v}"),
            Self::SuccessText => "success_text".into(),
            Self::SearchEmpty => "search_empty".into(),
            Self::AuthenticatedMarker => "authenticated_marker".into(),
            Self::SearchOutcome(v) => format!("search_outcome\t{v}"),
            Self::StateChanged => "state_changed".into(),
            Self::ModelDoneWithEvidence => "model_done_with_evidence".into(),
        }
    }
    fn decode(s: &str) -> Option<Self> {
        let (kind, value) = s.split_once('\t').unwrap_or((s, ""));
        Some(match kind {
            "text_visible" => Self::TextVisible(value.into()),
            "text_gone" => Self::TextGone(value.into()),
            "typed_value_visible" => Self::TypedValueVisible(value.into()),
            "typed_value_gone" => Self::TypedValueGone(value.into()),
            "screen_changed" => Self::ScreenChanged,
            "screen_template_is" => Self::ScreenTemplateIs(value.into()),
            "screen_template_not" => Self::ScreenTemplateNot(value.into()),
            "dialog_open" => Self::DialogOpen,
            "dialog_closed" => Self::DialogClosed,
            "assertion_passed" => Self::AssertionPassed,
            "no_error_text" => Self::NoErrorText,
            "action_performed" => Self::ActionPerformed(ActionRole::from_str(value)),
            "count_increased" => Self::CountIncreased,
            "count_decreased" => Self::CountDecreased,
            "detail_visible" => Self::DetailVisible(value.into()),
            "success_text" => Self::SuccessText,
            "search_empty" => Self::SearchEmpty,
            "authenticated_marker" => Self::AuthenticatedMarker,
            "search_outcome" => Self::SearchOutcome(value.into()),
            "state_changed" => Self::StateChanged,
            "model_done_with_evidence" => Self::ModelDoneWithEvidence,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct SuccessCheck {
    pub kind: CheckKind,
    /// Checks sharing a non-empty group are any-of; ungrouped checks are all-of.
    pub group: String,
    pub passed: bool,
    pub evidence: String,
}
impl SuccessCheck {
    pub fn new(kind: CheckKind) -> Self { Self { kind, group: String::new(), passed: false, evidence: String::new() } }
    pub fn grouped(kind: CheckKind, group: &str) -> Self { Self { kind, group: group.into(), passed: false, evidence: String::new() } }
    pub fn describe(&self) -> String {
        if self.group.is_empty() { self.kind.describe() } else { format!("{} (any-of:{})", self.kind.describe(), self.group) }
    }
}

#[derive(Clone, Debug)]
pub struct HarnessTask {
    pub id: String,
    pub title: String,
    pub status: TaskStatus,
    pub instructions: String,
    pub inputs: Vec<(String, String)>,
    pub preconditions: Vec<String>,
    pub success_checks: Vec<SuccessCheck>,
    pub forbidden_repeats: Vec<String>,
    pub max_steps: usize,
    pub evidence: Vec<String>,
    pub steps_used: usize,
    pub min_actions: usize,
    pub requires_type: bool,
    pub evidence_words: Vec<String>,
}
impl HarnessTask {
    fn new(index: usize, title: impl Into<String>, instructions: impl Into<String>) -> Self {
        let title = title.into();
        Self {
            id: format!("task_{}", index + 1), title: title.clone(), status: TaskStatus::Pending,
            instructions: instructions.into(), inputs: vec![],
            preconditions: if index == 0 { vec!["goal started".into()] } else { vec!["previous task passed".into()] },
            success_checks: vec![SuccessCheck::new(CheckKind::ModelDoneWithEvidence), SuccessCheck::new(CheckKind::NoErrorText)],
            forbidden_repeats: vec!["do not repeat a completed substep".into(), "do not repeat the same action on the same screen with no new evidence".into()],
            max_steps: 16, evidence: vec![], steps_used: 0, min_actions: 0, requires_type: false, evidence_words: vec![],
        }
    }
    pub fn checks_satisfied(&self) -> bool {
        // Outcome proof only: a legacy action_performed check (resumed
        // state from an older build) is a role hint, never required proof.
        let mut groups: BTreeSet<&str> = BTreeSet::new();
        for check in self.success_checks.iter().filter(|c| !matches!(c.kind, CheckKind::ActionPerformed(_))) {
            if check.group.is_empty() {
                if !check.passed { return false; }
            } else { groups.insert(check.group.as_str()); }
        }
        groups.iter().all(|g| self.success_checks.iter().any(|c| c.group == *g && c.passed && !matches!(c.kind, CheckKind::ActionPerformed(_))))
    }
    pub fn pending_checks(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut groups_seen: BTreeSet<&str> = BTreeSet::new();
        for check in self.success_checks.iter().filter(|c| !matches!(c.kind, CheckKind::ActionPerformed(_))) {
            if check.group.is_empty() {
                if !check.passed { out.push(check.describe()); }
            } else if groups_seen.insert(check.group.as_str())
                && !self.success_checks.iter().any(|c| c.group == check.group && c.passed) {
                let options: Vec<String> = self.success_checks.iter().filter(|c| c.group == check.group).map(|c| c.kind.describe()).collect();
                out.push(format!("one of [{}]", options.join(", ")));
            }
        }
        out
    }
    pub fn check_lines(&self) -> Vec<String> {
        self.success_checks.iter().map(|c| format!("{} {}{}", if c.passed { "[x]" } else { "[ ]" }, c.describe(),
            if c.evidence.is_empty() { String::new() } else { format!(" -- {}", c.evidence) })).collect()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Observation {
    pub text: String,
    /// Text seen only in intermediate (transient) frames between the
    /// previous capture and this stable frame: toasts, banners, dialogs
    /// that already disappeared. Generic host evidence, never app labels.
    pub transient_text: String,
    /// Generic host events for this capture (template_changed,
    /// transient_text, dialog_opened, loading_finished, ...).
    pub events: Vec<String>,
    pub normalized: String,
    pub tree: String,
    pub fingerprint: String,
    pub template: String,
    pub kind: ScreenKind,
    pub count: Option<i64>,
    /// Structural detail evidence (label/value pairs, secondary fields,
    /// detail marker), independent of the coarse screen kind.
    pub detail_score: usize,
    pub detail_pairs: Vec<String>,
    pub detail_signals: Vec<String>,
}
impl Observation {
    pub fn new(text: impl Into<String>, tree: impl Into<String>, fingerprint: impl Into<String>) -> Self {
        let text = text.into();
        let tree = tree.into();
        let normalized = normalize_words(&text);
        let kind = classify_screen(&text, &tree);
        let template = template_of(&normalized, &tree, kind);
        let count = extract_count(&normalized);
        let detail = detail_evidence(&text, &tree);
        Self { text, transient_text: String::new(), events: vec![], normalized, tree, fingerprint: fingerprint.into(), template, kind, count,
            detail_score: detail.score, detail_pairs: detail.pairs, detail_signals: detail.signals }
    }
    pub fn contains(&self, value: &str) -> bool { has_phrase(&self.normalized, value) }
    pub fn contains_transient(&self, value: &str) -> bool {
        has_phrase(&normalize_words(&self.transient_text), value)
    }
    pub fn with_transient(mut self, transient_text: String, events: Vec<String>) -> Self {
        self.transient_text = transient_text;
        self.events = events;
        self
    }
    pub fn summary(&self) -> String {
        format!("screen={} template={} fingerprint={} count={}", self.kind.as_str(), self.template,
            &self.fingerprint[..8.min(self.fingerprint.len())],
            self.count.map(|c| c.to_string()).unwrap_or_else(|| "unknown".into()))
    }
}

#[derive(Clone, Debug, Default)]
pub struct LedgerEntry {
    pub step: usize,
    pub task_id: String,
    pub before_fingerprint: String,
    pub before_template: String,
    pub after_fingerprint: String,
    pub after_template: String,
    pub action: String,
    pub labels: Vec<String>,
    pub typed: Vec<String>,
    pub roles: Vec<String>,
    pub diff: String,
    pub evidence_added: Vec<String>,
    pub check_results: Vec<String>,
    pub events: Vec<String>,
    pub progress: String,
}
impl LedgerEntry {
    pub fn line(&self) -> String {
        format!("step {} {} {} -> {} action={:?} labels={:?} typed={:?} roles_hint={:?} diff={} events={:?} evidence={:?} progress={}",
            self.step, self.task_id, self.before_template, self.after_template, self.action,
            self.labels, self.typed, self.roles, self.diff, self.events, self.evidence_added, self.progress)
    }
}

#[derive(Clone, Debug, Default)]
struct PendingAction {
    step: usize,
    task_id: String,
    action: String,
    signature: String,
    labels: Vec<String>,
    typed: Vec<String>,
    roles: Vec<ActionRole>,
    before: Observation,
    back_after_typing: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ObserveOutcome {
    pub passed_evidence: Option<String>,
    /// True when the checker passed on final evidence after the per-task
    /// step budget was already exceeded: outcome proof wins over budget.
    pub budget_grace: bool,
    pub check_results: Vec<String>,
    pub ledger: Option<LedgerEntry>,
    pub notes: Vec<String>,
}

fn has_phrase(normalized: &str, phrase: &str) -> bool {
    let p = normalize_words(phrase);
    !p.is_empty() && format!(" {normalized} ").contains(&format!(" {p} "))
}
fn has_any(normalized: &str, phrases: &[&str]) -> bool { phrases.iter().any(|p| has_phrase(normalized, p)) }
fn words(normalized: &str) -> Vec<&str> { normalized.split_whitespace().collect() }

fn extract_count(normalized: &str) -> Option<i64> {
    let ws = words(normalized);
    let mut best: Option<i64> = None;
    for (i, w) in ws.iter().enumerate() {
        if let Ok(n) = w.parse::<i64>() {
            let near = [ws.get(i.wrapping_sub(1)).copied().unwrap_or(""), ws.get(i + 1).copied().unwrap_or("")];
            if near.iter().any(|x| matches!(*x, "total" | "count" | "results" | "result" | "items" | "item" | "entries" | "entry" | "found" | "showing")) {
                best = Some(best.map_or(n, |b: i64| b.max(n)));
            }
        }
    }
    best
}

fn template_of(normalized: &str, tree: &str, kind: ScreenKind) -> String {
    // Structural template: screen kind + stable action verbs + tree roles.
    // Volatile values (names, counts, dates) are excluded so the same page
    // with different data keeps one template.
    let mut parts: Vec<String> = vec![kind.as_str().into()];
    for verb in ["search", "add", "new", "create", "save", "submit", "edit", "delete", "remove", "cancel", "confirm", "back", "next", "done", "login", "sign", "settings", "home", "profile"] {
        if has_phrase(normalized, verb) { parts.push(verb.into()); }
    }
    let mut roles: BTreeSet<String> = BTreeSet::new();
    for line in tree.lines() {
        let f: Vec<&str> = line.splitn(8, '\t').collect();
        if f.len() == 8 { roles.insert(f[6].to_lowercase()); }
    }
    for role in roles.iter().take(8) { parts.push(role.clone()); }
    crate::ai_agent::hash_text(&parts.join("|"))[..12].to_string()
}


#[derive(Clone, Debug, Default)]
pub struct DetailEvidence {
    pub score: usize,
    pub pairs: Vec<String>,
    pub signals: Vec<String>,
    pub repeated_rows: usize,
    pub has_search: bool,
}

const FIELD_LABELS: &[&str] = &[
    "id", "sku", "email", "phone", "mobile", "city", "address", "location",
    "status", "sync status", "state", "price", "total", "amount", "quantity",
    "stock", "availability", "category", "type", "date", "time", "created",
    "updated", "due", "author", "owner", "assignee", "priority", "rating",
    "description", "notes", "note", "tags", "website", "username", "account",
    "balance", "order", "invoice", "reference", "version", "size", "weight",
];

fn screen_lines(text: &str, tree: &str) -> Vec<String> {
    let mut lines: Vec<String> = text.lines().map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty()).collect();
    // OCR text may arrive as one flattened line while the tree carries the
    // real labels. Add tree labels as lines for pair detection.
    for line in tree.lines() {
        let f: Vec<&str> = line.splitn(8, '\t').collect();
        if f.len() == 8 && !f[7].trim().is_empty() { lines.push(f[7].trim().to_string()); }
    }
    if lines.len() <= 1 {
        // Flattened OCR: split before known field labels / detail markers so
        // "EMAIL a@b PHONE 123 CITY X" still yields label/value segments.
        let flat = normalize_words(text);
        let mut segments = Vec::new();
        let mut rest = format!(" {flat} ");
        for label in FIELD_LABELS.iter().chain(["detail", "details", "profile", "overview", "summary", "info"].iter()) {
            let needle = format!(" {label} ");
            if let Some(at) = rest.find(&needle) {
                let tail = rest[at + 1..].trim().to_string();
                if !tail.is_empty() { segments.push(tail); }
                rest = format!("{} ", &rest[..at]);
            }
        }
        if segments.len() >= 2 { lines.extend(segments); }
    }
    lines
}

/// Generic detail evidence: label/value structure, not app vocabulary.
/// A detail page shows one entity plus several associated fields; a list
/// shows repeated rows (often repeated emails/phones) and usually search.
pub fn detail_evidence(text: &str, tree: &str) -> DetailEvidence {
    let normalized = normalize_words(text);
    let lines = screen_lines(text, tree);
    let mut pairs: Vec<String> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let n = normalize_words(line);
        for label in FIELD_LABELS {
            if n == *label {
                if let Some(next) = lines.get(i + 1) {
                    let value = normalize_words(next);
                    if !value.is_empty() && !FIELD_LABELS.contains(&value.as_str()) {
                        let pair = format!("{label}={}", next.trim().chars().take(48).collect::<String>());
                        if !pairs.contains(&pair) { pairs.push(pair); }
                    }
                }
            } else if let Some(rest) = n.strip_prefix(&format!("{label} ")) {
                if !rest.trim().is_empty() && rest.split_whitespace().count() <= 8 {
                    let pair = format!("{label}={}", rest.chars().take(48).collect::<String>());
                    if !pairs.iter().any(|p| p.starts_with(&format!("{label}="))) { pairs.push(pair); }
                }
            }
        }
    }
    // Flattened text: distinct field labels present with following words.
    if pairs.len() < 2 {
        for label in FIELD_LABELS {
            if has_phrase(&normalized, label) && !pairs.iter().any(|p| p.starts_with(&format!("{label}="))) {
                pairs.push(format!("{label}=present"));
            }
        }
    }
    let emails = text.matches('@').count();
    let phone_lines = lines.iter().filter(|l| l.chars().filter(|c| c.is_ascii_digit()).count() >= 7
        && !normalize_words(l).starts_with("id ")).count();
    let repeated_rows = emails.max(phone_lines.saturating_sub(1));
    let has_search = has_any(&normalized, &["search", "filter"]);
    let marker = has_any(&normalized, &["detail", "details", "profile", "overview", "summary", "info"]);
    let secondary = [
        text.contains('@'),
        phone_lines >= 1,
        has_any(&normalized, &["synced", "active", "inactive", "pending", "completed", "in stock", "out of stock", "shipped", "delivered"]),
        lines.iter().any(|l| normalize_words(l).starts_with("id ")),
        has_any(&normalized, &["created", "updated", "due", "price", "total", "sku"]),
    ].iter().filter(|v| **v).count();
    let mut score = 0usize;
    let mut signals = Vec::new();
    if marker { score += 2; signals.push("detail_marker".into()); }
    if pairs.len() >= 2 { score += pairs.len().min(5); signals.push(format!("label_value_pairs={}", pairs.len())); }
    if secondary >= 2 { score += 2; signals.push(format!("secondary_fields={secondary}")); }
    if has_any(&normalized, &["edit", "delete", "remove", "share", "archive"]) { score += 1; signals.push("entity_actions".into()); }
    if has_search { score = score.saturating_sub(3); signals.push("search_present".into()); }
    if repeated_rows >= 2 { score = score.saturating_sub(3); signals.push(format!("repeated_rows={repeated_rows}")); }
    DetailEvidence { score, pairs, signals, repeated_rows, has_search }
}

/// Structural screen classification. No app nouns: editable fields, search
/// field, repeated rows, primary button position, and dialog buttons decide.
pub fn classify_screen(text: &str, tree: &str) -> ScreenKind {
    let t = normalize_words(text);
    if t.is_empty() && tree.trim().is_empty() { return ScreenKind::Unknown; }
    if has_any(&t, &["are you sure", "confirm delete", "delete this", "confirm removal", "discard changes"])
        || (has_phrase(&t, "cancel") && has_any(&t, &["delete", "remove", "confirm", "discard", "yes"])) {
        return ScreenKind::Dialog;
    }
    if has_any(&t, &["no matching", "no results", "nothing found", "no items found", "no entries", "empty list", "list is empty"])
        || (has_phrase(&t, "not found") && has_phrase(&t, "search")) {
        return ScreenKind::SearchEmpty;
    }
    let mut editable = 0usize;
    let mut clickable = 0usize;
    let mut switches = 0usize;
    let mut rows = 0usize;
    for line in tree.lines() {
        let f: Vec<&str> = line.splitn(8, '\t').collect();
        if f.len() != 8 { continue; }
        let role = f[6].to_lowercase();
        if role.contains("edittext") || role.contains("textfield") || role.contains("textinput") || role.contains("searchview") { editable += 1; }
        if f[5].contains('c') { clickable += 1; }
        if role.contains("switch") || role.contains("checkbox") || role.contains("toggle") || role.contains("radio") { switches += 1; }
        if role.contains("recyclerview") || role.contains("listview") || role.contains("lazycolumn") { rows += 3; }
    }
    let field_words = ["title", "name", "description", "notes", "note", "password", "username", "amount", "date", "comment", "message", "subject", "body", "label", "value", "email", "phone", "city", "address", "price", "quantity"]
        .iter().filter(|f| has_phrase(&t, f)).count();
    let primary = has_any(&t, &["save", "submit", "create", "add", "update", "done", "continue", "next", "login", "sign in", "send", "confirm", "apply", "publish", "post"]);
    let entry = has_any(&t, &["new", "add", "create", "plus"]);
    let search = has_phrase(&t, "search") || has_phrase(&t, "filter") || has_phrase(&t, "find");
    let repeated_values = text.matches('@').count() + text.lines().filter(|l| l.chars().filter(|c| c.is_ascii_digit()).count() >= 7).count();
    let detail = detail_evidence(text, tree);
    let mut form_score = 0usize;
    if editable >= 1 { form_score += editable.min(3) + 1; }
    if field_words >= 2 { form_score += 2; }
    if primary && (editable >= 1 || field_words >= 2) { form_score += 2; }
    let required = has_any(&t, &["required", "is required", "please enter", "enter your"]);
    if required { form_score += 1; }
    let mut list_score = rows;
    if search { list_score += 2; }
    if entry { list_score += 1; }
    if repeated_values >= 2 { list_score += 3; } else if repeated_values == 1 { list_score += 1; }
    if clickable >= 6 { list_score += 1; }
    if switches >= 2 { list_score += 1; }
    // A filled form can contain many label/value pairs; editable fields,
    // required hints and a primary submit keep it a form, not a detail.
    if form_score >= 5 && (editable >= 1 || (required && primary)) { return ScreenKind::Form; }
    if detail.score >= 5 && detail.pairs.len() >= 2 && !detail.has_search && detail.repeated_rows < 2 {
        return ScreenKind::Detail;
    }
    if list_score >= 4 && list_score > form_score { return ScreenKind::List; }
    if form_score >= 4 { return ScreenKind::Form; }
    if detail.score >= 4 && detail.pairs.len() >= 2 && !search { return ScreenKind::Detail; }
    let has_edit = has_phrase(&t, "edit");
    let has_delete = has_any(&t, &["delete", "remove", "archive"]);
    if has_edit && has_delete { return ScreenKind::Detail; }
    if search && entry || search && list_score >= 3 { return ScreenKind::List; }
    if has_edit || has_delete { return ScreenKind::Detail; }
    if form_score >= 3 { return ScreenKind::Form; }
    if list_score >= 3 { return ScreenKind::List; }
    ScreenKind::Unknown
}

/// Generic action role from common verbs + position + screen context.
/// The lexicon is verbs, never app-specific labels.
pub fn action_role(label: &str, screen: ScreenKind, y: f32, height: f32, after_typing: bool, target_visible: bool) -> ActionRole {
    let l = normalize_words(label);
    if l.is_empty() {
        if after_typing && height > 0. && y >= height * 0.72 && screen == ScreenKind::Form {
            return ActionRole::PrimarySubmit;
        }
        return ActionRole::Other;
    }
    if target_visible { return ActionRole::Item; }
    if screen == ScreenKind::Dialog && has_any(&l, &["delete", "remove", "confirm", "yes", "ok", "discard", "allow"]) {
        return ActionRole::Confirm;
    }
    if has_any(&l, &["delete", "remove", "trash", "discard", "archive", "clear all"]) { return ActionRole::Destructive; }
    if has_any(&l, &["search", "filter", "find"]) && !has_any(&l, &["save", "submit"]) { return ActionRole::Search; }
    if has_any(&l, &["back", "return", "previous", "close"]) { return ActionRole::Back; }
    if has_any(&l, &["toggle", "switch", "enable", "disable", "on", "off"]) && l.split_whitespace().count() <= 3 { return ActionRole::Toggle; }
    let lower = height > 0. && y >= height * 0.55;
    if has_any(&l, &["save", "submit", "done", "apply", "publish", "post", "send", "login", "sign in", "continue", "next", "confirm", "update", "create", "add"])
        && (screen == ScreenKind::Form || lower || after_typing) {
        // A lone entry verb on a list is an entry, not a submit.
        if matches!(screen, ScreenKind::List | ScreenKind::Unknown) && !after_typing
            && has_any(&l, &["add", "create", "new"]) && !has_any(&l, &["save", "submit", "done", "apply", "publish", "send", "login", "sign in", "continue", "next", "confirm", "update"]) {
            return ActionRole::Entry;
        }
        return ActionRole::PrimarySubmit;
    }
    if has_any(&l, &["new", "add", "create", "compose", "plus"]) { return ActionRole::Entry; }
    if has_any(&l, &["home", "profile", "settings", "account", "dashboard", "menu", "more", "inbox", "notifications"]) && l.split_whitespace().count() <= 2 {
        return ActionRole::Tab;
    }
    ActionRole::Other
}

// ---------- generic planner ----------

fn task(index: usize, title: &str, instructions: &str, checks: Vec<SuccessCheck>, min_actions: usize, requires_type: bool, evidence_words: &[&str]) -> HarnessTask {
    let mut t = HarnessTask::new(index, title, instructions);
    t.success_checks = checks;
    t.min_actions = min_actions;
    t.requires_type = requires_type;
    t.evidence_words = evidence_words.iter().map(|s| s.to_string()).collect();
    t
}
fn check(kind: CheckKind) -> SuccessCheck { SuccessCheck::new(kind) }
fn any_of(kind: CheckKind, group: &str) -> SuccessCheck { SuccessCheck::grouped(kind, group) }

fn open_task(index: usize, title: &str) -> HarnessTask {
    task(index, title, "Open the named app and wait until its main screen is visible and loading has settled.",
        vec![check(CheckKind::ModelDoneWithEvidence), check(CheckKind::NoErrorText)], 0, false,
        &["open", "visible", "foreground", "loaded", "shown"])
}

fn crud_tasks(start: usize, value: &str) -> Vec<HarnessTask> {
    let edited = format!("{value} Edited");
    let mut create = task(start, &format!("Create: add a new item named exactly {value} and save it"),
        "Use the entry action, fill the form with the exact test value in the main name/title field and plausible values in other required fields, then tap the primary save/create/submit button. Do not press Back before saving.",
        vec![
            check(CheckKind::TypedValueVisible(value.into())),
            check(CheckKind::ScreenTemplateNot("form".into())),
            check(CheckKind::NoErrorText),
        ], 2, true, &["created", "saved", "added", "visible"]);
    create.inputs = vec![("test_value".into(), value.into())];
    create.forbidden_repeats.push("do not tap the entry/add action again after the item is saved".into());
    create.forbidden_repeats.push("do not retype the test value after it is visible off-form".into());
    let mut read = task(start + 1, &format!("Read: find and open the {value} item and verify its details are visible"),
        "Search for or tap the exact test value item and verify its details are visible. Do not create another item.",
        vec![check(CheckKind::DetailVisible(value.into())), check(CheckKind::NoErrorText)],
        1, false, &["found", "visible", "opened", "shown", "details"]);
    read.inputs = vec![("test_value".into(), value.into())];
    read.forbidden_repeats.push("do not create a new item in the read task".into());
    let mut update = task(start + 2, &format!("Update: edit the {value} item to {edited} and save it"),
        "Open the item, edit its main name/title to the exact edited value, then tap the primary save/update/submit button. Do not press Back before saving.",
        vec![
            check(CheckKind::TypedValueVisible(edited.clone())),
            check(CheckKind::ScreenTemplateNot("form".into())),
            check(CheckKind::NoErrorText),
        ], 2, true, &["updated", "edited", "saved", "changed", "visible"]);
    update.inputs = vec![("test_value".into(), value.into()), ("edited_value".into(), edited.clone())];
    update.forbidden_repeats.push("do not save again after the edited value is visible off-form".into());
    let mut delete = task(start + 3, &format!("Delete: delete the {edited} item, confirm any dialog, and verify it is gone"),
        "Open the edited item, tap the destructive delete/remove action, confirm any dialog, then verify the edited value is gone or a deleted/removed success message is shown.",
        vec![
            any_of(CheckKind::TypedValueGone(edited.clone()), "gone"),
            any_of(CheckKind::SuccessText, "gone"),
            any_of(CheckKind::SearchEmpty, "gone"),
            check(CheckKind::NoErrorText),
        ], 2, false, &["deleted", "removed", "gone", "no matching", "not found"]);
    delete.inputs = vec![("edited_value".into(), edited)];
    delete.forbidden_repeats.push("do not repeat search/clear after delete evidence; the checker advances on gone/success evidence".into());
    delete.forbidden_repeats.push("do not delete a different item".into());
    vec![create, read, update, delete]
}

fn broad_feature_tasks(start: usize, known_features: &[String]) -> Vec<HarnessTask> {
    if !known_features.is_empty() {
        return known_features.iter().take(8).enumerate().map(|(i, feature)| {
            let mut t = task(start + i, &format!("Feature: visit and verify {feature}"),
                "Navigate to this known feature/screen using memory labels, exercise one safe action if present, and verify the screen responds without an error. Avoid destructive actions.",
                vec![
                    any_of(CheckKind::ScreenChanged, "responded"),
                    any_of(CheckKind::AssertionPassed, "responded"),
                    any_of(CheckKind::ModelDoneWithEvidence, "responded"),
                    check(CheckKind::NoErrorText),
                ], 1, false, &["visible", "opened", "shown", "responded", "verified"]);
            t.inputs = vec![("feature".into(), feature.clone())];
            t.forbidden_repeats.push("do not use destructive actions while verifying a feature".into());
            t
        }).collect();
    }
    vec![
        task(start, "Explore: inspect the main screen and identify primary navigation",
            "Inspect the current screen, identify primary navigation/entry actions, and report what is visible. Do not use destructive actions.",
            vec![check(CheckKind::ModelDoneWithEvidence), check(CheckKind::NoErrorText)], 0, false,
            &["visible", "shown", "navigation", "screen"]),
        task(start + 1, "Explore: visit each primary navigation area once",
            "Visit primary tabs/menu areas one at a time, verify each screen changes or responds, and return toward the main screen. Avoid destructive actions.",
            vec![
                any_of(CheckKind::ScreenChanged, "responded"),
                any_of(CheckKind::AssertionPassed, "responded"),
                any_of(CheckKind::ModelDoneWithEvidence, "responded"),
                check(CheckKind::NoErrorText),
            ], 1, false, &["visited", "visible", "opened", "shown", "responded"]),
        task(start + 2, "Explore: exercise one safe primary action and verify the result",
            "Use one safe entry/search/toggle/item action, verify the result screen or state, then go back if needed. Avoid destructive actions.",
            vec![
                any_of(CheckKind::ScreenChanged, "responded"),
                any_of(CheckKind::AssertionPassed, "responded"),
                any_of(CheckKind::ModelDoneWithEvidence, "responded"),
                check(CheckKind::NoErrorText),
            ], 1, false, &["verified", "visible", "changed", "responded", "shown"]),
    ]
}

fn generic_task_for(index: usize, part: &str, value: &str) -> HarnessTask {
    let lower = part.to_lowercase();
    let n = normalize_words(part);
    if lower.trim_start().starts_with("open ") || lower.trim_start().starts_with("launch ") || lower.trim_start().starts_with("start ") {
        return open_task(index, part);
    }
    if has_any(&n, &["toggle", "switch", "enable", "disable", "turn on", "turn off"]) {
        return task(index, part, "Change the named toggle/switch once and verify the state or screen responds.",
            vec![
                any_of(CheckKind::StateChanged, "responded"),
                any_of(CheckKind::AssertionPassed, "responded"),
                any_of(CheckKind::ModelDoneWithEvidence, "responded"),
                check(CheckKind::NoErrorText),
            ], 1, false, &["enabled", "disabled", "on", "off", "changed", "visible"]);
    }
    if has_any(&n, &["login", "log in", "sign in", "signin", "sign up", "register"]) {
        return task(index, part, "Fill the form fields with the provided or plausible test values, tap the primary submit button, and verify the next screen or a clear validation message.",
            vec![
                any_of(CheckKind::AuthenticatedMarker, "result"),
                any_of(CheckKind::SuccessText, "result"),
                any_of(CheckKind::ModelDoneWithEvidence, "result"),
                check(CheckKind::NoErrorText),
            ], 1, true, &["signed", "logged", "visible", "welcome", "home", "dashboard", "validation"]);
    }
    if has_any(&n, &["search", "find", "filter"]) {
        return task(index, part, "Use search/filter with the test value or the named query and verify matching results or an empty state.",
            vec![
                any_of(CheckKind::SearchOutcome(value.into()), "searched"),
                any_of(CheckKind::SearchEmpty, "searched"),
                any_of(CheckKind::ModelDoneWithEvidence, "searched"),
                check(CheckKind::NoErrorText),
            ], 1, false, &["found", "visible", "results", "shown", "empty"]);
    }
    if has_any(&n, &["delete", "remove"]) {
        return task(index, part, "Use the destructive action for the named item, confirm any dialog, and verify it is gone or a success message is shown.",
            vec![
                any_of(CheckKind::SuccessText, "gone"),
                any_of(CheckKind::SearchEmpty, "gone"),
                any_of(CheckKind::ModelDoneWithEvidence, "gone"),
                check(CheckKind::NoErrorText),
            ], 1, false, &["deleted", "removed", "gone"]);
    }
    if has_any(&n, &["create", "add", "new note", "new item", "new task", "compose"]) {
        let mut t = task(index, part, "Create the item using the exact test value where a name/title is needed, save/submit it, and verify it is visible off-form.",
            vec![
                check(CheckKind::TypedValueVisible(value.into())),
                check(CheckKind::ScreenTemplateNot("form".into())),
                check(CheckKind::NoErrorText),
            ], 1, true, &["created", "saved", "added", "visible"]);
        t.inputs = vec![("test_value".into(), value.into())];
        return t;
    }
    task(index, part, "Perform this task with real actions and report observed evidence from the resulting screen.",
        vec![check(CheckKind::ModelDoneWithEvidence), check(CheckKind::NoErrorText)], 0, false,
        &["visible", "shown", "opened", "changed", "verified", "done"])
}

/// Plan a goal into sequential generic tasks. Known feature names come from
/// explore/Turso memory when available; otherwise broad goals get generic
/// exploration tasks instead of one giant unverifiable task.
pub fn plan_goal(goal: &str, test_value: &str, known_features: &[String]) -> Vec<HarnessTask> {
    let parts: Vec<&str> = goal.split(';').flat_map(|p| p.split(" then ")).map(|p| p.trim()).filter(|p| !p.is_empty()).collect();
    let mut tasks: Vec<HarnessTask> = Vec::new();
    for part in parts {
        let lower = part.to_lowercase();
        let broad = ["all features", "all the features", "every feature", "all application features", "all app features", "test everything", "explore the app", "explore app"]
            .iter().any(|p| lower.contains(p));
        if let Some(at) = lower.find("crud") {
            let mut prefix = part[..at].trim().trim_end_matches(|c: char| !c.is_alphanumeric()).trim().to_string();
            for suffix in [" and test the", " test the", " and test", " test", " and"] {
                if prefix.to_lowercase().ends_with(suffix) { prefix.truncate(prefix.len() - suffix.len()); break; }
            }
            let prefix = prefix.trim();
            if prefix.len() > 3 { tasks.push(open_task(tasks.len(), prefix)); }
            tasks.extend(crud_tasks(tasks.len(), test_value));
        } else if broad {
            // Keep an "open X" prefix as its own checked task.
            let mut prefix = part.to_string();
            for marker in [" and test", " test all", " and explore", " explore"] {
                if let Some(at) = prefix.to_lowercase().find(marker) { prefix.truncate(at); break; }
            }
            let prefix = prefix.trim().trim_end_matches(|c: char| !c.is_alphanumeric()).trim();
            if prefix.len() > 3 && (prefix.to_lowercase().starts_with("open ") || prefix.to_lowercase().starts_with("launch ")) {
                tasks.push(open_task(tasks.len(), prefix));
            }
            tasks.extend(broad_feature_tasks(tasks.len(), known_features));
        } else {
            tasks.push(generic_task_for(tasks.len(), part, test_value));
        }
    }
    if tasks.is_empty() { tasks.push(generic_task_for(0, goal, test_value)); }
    for (i, t) in tasks.iter_mut().enumerate() {
        t.id = format!("task_{}", i + 1);
        if i > 0 && !t.preconditions.iter().any(|p| p == "previous task passed") {
            t.preconditions = vec!["previous task passed".into()];
        }
    }
    tasks
}

// ---------- harness state ----------

#[derive(Clone, Debug)]
pub struct Harness {
    pub goal: String,
    pub test_value: String,
    pub tasks: Vec<HarnessTask>,
    pub active: usize,
    pub ledger: Vec<LedgerEntry>,
    pub typed_all: Vec<String>,
    pub roles_done: Vec<ActionRole>,
    pub assertion_passes: usize,
    pub assertion_failures: usize,
    pub blocked_repeats: usize,
    pub last_observation: Option<Observation>,
    pub last_action_result: String,
    pub known_screen: String,
    baseline_count: Option<i64>,
    baseline_fingerprint: String,
    baseline_template: String,
    pending: Option<PendingAction>,
    unsaved_back: bool,
}

impl Harness {
    pub fn new(goal: impl Into<String>, test_value: impl Into<String>, tasks: Vec<HarnessTask>) -> Self {
        let mut h = Self {
            goal: goal.into(), test_value: test_value.into(), tasks, active: 0, ledger: vec![],
            typed_all: vec![], roles_done: vec![], assertion_passes: 0, assertion_failures: 0,
            blocked_repeats: 0, last_observation: None, last_action_result: "no action yet".into(),
            known_screen: String::new(), baseline_count: None, baseline_fingerprint: String::new(),
            baseline_template: String::new(), pending: None, unsaved_back: false,
        };
        h.activate_first_pending();
        h
    }
    fn activate_first_pending(&mut self) {
        if let Some(i) = self.tasks.iter().position(|t| t.status == TaskStatus::Pending) {
            self.active = i;
            self.tasks[i].status = TaskStatus::Active;
        } else if !self.tasks.is_empty() {
            self.active = self.tasks.len() - 1;
        }
    }
    pub fn active_task(&self) -> Option<&HarnessTask> { self.tasks.get(self.active) }
    pub fn all_passed(&self) -> bool { !self.tasks.is_empty() && self.tasks.iter().all(|t| t.status == TaskStatus::Passed) }
    pub fn checklist_text(&self) -> String {
        // One concise line per task: console/panel summary, not a dump.
        // Full check detail lives in panel_json / report JSON.
        self.tasks.iter().enumerate().map(|(i, t)| {
            let pending = t.pending_checks();
            format!("{} {}/{} {} [{}] steps {}/{} pending={}",
                t.status.mark(), i + 1, self.tasks.len(), t.title, t.status.as_str(),
                t.steps_used, t.max_steps,
                if pending.is_empty() { "none".into() } else { pending.join(", ") })
        }).collect::<Vec<_>>().join("\n")
    }
    /// Compact structured checklist for the serve sidebar: task rows with
    /// status/steps and check chips, no raw ledger dump by default.
    pub fn panel_json(&self) -> String {
        let tasks = self.tasks.iter().enumerate().map(|(i, t)| {
            let checks = t.success_checks.iter().map(|c| format!(
                "{{\"label\":{},\"passed\":{},\"group\":{}}}",
                crate::ai_http::json_string(&c.kind.describe()), c.passed,
                crate::ai_http::json_string(&c.group))).collect::<Vec<_>>().join(",");
            format!("{{\"n\":{},\"title\":{},\"status\":{},\"steps_used\":{},\"max_steps\":{},\"checks\":[{}],\"evidence\":{}}}",
                i + 1, crate::ai_http::json_string(&t.title), crate::ai_http::json_string(t.status.as_str()),
                t.steps_used, t.max_steps, checks,
                crate::ai_http::json_string(&t.evidence.join("; ")))
        }).collect::<Vec<_>>().join(",");
        format!("{{\"goal\":{},\"active\":{},\"tasks\":[{}]}}",
            crate::ai_http::json_string(&self.goal), self.active + 1, tasks)
    }
    pub fn panel_text(&self) -> String {
        let mut out = format!("Harness goal: {}\n{}", self.goal, self.checklist_text());
        if let Some(entry) = self.ledger.last() {
            if !entry.events.is_empty() {
                out.push_str(&format!("\nLast events: {}", entry.events.join("; ")));
            }
        }
        if !self.ledger.is_empty() {
            out.push_str("\nLedger last steps:");
            for entry in self.ledger.iter().rev().take(3).rev() {
                let line = entry.line();
                out.push_str(&format!("\n{}", line.chars().take(260).collect::<String>()));
            }
        }
        out
    }
    fn add_evidence(&mut self, evidence: &str) {
        if let Some(task) = self.tasks.get_mut(self.active) {
            if !task.evidence.iter().any(|e| e == evidence) { task.evidence.push(evidence.to_string()); }
        }
    }
    fn pass_active(&mut self, evidence: &str) -> String {
        let idx = self.active;
        if let Some(task) = self.tasks.get_mut(idx) {
            task.status = TaskStatus::Passed;
            if !task.evidence.iter().any(|e| e == evidence) { task.evidence.push(evidence.to_string()); }
            for check in task.success_checks.iter_mut() {
                if check.kind == CheckKind::ModelDoneWithEvidence && !check.passed {
                    check.passed = true;
                    check.evidence = evidence.to_string();
                }
            }
        }
        self.last_action_result = format!("task {}/{} passed: {evidence}", idx + 1, self.tasks.len());
        self.roles_done.clear();
        self.assertion_passes = 0;
        self.assertion_failures = 0;
        self.blocked_repeats = 0;
        self.unsaved_back = false;
        self.baseline_count = self.last_observation.as_ref().and_then(|o| o.count);
        self.baseline_fingerprint = self.last_observation.as_ref().map(|o| o.fingerprint.clone()).unwrap_or_default();
        self.baseline_template = self.last_observation.as_ref().map(|o| o.template.clone()).unwrap_or_default();
        self.activate_first_pending();
        evidence.to_string()
    }
    pub fn mark_passed_external(&mut self, evidence: &str) -> String { self.pass_active(evidence) }
    pub fn fail_active(&mut self, reason: &str, blocked: bool) {
        if let Some(task) = self.tasks.get_mut(self.active) {
            task.status = if blocked { TaskStatus::Blocked } else { TaskStatus::Failed };
            task.evidence.push(reason.to_string());
        }
        self.last_action_result = reason.to_string();
    }
    fn target_values(&self) -> Vec<String> {
        let mut values = vec![self.test_value.clone(), format!("{} Edited", self.test_value)];
        if let Some(task) = self.active_task() {
            for (_, v) in &task.inputs { if !values.contains(v) { values.push(v.clone()); } }
        }
        values
    }
    fn evaluate_checks(&mut self, obs: &Observation) -> Vec<String> {
        let mut results = Vec::new();
        let typed_all = self.typed_all.clone();
        let roles = self.roles_done.clone();
        let baseline_fp = self.baseline_fingerprint.clone();
        let baseline_template = self.baseline_template.clone();
        let baseline_count = self.baseline_count;
        let assertion_passes = self.assertion_passes;
        let pending_before = self.pending.as_ref().map(|p| (p.before.kind, p.before.template.clone(), p.before.fingerprint.clone(), p.typed.clone()));
        let transient_norm = normalize_words(&obs.transient_text);
        let Some(task) = self.tasks.get_mut(self.active) else { return results };
        for check in task.success_checks.iter_mut() {
            if check.passed { continue; }
            let (passed, evidence) = match &check.kind {
                CheckKind::TextVisible(v) => (obs.contains(v), format!("text {v:?} visible on {}", obs.kind.as_str())),
                CheckKind::TextGone(v) => (!obs.contains(v), format!("text {v:?} absent on {}", obs.kind.as_str())),
                CheckKind::TypedValueVisible(v) => {
                    // Outcome proof: the exact typed value is visible
                    // outside an input/editor/form context. No submit-role
                    // classification is required; a mislabelled button
                    // cannot block a visibly created/updated item. While
                    // the form is unchanged this stays false.
                    let typed = typed_all.iter().any(|x| normalize_words(x).contains(&normalize_words(v)));
                    (typed && obs.contains(v) && obs.kind != ScreenKind::Form,
                     format!("value_visible_outside_input typed {v:?} visible screen={} template={}", obs.kind.as_str(), obs.template))
                }
                CheckKind::TypedValueGone(v) => (!obs.contains(v), format!("typed {v:?} absent screen={}", obs.kind.as_str())),
                CheckKind::ScreenChanged => {
                    (!baseline_fp.is_empty() && obs.fingerprint != baseline_fp,
                     format!("fingerprint {} -> {}", &baseline_fp[..8.min(baseline_fp.len())], &obs.fingerprint[..8.min(obs.fingerprint.len())]))
                }
                CheckKind::ScreenTemplateIs(v) => {
                    (obs.kind.as_str() == v || &obs.template == v, format!("screen={} template={}", obs.kind.as_str(), obs.template))
                }
                CheckKind::ScreenTemplateNot(v) => {
                    (obs.kind.as_str() != v && &obs.template != v, format!("screen={} template={} not {v}", obs.kind.as_str(), obs.template))
                }
                CheckKind::DialogOpen => (obs.kind == ScreenKind::Dialog, "dialog visible".into()),
                CheckKind::DialogClosed => (obs.kind != ScreenKind::Dialog, format!("screen={} not dialog", obs.kind.as_str())),
                CheckKind::AssertionPassed => (assertion_passes > 0, format!("assertion_passes={assertion_passes}")),
                CheckKind::NoErrorText => {
                    let error = has_any(&obs.normalized, &["error", "failed", "failure", "invalid", "is required", "please enter", "could not", "cannot", "went wrong", "try again"]);
                    // A validation hint on a form is feedback, not a task
                    // failure by itself; it only blocks passing while shown
                    // with a required/invalid message, final or transient.
                    let blocking = has_any(&obs.normalized, &["is required", "invalid", "could not", "went wrong"])
                        || has_any(&transient_norm, &["is required", "invalid", "could not", "went wrong", "error", "failed"]);
                    (!blocking, if error { "error/validation text present".into() } else { "no error text".into() })
                }
                CheckKind::ActionPerformed(role) => (true, format!("demoted role hint only, not proof: role={} roles_hint={:?}", role.as_str(), roles.iter().map(|r| r.as_str()).collect::<Vec<_>>())),
                CheckKind::CountIncreased => {
                    match (baseline_count, obs.count) {
                        (Some(base), Some(now)) => (now > base, format!("count {base} -> {now}")),
                        _ => (false, "count unknown".into()),
                    }
                }
                CheckKind::CountDecreased => {
                    match (baseline_count, obs.count) {
                        (Some(base), Some(now)) => (now < base, format!("count {base} -> {now}")),
                        _ => (false, "count unknown".into()),
                    }
                }
                CheckKind::DetailVisible(v) => {
                    // Outcome: value visible outside an editor plus
                    // structural detail evidence. A list/search row or a
                    // form field alone never passes; a misclassified
                    // coarse kind cannot block strong label/value proof.
                    let transitioned = pending_before.as_ref().is_some_and(|(kind, template, _, _)| {
                        matches!(kind, ScreenKind::List | ScreenKind::SearchEmpty) && *template != obs.template
                    });
                    let detail_like = obs.kind == ScreenKind::Detail
                        || (obs.detail_score >= 5 && obs.detail_pairs.len() >= 2)
                        || (transitioned && obs.detail_pairs.len() >= 2
                            && !matches!(obs.kind, ScreenKind::Form | ScreenKind::SearchEmpty));
                    let blocked_context = matches!(obs.kind, ScreenKind::Form | ScreenKind::SearchEmpty)
                        || (obs.kind == ScreenKind::List && obs.detail_score < 5);
                    (obs.contains(v) && detail_like && !blocked_context,
                     format!("detail outcome {v:?} visible screen={} detail_score={} pairs={:?} signals={:?} transitioned={transitioned}",
                        obs.kind.as_str(), obs.detail_score, obs.detail_pairs, obs.detail_signals))
                }
                CheckKind::SuccessText => {
                    // Final or transient (storyboard/OCR intermediate)
                    // success wording counts: a toast that already
                    // disappeared is still outcome evidence.
                    let words = ["deleted", "removed", "created", "saved", "added", "updated", "success", "successful", "done", "completed"];
                    let final_ok = has_any(&obs.normalized, &words);
                    let transient_ok = has_any(&transient_norm, &words);
                    (final_ok || transient_ok,
                     if transient_ok && !final_ok { format!("transient success text {:?}", obs.transient_text.chars().take(120).collect::<String>()) }
                     else { "success text visible".into() })
                }
                CheckKind::AuthenticatedMarker => {
                    let marker = has_any(&obs.normalized, &["welcome", "dashboard", "home", "profile", "account", "logout", "log out", "sign out", "my account"]);
                    let login_form = obs.kind == ScreenKind::Form && has_phrase(&obs.normalized, "password");
                    (marker && !login_form && obs.kind != ScreenKind::Form,
                     format!("authenticated marker screen={} login_form={login_form}", obs.kind.as_str()))
                }
                CheckKind::StateChanged => {
                    // Outcome after an action: fingerprint moved and a
                    // state word/count is observable. Navigation alone
                    // (no pending action) cannot pass a toggle.
                    let acted = pending_before.as_ref().is_some_and(|(_, _, fp, _)| *fp != obs.fingerprint);
                    let state_word = has_any(&obs.normalized, &["on", "off", "enabled", "disabled", "checked", "unchecked", "yes", "no", "active", "inactive"]);
                    (acted && (state_word || obs.count != baseline_count),
                     format!("state outcome acted={acted} state_word={state_word} screen={}", obs.kind.as_str()))
                }
                CheckKind::SearchOutcome(v) => {
                    let acted = pending_before.is_some();
                    let empty = obs.kind == ScreenKind::SearchEmpty;
                    (acted && (obs.contains(v) || empty),
                     format!("search outcome acted={acted} value_visible={} empty={empty} screen={}", obs.contains(v), obs.kind.as_str()))
                }
                CheckKind::SearchEmpty => (obs.kind == ScreenKind::SearchEmpty, "search-empty screen".into()),
                CheckKind::ModelDoneWithEvidence => (false, "waiting for model done with evidence or deterministic checks".into()),
            };
            if passed {
                check.passed = true;
                check.evidence = evidence.clone();
                results.push(format!("check passed {}: {}", check.describe(), evidence));
            }
            let _ = baseline_template;
        }
        results
    }
    /// Generic host events from before/after observations plus storyboard
    /// transient evidence. No app vocabulary: template/dialog/loading/
    /// error/value visibility and text appear/disappear only.
    fn derive_events(&self, before: Option<&Observation>, obs: &Observation) -> Vec<String> {
        let mut events: Vec<String> = obs.events.clone();
        let push = |event: String, events: &mut Vec<String>| {
            if !events.iter().any(|e| e == &event) { events.push(event); }
        };
        if let Some(before) = before {
            if before.template != obs.template {
                push(format!("template_changed {}({}) -> {}({})", before.kind.as_str(), before.template, obs.kind.as_str(), obs.template), &mut events);
            }
            let (added, removed) = meaningful_text_diff(&before.normalized, &obs.normalized);
            if !added.is_empty() { push(format!("text_appeared added={added:?}"), &mut events); }
            if !removed.is_empty() { push(format!("text_disappeared removed={removed:?}"), &mut events); }
            if before.kind != ScreenKind::Dialog && obs.kind == ScreenKind::Dialog { push("dialog_opened".into(), &mut events); }
            if before.kind == ScreenKind::Dialog && obs.kind != ScreenKind::Dialog { push("dialog_closed".into(), &mut events); }
            let loading = |o: &Observation| has_any(&o.normalized, &["loading", "please wait", "fetching", "syncing", "refreshing", "connecting", "initializing", "preparing", "just a moment"]);
            if !loading(before) && loading(obs) { push("loading_started".into(), &mut events); }
            if loading(before) && !loading(obs) { push("loading_finished".into(), &mut events); }
            if before.fingerprint == obs.fingerprint && obs.transient_text.trim().is_empty() {
                push("no_change".into(), &mut events);
            }
        }
        if !obs.transient_text.trim().is_empty() {
            push(format!("transient_text {:?}", obs.transient_text.chars().take(160).collect::<String>()), &mut events);
        }
        if has_any(&obs.normalized, &["error", "failed", "invalid", "could not", "went wrong"])
            || has_any(&normalize_words(&obs.transient_text), &["error", "failed", "invalid", "could not", "went wrong"]) {
            push("error_text".into(), &mut events);
        }
        for value in self.target_values() {
            if obs.contains(&value) && obs.kind != ScreenKind::Form
                && self.typed_all.iter().any(|x| normalize_words(x).contains(&normalize_words(&value))) {
                push(format!("value_visible_outside_input {value:?} screen={}", obs.kind.as_str()), &mut events);
            }
        }
        events.truncate(12);
        events
    }
    /// Observe a stable capture. Finalizes the pending ledger entry, runs
    /// deterministic checks for the active task only, and advances the
    /// sequential gate when every required check group passes.
    pub fn observe(&mut self, obs: Observation) -> ObserveOutcome {
        let mut outcome = ObserveOutcome::default();
        if self.baseline_fingerprint.is_empty() {
            self.baseline_fingerprint = obs.fingerprint.clone();
            self.baseline_template = obs.template.clone();
            self.baseline_count = obs.count;
        }
        // Unsaved Back resolution: destination decides.
        if self.pending.as_ref().is_some_and(|p| p.back_after_typing) {
            if obs.kind == ScreenKind::Form {
                outcome.notes.push("back after typing only closed the keyboard (form still showing); typed evidence kept".into());
                self.unsaved_back = false;
            } else if matches!(obs.kind, ScreenKind::List | ScreenKind::Detail | ScreenKind::SearchEmpty) {
                outcome.notes.push(format!("back after typing closed the form without saving (destination screen={}); typed evidence for this task discarded, refill required", obs.kind.as_str()));
                self.unsaved_back = true;
                // Discard this task's typed values so checks cannot pass on
                // stale evidence; earlier tasks keep theirs in the ledger.
                let task_inputs: Vec<String> = self.active_task().map(|t| t.inputs.iter().map(|(_, v)| v.clone()).collect()).unwrap_or_default();
                self.typed_all.retain(|v| !task_inputs.iter().any(|input| normalize_words(v).contains(&normalize_words(input))));
                self.roles_done.retain(|r| *r != ActionRole::PrimarySubmit);
                if let Some(task) = self.tasks.get_mut(self.active) {
                    for check in task.success_checks.iter_mut() {
                        if matches!(check.kind, CheckKind::TypedValueVisible(_)) {
                            check.passed = false;
                            check.evidence.clear();
                        }
                    }
                }
            }
        }
        // Infer primary submit from a form -> off-form transition with a
        // typed target visible: the save happened even if its label was
        // missed by tree/OCR.
        if let Some(pending) = &self.pending {
            if pending.before.kind == ScreenKind::Form && obs.kind != ScreenKind::Form {
                let target_visible = self.target_values().iter().any(|v| obs.contains(v)
                    && self.typed_all.iter().any(|x| normalize_words(x).contains(&normalize_words(v))));
                if target_visible && !self.roles_done.contains(&ActionRole::PrimarySubmit) {
                    self.roles_done.push(ActionRole::PrimarySubmit);
                    outcome.notes.push(format!("outcome transition form -> {} with typed value visible outside input (role hint only, not proof)", obs.kind.as_str()));
                }
            }
        }
        let before_obs = self.pending.as_ref().map(|p| p.before.clone()).or_else(|| self.last_observation.clone());
        let events = self.derive_events(before_obs.as_ref(), &obs);
        if !events.is_empty() {
            outcome.notes.push(format!("events: {}", events.join("; ")));
        }
        outcome.check_results = self.evaluate_checks(&obs);
        for result in &outcome.check_results { self.add_evidence(result); }
        let satisfied = self.active_task().is_some_and(|t| t.status == TaskStatus::Active && t.checks_satisfied());
        // Finalize ledger for the pending action.
        if let Some(pending) = self.pending.take() {
            let diff = text_diff_summary(&pending.before.normalized, &obs.normalized);
            let mut evidence_added = outcome.check_results.clone();
            evidence_added.extend(outcome.notes.clone());
            let meaningful_event = events.iter().any(|e| e != "no_change");
            let progress = if satisfied { "passed" }
                else if !outcome.check_results.is_empty() || meaningful_event || pending.before.fingerprint != obs.fingerprint { "progress" }
                else { "no_progress" };
            let entry = LedgerEntry {
                step: pending.step, task_id: pending.task_id.clone(),
                before_fingerprint: pending.before.fingerprint.clone(), before_template: pending.before.template.clone(),
                after_fingerprint: obs.fingerprint.clone(), after_template: obs.template.clone(),
                action: pending.action.clone(), labels: pending.labels.clone(), typed: pending.typed.clone(),
                roles: pending.roles.iter().map(|r| r.as_str().to_string()).collect(),
                diff, evidence_added, check_results: outcome.check_results.clone(), events: events.clone(), progress: progress.into(),
            };
            self.last_action_result = format!("step {} {} -> {} progress={} diff={}", entry.step, entry.before_template, entry.after_template, entry.progress, entry.diff);
            self.ledger.push(entry.clone());
            outcome.ledger = Some(entry);
        }
        self.last_observation = Some(obs);
        if satisfied {
            // Checker before budget: final outcome evidence passes even
            // when steps_used already exceeded max_steps (budget grace).
            let (steps_used, max_steps) = self.active_task().map(|t| (t.steps_used, t.max_steps)).unwrap_or((0, 0));
            outcome.budget_grace = steps_used > max_steps;
            let evidence = format!("checker: task {}/{} {} outcome checks satisfied [{}]{}",
                self.active + 1, self.tasks.len(),
                self.active_task().map(|t| t.title.clone()).unwrap_or_default(),
                self.active_task().map(|t| t.check_lines().join("; ")).unwrap_or_default(),
                if outcome.budget_grace { format!("; budget grace: outcome evidence at steps {steps_used}/{max_steps}, checker ran before budget block") } else { String::new() });
            outcome.passed_evidence = Some(self.pass_active(&evidence));
        }
        outcome
    }
    pub fn record_action(&mut self, step: usize, action_summary: &str, evidence: &ActionEvidence, before: &Observation, height: f32) -> Vec<String> {
        let mut notes = Vec::new();
        let targets = self.target_values();
        let mut roles: Vec<ActionRole> = Vec::new();
        for tap in &evidence.taps {
            let target_visible = targets.iter().any(|v| has_phrase(&normalize_words(&tap.label), v));
            let role = action_role(&tap.label, before.kind, tap.y, height, tap.after_typing, target_visible);
            if role != ActionRole::Other && !roles.contains(&role) { roles.push(role); }
            if role != ActionRole::Other && !self.roles_done.contains(&role) { self.roles_done.push(role); }
            notes.push(format!("tap {:?} role={}", tap.label, role.as_str()));
        }
        if evidence.back_pressed && !roles.contains(&ActionRole::Back) {
            roles.push(ActionRole::Back);
            if !self.roles_done.contains(&ActionRole::Back) { self.roles_done.push(ActionRole::Back); }
        }
        for value in &evidence.typed {
            if !self.typed_all.contains(value) { self.typed_all.push(value.clone()); }
            notes.push(format!("typed={value:?}"));
            // Typing a target value into a search field is a search action.
            if targets.iter().any(|v| normalize_words(value).contains(&normalize_words(v)))
                && (before.kind == ScreenKind::List || has_phrase(&before.normalized, "search")) {
                if !roles.contains(&ActionRole::Search) { roles.push(ActionRole::Search); }
                if !self.roles_done.contains(&ActionRole::Search) { self.roles_done.push(ActionRole::Search); }
            }
        }
        if let Some(task) = self.tasks.get_mut(self.active) { task.steps_used += 1; }
        self.pending = Some(PendingAction {
            step, task_id: self.active_task().map(|t| t.id.clone()).unwrap_or_default(),
            action: action_summary.to_string(), signature: evidence.signature.clone(),
            labels: evidence.taps.iter().map(|t| t.label.clone()).filter(|l| !l.trim().is_empty()).collect(),
            typed: evidence.typed.clone(), roles, before: before.clone(),
            back_after_typing: evidence.back_after_typing,
        });
        notes
    }
    pub fn record_assertion(&mut self, kind: &str, text: &str, passed: bool, obs: &Observation) -> String {
        if passed {
            self.assertion_passes += 1;
            let note = format!("{kind} passed: {text:?} screen={} evidence=tree/ocr assertion_passes={}", obs.kind.as_str(), self.assertion_passes);
            self.add_evidence(&note);
            note
        } else {
            self.assertion_failures += 1;
            format!("{kind} failed: {text:?} screen={} evidence=tree/ocr assertion_failures={}/3; continue with a different action", obs.kind.as_str(), self.assertion_failures)
        }
    }
    /// Loop breaker: same action on same screen with no new evidence, entry
    /// repeat after typed+submit evidence, and search/clear cycles after
    /// destructive evidence are blocked before execution.
    pub fn check_action(&self, evidence: &ActionEvidence, obs: &Observation, height: f32) -> Option<String> {
        let targets = self.target_values();
        let roles: Vec<ActionRole> = evidence.taps.iter().map(|tap| {
            let target_visible = targets.iter().any(|v| has_phrase(&normalize_words(&tap.label), v));
            action_role(&tap.label, obs.kind, tap.y, height, tap.after_typing, target_visible)
        }).collect();
        let typed_target = self.typed_all.iter().any(|v| targets.iter().any(|t| normalize_words(v).contains(&normalize_words(t))));
        let value_off_form = self.last_observation.as_ref().is_some_and(|o| {
            o.kind != ScreenKind::Form && targets.iter().any(|t| o.contains(t))
        });
        if roles.contains(&ActionRole::Entry) && typed_target && (self.roles_done.contains(&ActionRole::PrimarySubmit) || value_off_form) {
            return Some("blocked repeated entry/add tap: test value already typed and visible off-form or submit hint seen; verify the outcome instead of creating another item".into());
        }
        if self.roles_done.contains(&ActionRole::Destructive)
            && (roles.contains(&ActionRole::Search) || evidence.typed.iter().any(|v| targets.iter().any(|t| normalize_words(v).contains(&normalize_words(t)))))
            && self.ledger.iter().rev().take(6).filter(|e| e.progress == "no_progress").count() >= 2 {
            return Some("blocked repeated search/clear cycle after destructive action with no new evidence; checker evidence is gone/success or the task is blocked".into());
        }
        let repeats = self.ledger.iter().filter(|e| {
            e.task_id == self.active_task().map(|t| t.id.as_str()).unwrap_or("")
                && e.before_fingerprint == obs.fingerprint
                && e.progress == "no_progress"
        }).count();
        let same_signature = self.pending.as_ref().is_some_and(|p| p.signature == evidence.signature)
            || self.ledger.iter().any(|e| e.action == evidence.signature && e.before_fingerprint == obs.fingerprint && e.progress == "no_progress");
        if same_signature || repeats >= 2 {
            return Some(format!("blocked repeated action on same screen with no new evidence (signature={:?} screen={} no_progress_repeats={repeats}); choose a different action or done with evidence",
                evidence.signature, obs.kind.as_str()));
        }
        None
    }
    pub fn validate_done(&mut self, summary: &str, actions: usize, typed: bool) -> Result<String, String> {
        let Some(task) = self.active_task().cloned() else { return Err("no active task".into()) };
        let s = summary.to_lowercase();
        for weak in ["can be tested", "could be tested", "can be done", "not tested", "not yet", "unable", "should work", "task complete"] {
            if s.contains(weak) && !task.evidence_words.is_empty() {
                return Err(format!("summary says {weak:?} instead of reporting observed evidence; actually perform the task, then report what you saw"));
            }
        }
        if actions < task.min_actions {
            return Err(format!("only {actions} action(s) performed; this task needs at least {} real actions before done", task.min_actions));
        }
        if task.requires_type && !typed {
            return Err("no text was typed; this task requires entering data before done".into());
        }
        if !task.evidence_words.is_empty() && !task.evidence_words.iter().any(|e| s.contains(e.as_str())) {
            return Err(format!("summary must state observed evidence (one of: {})", task.evidence_words.join(", ")));
        }
        // Deterministic checks other than model-done must already pass.
        let pending: Vec<String> = task.pending_checks().into_iter()
            .filter(|p| !p.contains("model_done_with_evidence")).collect();
        if !pending.is_empty() {
            return Err(format!("checker checks still pending: {}; perform the task until the host checker sees evidence", pending.join(", ")));
        }
        Ok(self.pass_active(&format!("model done with evidence: {summary}")))
    }
    pub fn context_packet(&self, screen_summary: &str) -> String {
        // Compact packet: checklist summary, active task detail, last few
        // ledger entries and storyboard events. No raw harness dump; the
        // full structured state lives in panel/report JSON.
        let active = self.active_task();
        let previous: Vec<String> = self.tasks.iter().enumerate()
            .filter(|(_, t)| t.status == TaskStatus::Passed)
            .map(|(i, t)| format!("  {}. {} PASSED: {}", i + 1, t.title,
                t.evidence.last().map(|e| e.chars().take(180).collect::<String>()).unwrap_or_else(|| "checked".into())))
            .collect();
        let done_in_task: Vec<String> = self.ledger.iter()
            .filter(|e| Some(e.task_id.as_str()) == active.map(|t| t.id.as_str()))
            .rev().take(6).collect::<Vec<_>>().into_iter().rev()
            .map(|e| e.line().chars().take(280).collect::<String>()).collect();
        let last_events: Vec<String> = self.ledger.last().map(|e| e.events.clone())
            .unwrap_or_else(|| self.last_observation.as_ref().map(|o| o.events.clone()).unwrap_or_default());
        let mut out = format!("GOAL: {}\nTASK CHECKLIST:\n{}\n", self.goal, self.checklist_text());
        if let Some(task) = active {
            out.push_str(&format!(
                "ACTIVE TASK {}/{} [{}]: {}\nINSTRUCTIONS: {}\nINPUTS: {:?}\nCHECKS:\n{}\nPENDING CHECKS: {:?}\nFORBIDDEN REPEATS: {:?}\n",
                self.active + 1, self.tasks.len(), task.status.as_str(), task.title, task.instructions,
                task.inputs,
                task.check_lines().iter().map(|l| format!("  {l}")).collect::<Vec<_>>().join("\n"),
                task.pending_checks(), task.forbidden_repeats));
            if self.unsaved_back {
                out.push_str("STATE: the form closed without saving after Back; refill the exact inputs and submit without pressing Back.\n");
            }
        }
        out.push_str(&format!(
            "PREVIOUS PASSED TASKS:\n{}\nDONE IN ACTIVE TASK (last ledger entries):\n{}\nSTORYBOARD EVENTS: {}\nTYPED VALUES: {:?}\nROLES HINT (not proof): {:?}\nLAST ACTION RESULT: {}\nKNOWN SCREEN MEMORY: {}\nCURRENT SCREEN: {}\nNEXT ACTION: choose exactly one JSON tool call for the active task only. Coordinates are final-frame original pixels; a storyboard image, when attached, is evidence only - never tap storyboard coordinates. Do not work on later tasks. Do not repeat completed substeps.\n",
            if previous.is_empty() { "  none".into() } else { previous.join("\n") },
            if done_in_task.is_empty() { "  none yet".into() } else { done_in_task.join("\n") },
            if last_events.is_empty() { "none".into() } else { last_events.join("; ") },
            self.typed_all,
            self.roles_done.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
            self.last_action_result.chars().take(300).collect::<String>(),
            if self.known_screen.is_empty() { "none".into() } else { self.known_screen.chars().take(400).collect::<String>() },
            screen_summary));
        out
    }
    pub fn to_json(&self) -> String {
        let tasks = self.tasks.iter().map(|t| {
            let checks = t.success_checks.iter().map(|c| format!(
                "{{\"check\":{},\"group\":{},\"passed\":{},\"evidence\":{}}}",
                crate::ai_http::json_string(&c.kind.describe()), crate::ai_http::json_string(&c.group), c.passed,
                crate::ai_http::json_string(&c.evidence))).collect::<Vec<_>>().join(",");
            let inputs = t.inputs.iter().map(|(k, v)| format!("{}:{}", crate::ai_http::json_string(k), crate::ai_http::json_string(v))).collect::<Vec<_>>().join(",");
            let evidence = t.evidence.iter().map(|e| crate::ai_http::json_string(e)).collect::<Vec<_>>().join(",");
            format!("{{\"id\":{},\"title\":{},\"status\":{},\"instructions\":{},\"inputs\":{{{}}},\"preconditions\":[{}],\"success_checks\":[{}],\"forbidden_repeats\":[{}],\"max_steps\":{},\"steps_used\":{},\"evidence\":[{}]}}",
                crate::ai_http::json_string(&t.id), crate::ai_http::json_string(&t.title), crate::ai_http::json_string(t.status.as_str()),
                crate::ai_http::json_string(&t.instructions), inputs,
                t.preconditions.iter().map(|p| crate::ai_http::json_string(p)).collect::<Vec<_>>().join(","),
                checks,
                t.forbidden_repeats.iter().map(|p| crate::ai_http::json_string(p)).collect::<Vec<_>>().join(","),
                t.max_steps, t.steps_used, evidence)
        }).collect::<Vec<_>>().join(",");
        let ledger = self.ledger.iter().map(|e| format!(
            "{{\"step\":{},\"task_id\":{},\"before_fingerprint\":{},\"before_template\":{},\"after_fingerprint\":{},\"after_template\":{},\"action\":{},\"labels\":[{}],\"typed\":[{}],\"roles_hint\":[{}],\"diff\":{},\"events\":[{}],\"evidence_added\":[{}],\"check_results\":[{}],\"progress\":{}}}",
            e.step, crate::ai_http::json_string(&e.task_id), crate::ai_http::json_string(&e.before_fingerprint),
            crate::ai_http::json_string(&e.before_template), crate::ai_http::json_string(&e.after_fingerprint),
            crate::ai_http::json_string(&e.after_template), crate::ai_http::json_string(&e.action),
            e.labels.iter().map(|x| crate::ai_http::json_string(x)).collect::<Vec<_>>().join(","),
            e.typed.iter().map(|x| crate::ai_http::json_string(x)).collect::<Vec<_>>().join(","),
            e.roles.iter().map(|x| crate::ai_http::json_string(x)).collect::<Vec<_>>().join(","),
            crate::ai_http::json_string(&e.diff),
            e.events.iter().map(|x| crate::ai_http::json_string(x)).collect::<Vec<_>>().join(","),
            e.evidence_added.iter().map(|x| crate::ai_http::json_string(x)).collect::<Vec<_>>().join(","),
            e.check_results.iter().map(|x| crate::ai_http::json_string(x)).collect::<Vec<_>>().join(","),
            crate::ai_http::json_string(&e.progress))).collect::<Vec<_>>().join(",");
        format!("{{\"goal\":{},\"test_value\":{},\"active_task\":{},\"tasks\":[{}],\"ledger\":[{}]}}",
            crate::ai_http::json_string(&self.goal), crate::ai_http::json_string(&self.test_value),
            self.active + 1, tasks, ledger)
    }
}

fn meaningful_word(word: &str) -> bool {
    // Pure numbers, clock/RAM/cache/status fragments flap every capture
    // and are not checker evidence. Alphanumeric ids with letters stay.
    if word.chars().all(|c| c.is_ascii_digit() || c == '.') { return false; }
    if matches!(word, "ram" | "cache" | "mb" | "gb" | "kb" | "battery" | "charging" | "am" | "pm") { return false; }
    if ["mb", "gb", "kb", "tb"].iter().any(|u| word.strip_suffix(u).is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit() || c == '.'))) { return false; }
    word.chars().any(|c| c.is_ascii_alphabetic())
}
pub fn meaningful_text_diff(before: &str, after: &str) -> (Vec<String>, Vec<String>) {
    let before_set: BTreeSet<&str> = before.split_whitespace().filter(|w| meaningful_word(w)).collect();
    let after_set: BTreeSet<&str> = after.split_whitespace().filter(|w| meaningful_word(w)).collect();
    (after_set.difference(&before_set).take(12).map(|s| s.to_string()).collect(),
     before_set.difference(&after_set).take(12).map(|s| s.to_string()).collect())
}
fn text_diff_summary(before: &str, after: &str) -> String {
    let (added, removed) = meaningful_text_diff(before, after);
    if added.is_empty() && removed.is_empty() { "text unchanged".into() }
    else { format!("added={added:?} removed={removed:?}") }
}

// ---------- resume encode/decode ----------

fn hex(s: &str) -> String { s.bytes().map(|b| format!("{b:02x}")).collect() }
fn unhex(s: &str) -> String {
    if s.len() % 2 != 0 { return String::new(); }
    let bytes: Vec<u8> = (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok()).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}
fn hex_list(items: &[String]) -> String { hex(&items.join("\n")) }
fn unhex_list(s: &str) -> Vec<String> {
    let text = unhex(s);
    if text.is_empty() { vec![] } else { text.split('\n').map(|x| x.to_string()).collect() }
}

impl Harness {
    pub fn encode_state(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("goal={}\ntest_value={}\nactive={}\ntyped_all={}\nroles_done={}\nassertion_passes={}\nassertion_failures={}\nblocked_repeats={}\nlast_action_result={}\nknown_screen={}\nbaseline_count={}\nbaseline_fingerprint={}\nbaseline_template={}\nunsaved_back={}\n",
            hex(&self.goal), hex(&self.test_value), self.active, hex_list(&self.typed_all),
            self.roles_done.iter().map(|r| r.as_str()).collect::<Vec<_>>().join(","),
            self.assertion_passes, self.assertion_failures, self.blocked_repeats,
            hex(&self.last_action_result), hex(&self.known_screen),
            self.baseline_count.map(|c| c.to_string()).unwrap_or_default(),
            self.baseline_fingerprint, self.baseline_template, self.unsaved_back as u8));
        out.push_str(&format!("tasks={}\n", self.tasks.len()));
        for (i, t) in self.tasks.iter().enumerate() {
            out.push_str(&format!("task.{i}.id={}\ntask.{i}.title={}\ntask.{i}.status={}\ntask.{i}.instructions={}\ntask.{i}.inputs={}\ntask.{i}.preconditions={}\ntask.{i}.forbidden={}\ntask.{i}.max_steps={}\ntask.{i}.steps_used={}\ntask.{i}.min_actions={}\ntask.{i}.requires_type={}\ntask.{i}.evidence_words={}\ntask.{i}.evidence={}\ntask.{i}.checks={}\n",
                hex(&t.id), hex(&t.title), t.status.as_str(), hex(&t.instructions),
                hex(&t.inputs.iter().map(|(k, v)| format!("{k}\t{v}")).collect::<Vec<_>>().join("\n")),
                hex_list(&t.preconditions), hex_list(&t.forbidden_repeats), t.max_steps, t.steps_used,
                t.min_actions, t.requires_type as u8, hex_list(&t.evidence_words), hex_list(&t.evidence),
                t.success_checks.len()));
            for (j, c) in t.success_checks.iter().enumerate() {
                out.push_str(&format!("task.{i}.check.{j}={}\ntask.{i}.check.{j}.group={}\ntask.{i}.check.{j}.passed={}\ntask.{i}.check.{j}.evidence={}\n",
                    hex(&c.kind.encode()), hex(&c.group), c.passed as u8, hex(&c.evidence)));
            }
        }
        out.push_str(&format!("ledger={}\n", self.ledger.len()));
        for (i, e) in self.ledger.iter().enumerate() {
            out.push_str(&format!("ledger.{i}.step={}\nledger.{i}.task_id={}\nledger.{i}.before_fp={}\nledger.{i}.before_tpl={}\nledger.{i}.after_fp={}\nledger.{i}.after_tpl={}\nledger.{i}.action={}\nledger.{i}.labels={}\nledger.{i}.typed={}\nledger.{i}.roles={}\nledger.{i}.diff={}\nledger.{i}.events={}\nledger.{i}.evidence={}\nledger.{i}.checks={}\nledger.{i}.progress={}\n",
                e.step, hex(&e.task_id), e.before_fingerprint, e.before_template, e.after_fingerprint, e.after_template,
                hex(&e.action), hex_list(&e.labels), hex_list(&e.typed), hex_list(&e.roles), hex(&e.diff), hex_list(&e.events),
                hex_list(&e.evidence_added), hex_list(&e.check_results), e.progress));
        }
        if let Some(p) = &self.pending {
            out.push_str(&format!("pending.step={}\npending.task_id={}\npending.action={}\npending.signature={}\npending.labels={}\npending.typed={}\npending.roles={}\npending.back_after_typing={}\npending.before_text={}\npending.before_tree={}\npending.before_fp={}\n",
                p.step, hex(&p.task_id), hex(&p.action), hex(&p.signature), hex_list(&p.labels), hex_list(&p.typed),
                p.roles.iter().map(|r| r.as_str()).collect::<Vec<_>>().join(","), p.back_after_typing as u8,
                hex(&p.before.text), hex(&p.before.tree), p.before.fingerprint));
        }
        if let Some(o) = &self.last_observation {
            out.push_str(&format!("last.text={}\nlast.tree={}\nlast.fp={}\n", hex(&o.text), hex(&o.tree), o.fingerprint));
        }
        out
    }
    pub fn decode_state(text: &str) -> Option<Self> {
        let get = |k: &str| text.lines().find_map(|l| l.strip_prefix(k)?.strip_prefix('=')).map(|v| v.trim().to_string());
        let goal = unhex(&get("goal")?);
        let test_value = unhex(&get("test_value")?);
        let task_count: usize = get("tasks")?.parse().ok()?;
        let mut tasks = Vec::new();
        for i in 0..task_count {
            let mut t = HarnessTask::new(i, unhex(&get(&format!("task.{i}.title"))?), unhex(&get(&format!("task.{i}.instructions"))?));
            t.id = unhex(&get(&format!("task.{i}.id"))?);
            t.status = TaskStatus::from_str(&get(&format!("task.{i}.status"))?);
            t.inputs = unhex(&get(&format!("task.{i}.inputs"))?).lines()
                .filter_map(|l| l.split_once('\t').map(|(k, v)| (k.to_string(), v.to_string()))).collect();
            t.preconditions = unhex_list(&get(&format!("task.{i}.preconditions"))?);
            t.forbidden_repeats = unhex_list(&get(&format!("task.{i}.forbidden"))?);
            t.max_steps = get(&format!("task.{i}.max_steps"))?.parse().ok()?;
            t.steps_used = get(&format!("task.{i}.steps_used"))?.parse().ok()?;
            t.min_actions = get(&format!("task.{i}.min_actions"))?.parse().ok()?;
            t.requires_type = get(&format!("task.{i}.requires_type"))? == "1";
            t.evidence_words = unhex_list(&get(&format!("task.{i}.evidence_words"))?);
            t.evidence = unhex_list(&get(&format!("task.{i}.evidence"))?);
            let check_count: usize = get(&format!("task.{i}.checks"))?.parse().ok()?;
            t.success_checks = (0..check_count).filter_map(|j| {
                let kind = CheckKind::decode(&unhex(&get(&format!("task.{i}.check.{j}"))?))?;
                Some(SuccessCheck {
                    kind,
                    group: unhex(&get(&format!("task.{i}.check.{j}.group"))?),
                    passed: get(&format!("task.{i}.check.{j}.passed"))? == "1",
                    evidence: unhex(&get(&format!("task.{i}.check.{j}.evidence"))?),
                })
            }).collect();
            tasks.push(t);
        }
        let ledger_count: usize = get("ledger").and_then(|v| v.parse().ok()).unwrap_or(0);
        let mut ledger = Vec::new();
        for i in 0..ledger_count {
            ledger.push(LedgerEntry {
                step: get(&format!("ledger.{i}.step")).and_then(|v| v.parse().ok()).unwrap_or(0),
                task_id: unhex(&get(&format!("ledger.{i}.task_id")).unwrap_or_default()),
                before_fingerprint: get(&format!("ledger.{i}.before_fp")).unwrap_or_default(),
                before_template: get(&format!("ledger.{i}.before_tpl")).unwrap_or_default(),
                after_fingerprint: get(&format!("ledger.{i}.after_fp")).unwrap_or_default(),
                after_template: get(&format!("ledger.{i}.after_tpl")).unwrap_or_default(),
                action: unhex(&get(&format!("ledger.{i}.action")).unwrap_or_default()),
                labels: unhex_list(&get(&format!("ledger.{i}.labels")).unwrap_or_default()),
                typed: unhex_list(&get(&format!("ledger.{i}.typed")).unwrap_or_default()),
                roles: unhex_list(&get(&format!("ledger.{i}.roles")).unwrap_or_default()),
                diff: unhex(&get(&format!("ledger.{i}.diff")).unwrap_or_default()),
                events: unhex_list(&get(&format!("ledger.{i}.events")).unwrap_or_default()),
                evidence_added: unhex_list(&get(&format!("ledger.{i}.evidence")).unwrap_or_default()),
                check_results: unhex_list(&get(&format!("ledger.{i}.checks")).unwrap_or_default()),
                progress: get(&format!("ledger.{i}.progress")).unwrap_or_default(),
            });
        }
        let pending = get("pending.step").and_then(|step| {
            Some(PendingAction {
                step: step.parse().ok()?,
                task_id: unhex(&get("pending.task_id")?),
                action: unhex(&get("pending.action")?),
                signature: unhex(&get("pending.signature")?),
                labels: unhex_list(&get("pending.labels")?),
                typed: unhex_list(&get("pending.typed")?),
                roles: get("pending.roles")?.split(',').filter(|s| !s.is_empty()).map(ActionRole::from_str).collect(),
                back_after_typing: get("pending.back_after_typing")? == "1",
                before: Observation::new(unhex(&get("pending.before_text")?), unhex(&get("pending.before_tree")?), get("pending.before_fp")?),
            })
        });
        let last_observation = get("last.fp").map(|fp| Observation::new(
            unhex(&get("last.text").unwrap_or_default()), unhex(&get("last.tree").unwrap_or_default()), fp));
        Some(Self {
            goal, test_value, tasks,
            active: get("active").and_then(|v| v.parse().ok()).unwrap_or(0),
            ledger,
            typed_all: unhex_list(&get("typed_all").unwrap_or_default()),
            roles_done: get("roles_done").unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(ActionRole::from_str).collect(),
            assertion_passes: get("assertion_passes").and_then(|v| v.parse().ok()).unwrap_or(0),
            assertion_failures: get("assertion_failures").and_then(|v| v.parse().ok()).unwrap_or(0),
            blocked_repeats: get("blocked_repeats").and_then(|v| v.parse().ok()).unwrap_or(0),
            last_observation,
            last_action_result: unhex(&get("last_action_result").unwrap_or_default()),
            known_screen: unhex(&get("known_screen").unwrap_or_default()),
            baseline_count: get("baseline_count").and_then(|v| v.parse().ok()),
            baseline_fingerprint: get("baseline_fingerprint").unwrap_or_default(),
            baseline_template: get("baseline_template").unwrap_or_default(),
            pending,
            unsaved_back: get("unsaved_back").is_some_and(|v| v == "1"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_agent::TapEvidence;

    fn tap(label: &str, x: f32, y: f32) -> ActionEvidence {
        ActionEvidence {
            signature: format!("tap:{label}"), kind: "tap".into(), typed: vec![],
            taps: vec![TapEvidence { x, y, label: label.into(), after_typing: false }],
            back_pressed: false, back_after_typing: false,
        }
    }
    fn batch_typed(value: &str, submit_label: &str) -> ActionEvidence {
        ActionEvidence {
            signature: format!("batch:{value}:{submit_label}"), kind: "batch".into(),
            typed: vec![value.into()],
            taps: vec![
                TapEvidence { x: 360., y: 400., label: "Title".into(), after_typing: false },
                TapEvidence { x: 360., y: 1200., label: submit_label.into(), after_typing: true },
            ],
            back_pressed: false, back_after_typing: false,
        }
    }
    fn obs(text: &str, fp: &str) -> Observation { Observation::new(text, "", fp) }

    #[test]
    fn generic_notes_crud_sequential_gate() {
        let tasks = plan_goal("Open Notes and test the CRUD operations", "TinyTest-ABC12", &[]);
        assert_eq!(tasks.len(), 5);
        assert!(tasks[1].title.contains("add a new item"));
        assert!(!tasks[1].title.to_lowercase().contains("contact"));
        let mut h = Harness::new("Open Notes and test CRUD", "TinyTest-ABC12", tasks);
        assert_eq!(h.active, 0);
        h.mark_passed_external("opened Notes foreground");
        assert_eq!(h.active, 1, "create starts only after open passed");
        assert_eq!(h.tasks[2].status, TaskStatus::Pending);
        // Form with typed value visible must not pass create.
        let form = obs("New note Title TinyTest-ABC12 Body Save", "fp-form");
        assert_eq!(form.kind, ScreenKind::Form);
        h.record_action(1, "batch fill", &batch_typed("TinyTest-ABC12", "Save"), &form, 1280.);
        let out = h.observe(form.clone());
        assert!(out.passed_evidence.is_none(), "create cannot pass while form unchanged");
        // List with value visible passes create, then read needs detail/item.
        let list = obs("Notes Search Add TinyTest-ABC12 Shopping list", "fp-list");
        assert_eq!(list.kind, ScreenKind::List);
        let out = h.observe(list.clone());
        assert!(out.passed_evidence.is_some(), "create passes off-form with typed value");
        assert_eq!(h.active, 2);
        h.record_action(2, "tap item", &tap("TinyTest-ABC12", 360., 500.), &list, 1280.);
        let detail = obs("TinyTest-ABC12 Body text Edit Delete", "fp-detail");
        let out = h.observe(detail);
        assert!(out.passed_evidence.is_some(), "read passes on detail");
        assert_eq!(h.active, 3);
    }

    #[test]
    fn generic_todo_delete_passes_on_success_and_gone() {
        let tasks = plan_goal("Open Todo and test CRUD", "TinyTest-XYZ99", &[]);
        let mut h = Harness::new("goal", "TinyTest-XYZ99", tasks);
        h.mark_passed_external("opened");
        // Fast-forward create/read/update with checker evidence.
        let form = obs("New task Title TinyTest-XYZ99 Save", "f1");
        h.record_action(1, "batch", &batch_typed("TinyTest-XYZ99", "Save"), &form, 1280.);
        assert!(h.observe(obs("Tasks Search Add TinyTest-XYZ99", "f2")).passed_evidence.is_some());
        h.record_action(2, "tap item", &tap("TinyTest-XYZ99", 360., 500.), &obs("Tasks Search Add TinyTest-XYZ99", "f2"), 1280.);
        assert!(h.observe(obs("TinyTest-XYZ99 Details Edit Delete", "f3")).passed_evidence.is_some());
        let edit_form = obs("Edit task Title TinyTest-XYZ99 Edited Save", "f4");
        h.record_action(3, "batch edit", &batch_typed("TinyTest-XYZ99 Edited", "Save"), &edit_form, 1280.);
        assert!(h.observe(obs("Tasks Search Add TinyTest-XYZ99 Edited", "f5")).passed_evidence.is_some());
        assert_eq!(h.active, 4, "delete active");
        let detail = obs("TinyTest-XYZ99 Edited Details Edit Delete", "f6");
        h.record_action(4, "tap delete", &tap("Delete", 360., 1100.), &detail, 1280.);
        let out = h.observe(obs("Tasks Search TinyTest-XYZ99 Edited No matching results Deleted TinyTest-XYZ99 Edited", "f7"));
        assert!(out.passed_evidence.is_some(), "delete passes on success/search-empty even if query text remains");
        assert!(h.all_passed());
    }

    #[test]
    fn settings_toggle_and_login_form_templates() {
        let tasks = plan_goal("Open Settings then toggle notifications", "TinyTest-ABC12", &[]);
        assert_eq!(tasks.len(), 2);
        assert!(tasks[1].success_checks.iter().any(|c| c.kind == CheckKind::StateChanged));
        assert!(!tasks[1].success_checks.iter().any(|c| matches!(c.kind, CheckKind::ActionPerformed(_))));
        let mut h = Harness::new("goal", "TinyTest-ABC12", tasks);
        h.mark_passed_external("opened Settings");
        let before = obs("Settings Notifications Off", "s1");
        h.observe(before.clone());
        h.record_action(1, "tap toggle", &tap("Notifications", 620., 400.), &before, 1280.);
        // Role inference: label alone is Other, but screen change + done evidence can pass.
        let out = h.observe(obs("Settings Notifications On", "s2"));
        assert!(out.passed_evidence.is_none() || h.tasks[1].status == TaskStatus::Passed);
        if h.tasks[1].status != TaskStatus::Passed {
            assert!(h.validate_done("Notifications toggle is now On and visible", 1, false).is_ok());
        }
        let login = plan_goal("Login with test account", "TinyTest-ABC12", &[]);
        assert!(login[0].requires_type);
        assert!(login[0].success_checks.iter().any(|c| c.kind == CheckKind::AuthenticatedMarker));
        assert!(!login[0].success_checks.iter().any(|c| matches!(c.kind, CheckKind::ActionPerformed(_))));
    }

    #[test]
    fn context_packet_has_previous_forbidden_and_checks() {
        let tasks = plan_goal("Open Notes and test CRUD", "TinyTest-ABC12", &[]);
        let mut h = Harness::new("Open Notes and test CRUD", "TinyTest-ABC12", tasks);
        h.mark_passed_external("opened Notes foreground visible");
        let packet = h.context_packet("screen=list template=abc");
        assert!(packet.contains("PREVIOUS PASSED TASKS"));
        assert!(packet.contains("opened Notes foreground visible"));
        assert!(packet.contains("FORBIDDEN REPEATS"));
        assert!(packet.contains("typed_value_visible"));
        assert!(packet.contains("ACTIVE TASK 2/5"));
        assert!(packet.contains("Do not work on later tasks"));
    }

    #[test]
    fn ledger_no_progress_loop_and_resume_roundtrip() {
        let tasks = plan_goal("Open Notes then search for TinyTest-ABC12", "TinyTest-ABC12", &[]);
        let mut h = Harness::new("goal", "TinyTest-ABC12", tasks);
        h.mark_passed_external("opened");
        let screen = obs("Notes Search Add Shopping", "same");
        h.observe(screen.clone());
        for (step, expected) in [(1, "no_progress"), (2, "no_progress"), (3, "no_progress")] {
            h.record_action(step, "tap search", &tap("Search", 360., 200.), &screen, 1280.);
            let out = h.observe(screen.clone());
            assert_eq!(out.ledger.unwrap().progress, expected);
        }
        assert!(h.check_action(&tap("Search", 360., 200.), &screen, 1280.).is_some(), "repeated no-progress action blocked");
        let restored = Harness::decode_state(&h.encode_state()).unwrap();
        assert_eq!(restored.tasks.len(), h.tasks.len());
        assert_eq!(restored.active, h.active);
        assert_eq!(restored.ledger.len(), 3);
        assert_eq!(restored.tasks[0].status, TaskStatus::Passed);
        assert!(restored.to_json().contains("\"ledger\""));
        assert!(restored.panel_text().contains("Ledger last steps"));
    }

    #[test]
    fn broad_goal_uses_known_features_or_generic_explore() {
        let known = vec!["Home".to_string(), "Profile".to_string()];
        let tasks = plan_goal("Open Shop and test all features", "TinyTest-ABC12", &known);
        assert_eq!(tasks.len(), 3);
        assert!(tasks[1].title.contains("Home"));
        let tasks = plan_goal("Open Shop and test all features", "TinyTest-ABC12", &[]);
        assert_eq!(tasks.len(), 4);
        assert!(tasks[1].title.starts_with("Explore:"));
    }

    #[test]
    fn screen_classification_is_structural() {
        assert_eq!(obs("Notes Search Add Alpha Beta Gamma", "a").kind, ScreenKind::List);
        assert_eq!(obs("Title Description Save", "b").kind, ScreenKind::Form);
        assert_eq!(obs("Are you sure Cancel Delete", "c").kind, ScreenKind::Dialog);
        assert_eq!(obs("Search query No matching results", "d").kind, ScreenKind::SearchEmpty);
        let tree = "0\t0\t0\t720\t100\tec--\tandroid.widget.EditText\tTitle\n1\t0\t120\t720\t220\tec--\tandroid.widget.EditText\tBody\n2\t0\t1100\t720\t1200\tec--\tandroid.widget.Button\tSave";
        assert_eq!(Observation::new("Title Body Save", tree, "e").kind, ScreenKind::Form);
    }

    #[test]
    fn detail_classification_and_read_outcome_generic() {
        // Live fixture shape, generic structure: one entity + label/value fields.
        let detail = obs("CONTACT // DETAIL\nTinyTest-ZZ66M\nSmith\nID: local_123\nEMAIL\ntiny@example.com\nPHONE\n+14155550199\nCITY\n-\nSYNC STATUS\nSYNCED", "detail-live");
        assert_eq!(detail.kind, ScreenKind::Detail, "score={} pairs={:?} signals={:?}", detail.detail_score, detail.detail_pairs, detail.detail_signals);
        assert!(detail.detail_pairs.len() >= 3);
        for (text, fp) in [
            ("Product detail\nWidget Pro\nPrice\n$49\nSKU\nW-123\nStock\nIn stock\nDescription\nA useful widget", "product"),
            ("Order summary\nOrder A-42\nTotal\n$120\nStatus\nShipped\nDate\n2026-12-31\nAddress\nMain Street", "order"),
            ("Note overview\nTrip plan\nCreated\n2026-12-30\nUpdated\n2026-12-31\nTags\nTravel", "note"),
        ] {
            assert_eq!(obs(text, fp).kind, ScreenKind::Detail, "{text}");
        }
        // Counterexamples stay list/form/search.
        assert_eq!(obs("Items Search New Alpha a@example.com Beta b@example.com Gamma c@example.com", "listx").kind, ScreenKind::List);
        assert_eq!(obs("Edit item Title TinyTest-ZZ66M Email tiny@example.com Phone 123 Save required", "formx").kind, ScreenKind::Form);
        assert_eq!(obs("Search TinyTest-ZZ66M No matching results", "searchx").kind, ScreenKind::SearchEmpty);
        assert_ne!(obs("Items Search TinyTest-ZZ66M", "rowx").kind, ScreenKind::Detail);

        // Read advances on the same capture, no model done/wait.
        let tasks = plan_goal("Open Notes and test CRUD", "TinyTest-ZZ66M", &[]);
        let mut h = Harness::new("goal", "TinyTest-ZZ66M", tasks);
        h.mark_passed_external("opened");
        h.tasks[h.active].status = TaskStatus::Passed;
        h.active = 2;
        h.tasks[h.active].status = TaskStatus::Active;
        let out = h.observe(detail);
        assert!(out.passed_evidence.is_some(), "detail evidence advances read: {:?}", out.check_results);
        assert_eq!(h.active, 3);
        assert!(h.tasks[2].check_lines().join(" ").contains("detail_score="));
    }

    #[test]
    fn meaningful_diff_filters_numeric_status_noise() {
        let (added, removed) = meaningful_text_diff(
            "contacts 122 22mb 26 56 660 alpha",
            "contacts 34 57 663 7 alpha beta");
        assert_eq!(added, vec!["beta".to_string()]);
        assert!(removed.is_empty(), "{removed:?}");
    }

    #[test]
    fn planner_never_requires_action_performed() {
        for goal in [
            "Open Notes and test the CRUD operations",
            "Open Shop and test all features",
            "toggle notifications", "login with test account",
            "search for TinyTest-ABC12", "delete the item", "create a new note",
        ] {
            for task in plan_goal(goal, "TinyTest-ABC12", &["Home".into()]) {
                assert!(!task.success_checks.iter().any(|c| matches!(c.kind, CheckKind::ActionPerformed(_))),
                    "goal {goal:?} task {:?} must be outcome-checked", task.title);
            }
        }
    }

    #[test]
    fn create_passes_on_outcome_with_budget_grace_no_submit_role() {
        // Exact live regression, generic wording: item visibly created,
        // value off-form, template changed, no error, but the submit tap
        // label was misclassified and steps already exceeded the budget.
        let tasks = plan_goal("Open Notes and test the CRUD operations", "TinyTest-NCANA", &[]);
        let mut h = Harness::new("goal", "TinyTest-NCANA", tasks);
        h.mark_passed_external("opened");
        h.tasks[h.active].steps_used = 16;
        h.tasks[h.active].max_steps = 16;
        let form = obs("New item Title TinyTest-NCANA Create item", "form1");
        let evidence = ActionEvidence {
            signature: "batch:create".into(), kind: "batch".into(),
            typed: vec!["TinyTest-NCANA".into()],
            taps: vec![TapEvidence { x: 360., y: 1252., label: "~ CREATE ITEM".into(), after_typing: false }],
            back_pressed: false, back_after_typing: false,
        };
        h.record_action(17, "batch fill and tap", &evidence, &form, 1280.);
        assert_eq!(h.tasks[h.active].steps_used, 17);
        let list = obs("Items Search New TinyTest-NCANA Other item", "list1");
        let out = h.observe(list);
        assert!(out.passed_evidence.is_some(), "outcome passes without action_performed(primary_submit)");
        assert!(out.budget_grace, "checker before budget: grace logged");
        assert!(out.passed_evidence.unwrap().contains("budget grace"));
        assert_eq!(h.active, 2, "read task next");
        let entry = out.ledger.unwrap();
        assert!(entry.events.iter().any(|e| e.contains("value_visible_outside_input")), "{:?}", entry.events);
    }

    #[test]
    fn back_closing_unsaved_editor_does_not_pass() {
        let tasks = plan_goal("Open Notes and test CRUD", "TinyTest-BACK1", &[]);
        let mut h = Harness::new("goal", "TinyTest-BACK1", tasks);
        h.mark_passed_external("opened");
        let form = obs("New note Title TinyTest-BACK1 Save", "bf");
        let mut evidence = batch_typed("TinyTest-BACK1", "Save");
        evidence.back_pressed = true;
        evidence.back_after_typing = true;
        evidence.taps.clear();
        h.record_action(1, "type then back", &evidence, &form, 1280.);
        // Destination list without the value: unsaved, must not pass.
        let out = h.observe(obs("Notes Search Add Shopping", "bl"));
        assert!(out.passed_evidence.is_none());
        assert!(h.typed_all.is_empty(), "typed evidence discarded");
        // Even if a same-named value is visible now, stale typed evidence
        // was discarded, so it cannot fake a pass.
        let out = h.observe(obs("Notes Search Add TinyTest-BACK1", "bl2"));
        assert!(out.passed_evidence.is_none());
    }

    #[test]
    fn transient_success_text_satisfies_delete() {
        let tasks = plan_goal("delete the item", "TinyTest-DEL1", &[]);
        let mut h = Harness::new("goal", "TinyTest-DEL1", tasks);
        let detail = obs("TinyTest-DEL1 Details Edit Delete", "d1");
        h.observe(detail.clone());
        h.record_action(1, "tap delete", &tap("Delete", 360., 1100.), &detail, 1280.);
        // Final frame still shows the query text; only the transient
        // banner (storyboard OCR) proves deletion.
        let fin = obs("Items Search TinyTest-DEL1", "d2")
            .with_transient("Deleted TinyTest-DEL1".into(), vec!["transient_region t=+400ms".into()]);
        let out = h.observe(fin);
        assert!(out.passed_evidence.is_some(), "transient success evidence passes delete");
        assert!(out.ledger.unwrap().events.iter().any(|e| e.contains("transient_text")));
    }

    #[test]
    fn login_search_toggle_outcomes() {
        // Login: authenticated marker, no submit role.
        let mut h = Harness::new("goal", "TinyTest-ABC12", plan_goal("login with test account", "TinyTest-ABC12", &[]));
        let form = obs("Login Username Password Sign in", "l1");
        h.observe(form.clone());
        h.record_action(1, "batch login", &batch_typed("tester@example.com", "Sign in"), &form, 1280.);
        assert!(h.observe(obs("Welcome Dashboard Profile Logout", "l2")).passed_evidence.is_some());
        // Search: outcome after action, empty state also passes.
        let mut h = Harness::new("goal", "TinyTest-ABC12", plan_goal("search for TinyTest-ABC12", "TinyTest-ABC12", &[]));
        let list = obs("Notes Search Add Shopping", "s1");
        h.observe(list.clone());
        assert!(h.observe(obs("Notes Search Add TinyTest-ABC12", "s2")).passed_evidence.is_none(),
            "value visible before any search action does not pass");
        h.record_action(1, "type query", &ActionEvidence {
            signature: "type:query".into(), kind: "type".into(), typed: vec!["TinyTest-ABC12".into()],
            taps: vec![], back_pressed: false, back_after_typing: false,
        }, &list, 1280.);
        assert!(h.observe(obs("Notes Search TinyTest-ABC12 No matching results", "s3")).passed_evidence.is_some());
    }
}
