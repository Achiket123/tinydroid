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
    pub fn from_goal(goal: &str) -> Vec<Task> { Self::from_goal_with_record(goal, "TinyTest") }
    pub fn from_goal_with_record(goal: &str, record_name: &str) -> Vec<Task> {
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
                tasks.push(Task::crud(&format!("Create: add a new test record named exactly {record_name} and save it"), 2, true, &["created", "saved", "added"]));
                tasks.push(Task::crud(&format!("Read: find and open the {record_name} record just created and verify its details are visible"), 1, false, &["found", "visible", "opened", "shown"]));
                tasks.push(Task::crud(&format!("Update: edit the {record_name} record (append Edited to the name, giving {record_name} Edited) and save it"), 2, true, &["updated", "edited", "saved", "changed"]));
                tasks.push(Task::crud(&format!("Delete: delete the {record_name} Edited record, confirm any dialog, and verify it is gone"), 2, false, &["deleted", "removed", "gone"]));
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

// ---------- deterministic CRUD task verifier / loop breaker ----------
//
// The LLM proposes actions; it does not get to decide alone whether a CRUD
// task is done, and it must not repeat a create cycle it already finished.
// Evidence comes from actions actually executed (typed values, tapped
// labels inferred from tree/OCR boxes) plus the next captured screen text.
// Generic CRUD semantics only: no app-specific names or layouts.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CrudKind { Create, Read, Update, Delete, #[default] Other }
impl CrudKind {
    pub fn from_title(title: &str) -> Self {
        let t = title.trim().to_lowercase();
        if t.starts_with("create") { Self::Create }
        else if t.starts_with("read") { Self::Read }
        else if t.starts_with("update") { Self::Update }
        else if t.starts_with("delete") { Self::Delete }
        else { Self::Other }
    }
    pub fn as_str(self) -> &'static str {
        match self { Self::Create => "create", Self::Read => "read", Self::Update => "update", Self::Delete => "delete", Self::Other => "other" }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScreenKind { List, Form, Detail, Dialog, SearchEmpty, #[default] Unknown }
impl ScreenKind {
    pub fn as_str(self) -> &'static str {
        match self { Self::List => "list", Self::Form => "form", Self::Detail => "detail", Self::Dialog => "dialog", Self::SearchEmpty => "search_empty", Self::Unknown => "unknown" }
    }
}

#[derive(Clone, Debug, Default)]
pub struct TapEvidence { pub x: f32, pub y: f32, pub label: String, pub after_typing: bool }
#[derive(Clone, Debug, Default)]
pub struct ActionEvidence {
    pub signature: String,
    pub kind: String,
    pub typed: Vec<String>,
    pub taps: Vec<TapEvidence>,
    /// A Back key (Android keycode 4) was pressed in this action.
    pub back_pressed: bool,
    /// Back came after typing in the same action and before any save tap:
    /// it may have closed the form unsaved (destination decides).
    pub back_after_typing: bool,
}

pub fn normalize_words(value: &str) -> String {
    value.chars().map(|c| if c.is_alphanumeric() { c.to_lowercase().next().unwrap_or(c) } else { ' ' })
        .collect::<String>().split_whitespace().collect::<Vec<_>>().join(" ")
}
fn has_phrase(normalized: &str, phrase: &str) -> bool {
    let p = normalize_words(phrase);
    !p.is_empty() && format!(" {normalized} ").contains(&format!(" {p} "))
}
fn has_any(normalized: &str, phrases: &[&str]) -> bool { phrases.iter().any(|p| has_phrase(normalized, p)) }

/// Run-unique test record name, e.g. TinyTest-K7QX2. Deterministic in the
/// seed so tests are stable; the caller seeds it once per run and persists
/// it across the app-launch re-exec.
pub fn unique_record_name(seed: u128) -> String {
    let mut h = seed ^ 0x9e3779b97f4a7c15u128;
    let alphabet = b"ABCDEFGHJKMNPQRSTUVWXYZ23456789";
    let mut suffix = String::new();
    for _ in 0..5 {
        h ^= h << 13; h ^= h >> 7; h ^= h << 17;
        suffix.push(alphabet[(h % alphabet.len() as u128) as usize] as char);
    }
    format!("TinyTest-{suffix}")
}

pub fn classify_screen(text: &str) -> ScreenKind {
    let t = normalize_words(text);
    if t.is_empty() { return ScreenKind::Unknown; }
    if has_any(&t, &["are you sure", "confirm delete", "delete this", "confirm removal"])
        || (has_phrase(&t, "cancel") && has_any(&t, &["delete", "remove", "confirm"])) {
        return ScreenKind::Dialog;
    }
    if has_any(&t, &["no matching", "no results", "not found", "no contacts", "no items", "no records", "nothing found"]) {
        return ScreenKind::SearchEmpty;
    }
    // Score list vs form instead of trusting field words alone: a contacts
    // LIST shows search placeholder + heading + rows full of emails/phones,
    // which contain every field word (name/email/phone/city) and used to
    // classify as form, contradicting the screenshot in the prompt.
    let fields = ["first name", "last name", "email", "phone", "address", "name", "title", "description", "notes", "city", "company"]
        .iter().filter(|f| has_phrase(&t, f)).count();
    let form_title = has_any(&t, &["create contact", "add contact", "edit contact", "new contact",
        "create record", "add record", "edit record", "new record",
        "create item", "add item", "edit item", "new item", "add new", "create new"]);
    let save_button = has_any(&t, &["save", "submit", "create contact", "add contact", "create record", "add record", "create item", "add item", "update contact", "update record"]);
    let email_rows = text.matches('@').count();
    let phone_rows = text.lines().filter(|line| line.chars().filter(|c| c.is_ascii_digit()).count() >= 7).count();
    let mut list_score = 0usize;
    if has_phrase(&t, "search") { list_score += 2; }
    if has_any(&t, &["contacts", "items", "records", "all contacts", "all items", "all records"]) { list_score += 2; }
    if has_any(&t, &["new", "add"]) && !form_title { list_score += 1; }
    if email_rows >= 2 { list_score += 3; } else if email_rows == 1 { list_score += 1; }
    if phone_rows >= 2 { list_score += 2; }
    let mut form_score = fields.min(3);
    if form_title { form_score += 4; }
    if save_button { form_score += 2; }
    if has_any(&t, &["required", "is required"]) { form_score += 1; }
    if list_score >= 4 && list_score > form_score {
        return ScreenKind::List;
    }
    if form_title && fields >= 1 || save_button && fields >= 2 || fields >= 4 && list_score < 4 {
        return ScreenKind::Form;
    }
    let has_edit = has_phrase(&t, "edit");
    let has_delete = has_any(&t, &["delete", "remove"]);
    if has_edit && has_delete || has_any(&t, &["details", "detail"]) && (has_edit || has_delete) {
        return ScreenKind::Detail;
    }
    let has_search = has_phrase(&t, "search");
    let has_entry = has_any(&t, &["new", "add", "create"]);
    let has_heading = has_any(&t, &["contacts", "items", "records", "list", "all"]);
    if has_search && has_entry || has_heading && has_entry || has_search && has_heading {
        return ScreenKind::List;
    }
    if has_edit || has_delete { return ScreenKind::Detail; }
    ScreenKind::Unknown
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TapRole { Entry, Save, Delete, Confirm, Record, Other }

#[derive(Clone, Debug)]
pub struct TaskVerifier {
    pub record_name: String,
    pub kind: CrudKind,
    pub typed_all: Vec<String>,
    pub typed_task: Vec<String>,
    pub save_tapped: bool,
    pub save_label: String,
    pub entry_taps: usize,
    pub delete_tapped: bool,
    pub confirm_tapped: bool,
    pub search_typed: bool,
    pub record_tapped: bool,
    pub edited_value: Option<String>,
    pub blocked_repeats: usize,
    pub assertion_passes: usize,
    pub assertion_failures: usize,
    pub asserted_record_visible: bool,
    pub asserted_record_gone: bool,
    /// Back pressed after typing, before save; destination screen decides
    /// whether the form closed unsaved or only the keyboard closed.
    pub pending_back_after_typing: bool,
    /// The form was closed without saving: typed evidence was discarded
    /// and one re-entry (NEW/add + refill) is allowed.
    pub unsaved_back_reset: bool,
    pub last_screen: ScreenKind,
    screen_history: Vec<ScreenKind>,
    action_history: Vec<String>,
    last_fingerprint: String,
}

impl TaskVerifier {
    pub fn new(record_name: impl Into<String>) -> Self {
        Self {
            record_name: record_name.into(), kind: CrudKind::Other,
            typed_all: vec![], typed_task: vec![], save_tapped: false, save_label: String::new(),
            entry_taps: 0, delete_tapped: false, confirm_tapped: false, search_typed: false,
            record_tapped: false, edited_value: None, blocked_repeats: 0,
            assertion_passes: 0, assertion_failures: 0,
            asserted_record_visible: false, asserted_record_gone: false,
            pending_back_after_typing: false, unsaved_back_reset: false,
            last_screen: ScreenKind::Unknown, screen_history: vec![], action_history: vec![],
            last_fingerprint: String::new(),
        }
    }
    /// Start a new task: per-task flags reset, record identity and every
    /// typed value from earlier tasks are kept as cross-task evidence.
    pub fn reset_for_task(&mut self, kind: CrudKind) {
        self.kind = kind;
        self.typed_task.clear();
        self.save_tapped = false;
        self.save_label.clear();
        self.entry_taps = 0;
        self.delete_tapped = false;
        self.confirm_tapped = false;
        self.search_typed = false;
        self.record_tapped = false;
        self.blocked_repeats = 0;
        self.assertion_passes = 0;
        self.assertion_failures = 0;
        self.asserted_record_visible = false;
        self.asserted_record_gone = false;
        self.pending_back_after_typing = false;
        self.unsaved_back_reset = false;
        self.action_history.clear();
        if kind != CrudKind::Update { self.edited_value = None; }
    }
    fn record_norm(&self) -> String { normalize_words(&self.record_name) }
    fn typed_unique(&self) -> Option<String> {
        self.typed_all.iter().chain(self.typed_task.iter())
            .find(|v| { let n = normalize_words(v); n.contains(&self.record_norm()) || n.contains("tinytest") })
            .cloned()
    }
    pub fn record_visible(&self, normalized_text: &str) -> bool {
        has_phrase(normalized_text, &self.record_name) || has_phrase(normalized_text, "tinytest")
    }
    fn edited_visible(&self, normalized_text: &str) -> bool {
        if let Some(v) = &self.edited_value {
            if has_phrase(normalized_text, v) { return true; }
        }
        has_phrase(normalized_text, &format!("{} Edited", self.record_name))
            || has_phrase(normalized_text, "tinytest edited")
            || (has_phrase(normalized_text, "tinytest") && has_phrase(normalized_text, "edited"))
    }
    fn tap_role(&self, label: &str, screen: ScreenKind) -> TapRole {
        let l = normalize_words(label);
        if l.is_empty() { return TapRole::Other; }
        if self.record_visible(&l) { return TapRole::Record; }
        let entry = has_any(&l, &["new", "add", "create new", "add new", "new contact", "new record", "new item"])
            && !has_any(&l, &["create contact", "add contact", "create record", "add record", "create item", "add item", "save"]);
        if screen == ScreenKind::Dialog && has_any(&l, &["delete", "remove", "confirm", "yes", "ok"]) {
            return TapRole::Confirm;
        }
        if has_any(&l, &["delete", "remove", "trash"]) {
            return if self.delete_tapped && screen == ScreenKind::Dialog { TapRole::Confirm } else { TapRole::Delete };
        }
        if screen == ScreenKind::Form && has_any(&l, &["save", "create", "update", "submit", "done", "add contact", "create contact", "add record", "create record", "add item", "create item"]) {
            return TapRole::Save;
        }
        if entry && screen != ScreenKind::Form { return TapRole::Entry; }
        if has_any(&l, &["save", "submit"]) { return TapRole::Save; }
        TapRole::Other
    }
    /// Record an action that was actually executed, against the screen it
    /// was executed on. Returns human-readable evidence notes for logs.
    pub fn record_action(&mut self, action: &ActionEvidence, screen_text: &str, screen_height: f32, fingerprint: &str) -> Vec<String> {
        let screen = classify_screen(screen_text);
        let mut notes = Vec::new();
        for value in &action.typed {
            if !value.trim().is_empty() {
                self.typed_all.push(value.clone());
                self.typed_task.push(value.clone());
                notes.push(format!("typed={value:?}"));
                let n = normalize_words(value);
                if self.kind == CrudKind::Read && (n.contains(&self.record_norm()) || n.contains("tinytest")) {
                    self.search_typed = true;
                    notes.push("search_typed=true".into());
                }
                if self.kind == CrudKind::Update && n.contains("edited") {
                    self.edited_value = Some(value.clone());
                    notes.push(format!("edited_value={value:?}"));
                }
            }
        }
        for tap in &action.taps {
            match self.tap_role(&tap.label, screen) {
                TapRole::Entry => { self.entry_taps += 1; notes.push(format!("entry_tap={:?} count={}", tap.label, self.entry_taps)); }
                TapRole::Save => {
                    self.save_tapped = true;
                    self.save_label = if tap.label.trim().is_empty() { "save".into() } else { tap.label.clone() };
                    notes.push(format!("save_tapped=true label={:?}", self.save_label));
                }
                TapRole::Delete => { self.delete_tapped = true; notes.push(format!("delete_tapped=true label={:?}", tap.label)); }
                TapRole::Confirm => { self.confirm_tapped = true; self.delete_tapped = true; notes.push(format!("confirm_tapped=true label={:?}", tap.label)); }
                TapRole::Record => { self.record_tapped = true; notes.push(format!("record_tapped=true label={:?}", tap.label)); }
                TapRole::Other => {
                    // Bottom primary button on a filled form is the save /
                    // create button even when OCR missed its label.
                    if screen == ScreenKind::Form && screen_height > 0. && tap.y >= screen_height * 0.82
                        && (tap.after_typing || !self.typed_task.is_empty() || self.typed_unique().is_some()) {
                        self.save_tapped = true;
                        self.save_label = format!("bottom primary button at {},{}", tap.x as i32, tap.y as i32);
                        notes.push(format!("save_tapped=true inferred {}", self.save_label));
                    }
                }
            }
        }
        if action.back_pressed {
            let typed_evidence = !self.typed_task.is_empty() || self.typed_unique().is_some();
            if matches!(self.kind, CrudKind::Create | CrudKind::Update)
                && !self.save_tapped
                && (action.back_after_typing || typed_evidence) {
                self.pending_back_after_typing = true;
                notes.push("back_after_typing=true pending_destination_check=true".into());
            } else {
                notes.push("back_pressed=true".into());
            }
        }
        if self.unsaved_back_reset && (self.entry_taps > 0 || !action.typed.is_empty()) {
            // Re-entry/refill after an unsaved Back: the reset has served
            // its purpose, normal loop-breaker rules apply again.
            self.unsaved_back_reset = false;
        }
        self.action_history.push(format!("{}|{}", fingerprint, action.signature));
        notes
    }
    /// Record a model assertion checked by the host against the current
    /// capture. Passing assertions are task evidence; failures are feedback
    /// for the model, not a fatal run error.
    pub fn record_assertion(&mut self, kind: &str, text: &str, passed: bool, screen_text: &str) -> String {
        let screen = classify_screen(screen_text);
        if passed {
            self.assertion_passes += 1;
            let n = normalize_words(text);
            if kind != "assert_gone" && (n.contains(&self.record_norm()) || n.contains("tinytest")) {
                self.asserted_record_visible = true;
            }
            if kind == "assert_gone" && (n.contains(&self.record_norm()) || n.contains("tinytest") || n.contains("edited")) {
                self.asserted_record_gone = true;
            }
            format!("{kind} passed: {text:?} screen={} evidence=tree/ocr assertion_passes={}", screen.as_str(), self.assertion_passes)
        } else {
            self.assertion_failures += 1;
            format!("{kind} failed: {text:?} screen={} evidence=tree/ocr assertion_failures={}/3; continue with a different action", screen.as_str(), self.assertion_failures)
        }
    }
    fn cycle_list_form_list(&self) -> bool {
        let h = &self.screen_history;
        h.windows(3).any(|w| w == [ScreenKind::List, ScreenKind::Form, ScreenKind::List])
    }
    /// Loop breaker, checked before executing a proposed action.
    pub fn check_action(&self, action: &ActionEvidence, screen_text: &str, fingerprint: &str) -> Option<String> {
        if self.kind == CrudKind::Other { return None; }
        let screen = classify_screen(screen_text);
        for tap in &action.taps {
            if self.tap_role(&tap.label, screen) == TapRole::Entry {
                if self.unsaved_back_reset && self.kind == CrudKind::Create {
                    // Form closed unsaved by Back: one re-entry is the
                    // correct next action, not a repeat-create loop.
                    continue;
                }
                if self.kind == CrudKind::Create && (self.save_tapped || self.typed_unique().is_some() && self.entry_taps >= 1 || self.cycle_list_form_list()) {
                    return Some(format!(
                        "blocked repeated {:?} entry tap in create task: already typed {:?}, save_tapped={}, entry_taps={}, screen={}; do not create another record, verify the created record instead",
                        tap.label, self.typed_unique().unwrap_or_default(), self.save_tapped, self.entry_taps, screen.as_str()));
                }
                if self.kind != CrudKind::Create && (self.save_tapped || self.delete_tapped) {
                    return Some(format!(
                        "blocked repeated {:?} entry tap in {} task after save/delete evidence; finish verifying this task instead of starting a new record",
                        tap.label, self.kind.as_str()));
                }
            }
        }
        if action.kind != "wait" && action.kind != "done" {
            let key = format!("{}|{}", fingerprint, action.signature);
            let repeats = self.action_history.iter().filter(|a| *a == &key).count();
            let limit = if action.kind == "type" || !action.typed.is_empty() { 1 } else { 2 };
            if repeats >= limit {
                return Some(format!(
                    "blocked repeated {} on same {} screen (fingerprint {}): already executed {repeats} time(s) in this {} task; choose a different action or done with evidence",
                    action.signature, screen.as_str(), &fingerprint[..8.min(fingerprint.len())], self.kind.as_str()));
            }
        }
        None
    }
    /// Resolve a pending Back-after-typing against the destination screen.
    /// Form still showing = Back only closed the keyboard, evidence kept.
    /// List/detail/search-empty = form closed without saving: discard the
    /// typed/entry/save evidence for this task so the model refills instead
    /// of being told to tap save on a list. Returns log notes.
    pub fn observe_destination(&mut self, screen_text: &str) -> Vec<String> {
        if !self.pending_back_after_typing { return vec![]; }
        let screen = classify_screen(screen_text);
        match screen {
            ScreenKind::Form => {
                self.pending_back_after_typing = false;
                vec!["back closed keyboard only; form still showing, typed evidence kept".into()]
            }
            ScreenKind::List | ScreenKind::Detail | ScreenKind::SearchEmpty => {
                self.pending_back_after_typing = false;
                // Remove this task's typed values from cross-task evidence:
                // they were never saved, so they must not satisfy
                // typed_unique or a later Read.
                for value in &self.typed_task {
                    if let Some(pos) = self.typed_all.iter().rposition(|v| v == value) {
                        self.typed_all.remove(pos);
                    }
                }
                self.typed_task.clear();
                self.entry_taps = 0;
                self.save_tapped = false;
                self.save_label.clear();
                self.edited_value = None;
                self.blocked_repeats = 0;
                self.action_history.clear();
                self.screen_history.clear();
                self.screen_history.push(screen);
                self.last_screen = screen;
                self.unsaved_back_reset = true;
                vec![format!("form closed without saving after Back (destination screen={}); typed evidence discarded, refill required", screen.as_str())]
            }
            _ => vec![],
        }
    }
    /// Evaluate the freshly captured screen. Some(evidence) means the task
    /// is deterministically complete and must advance without an LLM done.
    pub fn evaluate(&mut self, screen_text: &str, fingerprint: &str) -> Option<String> {
        let _ = self.observe_destination(screen_text);
        let screen = classify_screen(screen_text);
        if fingerprint != self.last_fingerprint {
            self.last_fingerprint = fingerprint.to_string();
            if self.screen_history.last() != Some(&screen) { self.screen_history.push(screen); }
        }
        self.last_screen = screen;
        let t = normalize_words(screen_text);
        let record_visible = self.record_visible(&t);
        match self.kind {
            CrudKind::Create => {
                let typed = self.typed_unique()?;
                let success = has_any(&t, &["created", "saved successfully", "added successfully", "contact created", "record created"]);
                // Typed unique record now visible on list/detail (or a
                // success message) proves the form was saved, even when
                // the save tap label was missed by tree/OCR inference.
                let inferred_save = !self.save_tapped
                    && (success || record_visible && matches!(screen, ScreenKind::List | ScreenKind::Detail)
                        || self.asserted_record_visible && screen != ScreenKind::Form);
                if inferred_save {
                    self.save_tapped = true;
                    self.save_label = format!("inferred form->{} transition with record visible", screen.as_str());
                }
                if !self.save_tapped { return None; }
                if success || screen == ScreenKind::List || screen == ScreenKind::Detail
                    || record_visible && screen != ScreenKind::Form {
                    return Some(format!(
                        "create evidence typed={typed:?} save_tapped=true save_label={:?} inferred_save={inferred_save} screen={} record_visible={record_visible} success_text={success}",
                        self.save_label, screen.as_str()));
                }
                None
            }
            CrudKind::Read => {
                if !record_visible { return None; }
                let detail_fields = has_any(&t, &["email", "phone", "address", "city"]) || self.typed_all.iter().any(|v| v.contains('@') && has_phrase(&t, v));
                if screen == ScreenKind::Detail
                    || self.record_tapped && screen != ScreenKind::Form
                    || self.search_typed && detail_fields {
                    return Some(format!(
                        "read evidence record={:?} record_visible=true screen={} record_tapped={} search_typed={} detail_fields={detail_fields}",
                        self.record_name, screen.as_str(), self.record_tapped, self.search_typed));
                }
                None
            }
            CrudKind::Update => {
                let edited = self.edited_value.clone()
                    .or_else(|| self.typed_task.iter().find(|v| normalize_words(v).contains("edited")).cloned())?;
                let success = has_any(&t, &["updated", "saved successfully", "edited successfully", "changes saved"]);
                let edited_visible = self.edited_visible(&t);
                let inferred_save = !self.save_tapped
                    && (success || edited_visible && matches!(screen, ScreenKind::List | ScreenKind::Detail));
                if inferred_save {
                    self.save_tapped = true;
                    self.save_label = format!("inferred form->{} transition with edited record visible", screen.as_str());
                }
                if !self.save_tapped { return None; }
                if success || edited_visible && matches!(screen, ScreenKind::List | ScreenKind::Detail)
                    || screen == ScreenKind::Detail && record_visible {
                    return Some(format!(
                        "update evidence edited={edited:?} save_tapped=true save_label={:?} inferred_save={inferred_save} screen={} edited_visible={edited_visible} success_text={success}",
                        self.save_label, screen.as_str()));
                }
                None
            }
            CrudKind::Delete => {
                if !self.delete_tapped && !self.confirm_tapped && !self.asserted_record_gone { return None; }
                let success = has_any(&t, &["deleted", "removed successfully", "contact deleted", "record deleted"]);
                let absent = !record_visible;
                if success || screen == ScreenKind::SearchEmpty && absent
                    || screen == ScreenKind::List && absent
                    || self.asserted_record_gone && matches!(screen, ScreenKind::SearchEmpty | ScreenKind::List) {
                    return Some(format!(
                        "delete evidence record={:?} delete_tapped=true confirm_tapped={} asserted_gone={} screen={} record_visible={record_visible} success_text={success}",
                        self.record_name, self.confirm_tapped, self.asserted_record_gone, screen.as_str()));
                }
                None
            }
            CrudKind::Other => None,
        }
    }
    /// Serialize evidence so it survives the app-launch process re-exec.
    pub fn encode_state(&self) -> String {
        let hex = |s: &str| s.bytes().map(|b| format!("{b:02x}")).collect::<String>();
        let list = |items: &[String]| hex(&items.join("\n"));
        format!("kind={}\ntyped_all={}\ntyped_task={}\nsave_tapped={}\nsave_label={}\nentry_taps={}\ndelete_tapped={}\nconfirm_tapped={}\nsearch_typed={}\nrecord_tapped={}\nedited_value={}\nblocked_repeats={}\nassertion_passes={}\nassertion_failures={}\nasserted_visible={}\nasserted_gone={}\npending_back={}\nunsaved_back={}\nscreen_history={}\naction_history={}\nlast_fingerprint={}\n",
            self.kind.as_str(), list(&self.typed_all), list(&self.typed_task),
            self.save_tapped as u8, hex(&self.save_label), self.entry_taps,
            self.delete_tapped as u8, self.confirm_tapped as u8, self.search_typed as u8,
            self.record_tapped as u8, hex(self.edited_value.as_deref().unwrap_or("")),
            self.blocked_repeats, self.assertion_passes, self.assertion_failures,
            self.asserted_record_visible as u8, self.asserted_record_gone as u8,
            self.pending_back_after_typing as u8, self.unsaved_back_reset as u8,
            self.screen_history.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(","),
            list(&self.action_history), self.last_fingerprint)
    }
    pub fn decode_state(record_name: &str, text: &str) -> Self {
        let mut v = Self::new(record_name);
        let get = |k: &str| text.lines().find_map(|l| l.strip_prefix(k)?.strip_prefix('=')).map(|x| x.trim().to_string());
        let unhex = |s: &str| -> String {
            let bytes: Vec<u8> = (0..s.len().saturating_sub(1)).step_by(2)
                .filter_map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok()).collect();
            String::from_utf8_lossy(&bytes).into_owned()
        };
        let list = |k: &str| -> Vec<String> {
            let raw = get(k).map(|s| unhex(&s)).unwrap_or_default();
            if raw.is_empty() { vec![] } else { raw.split('\n').map(|x| x.to_string()).collect() }
        };
        let flag = |k: &str| get(k).is_some_and(|x| x == "1");
        v.kind = match get("kind").as_deref() {
            Some("create") => CrudKind::Create, Some("read") => CrudKind::Read,
            Some("update") => CrudKind::Update, Some("delete") => CrudKind::Delete,
            _ => CrudKind::Other,
        };
        v.typed_all = list("typed_all");
        v.typed_task = list("typed_task");
        v.save_tapped = flag("save_tapped");
        v.save_label = get("save_label").map(|s| unhex(&s)).unwrap_or_default();
        v.entry_taps = get("entry_taps").and_then(|x| x.parse().ok()).unwrap_or(0);
        v.delete_tapped = flag("delete_tapped");
        v.confirm_tapped = flag("confirm_tapped");
        v.search_typed = flag("search_typed");
        v.record_tapped = flag("record_tapped");
        let edited = get("edited_value").map(|s| unhex(&s)).unwrap_or_default();
        v.edited_value = (!edited.is_empty()).then_some(edited);
        v.blocked_repeats = get("blocked_repeats").and_then(|x| x.parse().ok()).unwrap_or(0);
        v.assertion_passes = get("assertion_passes").and_then(|x| x.parse().ok()).unwrap_or(0);
        v.assertion_failures = get("assertion_failures").and_then(|x| x.parse().ok()).unwrap_or(0);
        v.asserted_record_visible = flag("asserted_visible");
        v.asserted_record_gone = flag("asserted_gone");
        v.pending_back_after_typing = flag("pending_back");
        v.unsaved_back_reset = flag("unsaved_back");
        v.screen_history = get("screen_history").unwrap_or_default().split(',')
            .filter_map(|s| match s { "list" => Some(ScreenKind::List), "form" => Some(ScreenKind::Form),
                "detail" => Some(ScreenKind::Detail), "dialog" => Some(ScreenKind::Dialog),
                "search_empty" => Some(ScreenKind::SearchEmpty), _ => None }).collect();
        v.last_screen = v.screen_history.last().copied().unwrap_or_default();
        v.action_history = list("action_history");
        v.last_fingerprint = get("last_fingerprint").unwrap_or_default();
        v
    }
    /// State summary injected into the prompt so the model knows what is
    /// already done and what it must not repeat.
    pub fn state_summary(&self, screen_text: &str) -> String {
        if self.kind == CrudKind::Other { return String::new(); }
        let screen = classify_screen(screen_text);
        let t = normalize_words(screen_text);
        let mut done: Vec<String> = Vec::new();
        if self.unsaved_back_reset { done.push("form closed without saving after Back; typed evidence discarded".into()); }
        if let Some(v) = self.typed_unique() { done.push(format!("already typed unique record {v:?}")); }
        if !self.typed_task.is_empty() { done.push(format!("typed this task: {:?}", self.typed_task)); }
        if self.entry_taps > 0 { done.push(format!("already tapped new/add entry {} time(s)", self.entry_taps)); }
        if self.save_tapped { done.push(format!("already tapped save/create ({:?})", self.save_label)); }
        if self.search_typed { done.push("already searched for the record".into()); }
        if self.record_tapped { done.push("already tapped the record".into()); }
        if self.delete_tapped { done.push("already tapped delete".into()); }
        if self.confirm_tapped { done.push("already confirmed delete".into()); }
        if self.assertion_passes > 0 { done.push(format!("{} assertion(s) passed on current screen evidence", self.assertion_passes)); }
        if self.asserted_record_visible { done.push("record visibility asserted".into()); }
        if self.asserted_record_gone { done.push("record absence asserted".into()); }
        let next = match self.kind {
            CrudKind::Create if self.unsaved_back_reset => "next expected: the form closed without saving, so tap NEW/add once and refill the exact unique record name, then tap save/create; do not press Back before saving",
            CrudKind::Create if self.save_tapped => "next expected: verify created record on list/detail or done with evidence; do NOT tap NEW/add/create entry again",
            CrudKind::Create if self.typed_unique().is_some() && self.record_visible(&t) && matches!(screen, ScreenKind::List | ScreenKind::Detail) => "next expected: created record is already visible on list/detail, so Create is complete and the verifier will advance; do not tap save or NEW again",
            CrudKind::Create if self.typed_unique().is_some() => "next expected: tap save/create once, then verify; do not retype the record or tap NEW again",
            CrudKind::Create => "next expected: tap NEW/add once, fill the form with the exact unique record name, tap save/create",
            CrudKind::Read => "next expected: search/open the exact record and verify its details; do not create a new record",
            CrudKind::Update if self.unsaved_back_reset => "next expected: the edit form closed without saving, so reopen the record, re-apply the Edited value, then tap save; do not press Back before saving",
            CrudKind::Update if self.save_tapped => "next expected: verify the edited value on list/detail or done with evidence; do not edit or save again",
            CrudKind::Update if self.edited_visible(&t) && matches!(screen, ScreenKind::List | ScreenKind::Detail) => "next expected: edited record is already visible on list/detail, so Update is complete and the verifier will advance; do not save again",
            CrudKind::Update => "next expected: open the record, edit the name to the Edited value, tap save once",
            CrudKind::Delete if self.confirm_tapped => "next expected: verify the record is gone (search/list/no matching) or done with evidence; do not delete another record",
            CrudKind::Delete if self.delete_tapped => "next expected: confirm the delete dialog if shown, then verify the record is gone",
            CrudKind::Delete => "next expected: open the Edited record, tap delete, confirm any dialog, verify it is gone",
            CrudKind::Other => "",
        };
        format!(
            "Task verifier state ({}): record={:?} screen={} record_visible={} completed=[{}]. Forbidden repeats: do not repeat a completed substep or the same action on the same screen. {next}.",
            self.kind.as_str(), self.record_name, screen.as_str(), self.record_visible(&t),
            if done.is_empty() { "none yet".into() } else { done.join("; ") })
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
    pub fn write(&self, path: &str) -> Result<(), String> { let outcome = crate::ai_file::write_text_nonfatal("agent report", std::path::Path::new(path), &self.to_json()); if outcome.saved { Ok(()) } else { Err(format!("cannot write report {path}: {}", outcome.error.unwrap_or_default())) } }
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
CREATE TABLE IF NOT EXISTS app_screens(package TEXT NOT NULL, app_label TEXT, template_key TEXT NOT NULL, fingerprint TEXT, title TEXT, activity TEXT, labels TEXT, text_summary TEXT, embedding F32_BLOB(128), screenshot TEXT, depth INTEGER NOT NULL DEFAULT 0, tree_empty INTEGER NOT NULL DEFAULT 0, external INTEGER NOT NULL DEFAULT 0, done INTEGER NOT NULL DEFAULT 0, edges_total INTEGER NOT NULL DEFAULT 0, edges_done INTEGER NOT NULL DEFAULT 0, visit_count INTEGER NOT NULL DEFAULT 1, first_seen INTEGER NOT NULL DEFAULT (unixepoch()), last_seen INTEGER NOT NULL DEFAULT (unixepoch()), last_run_id TEXT, PRIMARY KEY(package, template_key));
CREATE INDEX IF NOT EXISTS app_screens_vec ON app_screens(libsql_vector_idx(embedding, 'metric=cosine'));
CREATE TABLE IF NOT EXISTS app_edges(package TEXT NOT NULL, edge_key TEXT NOT NULL, from_template TEXT NOT NULL, from_fingerprint TEXT, label TEXT, source TEXT, safety TEXT, action_json TEXT, selector_json TEXT, status TEXT, result TEXT, to_template TEXT, to_fingerprint TEXT, attempts INTEGER NOT NULL DEFAULT 0, successes INTEGER NOT NULL DEFAULT 0, noops INTEGER NOT NULL DEFAULT 0, crashes INTEGER NOT NULL DEFAULT 0, done INTEGER NOT NULL DEFAULT 0, before_frame TEXT, after_frame TEXT, first_seen INTEGER NOT NULL DEFAULT (unixepoch()), last_seen INTEGER NOT NULL DEFAULT (unixepoch()), last_run_id TEXT, embedding F32_BLOB(128), PRIMARY KEY(package, edge_key));
CREATE INDEX IF NOT EXISTS app_edges_vec ON app_edges(libsql_vector_idx(embedding, 'metric=cosine'));
CREATE INDEX IF NOT EXISTS app_edges_from ON app_edges(package, from_template);
CREATE TABLE IF NOT EXISTS app_runs(run_id TEXT PRIMARY KEY, package TEXT, app_label TEXT, started_ms INTEGER, finished INTEGER NOT NULL DEFAULT 0, stop_reason TEXT, summary TEXT, nodes INTEGER NOT NULL DEFAULT 0, templates INTEGER NOT NULL DEFAULT 0, edges INTEGER NOT NULL DEFAULT 0, explored INTEGER NOT NULL DEFAULT 0, blocked INTEGER NOT NULL DEFAULT 0, needs_input INTEGER NOT NULL DEFAULT 0, skipped_from_memory INTEGER NOT NULL DEFAULT 0, new_discoveries INTEGER NOT NULL DEFAULT 0, pages_done INTEGER NOT NULL DEFAULT 0, pages_total INTEGER NOT NULL DEFAULT 0, buttons_done INTEGER NOT NULL DEFAULT 0, buttons_total INTEGER NOT NULL DEFAULT 0, coverage_percent INTEGER NOT NULL DEFAULT 0, updated INTEGER NOT NULL DEFAULT (unixepoch()));
";

/// One known page from persistent explore memory.
#[derive(Clone, Debug, Default)]
pub struct AppScreenMemory {
    pub package: String, pub app_label: String, pub template_key: String,
    pub fingerprint: String, pub title: String, pub activity: String,
    pub labels: String, pub text_summary: String, pub screenshot: String,
    pub depth: usize, pub tree_empty: bool, pub external: bool, pub done: bool,
    pub edges_total: usize, pub edges_done: usize, pub visit_count: usize,
}
/// One known button + what happened when it was clicked.
#[derive(Clone, Debug, Default)]
pub struct AppEdgeMemory {
    pub package: String, pub edge_key: String, pub from_template: String,
    pub from_fingerprint: String, pub label: String, pub source: String,
    pub safety: String, pub action_json: String, pub selector_json: String,
    pub status: String, pub result: String, pub to_template: String,
    pub to_fingerprint: String, pub attempts: usize, pub successes: usize,
    pub noops: usize, pub crashes: usize, pub done: bool,
    pub before_frame: String, pub after_frame: String,
}
#[derive(Clone, Debug, Default)]
pub struct ExploreMemoryLoad {
    pub screens: Vec<AppScreenMemory>,
    pub edges: Vec<AppEdgeMemory>,
}
impl ExploreMemoryLoad {
    pub fn done_screens(&self) -> usize { self.screens.iter().filter(|s| s.done && !s.external).count() }
    pub fn done_edges(&self) -> usize { self.edges.iter().filter(|e| e.done).count() }
    pub fn coverage_percent(&self) -> usize {
        let total = self.screens.iter().filter(|s| !s.external).count() + self.edges.len();
        if total == 0 { 0 } else { (self.done_screens() + self.done_edges()) * 100 / total }
    }
}

fn app_label_tokens(text: &str) -> Vec<String> {
    text.to_lowercase().split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() > 1 && !matches!(*t, "the" | "app" | "application" | "open" | "launch" | "start"))
        .map(|t| t.to_string()).collect()
}
/// Score a remembered app candidate against an "open X" label. Exact
/// app_label wins; title/labels only support it, so a Contacts page inside
/// another app cannot outrank the app actually named Contacts manager.
pub fn score_app_candidate(query: &str, app_label: &str, title: &str, labels: &str) -> f32 {
    let q = app_label_tokens(query);
    if q.is_empty() { return 0.; }
    let label = app_label_tokens(app_label);
    if label == q { return 1.; }
    let overlap = |tokens: &[String]| q.iter().filter(|t| tokens.iter().any(|x| x == *t || x.starts_with(t.as_str()) || t.starts_with(x.as_str()))).count() as f32 / q.len() as f32;
    let mut score = overlap(&label) * 0.85;
    if !label.is_empty() && q.iter().all(|t| label.iter().any(|x| x.starts_with(t.as_str()))) { score = score.max(0.9); }
    score = score.max(overlap(&app_label_tokens(title)) * 0.45);
    score = score.max(overlap(&app_label_tokens(labels)) * 0.35);
    score
}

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

    pub fn has_db(&self) -> bool { self.conn.is_some() }
    /// Load every known page/button for this app (package key, or the app
    /// label when no package is known). Empty when no DB / first run.
    pub fn load_explore_memory(&self, package: &str) -> ExploreMemoryLoad {
        let mut load = ExploreMemoryLoad::default();
        let (Some(rt), Some(conn)) = (&self.rt, &self.conn) else { return load };
        let package = package.to_string();
        let (screens, edges) = rt.block_on(async {
            let mut screens = Vec::new();
            if let Ok(mut rows) = conn.query(
                "SELECT package,COALESCE(app_label,''),template_key,COALESCE(fingerprint,''),COALESCE(title,''),COALESCE(activity,''),COALESCE(labels,''),COALESCE(text_summary,''),COALESCE(screenshot,''),depth,tree_empty,external,done,edges_total,edges_done,visit_count FROM app_screens WHERE package=?1 ORDER BY depth, first_seen",
                libsql::params![package.clone()],
            ).await {
                while let Ok(Some(row)) = rows.next().await {
                    let t = |i: i32| row.get::<String>(i).unwrap_or_default();
                    let n = |i: i32| row.get::<i64>(i).unwrap_or(0).max(0) as usize;
                    screens.push(AppScreenMemory {
                        package: t(0), app_label: t(1), template_key: t(2), fingerprint: t(3),
                        title: t(4), activity: t(5), labels: t(6), text_summary: t(7),
                        screenshot: t(8), depth: n(9), tree_empty: n(10) != 0,
                        external: n(11) != 0, done: n(12) != 0, edges_total: n(13),
                        edges_done: n(14), visit_count: n(15),
                    });
                }
            }
            let mut edges = Vec::new();
            if let Ok(mut rows) = conn.query(
                "SELECT package,edge_key,from_template,COALESCE(from_fingerprint,''),COALESCE(label,''),COALESCE(source,''),COALESCE(safety,''),COALESCE(action_json,''),COALESCE(selector_json,''),COALESCE(status,''),COALESCE(result,''),COALESCE(to_template,''),COALESCE(to_fingerprint,''),attempts,successes,noops,crashes,done,COALESCE(before_frame,''),COALESCE(after_frame,'') FROM app_edges WHERE package=?1 ORDER BY first_seen",
                libsql::params![package],
            ).await {
                while let Ok(Some(row)) = rows.next().await {
                    let t = |i: i32| row.get::<String>(i).unwrap_or_default();
                    let n = |i: i32| row.get::<i64>(i).unwrap_or(0).max(0) as usize;
                    edges.push(AppEdgeMemory {
                        package: t(0), edge_key: t(1), from_template: t(2), from_fingerprint: t(3),
                        label: t(4), source: t(5), safety: t(6), action_json: t(7),
                        selector_json: t(8), status: t(9), result: t(10), to_template: t(11),
                        to_fingerprint: t(12), attempts: n(13), successes: n(14), noops: n(15),
                        crashes: n(16), done: n(17) != 0, before_frame: t(18), after_frame: t(19),
                    });
                }
            }
            (screens, edges)
        });
        load.screens = screens;
        load.edges = edges;
        load
    }
    /// Infer a package from persistent app memory by app label, so an
    /// "Open the Contacts manager App" goal can launch deterministically
    /// without --ai-package and without asking the LLM to tap the launcher.
    pub fn package_for_app_label(&self, query: &str) -> Option<(String, String, f32)> {
        let (Some(rt), Some(conn)) = (&self.rt, &self.conn) else { return None };
        let rows: Vec<(String, String, String, String)> = rt.block_on(async {
            let mut out = Vec::new();
            if let Ok(mut rows) = conn.query(
                "SELECT package,COALESCE(app_label,''),COALESCE(title,''),COALESCE(labels,'') FROM app_screens WHERE external=0 UNION ALL SELECT COALESCE(package,''),COALESCE(app_label,''),'','' FROM app_runs WHERE COALESCE(package,'')<>''",
                (),
            ).await {
                while let Ok(Some(row)) = rows.next().await {
                    let t = |i: i32| row.get::<String>(i).unwrap_or_default();
                    out.push((t(0), t(1), t(2), t(3)));
                }
            }
            out
        });
        let mut best: Option<(String, String, f32)> = None;
        for (package, app_label, title, labels) in rows {
            if package.is_empty() || package == "id.tinydroid.home" { continue; }
            let score = score_app_candidate(query, &app_label, &title, &labels);
            if score >= 0.6 && best.as_ref().is_none_or(|(_, _, b)| score > *b) {
                best = Some((package, app_label, score));
            }
        }
        best
    }
    /// Upsert one page: this page is known, this much of it is done.
    pub fn record_app_screen(&mut self, run_id: &str, screen: &AppScreenMemory) {
        let text = if screen.text_summary.is_empty() {
            format!("{} {}", screen.title, screen.labels.replace('|', " "))
        } else { screen.text_summary.clone() };
        self.exec(
            "INSERT INTO app_screens(package,app_label,template_key,fingerprint,title,activity,labels,text_summary,embedding,screenshot,depth,tree_empty,external,done,edges_total,edges_done,visit_count,last_run_id) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,vector(?9),?10,?11,?12,?13,?14,?15,?16,1,?17) \
             ON CONFLICT(package,template_key) DO UPDATE SET app_label=excluded.app_label,fingerprint=excluded.fingerprint,title=excluded.title,activity=excluded.activity,labels=excluded.labels,text_summary=excluded.text_summary,embedding=excluded.embedding,screenshot=excluded.screenshot,depth=MIN(depth,excluded.depth),tree_empty=excluded.tree_empty,external=excluded.external,done=excluded.done,edges_total=excluded.edges_total,edges_done=excluded.edges_done,visit_count=visit_count+1,last_seen=unixepoch(),last_run_id=excluded.last_run_id",
            libsql::params![
                screen.package.clone(), screen.app_label.clone(), screen.template_key.clone(),
                screen.fingerprint.clone(), screen.title.clone(), screen.activity.clone(),
                screen.labels.clone(), text.clone(), vector_json(&embed(&text)),
                screen.screenshot.clone(), screen.depth as i64, screen.tree_empty as i64,
                screen.external as i64, screen.done as i64, screen.edges_total as i64,
                screen.edges_done as i64, run_id.to_string(),
            ],
        );
    }
    /// Upsert one button outcome: this button was clicked, this happened.
    /// `count_attempt` is true only for a real traversal, so discovery and
    /// done-from-memory skips never inflate attempts/success counters.
    pub fn record_app_edge(&mut self, run_id: &str, edge: &AppEdgeMemory, count_attempt: bool) {
        let (attempt, success, noop, crash) = if count_attempt {
            (1i64,
             matches!(edge.status.as_str(), "explored" | "external") as i64,
             (edge.status == "no_op") as i64,
             (edge.status == "crash") as i64)
        } else { (0, 0, 0, 0) };
        let text = format!("{} {} {} {}", edge.label, edge.source, edge.safety, edge.result);
        self.exec(
            "INSERT INTO app_edges(package,edge_key,from_template,from_fingerprint,label,source,safety,action_json,selector_json,status,result,to_template,to_fingerprint,attempts,successes,noops,crashes,done,before_frame,after_frame,last_run_id,embedding) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,vector(?22)) \
             ON CONFLICT(package,edge_key) DO UPDATE SET from_template=excluded.from_template,from_fingerprint=excluded.from_fingerprint,label=excluded.label,source=excluded.source,safety=excluded.safety,action_json=excluded.action_json,selector_json=excluded.selector_json,status=excluded.status,result=excluded.result,to_template=excluded.to_template,to_fingerprint=excluded.to_fingerprint,attempts=attempts+excluded.attempts,successes=successes+excluded.successes,noops=noops+excluded.noops,crashes=crashes+excluded.crashes,done=excluded.done,before_frame=excluded.before_frame,after_frame=excluded.after_frame,last_seen=unixepoch(),last_run_id=excluded.last_run_id,embedding=excluded.embedding",
            libsql::params![
                edge.package.clone(), edge.edge_key.clone(), edge.from_template.clone(),
                edge.from_fingerprint.clone(), edge.label.clone(), edge.source.clone(),
                edge.safety.clone(), edge.action_json.clone(), edge.selector_json.clone(),
                edge.status.clone(), edge.result.clone(), edge.to_template.clone(),
                edge.to_fingerprint.clone(), attempt, success, noop, crash,
                edge.done as i64, edge.before_frame.clone(), edge.after_frame.clone(),
                run_id.to_string(), vector_json(&embed(&text)),
            ],
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub fn record_app_run(&mut self, run_id: &str, package: &str, app_label: &str, started_ms: u128,
        finished: bool, stop_reason: &str, summary: &str, nodes: usize, templates: usize,
        edges: usize, explored: usize, blocked: usize, needs_input: usize,
        skipped_from_memory: usize, new_discoveries: usize, pages_done: usize,
        pages_total: usize, buttons_done: usize, buttons_total: usize) {
        let coverage = if pages_total + buttons_total == 0 { 0 }
            else { (pages_done + buttons_done) * 100 / (pages_total + buttons_total) };
        self.exec(
            "INSERT INTO app_runs(run_id,package,app_label,started_ms,finished,stop_reason,summary,nodes,templates,edges,explored,blocked,needs_input,skipped_from_memory,new_discoveries,pages_done,pages_total,buttons_done,buttons_total,coverage_percent) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20) \
             ON CONFLICT(run_id) DO UPDATE SET finished=excluded.finished,stop_reason=excluded.stop_reason,summary=excluded.summary,nodes=excluded.nodes,templates=excluded.templates,edges=excluded.edges,explored=excluded.explored,blocked=excluded.blocked,needs_input=excluded.needs_input,skipped_from_memory=excluded.skipped_from_memory,new_discoveries=excluded.new_discoveries,pages_done=excluded.pages_done,pages_total=excluded.pages_total,buttons_done=excluded.buttons_done,buttons_total=excluded.buttons_total,coverage_percent=excluded.coverage_percent,updated=unixepoch()",
            libsql::params![
                run_id.to_string(), package.to_string(), app_label.to_string(),
                started_ms as i64, finished as i64, stop_reason.to_string(), summary.to_string(),
                nodes as i64, templates as i64, edges as i64, explored as i64, blocked as i64,
                needs_input as i64, skipped_from_memory as i64, new_discoveries as i64,
                pages_done as i64, pages_total as i64, buttons_done as i64, buttons_total as i64,
                coverage as i64,
            ],
        );
    }
    /// Vector nearest known page for this app (libSQL cosine index), scored
    /// in Rust against the stored text so the caller gets a real cosine.
    pub fn similar_app_screen(&self, package: &str, text: &str) -> Option<(f32, AppScreenMemory)> {
        let load = self.load_explore_memory(package);
        let qv = embed(text);
        load.screens.into_iter().filter(|s| !s.external).map(|s| {
            let stored = if s.text_summary.is_empty() {
                format!("{} {}", s.title, s.labels.replace('|', " "))
            } else { s.text_summary.clone() };
            (cosine(&qv, &embed(&stored)), s)
        }).max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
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
    #[test] fn explore_memory_roundtrips_pages_buttons_and_runs() {
        let dir = std::env::temp_dir().join(format!("tinydroid-explore-mem-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("memory.jsonl").to_string_lossy().into_owned();
        let mut m = Memory::load(Some(path.clone()));
        assert!(m.has_db());
        assert!(m.load_explore_memory("com.example.contacts_manager").screens.is_empty());
        let screen = AppScreenMemory {
            package: "com.example.contacts_manager".into(), app_label: "Contacts manager".into(),
            template_key: "tpl-list".into(), fingerprint: "fp-list".into(), title: "CONTACTS".into(),
            activity: "com.example.contacts_manager/.MainActivity".into(),
            labels: "NEW|Search|Alexander Jones".into(),
            text_summary: "contacts new search alexander jones".into(),
            screenshot: "runs/x/nodes/screen_0001.jpg".into(), depth: 0, tree_empty: true,
            external: false, done: true, edges_total: 2, edges_done: 2, visit_count: 1,
        };
        m.record_app_screen("runs/x", &screen);
        let edge = AppEdgeMemory {
            package: screen.package.clone(), edge_key: "key-new".into(),
            from_template: "tpl-list".into(), from_fingerprint: "fp-list".into(),
            label: "NEW".into(), source: "ocr".into(), safety: "safe".into(),
            action_json: "{\"tool\":\"tap\",\"x\":620,\"y\":120}".into(),
            selector_json: "{\"element_id\":\"\",\"tree_text\":\"\",\"ocr_text\":\"NEW\",\"bounds\":[560,80,680,160],\"relative\":[0.8600,0.0900]}".into(),
            status: "explored".into(), result: "new_screen: Add Contact".into(),
            to_template: "tpl-add".into(), to_fingerprint: "fp-add".into(),
            attempts: 1, successes: 0, noops: 0, crashes: 0, done: true,
            before_frame: "runs/x/edges/edge_0001-before.jpg".into(),
            after_frame: "runs/x/edges/edge_0001-after.jpg".into(),
        };
        m.record_app_edge("runs/x", &edge, true);
        // Discovery/skip upsert must not inflate attempt counters.
        m.record_app_edge("runs/x", &edge, false);
        m.record_app_run("runs/x", &screen.package, "Contacts manager", 123, true,
            "frontier_empty", "explored", 2, 2, 2, 1, 0, 0, 0, 4, 1, 1, 2, 2);
        drop(m);
        // Reload from the same DB file: this is the second explore run.
        let m = Memory::load(Some(path));
        let load = m.load_explore_memory("com.example.contacts_manager");
        assert_eq!(load.screens.len(), 1);
        assert_eq!(load.edges.len(), 1);
        assert!(load.screens[0].done);
        assert_eq!(load.edges[0].label, "NEW");
        assert_eq!(load.edges[0].result, "new_screen: Add Contact");
        assert_eq!(load.edges[0].attempts, 1, "skip upsert must not recount");
        assert_eq!(load.edges[0].successes, 1);
        assert_eq!(load.coverage_percent(), 100);
        let (score, found) = m.similar_app_screen("com.example.contacts_manager", "contacts search new alexander").unwrap();
        assert!(score > 0.5, "vector score {score}");
        assert_eq!(found.template_key, "tpl-list");
        assert!(m.load_explore_memory("com.other.app").screens.is_empty());
        let (package, label, score) = m.package_for_app_label("Contacts manager").unwrap();
        assert_eq!(package, "com.example.contacts_manager");
        assert_eq!(label, "Contacts manager");
        assert!(score >= 0.99, "score {score}");
        assert!(m.package_for_app_label("Calculator").is_none());
        assert!(score_app_candidate("Contacts manager", "Files", "CONTACTS", "NEW") < 0.6);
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
    }    fn tap(label: &str, x: f32, y: f32) -> ActionEvidence {
        ActionEvidence { signature: format!("tap:{label}"), kind: "tap".into(), typed: vec![],
            taps: vec![TapEvidence { x, y, label: label.into(), after_typing: false }], back_pressed: false, back_after_typing: false }
    }
    fn batch_form(name: &str) -> ActionEvidence {
        ActionEvidence { signature: format!("batch:type:{name}"), kind: "batch".into(),
            typed: vec![name.into(), "Tester".into(), "tinytest@example.com".into()], taps: vec![],
            back_pressed: false, back_after_typing: false }
    }
    const LIST: &str = "CONTACTS Search by name email phone city + NEW Charlotte Lopez";
    const FORM: &str = "Create Contact First name Last name Email Phone City CREATE CONTACT";
    #[test] fn verifier_create_advances_on_list_and_blocks_repeat_new() {
        // Exact user loop: detail -> back -> form filled -> CREATE tapped ->
        // list with +NEW -> model taps NEW again instead of advancing.
        let mut v = TaskVerifier::new("TinyTest-K7QX2");
        v.reset_for_task(CrudKind::Create);
        assert!(v.evaluate(LIST, "fp-list").is_none(), "no evidence yet");
        v.record_action(&tap("+ NEW", 635., 110.), LIST, 1280., "fp-list");
        assert_eq!(v.entry_taps, 1);
        assert!(v.evaluate(FORM, "fp-form").is_none());
        v.record_action(&batch_form("TinyTest-K7QX2"), FORM, 1280., "fp-form");
        assert!(v.evaluate(FORM, "fp-form2").is_none(), "typed but not saved");
        v.record_action(&tap("CREATE CONTACT", 360., 1240.), FORM, 1280., "fp-form2");
        assert!(v.save_tapped);
        let evidence = v.evaluate(LIST, "fp-list2").expect("create must advance on returned list");
        assert!(evidence.contains("typed=\"TinyTest-K7QX2\""), "{evidence}");
        assert!(evidence.contains("save_tapped=true"), "{evidence}");
        assert!(evidence.contains("screen=list"), "{evidence}");
        // Even if evaluation were missed, tapping NEW again is blocked.
        let blocked = v.check_action(&tap("+ NEW", 635., 110.), LIST, "fp-list2")
            .expect("repeat NEW must be blocked");
        assert!(blocked.contains("blocked repeated"), "{blocked}");
        assert!(v.state_summary(LIST).contains("do NOT tap NEW"));
    }
    #[test] fn verifier_create_ambiguous_does_not_advance() {
        let mut v = TaskVerifier::new("TinyTest-ABC12");
        v.reset_for_task(CrudKind::Create);
        v.record_action(&batch_form("TinyTest-ABC12"), FORM, 1280., "fp-form");
        // Still on form, validation error: no advance.
        assert!(v.evaluate("Create Contact First name Email is required CREATE CONTACT", "fp-err").is_none());
        // Save tapped but destination unknown: no advance.
        v.record_action(&tap("CREATE CONTACT", 360., 1240.), FORM, 1280., "fp-form");
        assert!(v.evaluate("Please wait", "fp-wait").is_none());
        // Success text advances even without list classification.
        assert!(v.evaluate("Contact created successfully", "fp-ok").is_some());
    }
    #[test] fn verifier_read_update_delete_transitions() {
        let mut v = TaskVerifier::new("TinyTest-K7QX2");
        v.typed_all.push("TinyTest-K7QX2".into());
        v.reset_for_task(CrudKind::Read);
        assert!(v.evaluate(LIST, "fp1").is_none(), "record not visible/opened yet");
        let detail = "TinyTest-K7QX2 Tester tinytest@example.com Phone City Edit Delete";
        let ev = v.evaluate(detail, "fp2").expect("detail with record completes read");
        assert!(ev.contains("read evidence"), "{ev}");
        v.reset_for_task(CrudKind::Update);
        v.record_action(&ActionEvidence { signature: "type:edited".into(), kind: "type".into(),
            typed: vec!["TinyTest-K7QX2 Edited".into()], taps: vec![], back_pressed: false, back_after_typing: false },
            "Edit Contact First name Last name Email SAVE", 1280., "fp3");
        assert!(v.evaluate("Edit Contact First name TinyTest-K7QX2 Edited SAVE", "fp4").is_none(),
            "edited but not saved");
        v.record_action(&tap("SAVE", 360., 1240.), "Edit Contact First name Email SAVE", 1280., "fp4");
        let ev = v.evaluate("CONTACTS Search NEW TinyTest-K7QX2 Edited", "fp5")
            .expect("edited value on list completes update");
        assert!(ev.contains("update evidence"), "{ev}");
        v.reset_for_task(CrudKind::Delete);
        v.record_action(&tap("Delete", 600., 200.), detail, 1280., "fp6");
        assert!(v.evaluate("Delete this contact? Cancel Delete", "fp7").is_none(),
            "dialog alone does not complete delete");
        v.record_action(&tap("Delete", 520., 770.), "Delete this contact? Cancel Delete", 1280., "fp7");
        assert!(v.confirm_tapped);
        let ev = v.evaluate("CONTACTS Search by name + NEW Charlotte Lopez", "fp8")
            .expect("list without record completes delete");
        assert!(ev.contains("delete evidence"), "{ev}");
        assert!(ev.contains("confirm_tapped=true"), "{ev}");
    }
    #[test] fn verifier_loop_breaker_same_action_and_cycle() {
        let mut v = TaskVerifier::new("TinyTest-K7QX2");
        v.reset_for_task(CrudKind::Create);
        let type_action = ActionEvidence { signature: "type:tinytest k7qx2".into(), kind: "type".into(),
            typed: vec!["TinyTest-K7QX2".into()], taps: vec![], back_pressed: false, back_after_typing: false };
        v.record_action(&type_action, FORM, 1280., "fp-form");
        assert!(v.check_action(&type_action, FORM, "fp-form").is_some(),
            "same type on same screen blocked");
        // list->form->list cycle, then entry tap again: blocked.
        let mut v = TaskVerifier::new("TinyTest-K7QX2");
        v.reset_for_task(CrudKind::Create);
        v.evaluate(LIST, "a"); v.evaluate(FORM, "b"); v.evaluate(LIST, "c");
        v.record_action(&batch_form("TinyTest-K7QX2"), FORM, 1280., "b");
        assert!(v.check_action(&tap("+ NEW", 635., 110.), LIST, "c").is_some());
    }
    #[test] fn unique_record_name_is_run_unique_and_in_task_titles() {
        let a = unique_record_name(12345);
        let b = unique_record_name(67890);
        assert!(a.starts_with("TinyTest-") && a.len() == 14, "{a}");
        assert_ne!(a, b);
        assert_eq!(a, unique_record_name(12345), "deterministic in seed");
        let t = Task::from_goal_with_record("Open the Contacts manager App and test the CRUD operations plz", &a);
        assert!(t[1].title.contains(&a), "{}", t[1].title);
        assert!(t[3].title.contains(&format!("{a} Edited")), "{}", t[3].title);
        // Legacy TinyTest evidence is still accepted.
        let mut v = TaskVerifier::new(&a);
        v.reset_for_task(CrudKind::Create);
        v.record_action(&batch_form("TinyTest"), FORM, 1280., "fp");
        v.record_action(&tap("CREATE CONTACT", 360., 1240.), FORM, 1280., "fp");
        assert!(v.evaluate(LIST, "fp2").is_some());
        // State round-trips across the app-launch re-exec.
        let restored = TaskVerifier::decode_state(&a, &v.encode_state());
        assert!(restored.save_tapped && restored.typed_all.iter().any(|x| x == "TinyTest"));
    }
    #[test] fn classify_contacts_list_with_rows_is_list_not_form() {
        // Exact OCR shape from the 31 Dec run: heading + search placeholder
        // + rows of emails/phones. Field words everywhere, still a list.
        let list = "[35,90,233,26] CONTACTS 8\n[61,218,484,29] Q Search name, email, phone, city...\n[56,343,296,49] AR Abigail Rivera\n[150,396,395,24] abigail.rivera@x.dummyjson.com\n[150,439,226,16] +91 228-363-7806\n[56,523,340,49] AJ Alexander Jones\n[150,576,429,24] alexander.jones@x.dummyjson.com\n[150,619,226,16] +91 555-010-2030";
        assert_eq!(classify_screen(list), ScreenKind::List);
        assert_eq!(classify_screen(FORM), ScreenKind::Form);
        assert_eq!(classify_screen("Edit Contact First name Last name Email Phone SAVE"), ScreenKind::Form);
        assert_eq!(classify_screen("TinyTest-K7QX2 Tester tinytest@example.com Phone City Edit Delete"), ScreenKind::Detail);
    }
    #[test] fn back_after_typing_to_list_resets_unsaved_create() {
        let mut v = TaskVerifier::new("TinyTest-5C782");
        v.reset_for_task(CrudKind::Create);
        v.evaluate(LIST, "a");
        v.record_action(&tap("+ NEW", 630., 106.), LIST, 1280., "a");
        v.evaluate(FORM, "b");
        let mut batch = batch_form("TinyTest-5C782");
        batch.back_pressed = true;
        batch.back_after_typing = true;
        let notes = v.record_action(&batch, FORM, 1280., "b");
        assert!(notes.iter().any(|n| n.contains("back_after_typing=true")), "{notes:?}");
        assert!(v.pending_back_after_typing);
        // Destination is the list: form closed unsaved.
        let notes = v.observe_destination(LIST);
        assert!(notes.iter().any(|n| n.contains("closed without saving")), "{notes:?}");
        assert!(v.unsaved_back_reset);
        assert!(v.typed_task.is_empty() && v.typed_unique().is_none());
        assert_eq!(v.entry_taps, 0);
        assert!(!v.save_tapped);
        assert!(v.evaluate(LIST, "c").is_none(), "unsaved create must not advance");
        let summary = v.state_summary(LIST);
        assert!(summary.contains("screen=list"), "{summary}");
        assert!(summary.contains("closed without saving"), "{summary}");
        assert!(summary.contains("refill"), "{summary}");
        // One re-entry is allowed, not blocked as a repeat-create loop.
        assert!(v.check_action(&tap("+ NEW", 630., 106.), LIST, "c").is_none());
        // State round-trips.
        let restored = TaskVerifier::decode_state("TinyTest-5C782", &v.encode_state());
        assert!(restored.unsaved_back_reset);
    }
    #[test] fn back_closing_keyboard_only_keeps_form_evidence() {
        let mut v = TaskVerifier::new("TinyTest-5C782");
        v.reset_for_task(CrudKind::Create);
        v.record_action(&tap("+ NEW", 630., 106.), LIST, 1280., "a");
        let mut batch = batch_form("TinyTest-5C782");
        batch.back_pressed = true;
        batch.back_after_typing = true;
        v.record_action(&batch, FORM, 1280., "b");
        let notes = v.observe_destination(FORM);
        assert!(notes.iter().any(|n| n.contains("keyboard only")), "{notes:?}");
        assert!(!v.unsaved_back_reset);
        assert!(v.typed_unique().is_some());
        assert!(v.state_summary(FORM).contains("tap save/create once"));
    }

    #[test] fn create_detail_without_save_label_advances_then_read_immediately() {
        // Exact 31 Dec 00:44 shape: typed unique record, save tap label was
        // not inferred, destination is detail with the record visible.
        let mut v = TaskVerifier::new("TinyTest-C2DPE");
        v.reset_for_task(CrudKind::Create);
        v.record_action(&batch_form("TinyTest-C2DPE"), FORM, 1280., "fp-form");
        assert!(!v.save_tapped);
        let detail = "TinyTest-C2DPE Tester tinytest@example.com Phone City Edit Delete";
        assert!(v.state_summary(detail).contains("Create is complete"), "{}", v.state_summary(detail));
        let ev = v.evaluate(detail, "fp-detail").expect("detail record visible completes create");
        assert!(ev.contains("inferred_save=true"), "{ev}");
        assert!(ev.contains("screen=detail"), "{ev}");
        assert!(v.save_tapped, "save inferred from form->detail transition");
        // Same capture, next task: Read passes immediately, no LLM needed.
        v.reset_for_task(CrudKind::Read);
        let ev = v.evaluate(detail, "fp-detail").expect("detail fields visible completes read immediately");
        assert!(ev.contains("read evidence"), "{ev}");
    }
    #[test] fn assertion_pass_fail_are_evidence_not_fatal() {
        let mut v = TaskVerifier::new("TinyTest-C2DPE");
        v.reset_for_task(CrudKind::Create);
        v.record_action(&batch_form("TinyTest-C2DPE"), FORM, 1280., "fp-form");
        let detail = "TinyTest-C2DPE Tester tinytest@example.com Phone City Edit Delete";
        let note = v.record_assertion("assert_text", "TinyTest-C2DPE", true, detail);
        assert!(note.contains("passed"), "{note}");
        assert_eq!(v.assertion_passes, 1);
        assert!(v.asserted_record_visible);
        assert!(v.evaluate(detail, "fp-detail").is_some(), "passing assert + detail advances create");
        let note = v.record_assertion("assert_text", "NoSuchRecord", false, detail);
        assert!(note.contains("failed"), "{note}");
        assert_eq!(v.assertion_failures, 1);
        // Delete: asserted absence after confirm completes even on a
        // search-empty screen that does not classify as list.
        v.reset_for_task(CrudKind::Delete);
        v.record_action(&tap("Delete", 600., 200.), detail, 1280., "fp-detail");
        v.record_action(&tap("Delete", 520., 770.), "Delete this contact? Cancel Delete", 1280., "fp-dialog");
        let empty = "Search TinyTest-C2DPE No contacts found";
        // Record text is in the search box, so absence is asserted by host
        // checking tree+OCR for the row; verifier trusts asserted_gone.
        let note = v.record_assertion("assert_gone", "TinyTest-C2DPE", true, "No contacts found");
        assert!(note.contains("passed"), "{note}");
        assert!(v.asserted_record_gone);
        let ev = v.evaluate(empty, "fp-empty").expect("asserted absence completes delete");
        assert!(ev.contains("asserted_gone=true"), "{ev}");
        // Assertion state round-trips.
        let restored = TaskVerifier::decode_state("TinyTest-C2DPE", &v.encode_state());
        assert!(restored.asserted_record_gone && restored.assertion_passes >= 1);
    }
    #[test] fn bottom_tap_after_typing_infers_save_without_label() {
        let mut v = TaskVerifier::new("TinyTest-C2DPE");
        v.reset_for_task(CrudKind::Create);
        // One batch: type fields, then tap the bottom primary button whose
        // OCR/tree label was missed (empty label, y=1100 of 1280 = 86%).
        let batch = ActionEvidence { signature: "batch:form+bottom".into(), kind: "batch".into(),
            typed: vec!["TinyTest-C2DPE".into(), "Tester".into()],
            taps: vec![TapEvidence { x: 360., y: 1100., label: String::new(), after_typing: true }],
            back_pressed: false, back_after_typing: false };
        let notes = v.record_action(&batch, FORM, 1280., "fp-form");
        assert!(v.save_tapped, "bottom tap after typing is save: {notes:?}");
        assert!(notes.iter().any(|n| n.contains("save_tapped=true")), "{notes:?}");
        // A field tap before typing at the same height is not save.
        let mut v2 = TaskVerifier::new("TinyTest-C2DPE");
        v2.reset_for_task(CrudKind::Create);
        let field = ActionEvidence { signature: "tap:field".into(), kind: "tap".into(), typed: vec![],
            taps: vec![TapEvidence { x: 360., y: 1100., label: "City".into(), after_typing: false }],
            back_pressed: false, back_after_typing: false };
        v2.record_action(&field, FORM, 1280., "fp-form");
        assert!(!v2.save_tapped);
        // Update: edited value visible on detail infers save too.
        let mut v3 = TaskVerifier::new("TinyTest-C2DPE");
        v3.reset_for_task(CrudKind::Update);
        v3.record_action(&ActionEvidence { signature: "type:edited".into(), kind: "type".into(),
            typed: vec!["TinyTest-C2DPE Edited".into()], taps: vec![], back_pressed: false, back_after_typing: false },
            "Edit Contact First name Email SAVE", 1280., "fp-edit");
        assert!(!v3.save_tapped);
        let ev = v3.evaluate("TinyTest-C2DPE Edited Tester tinytest@example.com Edit Delete", "fp-detail")
            .expect("edited value on detail completes update without save label");
        assert!(ev.contains("inferred_save=true"), "{ev}");
    }
}
