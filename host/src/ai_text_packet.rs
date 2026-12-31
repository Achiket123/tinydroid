//! OCR/tree/diff text packet (preview/shadow mode first).
//!
//! A generic synthetic element view of one stable screen: accessibility
//! tree elements merged with OCR lines, a text diff against the previous
//! screen, storyboard transient events, and harness checker state. It is
//! generated so a human can inspect exactly what a text-first model input
//! would look like. In `preview` mode (the default) it is saved, logged
//! and shown in the sidebar, but model input is unchanged. `on` appends
//! it to the existing context packet experimentally; `off` disables it.
//! Nothing here knows about a particular app.

use crate::ai_ocr::{self, OcrResult};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextPacketMode {
    #[default]
    Preview,
    Off,
    On,
}
impl TextPacketMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "preview" | "shadow" => Some(Self::Preview),
            "off" | "false" | "no" | "disabled" | "disable" | "0" | "none" => Some(Self::Off),
            "on" | "true" | "yes" | "enabled" | "enable" | "1" => Some(Self::On),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self { Self::Preview => "preview", Self::Off => "off", Self::On => "on" }
    }
    pub fn enabled(self) -> bool { self != Self::Off }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Element {
    pub role: String,
    pub label: String,
    pub value: String,
    pub bounds: [i32; 4],
    pub confidence: f32,
    pub source: String,
    pub clickable: bool,
    pub enabled: bool,
    pub selected: bool,
}
impl Element {
    fn center(&self) -> (i32, i32) {
        ((self.bounds[0] + self.bounds[2]) / 2, (self.bounds[1] + self.bounds[3]) / 2)
    }
    fn normalized(&self) -> String { ai_ocr::normalize_text(&self.label) }
}

#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub template: String,
    pub kind: String,
    pub title: String,
    pub fingerprint: String,
    pub elements: Vec<Element>,
    /// (masked normalized key, display text) for diffing.
    pub lines: Vec<(String, String)>,
}

#[derive(Clone, Debug, Default)]
pub struct PacketInput {
    pub step: usize,
    pub kind: String,
    pub template: String,
    pub width: i32,
    pub height: i32,
    pub fingerprint: String,
    pub tree: String,
    pub ocr: Option<OcrResult>,
    pub ocr_unavailable: bool,
    pub previous: Option<Snapshot>,
    pub dt_ms: u64,
    pub transient_text: String,
    pub events: Vec<String>,
    pub active_task: String,
    pub pending_checks: Vec<String>,
    /// proven | not_proven | unknown
    pub outcome: String,
    pub outcome_reason: String,
    pub next_hint: String,
    pub image_policy: String,
    pub image_reason: String,
    /// Values the harness typed / expects (test value, edited value).
    pub values: Vec<String>,
    pub mode: TextPacketMode,
    pub max_elements: usize,
    pub max_chars: usize,
}

#[derive(Clone, Debug)]
pub struct Packet {
    pub text: String,
    pub snapshot: Snapshot,
    pub chars: usize,
    pub est_tokens: usize,
    pub elements: usize,
    pub diff_lines: usize,
    /// Compact delta for log/artifact when the screen is unchanged.
    /// `text` always retains the full packet for panel/report.
    pub delta_text: String,
    pub unchanged: bool,
}

fn clean_label(label: &str) -> String {
    label.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(90).collect()
}

fn is_error_text(normalized: &str) -> bool {
    if normalized.contains("no error") { return false; }
    ["is required", "required", "invalid", "not valid", "error", "failed", "failure",
     "could not", "cannot", "can t", "please enter", "must be", "try again", "went wrong"]
        .iter().any(|p| normalized == *p || normalized.contains(&format!(" {p}")) || normalized.starts_with(&format!("{p} ")))
}

fn tree_role(role: &str, label: &str, clickable: bool, kind: &str) -> String {
    let r = role.to_ascii_lowercase();
    let n = ai_ocr::normalize_text(label);
    if is_error_text(&n) { return "error".into(); }
    if r.contains("edittext") || r.contains("textfield") || r.contains("textinput")
        || r.contains("searchview") || r.contains("autocomplete") { return "input".into(); }
    if r.contains("switch") || r.contains("checkbox") || r.contains("toggle") || r.contains("radio") { return "toggle".into(); }
    if r.contains("button") || r.contains("fab") || r.contains("floatingaction") { return "button".into(); }
    if r.contains("tab") { return "tab".into(); }
    if r.contains("image") { return if clickable { "button".into() } else { "image".into() }; }
    if clickable { return if kind == "list" { "item".into() } else { "button".into() }; }
    "text".into()
}

fn parse_tree(tree: &str, kind: &str) -> Vec<Element> {
    let mut out = Vec::new();
    for line in tree.lines() {
        let f: Vec<&str> = line.splitn(8, '\t').collect();
        if f.len() != 8 { continue; }
        let nums: Vec<i32> = f[1..5].iter().filter_map(|v| v.parse().ok()).collect();
        if nums.len() != 4 { continue; }
        let flags = f[5];
        let label = clean_label(f[7].trim());
        let clickable = flags.contains('c') || flags.contains('l');
        let role = tree_role(f[6], &label, clickable, kind);
        if label.is_empty() && !clickable && role != "input" { continue; }
        let value = if role == "input" && label != "[redacted]" { label.clone() } else { String::new() };
        out.push(Element {
            role, label: if label == "[redacted]" { "[redacted]".into() } else { label }, value,
            bounds: [nums[0], nums[1], nums[2], nums[3]], confidence: 1.0,
            source: "tree".into(), clickable, enabled: flags.contains('e'),
            selected: flags.contains('s'),
        });
    }
    out
}

/// Group OCR words into reading lines: same vertical band, left to right.
fn ocr_lines(ocr: &OcrResult) -> Vec<(String, [i32; 4], f32)> {
    let mut words: Vec<_> = ocr.words.iter().filter(|w| !w.text.trim().is_empty()).collect();
    words.sort_by_key(|w| (w.top, w.left));
    let mut lines: Vec<Vec<&crate::ai_ocr::OcrWord>> = Vec::new();
    for word in words {
        let placed = lines.iter_mut().rev().take(4).find(|line| {
            let top = line.iter().map(|w| w.top).min().unwrap_or(0);
            let bottom = line.iter().map(|w| w.top + w.height).max().unwrap_or(0);
            let overlap = (bottom.min(word.top + word.height) - top.max(word.top)).max(0);
            overlap * 2 >= word.height.max(1).min((bottom - top).max(1)) || ((word.top + word.height / 2) - (top + bottom) / 2).abs() <= word.height.max(10) / 3
        });
        match placed {
            Some(line) => line.push(word),
            None => lines.push(vec![word]),
        }
    }
    let mut out: Vec<(String, [i32; 4], f32)> = lines.into_iter().map(|mut line| {
        line.sort_by_key(|w| w.left);
        // Split a line at a wide horizontal gap: separate controls/columns
        // on one row (title + NEW button) are separate elements.
        let mut groups: Vec<Vec<&crate::ai_ocr::OcrWord>> = vec![vec![]];
        for word in line {
            let gap = groups.last().and_then(|g: &Vec<&crate::ai_ocr::OcrWord>| g.last())
                .map(|prev| word.left - (prev.left + prev.width)).unwrap_or(0);
            if gap > 72 && !groups.last().map(|g| g.is_empty()).unwrap_or(true) {
                groups.push(vec![]);
            }
            groups.last_mut().unwrap().push(word);
        }
        groups.into_iter().filter(|g| !g.is_empty()).map(|group| {
            let text = clean_label(&group.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" "));
            let left = group.iter().map(|w| w.left).min().unwrap_or(0);
            let top = group.iter().map(|w| w.top).min().unwrap_or(0);
            let right = group.iter().map(|w| w.left + w.width).max().unwrap_or(left);
            let bottom = group.iter().map(|w| w.top + w.height).max().unwrap_or(top);
            let conf = group.iter().map(|w| w.confidence).sum::<f32>() / group.len() as f32 / 100.0;
            (text, [left, top, right, bottom], conf.clamp(0.0, 1.0))
        }).collect::<Vec<_>>()
    }).flatten().collect();
    out.sort_by_key(|(_, b, _)| (b[1], b[0]));
    out
}

fn ocr_role(label: &str, bounds: [i32; 4], kind: &str, height: i32) -> (String, bool) {
    let n = ai_ocr::normalize_text(label);
    let words = n.split_whitespace().count();
    if is_error_text(&n) { return ("error".into(), false); }
    if n.starts_with("search") || n.contains("search ") && (label.contains("...") || label.contains('…')) {
        return ("input".into(), true);
    }
    let button_words = ["new", "add", "create", "save", "submit", "done", "cancel", "confirm",
        "delete", "remove", "edit", "next", "continue", "login", "sign in", "send", "apply",
        "retry", "ok", "yes", "no", "back", "close", "open", "start", "update", "publish"];
    let starts_button = button_words.iter().any(|w| n == *w || n.starts_with(&format!("{w} ")));
    if starts_button && words <= 4 { return ("button".into(), true); }
    if label.starts_with('+') && words <= 3 { return ("button".into(), true); }
    if bounds[1] < 170 && words <= 5 && height > 0 { return ("title".into(), false); }
    if kind == "list" { return ("item".into(), true); }
    if kind == "form" && label.ends_with('*') { return ("label".into(), false); }
    ("text".into(), false)
}

fn parse_ocr(ocr: &OcrResult, kind: &str, height: i32) -> Vec<Element> {
    ocr_lines(ocr).into_iter().filter(|(text, _, _)| !text.is_empty()).map(|(label, bounds, conf)| {
        let (role, clickable) = ocr_role(&label, bounds, kind, height);
        let value = if role == "input" && !label.to_ascii_lowercase().starts_with("search") { label.clone() } else { String::new() };
        Element { role, label, value, bounds, confidence: conf, source: "ocr".into(),
            clickable, enabled: true, selected: false }
    }).collect()
}

fn overlap_ratio(a: [i32; 4], b: [i32; 4]) -> f32 {
    let x = (a[2].min(b[2]) - a[0].max(b[0])).max(0) as f32;
    let y = (a[3].min(b[3]) - a[1].max(b[1])).max(0) as f32;
    let inter = x * y;
    let area_a = ((a[2] - a[0]).max(0) * (a[3] - a[1]).max(0)) as f32;
    let area_b = ((b[2] - b[0]).max(0) * (b[3] - b[1]).max(0)) as f32;
    if area_a <= 0.0 || area_b <= 0.0 { return 0.0; }
    inter / area_a.min(area_b)
}

fn merge_elements(tree: Vec<Element>, ocr: Vec<Element>) -> Vec<Element> {
    let mut out = tree;
    for mut candidate in ocr {
        let cn = candidate.normalized();
        let existing = out.iter_mut().find(|e| {
            let en = e.normalized();
            !cn.is_empty() && (en == cn || en.contains(&cn) || cn.contains(&en))
                && (overlap_ratio(e.bounds, candidate.bounds) > 0.3
                    || (e.center().1 - candidate.center().1).abs() <= 36)
        });
        match existing {
            Some(e) => {
                e.source = "tree+ocr".into();
                e.confidence = candidate.confidence;
                if candidate.label.len() > e.label.len() && e.role != "input" {
                    e.label = candidate.label.clone();
                }
                if e.role == "text" && candidate.role != "text" { e.role = candidate.role.clone(); }
                // Bounds union: a tiny tree node must not shrink the
                // OCR-proven title/label box.
                e.bounds = [e.bounds[0].min(candidate.bounds[0]), e.bounds[1].min(candidate.bounds[1]),
                    e.bounds[2].max(candidate.bounds[2]), e.bounds[3].max(candidate.bounds[3])];
                // Clickable needs tree/action evidence. OCR guessing a
                // row/label is clickable made EMAIL/PHONE look tappable.
                e.clickable = e.clickable || (candidate.clickable
                    && matches!(candidate.role.as_str(), "button" | "input"));
            }
            None => {
                candidate.source = "ocr".into();
                out.push(candidate);
            }
        }
    }
    out
}


fn is_field_label(normalized: &str) -> bool {
    matches!(normalized, "id" | "sku" | "email" | "phone" | "mobile" | "city" | "address"
        | "location" | "status" | "sync status" | "state" | "price" | "total" | "amount"
        | "quantity" | "stock" | "availability" | "category" | "type" | "date" | "time"
        | "created" | "updated" | "due" | "author" | "owner" | "assignee" | "priority"
        | "rating" | "description" | "notes" | "note" | "tags" | "website" | "username"
        | "account" | "balance" | "order" | "invoice" | "reference" | "version" | "size" | "weight")
}
fn looks_like_value(label: &str) -> bool {
    let n = ai_ocr::normalize_text(label);
    label.contains('@') || label.starts_with("http") || label.starts_with("www.")
        || n.starts_with("id ") || n.starts_with("sku ")
        || matches!(n.as_str(), "synced" | "active" | "inactive" | "pending" | "completed"
            | "in stock" | "out of stock" | "shipped" | "delivered" | "-")
        || (label.chars().filter(|c| c.is_ascii_digit()).count() >= 7
            && label.chars().all(|c| c.is_ascii_digit() || "+- ()".contains(c)))
        || (label.starts_with('$') && label.chars().any(|c| c.is_ascii_digit()))
}
fn refine_elements(elements: &mut Vec<Element>, kind: &str) {
    // Merge adjacent title fragments in the header band (CONTACT + // + DETAIL).
    let mut merged: Vec<Element> = Vec::new();
    for e in elements.drain(..) {
        let joinable = e.bounds[1] < 170 && !matches!(e.role.as_str(), "button" | "input" | "error");
        if joinable {
            if let Some(prev) = merged.iter_mut().rev().find(|p: &&mut Element| {
                p.bounds[1] < 170 && !matches!(p.role.as_str(), "button" | "input" | "error")
                    && (p.center().1 - e.center().1).abs() <= 28
                    && e.bounds[0] - p.bounds[2] <= 90 && e.bounds[0] >= p.bounds[0]
            }) {
                if !prev.normalized().contains(&e.normalized()) {
                    prev.label = clean_label(&format!("{} {}", prev.label, e.label));
                }
                prev.bounds = [prev.bounds[0].min(e.bounds[0]), prev.bounds[1].min(e.bounds[1]),
                    prev.bounds[2].max(e.bounds[2]), prev.bounds[3].max(e.bounds[3])];
                prev.role = "title".into();
                prev.clickable = false;
                if prev.source != e.source { prev.source = "tree+ocr".into(); }
                continue;
            }
        }
        merged.push(e);
    }
    *elements = merged;
    let mut previous_was_label = false;
    for e in elements.iter_mut() {
        let n = e.normalized();
        let initials = e.label.chars().count() <= 3
            && e.label.chars().all(|c| c.is_ascii_uppercase());
        if initials && e.role == "item" {
            e.role = "text".into(); e.clickable = false;
        } else if is_field_label(&n) && !matches!(e.role.as_str(), "input" | "button" | "error") {
            e.role = "label".into(); e.clickable = false;
        } else if previous_was_label && !matches!(e.role.as_str(), "input" | "button" | "error" | "title") {
            e.role = if e.clickable && (e.label.contains('@') || e.label.starts_with("http")) { "link".into() } else { "value".into() };
            if e.role == "value" { e.clickable = false; }
        } else if looks_like_value(&e.label) && matches!(e.role.as_str(), "item" | "text" | "button") {
            e.role = if e.clickable && e.source.contains("tree") && (e.label.contains('@') || e.label.starts_with("http")) {
                "link".into()
            } else { "value".into() };
            if e.role == "value" { e.clickable = false; }
        }
        if kind == "detail" && e.role == "item" {
            e.role = "text".into(); e.clickable = false;
        }
        if matches!(e.role.as_str(), "label" | "value" | "text" | "title" | "error" | "image") {
            e.clickable = false;
        }
        previous_was_label = e.role == "label";
    }
}

fn priority(e: &Element) -> u8 {
    match e.role.as_str() {
        "error" => 0,
        "input" => 1,
        "button" => 2,
        "title" => 3,
        "toggle" | "tab" => 4,
        "item" => 5,
        "label" | "value" | "link" => 6,
        _ => 7,
    }
}

/// Mask volatile status text (clock, date, RAM/cache, battery) so it does
/// not flap the diff. Returns None for a line that is only volatile.
pub fn mask_volatile(display: &str) -> Option<String> {
    let n = ai_ocr::normalize_text(display);
    if n.is_empty() { return None; }
    let volatile_words = ["ram", "cache", "mb", "gb", "kb", "battery", "charging",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december", "am", "pm"];
    let mut kept: Vec<String> = Vec::new();
    let mut masked_any = false;
    for word in n.split_whitespace() {
        let is_number = word.chars().all(|c| c.is_ascii_digit() || c == '.');
        let number_unit = ["mb", "gb", "kb", "tb"].iter().any(|unit| word.strip_suffix(unit)
            .is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit() || c == '.')));
        if volatile_words.contains(&word) || number_unit || (is_number && word.len() <= 4 && n.split_whitespace().count() <= 6) {
            masked_any = true;
            continue;
        }
        kept.push(word.to_string());
    }
    if kept.is_empty() { return None; }
    if masked_any && kept.len() <= 1 && kept[0].len() <= 3 { return None; }
    Some(kept.join(" "))
}

fn snapshot_lines(elements: &[Element]) -> Vec<(String, String)> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for e in elements {
        if e.label.is_empty() || e.label == "[redacted]" { continue; }
        if e.bounds[3] <= 64 && !matches!(e.role.as_str(), "button" | "input") { continue; } // status bar
        if let Some(key) = mask_volatile(&e.label) {
            // Numeric/status-only lines flap and are not meaningful diff.
            if !key.chars().any(|c| c.is_ascii_alphabetic()) { continue; }
            if seen.insert(key.clone()) { out.push((key, e.label.clone())); }
        }
    }
    out
}

fn quote(s: &str) -> String { format!("{:?}", clean_label(s)) }

pub fn build(input: &PacketInput) -> Packet {
    let tree_elements = parse_tree(&input.tree, &input.kind);
    let tree_empty = tree_elements.iter().all(|e| e.label.is_empty()) && input.tree.trim().is_empty();
    let ocr_elements = input.ocr.as_ref().map(|o| parse_ocr(o, &input.kind, input.height)).unwrap_or_default();
    let source = match (!tree_elements.is_empty(), !ocr_elements.is_empty()) {
        (true, true) => "tree+ocr", (true, false) => "tree", (false, true) => "ocr", (false, false) => "none",
    };
    let mut elements = merge_elements(tree_elements, ocr_elements);
    // Status-bar clock/RAM/cache is noise for a model packet and flaps
    // every diff; app headers below the status band are kept.
    elements.retain(|e| !(e.bounds[3] <= 64
        && !matches!(e.role.as_str(), "button" | "input")
        && mask_volatile(&e.label).is_none()));
    elements.sort_by_key(|e| (e.bounds[1] / 28, e.bounds[0], e.bounds[1]));
    refine_elements(&mut elements, &input.kind);
    let total_elements = elements.len();
    // Cap by priority, then present in reading order with stable E ids.
    let cap = input.max_elements.clamp(1, 80);
    if elements.len() > cap {
        let mut indexed: Vec<(usize, Element)> = elements.into_iter().enumerate().collect();
        indexed.sort_by_key(|(i, e)| (priority(e), e.bounds[1] / 28, e.bounds[0], *i));
        indexed.truncate(cap);
        elements = indexed.into_iter().map(|(_, e)| e).collect();
    }
    elements.sort_by_key(|e| (e.bounds[1] / 28, e.bounds[0], e.bounds[1]));
    let title = elements.iter()
        .filter(|e| e.bounds[1] < 200 && !e.label.is_empty() && e.role != "button")
        .max_by_key(|e| (e.bounds[3] - e.bounds[1], e.label.len()))
        .map(|e| e.label.clone()).unwrap_or_default();
    let lines = snapshot_lines(&elements);
    let snapshot = Snapshot {
        template: input.template.clone(), kind: input.kind.clone(), title: title.clone(),
        fingerprint: input.fingerprint.clone(), elements: elements.clone(), lines: lines.clone(),
    };

    // Diff against the previous snapshot (masked volatile text).
    let (mut gone, mut appeared) = (Vec::new(), Vec::new());
    let (from_kind, from_template) = match &input.previous {
        Some(prev) => {
            let current: BTreeSet<&str> = lines.iter().map(|(k, _)| k.as_str()).collect();
            let before: BTreeSet<&str> = prev.lines.iter().map(|(k, _)| k.as_str()).collect();
            for (key, display) in &prev.lines {
                if !current.contains(key.as_str()) { gone.push(display.clone()); }
            }
            for (key, display) in &lines {
                if !before.contains(key.as_str()) { appeared.push(display.clone()); }
            }
            (prev.kind.clone(), prev.template.clone())
        }
        None => ("none".into(), "none".into()),
    };
    let diff_cap = 12usize;
    let gone_omitted = gone.len().saturating_sub(diff_cap);
    let appeared_omitted = appeared.len().saturating_sub(diff_cap);
    gone.truncate(diff_cap);
    appeared.truncate(diff_cap);
    let diff_lines = gone.len() + appeared.len();

    let errors: Vec<String> = elements.iter().filter(|e| e.role == "error").map(|e| e.label.clone()).collect();
    let mut events: Vec<String> = Vec::new();
    for event in &input.events {
        // Drop numeric-only OCR diff events and exact duplicates; the
        // appeared/disappeared pair must not repeat the same payload.
        let payload = event.split(['=', '[']).nth(1).unwrap_or("");
        if (event.starts_with("text_appeared") || event.starts_with("text_disappeared"))
            && !payload.chars().any(|c| c.is_ascii_alphabetic()) { continue; }
        if !events.contains(event) { events.push(event.clone()); }
    }
    if input.previous.as_ref().is_some_and(|p| p.kind != input.kind || p.template != input.template) {
        let ev = format!("template_changed({}->{})", from_kind, input.kind);
        if !events.iter().any(|e| e.contains("template_changed")) { events.insert(0, ev); }
    }
    if !errors.is_empty() && !events.iter().any(|e| e.contains("error_text")) {
        events.push("error_text".into());
    }
    if events.is_empty() { events.push("no_change".into()); }

    // Typed/expected value visible outside an input?
    let value_lines: Vec<String> = input.values.iter().filter(|v| !v.trim().is_empty()).map(|value| {
        let needle = ai_ocr::normalize_text(value);
        let outside = elements.iter().any(|e| e.role != "input" && e.normalized().contains(&needle))
            || (!input.transient_text.is_empty()
                && ai_ocr::normalize_text(&input.transient_text).contains(&needle)
                && input.kind != "form");
        let inside_only = !outside && elements.iter().any(|e| e.role == "input" && e.normalized().contains(&needle));
        let state = if outside { "true" }
            else if inside_only { "false" }
            else if input.ocr_unavailable && source != "tree" && source != "tree+ocr" { "unknown" }
            else { "false" };
        format!("+ value_visible_outside_input {} = {}", quote(value), state)
    }).collect();

    let mut body: Vec<String> = Vec::new();
    body.push(format!("SCREEN template={} kind={} title={} size={}x{} fingerprint={}",
        input.template, input.kind, quote(&title), input.width, input.height,
        &input.fingerprint[..12.min(input.fingerprint.len())]));
    body.push(format!("TREE empty={} source={} elements={}{}", tree_empty, source, elements.len(),
        if total_elements > elements.len() { format!(" ({} total, capped)", total_elements) } else { String::new() }));
    for (i, e) in elements.iter().enumerate() {
        let (cx, cy) = e.center();
        let mut line = format!("E{} {} {} bounds=[{},{},{},{}] center=[{},{}] conf={:.2} source={} clickable={} enabled={}",
            i + 1, e.role, quote(&e.label), e.bounds[0], e.bounds[1], e.bounds[2], e.bounds[3],
            cx, cy, e.confidence, e.source, e.clickable, e.enabled);
        if e.role == "input" { line.push_str(&format!(" value={}", quote(&e.value))); }
        if e.selected { line.push_str(" selected=true"); }
        body.push(line);
    }
    body.push(format!("DIFF from=template:{}({}) to=template:{}({}) capture_dt_ms={}",
        from_kind, from_template, input.kind, input.template, input.dt_ms));
    for display in &gone { body.push(format!("- text_gone {}", quote(display))); }
    if gone_omitted > 0 { body.push(format!("- text_gone ... +{gone_omitted} more")); }
    for display in &appeared { body.push(format!("+ text_appeared {}", quote(display))); }
    if appeared_omitted > 0 { body.push(format!("+ text_appeared ... +{appeared_omitted} more")); }
    if gone.is_empty() && appeared.is_empty() { body.push("  (no text diff)".into()); }
    body.push(format!("+ transient_text {}", if input.transient_text.trim().is_empty() { "none".into() } else { quote(&input.transient_text) }));
    body.push(format!("+ error_text {}", if errors.is_empty() { "none".into() } else { quote(&errors.join("; ")) }));
    body.extend(value_lines);
    body.push(format!("EVENTS {}", events.join(", ")));
    body.push(format!("CHECK active_task={} pending={:?} outcome={} reason={}",
        quote(&input.active_task), input.pending_checks,
        if input.outcome.is_empty() { "unknown" } else { &input.outcome },
        quote(&input.outcome_reason)));
    body.push(format!("NEXT_HINT {}", if input.next_hint.trim().is_empty() { "none".into() } else { input.next_hint.clone() }));
    body.push(format!("IMAGE current_policy={} preview_only={} would_send_image={} reason={}",
        input.image_policy, input.mode == TextPacketMode::Preview,
        input.image_policy, quote(&input.image_reason)));

    // Respect max_chars: drop middle element/diff lines, keep the tail
    // (EVENTS/CHECK/NEXT_HINT/IMAGE/TOKENS) intact.
    let max_chars = input.max_chars.clamp(600, 40_000);
    let render = |body: &[String]| -> String {
        let base = body.join("\n");
        let mut chars = base.len() + 64;
        for _ in 0..4 {
            let line = format!("TOKENS chars={} est_tokens~{} elements={} diff_lines={}",
                chars, chars.div_ceil(4), elements.len(), diff_lines);
            let actual = base.len() + 1 + line.len();
            if actual == chars { return format!("{base}\n{line}"); }
            chars = actual;
        }
        let line = format!("TOKENS chars={} est_tokens~{} elements={} diff_lines={}",
            chars, chars.div_ceil(4), elements.len(), diff_lines);
        format!("{base}\n{line}")
    };
    let mut text = render(&body);
    if text.len() > max_chars && body.len() > 8 {
        let tail_start = body.len().saturating_sub(5);
        let mut kept: Vec<String> = body[..2].to_vec();
        let mut omitted = 0usize;
        for line in &body[2..tail_start] {
            if render(&kept.iter().cloned().chain(body[tail_start..].iter().cloned()).collect::<Vec<_>>()).len() + line.len() + 40 <= max_chars {
                kept.push(line.clone());
            } else { omitted += 1; }
        }
        if omitted > 0 { kept.push(format!("... {omitted} line(s) omitted for max_chars={max_chars}")); }
        kept.extend(body[tail_start..].iter().cloned());
        text = render(&kept);
        if text.len() > max_chars {
            text = text.chars().take(max_chars.saturating_sub(16)).collect::<String>() + "\n... truncated";
        }
    }
    let chars = text.len();
    let unchanged = input.previous.as_ref().is_some_and(|p| {
        p.template == input.template && p.kind == input.kind && p.lines == lines
    }) && gone.is_empty() && appeared.is_empty();
    let delta_text = if unchanged {
        let mut delta = vec![
            format!("SCREEN unchanged template={} kind={} title={} fingerprint={}",
                input.template, input.kind, quote(&title),
                &input.fingerprint[..12.min(input.fingerprint.len())]),
            format!("DIFF capture_dt_ms={} (no meaningful text diff) elements={}", input.dt_ms, elements.len()),
            format!("CHECK active_task={} pending={:?} outcome={}",
                quote(&input.active_task), input.pending_checks,
                if input.outcome.is_empty() { "unknown" } else { &input.outcome }),
            format!("NEXT_HINT {}", if input.next_hint.trim().is_empty() { "none".into() } else { input.next_hint.clone() }),
            format!("IMAGE current_policy={} preview_only={}", input.image_policy, input.mode == TextPacketMode::Preview),
        ];
        let base = delta.join("\n");
        delta.push(format!("TOKENS delta_chars={} delta_est_tokens~{} full_chars={} full_est_tokens~{}",
            base.len() + 72, (base.len() + 72).div_ceil(4), chars, chars.div_ceil(4)));
        delta.join("\n")
    } else { text.clone() };
    Packet { text, snapshot, chars, est_tokens: chars.div_ceil(4), elements: elements.len(), diff_lines, delta_text, unchanged }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_ocr::OcrWord;

    fn ocr(words: &[(&str, i32, i32, i32, i32)]) -> OcrResult {
        OcrResult {
            text: String::new(), normalized: String::new(), hash: "x".into(),
            words: words.iter().map(|(t, l, top, w, h)| OcrWord {
                text: t.to_string(), left: *l, top: *top, width: *w, height: *h, confidence: 95.0,
            }).collect(),
        }
    }
    fn base() -> PacketInput {
        PacketInput {
            step: 6, kind: "list".into(), template: "abc123".into(), width: 720, height: 1280,
            fingerprint: "0123456789abcdef".into(), tree: String::new(),
            ocr: Some(ocr(&[
                ("CONTACTS", 40, 80, 220, 44), ("+", 585, 78, 24, 40), ("NEW", 615, 80, 70, 40),
                ("Search", 80, 185, 110, 36), ("name,", 200, 185, 90, 36), ("email,", 300, 185, 90, 36),
                ("phone,", 400, 185, 90, 36), ("city...", 500, 185, 90, 36),
                ("Abigail", 130, 300, 130, 40), ("Rivera", 270, 300, 110, 40),
                ("Alexander", 130, 430, 170, 40), ("Jones", 310, 430, 100, 40),
            ])),
            ocr_unavailable: false, previous: None, dt_ms: 2072,
            transient_text: String::new(), events: vec!["template_changed(form->list)".into()],
            active_task: "Create: add a new item named exactly TinyTest-M82K7 and save it".into(),
            pending_checks: vec!["typed_value_visible(\"TinyTest-M82K7\")".into()],
            outcome: "not_proven".into(), outcome_reason: "typed value not visible outside input".into(),
            next_hint: "search for \"TinyTest-M82K7\" or scroll list".into(),
            image_policy: "final".into(), image_reason: "final stable frame only".into(),
            values: vec!["TinyTest-M82K7".into()],
            mode: TextPacketMode::Preview, max_elements: 24, max_chars: 6000,
        }
    }

    #[test]
    fn packet_format_goldenish() {
        let packet = build(&base());
        for needle in [
            "SCREEN template=abc123 kind=list title=\"CONTACTS\" size=720x1280",
            "TREE empty=true source=ocr",
            "button \"+ NEW\"",
            "input \"Search name, email, phone, city...\"",
            "item \"Abigail Rivera\"",
            "DIFF from=template:none(none) to=template:list(abc123) capture_dt_ms=2072",
            "+ transient_text none",
            "+ error_text none",
            "+ value_visible_outside_input \"TinyTest-M82K7\" = false",
            "EVENTS template_changed(form->list)",
            "CHECK active_task=",
            "outcome=not_proven",
            "NEXT_HINT search for",
            "IMAGE current_policy=final preview_only=true would_send_image=final",
            "TOKENS chars=",
        ] {
            assert!(packet.text.contains(needle), "missing {needle:?} in:\n{}", packet.text);
        }
        assert!(packet.est_tokens > 50 && packet.est_tokens < 600, "{}", packet.text);
    }

    #[test]
    fn dedupes_tree_and_ocr_same_label_bounds() {
        let mut input = base();
        input.tree = "0\t560\t70\t690\t130\tec--\tButton\t+ NEW\n1\t40\t270\t680\t380\tec--\tTextView\tAbigail Rivera".into();
        let packet = build(&input);
        assert_eq!(packet.text.matches("+ NEW").count(), 1, "{}", packet.text);
        assert!(packet.text.contains("source=tree+ocr"), "{}", packet.text);
        assert!(packet.text.contains("TREE empty=false source=tree+ocr"), "{}", packet.text);
    }

    #[test]
    fn element_cap_prioritizes_controls() {
        let mut input = base();
        let mut words: Vec<(String, i32, i32, i32, i32)> = (0..40)
            .map(|i| (format!("Row{i}"), 60, 300 + i * 24, 160, 20)).collect();
        words.push(("Save".into(), 300, 1180, 120, 44));
        input.ocr = Some(OcrResult { text: String::new(), normalized: String::new(), hash: "x".into(),
            words: words.iter().map(|(t, l, top, w, h)| OcrWord { text: t.clone(), left: *l, top: *top, width: *w, height: *h, confidence: 90.0 }).collect() });
        input.kind = "form".into();
        input.max_elements = 8;
        let packet = build(&input);
        assert!(packet.elements <= 8);
        assert!(packet.text.contains("button \"Save\""), "{}", packet.text);
        assert!(packet.text.contains("capped"), "{}", packet.text);
    }

    #[test]
    fn diff_added_gone_and_volatile_masked() {
        let first = build(&base());
        let mut second_input = base();
        second_input.previous = Some(first.snapshot.clone());
        second_input.ocr = Some(ocr(&[
            ("11:42", 40, 12, 90, 30), ("127MB", 560, 12, 90, 30),
            ("CONTACTS", 40, 80, 220, 44), ("+", 585, 78, 24, 40), ("NEW", 615, 80, 70, 40),
            ("TinyTest-M82K7", 130, 300, 260, 40), ("Lovelace", 400, 300, 140, 40),
            ("Email", 60, 900, 90, 34), ("is", 160, 900, 30, 34), ("required", 200, 900, 130, 34),
        ]));
        second_input.transient_text = "Created TinyTest-M82K7".into();
        second_input.events = vec![];
        let packet = build(&second_input);
        assert!(packet.text.contains("- text_gone \"Abigail Rivera\""), "{}", packet.text);
        assert!(packet.text.contains("+ text_appeared \"TinyTest-M82K7 Lovelace\""), "{}", packet.text);
        assert!(!packet.text.contains("11:42") && !packet.text.contains("127MB"), "volatile leaked:\n{}", packet.text);
        assert!(packet.text.contains("+ transient_text \"Created TinyTest-M82K7\""), "{}", packet.text);
        assert!(packet.text.contains("+ error_text \"Email is required\""), "{}", packet.text);
        assert!(packet.text.contains("value_visible_outside_input \"TinyTest-M82K7\" = true"), "{}", packet.text);
        assert!(packet.text.contains("error_text"), "{}", packet.text);
    }

    #[test]
    fn value_inside_input_only_is_false_and_unavailable_unknown() {
        let mut input = base();
        input.kind = "form".into();
        input.tree = "0\t40\t300\t680\t380\tec-f-\tEditText\tTinyTest-M82K7".into();
        input.ocr = None;
        let packet = build(&input);
        assert!(packet.text.contains("input \"TinyTest-M82K7\""), "{}", packet.text);
        assert!(packet.text.contains("value=\"TinyTest-M82K7\""), "{}", packet.text);
        assert!(packet.text.contains("= false"), "{}", packet.text);

        let mut unknown = base();
        unknown.ocr = None;
        unknown.ocr_unavailable = true;
        let packet = build(&unknown);
        assert!(packet.text.contains("= unknown"), "{}", packet.text);
        assert!(packet.text.contains("source=none"), "{}", packet.text);
    }


    #[test]
    fn detail_packet_roles_title_and_unchanged_delta() {
        let mut input = base();
        input.kind = "detail".into();
        input.tree = "0\t40\t88\t72\t120\te---\tTextView\tCONTACT".into();
        input.ocr = Some(ocr(&[
            ("CONTACT", 40, 88, 150, 32), ("//", 198, 88, 34, 32), ("DETAIL", 240, 88, 120, 32),
            ("TS", 70, 240, 44, 42), ("TinyTest-ZZ66M", 228, 240, 323, 42),
            ("Smith", 228, 292, 110, 36), ("ID:", 228, 338, 44, 32), ("local_123", 282, 338, 220, 32),
            ("EMAIL", 60, 430, 90, 32), ("tiny@example.com", 60, 470, 280, 36),
            ("PHONE", 60, 550, 100, 32), ("+14155550199", 60, 590, 240, 36),
            ("CITY", 60, 670, 80, 32), ("SYNC", 60, 750, 80, 32), ("STATUS", 150, 750, 110, 32),
            ("SYNCED", 60, 790, 120, 36),
        ]));
        input.values = vec!["TinyTest-ZZ66M".into()];
        input.next_hint = "host checker proven; advance task, no action needed".into();
        input.outcome = "proven".into();
        let packet = build(&input);
        assert!(packet.text.contains("title \"CONTACT // DETAIL\" bounds=[40,88,360,120]"), "{}", packet.text);
        assert!(packet.text.contains("text \"TS\""), "{}", packet.text);
        assert!(packet.text.contains("label \"EMAIL\""), "{}", packet.text);
        assert!(packet.text.contains("value \"tiny@example.com\""), "{}", packet.text);
        assert!(packet.text.contains("label \"PHONE\""), "{}", packet.text);
        assert!(!packet.text.contains("item \"EMAIL\""), "{}", packet.text);
        assert!(packet.text.contains("NEXT_HINT host checker proven"), "{}", packet.text);

        let mut again = input.clone();
        again.previous = Some(packet.snapshot.clone());
        again.dt_ms = 900;
        let second = build(&again);
        assert!(second.unchanged, "{}", second.text);
        assert!(second.delta_text.contains("SCREEN unchanged"), "{}", second.delta_text);
        assert!(second.delta_text.contains("capture_dt_ms=900"), "{}", second.delta_text);
        assert!(second.delta_text.len() < second.text.len() / 2, "{}", second.delta_text);
        assert!(second.text.contains("E1 title"), "full packet retained for panel");
    }

    #[test]
    fn max_chars_respected_and_mode_parse() {
        let mut input = base();
        input.max_chars = 900;
        let packet = build(&input);
        assert!(packet.text.len() <= 900, "{} chars:\n{}", packet.text.len(), packet.text);
        assert!(packet.text.contains("TOKENS chars="));
        assert_eq!(TextPacketMode::parse("preview"), Some(TextPacketMode::Preview));
        assert_eq!(TextPacketMode::parse("shadow"), Some(TextPacketMode::Preview));
        assert_eq!(TextPacketMode::parse("on"), Some(TextPacketMode::On));
        assert_eq!(TextPacketMode::parse("off"), Some(TextPacketMode::Off));
        assert_eq!(TextPacketMode::parse("sometimes"), None);
        assert_eq!(TextPacketMode::default(), TextPacketMode::Preview);
    }
}
