//! Delta storyboard stitching for the AI watcher.
//!
//! The watcher samples at a few fps while waiting for a stable keyframe.
//! Sending every sampled frame to a vision model would waste tokens, and
//! sending only the final stable frame loses transient evidence (a toast,
//! dialog, loading spinner, or success banner that appears and disappears
//! between actions). This module keeps the middle ground, generically for
//! any app: diff intermediate frames against the before/final frames on a
//! coarse signature grid, select the few changed regions that matter
//! (transient regions first), and stitch before thumbnail + changed crops
//! with timestamp labels + final thumbnail into one compact image.
//!
//! The storyboard is evidence only. Coordinates always remain final-frame
//! original pixels; nothing here knows about a particular app or label.

/// One sampled frame, already downscaled to a thumbnail by the caller.
/// Pixels are 0xAABBGGRR, matching the rest of the host.
#[derive(Clone, Debug)]
pub struct Frame {
    pub t_ms: u64,
    pub pixels: Vec<u32>,
    pub width: usize,
    pub height: usize,
    /// Original screen size this thumbnail came from (for reporting crop
    /// rectangles in original pixels).
    pub orig_width: usize,
    pub orig_height: usize,
    signature: Vec<u8>,
}

const SIG: usize = 32;

fn luminance(px: u32) -> u32 {
    let (r, g, b) = ((px & 0xff) as u32, ((px >> 8) & 0xff) as u32, ((px >> 16) & 0xff) as u32);
    (r * 299 + g * 587 + b * 114) / 1000
}

fn signature(pixels: &[u32], w: usize, h: usize) -> Vec<u8> {
    if w == 0 || h == 0 || pixels.is_empty() { return vec![0; SIG * SIG]; }
    let mut out = vec![0u8; SIG * SIG];
    for cy in 0..SIG {
        let y0 = cy * h / SIG;
        let y1 = (((cy + 1) * h / SIG).max(y0 + 1)).min(h);
        for cx in 0..SIG {
            let x0 = cx * w / SIG;
            let x1 = (((cx + 1) * w / SIG).max(x0 + 1)).min(w);
            let (mut sum, mut n) = (0u64, 0u64);
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += luminance(pixels.get(y * w + x).copied().unwrap_or(0)) as u64;
                    n += 1;
                }
            }
            out[cy * SIG + cx] = (sum / n.max(1)) as u8;
        }
    }
    out
}

impl Frame {
    pub fn new(t_ms: u64, pixels: Vec<u32>, width: usize, height: usize, orig_width: usize, orig_height: usize) -> Self {
        let signature = signature(&pixels, width, height);
        Self { t_ms, pixels, width, height, orig_width, orig_height, signature }
    }
    /// Percent of signature cells that moved materially vs another frame.
    pub fn diff_pct(&self, other: &Frame) -> f64 {
        let n = self.signature.len().min(other.signature.len());
        if n == 0 { return 100.0; }
        let changed = (0..n).filter(|&i| self.signature[i].abs_diff(other.signature[i]) > 18).count();
        changed as f64 * 100.0 / n as f64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect { pub x: usize, pub y: usize, pub w: usize, pub h: usize }

impl Rect {
    fn overlap_ratio(&self, other: &Rect) -> f64 {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = (self.x + self.w).min(other.x + other.w);
        let y1 = (self.y + self.h).min(other.y + other.h);
        if x1 <= x0 || y1 <= y0 { return 0.0; }
        let inter = ((x1 - x0) * (y1 - y0)) as f64;
        inter / ((self.w * self.h).min(other.w * other.h).max(1)) as f64
    }
    /// Rectangle scaled into original screen pixels.
    pub fn to_original(&self, frame: &Frame) -> Rect {
        let sx = frame.orig_width as f64 / frame.width.max(1) as f64;
        let sy = frame.orig_height as f64 / frame.height.max(1) as f64;
        Rect {
            x: (self.x as f64 * sx) as usize,
            y: (self.y as f64 * sy) as usize,
            w: ((self.w as f64 * sx) as usize).max(1),
            h: ((self.h as f64 * sy) as usize).max(1),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SelectedCrop {
    pub frame: Frame,
    pub rect: Rect,
    pub transient: bool,
    pub changed_cells: usize,
    pub reason: String,
    /// Generic panel kind: TRANSIENT or CHANGED. More specific kinds are
    /// only used when host evidence actually knows them; pixels alone do
    /// not prove a dialog/loading state.
    pub kind: &'static str,
    pub coverage_pct: f64,
    pub edge_density: f64,
}

#[derive(Clone, Debug, Default)]
pub struct CropSelection {
    pub crops: Vec<SelectedCrop>,
    pub deduped: usize,
    pub dedupe_reasons: Vec<String>,
}

struct Component {
    rect: Rect,
    cells: Vec<usize>,
}

/// Connected changed regions on the signature grid. A full-screen
/// navigation and a small toast are different components when they do not
/// touch, instead of one giant bounding box covering both.
fn diff_components(base: &Frame, frame: &Frame) -> Vec<Component> {
    let n = base.signature.len().min(frame.signature.len());
    let mut changed = vec![false; SIG * SIG];
    for i in 0..n {
        changed[i] = base.signature[i].abs_diff(frame.signature[i]) > 18;
    }
    let mut seen = vec![false; SIG * SIG];
    let mut out = Vec::new();
    for start in 0..SIG * SIG {
        if !changed[start] || seen[start] { continue; }
        let mut stack = vec![start];
        seen[start] = true;
        let mut cells = Vec::new();
        let (mut min_cx, mut min_cy, mut max_cx, mut max_cy) = (SIG, SIG, 0usize, 0usize);
        while let Some(i) = stack.pop() {
            cells.push(i);
            let (cx, cy) = (i % SIG, i / SIG);
            min_cx = min_cx.min(cx); max_cx = max_cx.max(cx);
            min_cy = min_cy.min(cy); max_cy = max_cy.max(cy);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (nx, ny) = (cx as i32 + dx, cy as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= SIG as i32 || ny >= SIG as i32 { continue; }
                    let ni = ny as usize * SIG + nx as usize;
                    if changed[ni] && !seen[ni] {
                        seen[ni] = true;
                        stack.push(ni);
                    }
                }
            }
        }
        let min_cx = min_cx.saturating_sub(1);
        let min_cy = min_cy.saturating_sub(1);
        let max_cx = (max_cx + 1).min(SIG - 1);
        let max_cy = (max_cy + 1).min(SIG - 1);
        let x = min_cx * frame.width / SIG;
        let y = min_cy * frame.height / SIG;
        let x1 = ((max_cx + 1) * frame.width / SIG).min(frame.width);
        let y1 = ((max_cy + 1) * frame.height / SIG).min(frame.height);
        out.push(Component {
            rect: Rect { x, y, w: (x1 - x).max(1), h: (y1 - y).max(1) },
            cells,
        });
    }
    out
}

fn component_returned(base: &Frame, cells: &[usize], later: &Frame) -> bool {
    if cells.len() < 2 { return false; }
    let returned = cells.iter().filter(|&&i| {
        base.signature.get(i).zip(later.signature.get(i))
            .is_some_and(|(a, b)| a.abs_diff(*b) <= 18)
    }).count();
    returned * 4 >= cells.len() * 3
}

fn coverage_pct(frame: &Frame, rect: Rect) -> f64 {
    (rect.w * rect.h) as f64 * 100.0 / (frame.width.max(1) * frame.height.max(1)) as f64
}

/// Text/edge density proxy inside a crop: regions full of glyphs and
/// borders score higher than flat colour washes, so crop selection prefers
/// readable evidence over blank changed area.
fn edge_density(frame: &Frame, rect: Rect) -> f64 {
    let x1 = (rect.x + rect.w).min(frame.width);
    let y1 = (rect.y + rect.h).min(frame.height);
    let (mut edges, mut total) = (0usize, 0usize);
    let mut y = rect.y;
    while y < y1 {
        let mut x = rect.x;
        while x < x1 {
            let here = luminance(frame.pixels.get(y * frame.width + x).copied().unwrap_or(0));
            if x + 2 < x1 {
                let right = luminance(frame.pixels.get(y * frame.width + x + 2).copied().unwrap_or(0));
                if here.abs_diff(right) > 40 { edges += 1; }
                total += 1;
            }
            if y + 2 < y1 {
                let down = luminance(frame.pixels.get((y + 2) * frame.width + x).copied().unwrap_or(0));
                if here.abs_diff(down) > 40 { edges += 1; }
                total += 1;
            }
            x += 3;
        }
        y += 3;
    }
    if total == 0 { 0.0 } else { edges as f64 / total as f64 }
}

/// For a transient change that covers most of the screen, keep only the
/// densest horizontal band (where a banner/dialog/validation message
/// usually lives) instead of duplicating a whole screen panel.
fn important_band(frame: &Frame, cells: &[usize]) -> Rect {
    let mut rows = [0usize; SIG];
    for &i in cells { rows[i / SIG] += 1; }
    let window = 14usize; // ~44% of screen height
    let (mut best_y, mut best_n) = (0usize, 0usize);
    for y in 0..=SIG - window {
        let n: usize = rows[y..y + window].iter().sum();
        if n > best_n { best_n = n; best_y = y; }
    }
    let in_band: Vec<usize> = cells.iter().copied()
        .filter(|i| (best_y..best_y + window).contains(&(i / SIG))).collect();
    let min_cx = in_band.iter().map(|i| i % SIG).min().unwrap_or(0).saturating_sub(1);
    let max_cx = (in_band.iter().map(|i| i % SIG).max().unwrap_or(SIG - 1) + 1).min(SIG - 1);
    let x = min_cx * frame.width / SIG;
    let x1 = ((max_cx + 1) * frame.width / SIG).min(frame.width);
    let y = best_y * frame.height / SIG;
    let y1 = ((best_y + window) * frame.height / SIG).min(frame.height);
    Rect { x, y, w: (x1 - x).max(1), h: (y1 - y).max(1) }
}

fn padded(frame: &Frame, rect: Rect) -> Rect {
    let pad_x = (frame.width / 40).max(6);
    let pad_y = (frame.height / 60).max(6);
    let x = rect.x.saturating_sub(pad_x);
    let y = rect.y.saturating_sub(pad_y);
    let x1 = (rect.x + rect.w + pad_x).min(frame.width);
    let y1 = (rect.y + rect.h + pad_y).min(frame.height);
    Rect { x, y, w: (x1 - x).max(1), h: (y1 - y).max(1) }
}

/// Select up to `max_crops` changed moments: transient regions first, then
/// text-dense changes, deduplicated against before/final and each other.
/// Full-screen navigation is represented by the BEFORE and FINAL panels,
/// never by a third near-identical full-screen crop.
pub fn select_crops_detailed(before: Option<&Frame>, intermediates: &[Frame], final_frame: &Frame, max_crops: usize) -> CropSelection {
    let mut selection = CropSelection::default();
    if max_crops == 0 { return selection; }
    let base = before.or_else(|| intermediates.first()).unwrap_or(final_frame);
    let mut candidates: Vec<SelectedCrop> = Vec::new();
    let mut note_dedupe = |selection: &mut CropSelection, reason: &str| {
        selection.deduped += 1;
        if !selection.dedupe_reasons.iter().any(|r| r == reason) {
            selection.dedupe_reasons.push(reason.to_string());
        }
    };
    for (i, frame) in intermediates.iter().enumerate() {
        let mut sources: Vec<(&Frame, &'static str)> = vec![(base, "changed_vs_before")];
        if i > 0 { sources.push((&intermediates[i - 1], "changed_vs_previous")); }
        for (source, reason) in sources {
            for component in diff_components(source, frame) {
                if component.cells.len() < 2 { continue; }
                let transient = component_returned(source, &component.cells, final_frame)
                    || intermediates[i + 1..].iter().any(|later| component_returned(source, &component.cells, later));
                let mut rect = padded(frame, component.rect);
                let mut coverage = coverage_pct(frame, rect);
                let mut crop_reason = if transient { "transient_region".to_string() } else { reason.to_string() };
                if coverage > 78.0 {
                    if transient {
                        rect = padded(frame, important_band(frame, &component.cells));
                        coverage = coverage_pct(frame, rect);
                        crop_reason = "transient_band".into();
                    } else {
                        note_dedupe(&mut selection, "fullscreen_crop_duplicate_of_before_or_final");
                        continue;
                    }
                }
                if !transient && frame.diff_pct(final_frame) < 2.5 {
                    note_dedupe(&mut selection, "intermediate_duplicate_of_final");
                    continue;
                }
                if !transient && frame.diff_pct(base) < 2.5 {
                    note_dedupe(&mut selection, "intermediate_duplicate_of_before");
                    continue;
                }
                candidates.push(SelectedCrop {
                    frame: frame.clone(), rect, transient,
                    changed_cells: component.cells.len(), reason: crop_reason,
                    kind: if transient { "TRANSIENT" } else { "CHANGED" },
                    coverage_pct: coverage, edge_density: edge_density(frame, rect),
                });
            }
        }
    }
    candidates.sort_by(|a, b| {
        b.transient.cmp(&a.transient)
            .then(((b.edge_density * 1000.0) as i64).cmp(&((a.edge_density * 1000.0) as i64)))
            .then(b.changed_cells.cmp(&a.changed_cells))
            .then(a.frame.t_ms.cmp(&b.frame.t_ms))
    });
    for cand in candidates {
        if selection.crops.len() >= max_crops { break; }
        let duplicate = selection.crops.iter().any(|s: &SelectedCrop| {
            (s.rect.overlap_ratio(&cand.rect) > 0.72
                && (s.frame.t_ms.abs_diff(cand.frame.t_ms) < 800 || s.transient == cand.transient))
                || (s.frame.diff_pct(&cand.frame) < 2.5 && s.rect.overlap_ratio(&cand.rect) > 0.5)
        });
        if duplicate {
            note_dedupe(&mut selection, "overlapping_crop");
        } else {
            selection.crops.push(cand);
        }
    }
    selection.crops.sort_by_key(|c| c.frame.t_ms);
    selection
}

pub fn select_crops(before: Option<&Frame>, intermediates: &[Frame], final_frame: &Frame, max_crops: usize) -> Vec<SelectedCrop> {
    select_crops_detailed(before, intermediates, final_frame, max_crops).crops
}

#[derive(Clone, Debug)]
pub struct Storyboard {
    pub pixels: Vec<u32>,
    pub width: usize,
    pub height: usize,
    pub crops: Vec<SelectedCrop>,
    pub events: Vec<String>,
    /// Rough bytes the sampled full frames would have cost as separate
    /// model images, for the saved-vs-full-frames log estimate. The caller
    /// fills the real JPEG byte count after encoding.
    pub sampled_frames: usize,
    pub panel_labels: Vec<String>,
    pub panel_sizes: Vec<(usize, usize)>,
    pub layout: String,
    pub deduped: usize,
    pub dedupe_reasons: Vec<String>,
    /// Rough vision-token estimate: one token per 32x32 pixel block.
    pub estimated_tokens: usize,
}

fn resize(pixels: &[u32], w: usize, h: usize, sw: usize, sh: usize) -> Vec<u32> {
    if w == 0 || h == 0 || sw == 0 || sh == 0 { return vec![0xff20_2020; sw * sh]; }
    let mut out = vec![0u32; sw * sh];
    for y in 0..sh {
        let y0 = y * h / sh;
        let y1 = (((y + 1) * h / sh).max(y0 + 1)).min(h);
        for x in 0..sw {
            let x0 = x * w / sw;
            let x1 = (((x + 1) * w / sw).max(x0 + 1)).min(w);
            let (mut r, mut g, mut b, mut n) = (0u64, 0u64, 0u64, 0u64);
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let px = pixels.get(sy * w + sx).copied().unwrap_or(0);
                    r += (px & 0xff) as u64;
                    g += ((px >> 8) & 0xff) as u64;
                    b += ((px >> 16) & 0xff) as u64;
                    n += 1;
                }
            }
            let n = n.max(1);
            out[y * sw + x] = 0xff00_0000 | (((b / n) as u32) << 16) | (((g / n) as u32) << 8) | ((r / n) as u32);
        }
    }
    out
}

fn crop_pixels(frame: &Frame, rect: Rect) -> (Vec<u32>, usize, usize) {
    let x1 = (rect.x + rect.w).min(frame.width);
    let y1 = (rect.y + rect.h).min(frame.height);
    let (w, h) = (x1.saturating_sub(rect.x).max(1), y1.saturating_sub(rect.y).max(1));
    let mut out = Vec::with_capacity(w * h);
    for y in rect.y..rect.y + h {
        for x in rect.x..rect.x + w {
            out.push(frame.pixels.get(y * frame.width + x).copied().unwrap_or(0));
        }
    }
    (out, w, h)
}

/// Crop pixels padded and upscaled for OCR: small transient text (a toast
/// line) needs the extra resolution tesseract expects.
pub fn ocr_crop(frame: &Frame, rect: Rect) -> (Vec<u32>, usize, usize) {
    let pad_x = frame.width / 16;
    let pad_y = frame.height / 32;
    let padded = Rect {
        x: rect.x.saturating_sub(pad_x),
        y: rect.y.saturating_sub(pad_y),
        w: (rect.w + pad_x * 2).min(frame.width),
        h: (rect.h + pad_y * 2).min(frame.height),
    };
    let (pixels, w, h) = crop_pixels(frame, padded);
    let scale = if w < 360 { 3 } else if w < 720 { 2 } else { 1 };
    if scale == 1 { return (pixels, w, h); }
    (resize(&pixels, w, h, w * scale, h * scale), w * scale, h * scale)
}

// 3x5 bitmap font for panel labels. Drawn at scale 3 (15px tall) on a
// solid label bar so BEFORE / +757MS TRANSIENT / FINAL stay readable
// after JPEG compression.
fn glyph(c: char) -> [&'static str; 5] {
    match c {
        '0' => ["###", "#.#", "#.#", "#.#", "###"],
        '1' => [".#.", "##.", ".#.", ".#.", "###"],
        '2' => ["##.", "..#", ".#.", "#..", "###"],
        '3' => ["##.", "..#", ".#.", "..#", "##."],
        '4' => ["#.#", "#.#", "###", "..#", "..#"],
        '5' => ["###", "#..", "##.", "..#", "##."],
        '6' => [".##", "#..", "##.", "#.#", ".#."],
        '7' => ["###", "..#", ".#.", ".#.", ".#."],
        '8' => [".#.", "#.#", ".#.", "#.#", ".#."],
        '9' => [".#.", "#.#", ".##", "..#", "##."],
        'A' => [".#.", "#.#", "###", "#.#", "#.#"],
        'B' => ["##.", "#.#", "##.", "#.#", "##."],
        'C' => [".##", "#..", "#..", "#..", ".##"],
        'D' => ["##.", "#.#", "#.#", "#.#", "##."],
        'E' => ["###", "#..", "##.", "#..", "###"],
        'F' => ["###", "#..", "##.", "#..", "#.."],
        'G' => [".##", "#..", "#.#", "#.#", ".#."],
        'H' => ["#.#", "#.#", "###", "#.#", "#.#"],
        'I' => ["###", ".#.", ".#.", ".#.", "###"],
        'J' => ["..#", "..#", "..#", "#.#", ".#."],
        'K' => ["#.#", "#.#", "##.", "#.#", "#.#"],
        'L' => ["#..", "#..", "#..", "#..", "###"],
        'M' => ["#.#", "###", "###", "#.#", "#.#"],
        'N' => ["#.#", "###", "###", "#.#", "#.#"],
        'O' => [".#.", "#.#", "#.#", "#.#", ".#."],
        'P' => ["##.", "#.#", "##.", "#..", "#.."],
        'Q' => [".#.", "#.#", "#.#", "##.", ".##"],
        'R' => ["##.", "#.#", "##.", "#.#", "#.#"],
        'S' => [".##", "#..", ".#.", "..#", "##."],
        'T' => ["###", ".#.", ".#.", ".#.", ".#."],
        'U' => ["#.#", "#.#", "#.#", "#.#", "###"],
        'V' => ["#.#", "#.#", "#.#", "#.#", ".#."],
        'W' => ["#.#", "#.#", "###", "###", "#.#"],
        'X' => ["#.#", "#.#", ".#.", "#.#", "#.#"],
        'Y' => ["#.#", "#.#", ".#.", ".#.", ".#."],
        'Z' => ["###", "..#", ".#.", "#..", "###"],
        '+' => ["...", ".#.", "###", ".#.", "..."],
        '-' => ["...", "...", "###", "...", "..."],
        _ => ["...", "...", "...", "...", "..."],
    }
}

fn label_width(text: &str, scale: usize) -> usize {
    text.chars().count() * 4 * scale
}

fn draw_label(canvas: &mut [u32], canvas_w: usize, x0: usize, y0: usize, text: &str, color: u32, scale: usize) {
    let mut cx = x0;
    for c in text.chars() {
        for (row, line) in glyph(c).iter().enumerate() {
            for (col, mark) in line.chars().enumerate() {
                if mark != '#' { continue; }
                for dy in 0..scale {
                    for dx in 0..scale {
                        let (x, y) = (cx + col * scale + dx, y0 + row * scale + dy);
                        if x < canvas_w {
                            if let Some(px) = canvas.get_mut(y * canvas_w + x) { *px = color; }
                        }
                    }
                }
            }
        }
        cx += 4 * scale;
    }
}

struct Panel {
    pixels: Vec<u32>,
    w: usize,
    h: usize,
    label: String,
    border: u32,
}

/// Stitch BEFORE + selected changed crops + FINAL into one readable image.
/// Returns None when nothing material changed. Full-screen navigation
/// yields exactly two large panels; transient/changed regions are zoomed
/// crops between them. Layout wraps to a grid instead of shrinking every
/// panel into one tiny row.
pub fn build(before: Option<&Frame>, intermediates: &[Frame], final_frame: &Frame, max_crops: usize, max_dim: usize) -> Option<Storyboard> {
    let selection = select_crops_detailed(before, intermediates, final_frame, max_crops);
    let crops = selection.crops;
    let before_frame = before.or_else(|| intermediates.first()).unwrap_or(final_frame);
    let changed = !crops.is_empty()
        || before_frame.diff_pct(final_frame) >= 1.0
        || intermediates.iter().any(|f| f.diff_pct(before_frame) >= 1.0);
    if !changed { return None; }
    let max_dim = max_dim.clamp(320, 4096);
    // Relative monotonic timestamps from capture start: BEFORE is +0ms,
    // crops and FINAL use their sampled offsets. The before frame's own
    // t_ms belongs to the previous capture and is never shown.
    let final_t = final_frame.t_ms.max(crops.iter().map(|c| c.frame.t_ms).max().unwrap_or(0));
    let mut panels: Vec<Panel> = Vec::new();
    panels.push(Panel {
        pixels: before_frame.pixels.clone(), w: before_frame.width, h: before_frame.height,
        label: "BEFORE +0MS".into(), border: 0xff9e_9e9e,
    });
    for crop in &crops {
        let (pixels, w, h) = crop_pixels(&crop.frame, crop.rect);
        panels.push(Panel {
            pixels, w, h,
            label: format!("+{}MS {}", crop.frame.t_ms.min(final_t), crop.kind),
            border: if crop.transient { 0xff00_8cff } else { 0xffff_b000 },
        });
    }
    panels.push(Panel {
        pixels: final_frame.pixels.clone(), w: final_frame.width, h: final_frame.height,
        label: format!("FINAL +{}MS", final_t), border: 0xff00_c853,
    });

    let cols = match panels.len() {
        0..=3 => panels.len().max(1),
        4 => 2,
        _ => 3,
    };
    let rows = panels.len().div_ceil(cols);
    // Readability-first geometry at the 1600px default, scaled down
    // proportionally when the configured budget is smaller.
    let scale = (max_dim as f64 / 1600.0).clamp(0.4, 1.0);
    let gap = ((10.0 * scale) as usize).max(4);
    let label_h = ((34.0 * scale) as usize).max(22);
    let col_w = (((max_dim - gap * (cols + 1)) / cols).min(560)).max(120);
    let panel_h_cap = if rows == 1 {
        ((820.0 * scale) as usize).max(240)
    } else {
        ((560.0 * scale) as usize).max(200)
    };
    let mut sizes: Vec<(usize, usize)> = panels.iter().map(|panel| {
        let fit = (col_w as f64 / panel.w.max(1) as f64)
            .min(panel_h_cap as f64 / panel.h.max(1) as f64);
        // Small changed regions zoom at least 2x when the panel box allows.
        let zoom = if panel.w * 2 <= col_w && panel.h * 2 <= panel_h_cap {
            fit.max(2.0)
        } else {
            fit
        };
        let w = ((panel.w as f64 * zoom).round() as usize).clamp(40, col_w);
        let h = ((panel.h as f64 * zoom).round() as usize).clamp(32, panel_h_cap);
        (w, h)
    }).collect();
    let layout_name = if rows == 1 {
        format!("row x{}", panels.len())
    } else {
        format!("grid {cols}x{rows}")
    };
    // Canvas hugs actual panel widths; no empty column padding.
    let col_widths: Vec<usize> = (0..cols).map(|col| {
        (0..rows).filter_map(|row| sizes.get(row * cols + col)).map(|(w, _)| *w).max().unwrap_or(col_w)
    }).collect();
    let mut width = col_widths.iter().sum::<usize>() + gap * (cols + 1);
    let row_heights: Vec<usize> = (0..rows).map(|row| {
        (0..cols).filter_map(|col| sizes.get(row * cols + col)).map(|(_, h)| *h).max().unwrap_or(0)
    }).collect();
    let mut height = row_heights.iter().sum::<usize>() + rows * label_h + gap * (rows + 1);
    // Respect the configured longest-dimension budget.
    if width.max(height) > max_dim {
        let shrink = max_dim as f64 / width.max(height) as f64;
        sizes = sizes.iter().map(|(w, h)| {
            (((*w as f64 * shrink) as usize).max(32), ((*h as f64 * shrink) as usize).max(24))
        }).collect();
        width = ((width as f64 * shrink) as usize).max(64);
        height = ((height as f64 * shrink) as usize).max(64);
    }
    let row_heights: Vec<usize> = (0..rows).map(|row| {
        (0..cols).filter_map(|col| sizes.get(row * cols + col)).map(|(_, h)| *h).max().unwrap_or(0)
    }).collect();
    height = row_heights.iter().sum::<usize>() + rows * label_h + gap * (rows + 1);
    if height > max_dim {
        height = max_dim;
    }
    let mut canvas = vec![0xff18_1818u32; width * height];
    let mut y_cursor = gap;
    for row in 0..rows {
        for col in 0..cols {
            let Some(panel) = panels.get(row * cols + col) else { continue };
            let (pw, ph) = sizes[row * cols + col];
            let cell_x = gap + col_widths[..col].iter().sum::<usize>() + col * gap;
            let x = cell_x + col_widths[col].saturating_sub(pw) / 2;
            // Solid label bar, readable scale, high contrast.
            for y in y_cursor..(y_cursor + label_h).min(height) {
                for px in x..(x + pw).min(width) {
                    canvas[y * width + px] = 0xff00_0000;
                }
            }
            let text_scale = if label_width(&panel.label, 3) + 12 <= pw { 3 } else { 2 };
            draw_label(&mut canvas, width, x + 6, y_cursor + label_h.saturating_sub(5 * text_scale) / 2,
                &panel.label, 0xffff_ffff, text_scale);
            let img = resize(&panel.pixels, panel.w, panel.h, pw, ph);
            let y0 = y_cursor + label_h;
            for y in 0..ph {
                if y0 + y >= height { break; }
                for px in 0..pw {
                    if x + px >= width { break; }
                    let edge = px < 4 || y < 4 || px + 4 >= pw || y + 4 >= ph;
                    canvas[(y0 + y) * width + x + px] = if edge { panel.border } else { img[y * pw + px] };
                }
            }
        }
        y_cursor += label_h + row_heights[row] + gap;
    }
    let mut events: Vec<String> = crops.iter().map(|crop| {
        let orig = crop.rect.to_original(&crop.frame);
        format!("{} t=+{}ms rect={},{},{}x{} coverage={:.0}% edge_density={:.2} changed_cells={} reason={}",
            if crop.transient { "transient_region" } else { "changed_region" },
            crop.frame.t_ms.min(final_t), orig.x, orig.y, orig.w, orig.h,
            crop.coverage_pct, crop.edge_density, crop.changed_cells, crop.reason)
    }).collect();
    if crops.iter().any(|c| c.transient) {
        events.push("transient_text_candidate: a changed region appeared then disappeared between before and final frames".into());
    }
    if selection.deduped > 0 {
        events.push(format!("storyboard_deduped panels={} reasons={:?}", selection.deduped, selection.dedupe_reasons));
    }
    Some(Storyboard {
        estimated_tokens: (width * height).div_ceil(1024),
        panel_labels: panels.iter().map(|p| p.label.clone()).collect(),
        panel_sizes: sizes,
        layout: layout_name,
        deduped: selection.deduped,
        dedupe_reasons: selection.dedupe_reasons,
        pixels: canvas, width, height, crops, events,
        sampled_frames: intermediates.len() + 2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(t_ms: u64, toast: bool, dark: bool) -> Frame {
        let (w, h) = (180usize, 320usize);
        let bg = if dark { 0xff10_1010 } else { 0xffff_ffff };
        let mut pixels = vec![bg; w * h];
        // A header band so frames are not uniform.
        for y in 0..24 { for x in 0..w { pixels[y * w + x] = 0xff30_60c0; } }
        // Text-like rows: dark bars on light, light bars on dark.
        let ink = if dark { 0xffff_ffff } else { 0xff20_2020 };
        for row in 0..8 {
            let y = 48 + row * 30;
            for yy in y..y + 7 {
                for x in 16..(120 + (row * 13) % 44) {
                    pixels[yy * w + x] = ink;
                }
            }
        }
        if toast {
            for y in 260..292 { for x in 20..160 { pixels[y * w + x] = 0xff20_2020; } }
            for y in 270..277 { for x in 32..140 { pixels[y * w + x] = 0xffff_ffff; } }
        }
        Frame::new(t_ms, pixels, w, h, 720, 1280)
    }

    #[test]
    fn transient_region_is_selected_and_stitched() {
        let before = frame(0, false, false);
        let mid = frame(400, true, false);
        let fin = frame(1400, false, false);
        let board = build(Some(&before), &[mid], &fin, 4, 1600).expect("storyboard");
        assert_eq!(board.crops.len(), 1);
        assert!(board.crops[0].transient);
        assert!(board.width <= 1600 && board.height <= 1600, "{}x{}", board.width, board.height);
        assert_eq!(board.panel_labels, vec!["BEFORE +0MS", "+400MS TRANSIENT", "FINAL +1400MS"]);
        assert_eq!(board.layout, "row x3");
        // Before/final panels are large, not the old ~180px thumbnails.
        assert!(board.panel_sizes[0].0 >= 360 && board.panel_sizes[0].1 >= 640, "{:?}", board.panel_sizes);
        assert!(board.events.iter().any(|e| e.contains("transient_region")));
        let orig = board.crops[0].rect.to_original(&board.crops[0].frame);
        assert!(orig.y > 800, "toast rect in original pixels: {orig:?}");
    }

    #[test]
    fn unchanged_sequence_has_no_storyboard() {
        let before = frame(0, false, false);
        let mid = frame(400, false, false);
        let fin = frame(900, false, false);
        assert!(build(Some(&before), &[mid], &fin, 4, 1600).is_none());
        assert!(select_crops(Some(&before), &[], &fin, 4).is_empty());
    }

    #[test]
    fn duplicate_intermediate_of_final_is_deduped() {
        // Live regression shape: form -> list at +757ms -> same list final.
        // The intermediate full screen must not be stitched again.
        let before = frame(1088, false, false);
        let mid = frame(757, false, true);
        let fin = frame(2072, false, true);
        let board = build(Some(&before), &[mid], &fin, 4, 1600).expect("storyboard");
        assert!(board.crops.is_empty(), "duplicate full screen kept: {:?}", board.crops.len());
        assert_eq!(board.panel_labels, vec!["BEFORE +0MS", "FINAL +2072MS"]);
        assert_eq!(board.layout, "row x2");
        assert!(board.deduped >= 1, "deduped={}", board.deduped);
        assert!(board.dedupe_reasons.iter().any(|r| r.contains("fullscreen") || r.contains("duplicate_of_final")),
            "{:?}", board.dedupe_reasons);
        assert!(board.panel_sizes.iter().all(|(w, h)| *w >= 360 && *h >= 640), "{:?}", board.panel_sizes);
    }

    #[test]
    fn full_screen_navigation_is_before_and_final_only() {
        let before = frame(0, false, false);
        let mids: Vec<Frame> = (0..6).map(|i| frame(200 * (i + 1), false, true)).collect();
        let fin = frame(2400, false, true);
        let board = build(Some(&before), &mids, &fin, 4, 1600).expect("storyboard");
        assert_eq!(board.panel_labels.len(), 2, "{:?}", board.panel_labels);
        assert!(board.width <= 1600 && board.height <= 1600);
    }

    #[test]
    fn small_transient_crop_is_zoomed_with_minimum_height() {
        let before = frame(0, false, false);
        let mid = frame(400, true, false);
        let fin = frame(1400, false, false);
        let board = build(Some(&before), &[mid], &fin, 4, 1600).expect("storyboard");
        let (crop_w, crop_h) = board.panel_sizes[1];
        assert!(crop_w >= 400, "crop zoomed wide: {crop_w}x{crop_h}");
        assert!(crop_h >= 80, "crop minimum readable height: {crop_w}x{crop_h}");
    }

    #[test]
    fn configured_budget_is_respected() {
        let before = frame(0, false, false);
        let mid = frame(400, true, false);
        let fin = frame(1400, false, true);
        for max_dim in [720usize, 960, 1600] {
            let board = build(Some(&before), &[mid.clone()], &fin, 4, max_dim).expect("storyboard");
            assert!(board.width <= max_dim && board.height <= max_dim,
                "max_dim={max_dim} got {}x{}", board.width, board.height);
            assert!(board.estimated_tokens > 0);
        }
    }

    #[test]
    fn many_panels_wrap_to_grid() {
        // Four distinct transient bands at different heights.
        let (w, h) = (180usize, 320usize);
        let base = frame(0, false, false);
        let mut mids = Vec::new();
        for i in 0..4 {
            let mut pixels = base.pixels.clone();
            let y0 = 40 + i * 64;
            for y in y0..y0 + 26 {
                for x in 24..156 { pixels[y * w + x] = 0xff00_8cff; }
            }
            mids.push(Frame::new(300 * (i as u64 + 1), pixels, w, h, 720, 1280));
        }
        let fin = frame(2000, false, false);
        let board = build(Some(&base), &mids, &fin, 4, 1600).expect("storyboard");
        assert!(board.panel_labels.len() >= 4, "{:?}", board.panel_labels);
        assert!(board.layout.starts_with("grid"), "{}", board.layout);
        assert!(board.width <= 1600 && board.height <= 1600, "{}x{}", board.width, board.height);
    }

    #[test]
    fn ocr_crop_upscales_small_regions() {
        let mid = frame(400, true, false);
        let (pixels, w, h) = ocr_crop(&mid, Rect { x: 20, y: 260, w: 140, h: 32 });
        assert_eq!(pixels.len(), w * h);
        assert!(w >= 420 && h >= 96, "upscaled for OCR: {w}x{h}");
    }

    /// Manual sample generation:
    /// STORYBOARD_SAMPLE_PPM=/tmp/sample.ppm cargo test -p tinydroid \
    ///   write_sample_storyboard -- --ignored
    #[test]
    #[ignore]
    fn write_sample_storyboard() {
        let before = frame(1088, false, false);
        let navigated = frame(500, false, true);
        let toast = frame(757, true, true);
        let fin = frame(2072, false, true);
        let board = build(Some(&before), &[navigated, toast], &fin, 4, 1600).expect("storyboard");
        let path = std::env::var("STORYBOARD_SAMPLE_PPM").unwrap_or_else(|_| "/tmp/storyboard-sample.ppm".into());
        let mut out = format!("P6\n{} {}\n255\n", board.width, board.height).into_bytes();
        for px in &board.pixels {
            out.push((px & 0xff) as u8);
            out.push(((px >> 8) & 0xff) as u8);
            out.push(((px >> 16) & 0xff) as u8);
        }
        std::fs::write(&path, out).expect("write sample ppm");
        eprintln!("sample storyboard {}x{} panels={:?} layout={} deduped={} -> {path}",
            board.width, board.height, board.panel_labels, board.layout, board.deduped);
    }
}
