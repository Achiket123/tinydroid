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

/// Bounding box (in `frame` pixels) of signature cells that differ from
/// `base`, plus the changed-cell count. None when nothing material moved.
fn diff_bbox(base: &Frame, frame: &Frame) -> Option<(Rect, usize)> {
    let n = base.signature.len().min(frame.signature.len());
    let (mut min_cx, mut min_cy, mut max_cx, mut max_cy) = (SIG, SIG, 0usize, 0usize);
    let mut changed = 0usize;
    for i in 0..n {
        if base.signature[i].abs_diff(frame.signature[i]) > 18 {
            changed += 1;
            let (cx, cy) = (i % SIG, i / SIG);
            min_cx = min_cx.min(cx); max_cx = max_cx.max(cx);
            min_cy = min_cy.min(cy); max_cy = max_cy.max(cy);
        }
    }
    if changed == 0 { return None; }
    // Pad by one signature cell so crop text is not clipped at the edge.
    let min_cx = min_cx.saturating_sub(1);
    let min_cy = min_cy.saturating_sub(1);
    let max_cx = (max_cx + 1).min(SIG - 1);
    let max_cy = (max_cy + 1).min(SIG - 1);
    let x = min_cx * frame.width / SIG;
    let y = min_cy * frame.height / SIG;
    let x1 = ((max_cx + 1) * frame.width / SIG).min(frame.width);
    let y1 = ((max_cy + 1) * frame.height / SIG).min(frame.height);
    Some((Rect { x, y, w: (x1 - x).max(1), h: (y1 - y).max(1) }, changed))
}

/// Did the changed region in `frame` (vs `base`) go away again by `later`?
/// That is the transient toast/dialog/loading signature: present in an
/// intermediate frame, absent from both before and final.
fn region_returned(base: &Frame, frame: &Frame, later: &Frame) -> bool {
    let n = base.signature.len().min(frame.signature.len()).min(later.signature.len());
    let (mut changed, mut returned) = (0usize, 0usize);
    for i in 0..n {
        if base.signature[i].abs_diff(frame.signature[i]) > 18 {
            changed += 1;
            if base.signature[i].abs_diff(later.signature[i]) <= 18 { returned += 1; }
        }
    }
    changed >= 2 && returned * 4 >= changed * 3
}

#[derive(Clone, Debug)]
pub struct SelectedCrop {
    pub frame: Frame,
    pub rect: Rect,
    pub transient: bool,
    pub changed_cells: usize,
    pub reason: String,
}

/// Select up to `max_crops` changed moments: transient regions first, then
/// the largest changes, deduplicated by overlap+time, returned in time
/// order. An unchanged sequence selects nothing.
pub fn select_crops(before: Option<&Frame>, intermediates: &[Frame], final_frame: &Frame, max_crops: usize) -> Vec<SelectedCrop> {
    if max_crops == 0 { return vec![]; }
    let base = before.or_else(|| intermediates.first()).unwrap_or(final_frame);
    let mut candidates: Vec<SelectedCrop> = Vec::new();
    for (i, frame) in intermediates.iter().enumerate() {
        // Diff against before (what appeared) and against the previous
        // sample (what just changed, e.g. dialog after navigation).
        let mut best: Option<(Rect, usize, &'static str)> = None;
        if let Some((rect, cells)) = diff_bbox(base, frame) {
            best = Some((rect, cells, "changed_vs_before"));
        }
        if i > 0 {
            if let Some((rect, cells)) = diff_bbox(&intermediates[i - 1], frame) {
                if best.as_ref().is_none_or(|(_, c, _)| cells > *c) {
                    best = Some((rect, cells, "changed_vs_previous"));
                }
            }
        }
        let Some((rect, cells, reason)) = best else { continue };
        if cells < 2 { continue; } // cursor/spinner-sized noise
        let transient = region_returned(base, frame, final_frame)
            || intermediates[i + 1..].iter().any(|later| region_returned(base, frame, later));
        candidates.push(SelectedCrop {
            frame: frame.clone(), rect, transient, changed_cells: cells,
            reason: if transient { "transient_region".into() } else { reason.into() },
        });
    }
    // The final transition itself is a crop when no intermediate captured
    // it (fast navigation with no sample in between).
    if let Some((rect, cells)) = diff_bbox(base, final_frame) {
        if cells >= 2 && !candidates.iter().any(|c| c.rect.overlap_ratio(&rect) > 0.8) {
            candidates.push(SelectedCrop {
                frame: final_frame.clone(), rect, transient: false, changed_cells: cells,
                reason: "final_transition".into(),
            });
        }
    }
    candidates.sort_by(|a, b| {
        b.transient.cmp(&a.transient)
            .then(b.changed_cells.cmp(&a.changed_cells))
            .then(a.frame.t_ms.cmp(&b.frame.t_ms))
    });
    let mut selected: Vec<SelectedCrop> = Vec::new();
    for cand in candidates {
        if selected.len() >= max_crops { break; }
        let duplicate = selected.iter().any(|s: &SelectedCrop| {
            s.rect.overlap_ratio(&cand.rect) > 0.8
                && s.frame.t_ms.abs_diff(cand.frame.t_ms) < 500
                && s.transient == cand.transient
        });
        if !duplicate { selected.push(cand); }
    }
    selected.sort_by_key(|c| c.frame.t_ms);
    selected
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

// Tiny 3x5 bitmap font for panel timestamp labels (digits + B/F/M/S/+/-).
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
        'B' => ["##.", "#.#", "##.", "#.#", "##."],
        'F' => ["###", "#..", "##.", "#..", "#.."],
        'M' => ["#.#", "###", "###", "#.#", "#.#"],
        'S' => [".##", "#..", ".#.", "..#", "##."],
        '+' => ["...", ".#.", "###", ".#.", "..."],
        '-' => ["...", "...", "###", "...", "..."],
        _ => ["...", "...", "...", "...", "..."],
    }
}

fn draw_label(canvas: &mut [u32], canvas_w: usize, x0: usize, y0: usize, text: &str, color: u32) {
    let scale = 2usize;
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

/// Stitch before thumbnail + selected changed crops + final thumbnail into
/// one compact image. Returns None when nothing material changed (the
/// caller then sends no storyboard and, if the screen is unchanged, may
/// send no image at all).
pub fn build(before: Option<&Frame>, intermediates: &[Frame], final_frame: &Frame, max_crops: usize, max_dim: usize) -> Option<Storyboard> {
    let crops = select_crops(before, intermediates, final_frame, max_crops);
    if crops.is_empty() { return None; }
    let before_frame = before.or_else(|| intermediates.first()).unwrap_or(final_frame);
    let max_dim = max_dim.clamp(320, 4096);
    let label_h = 16usize;
    let gap = 6usize;
    // Panel plan: (pixels, w, h, label, border color).
    let mut panels: Vec<(Vec<u32>, usize, usize, String, u32)> = Vec::new();
    panels.push((before_frame.pixels.clone(), before_frame.width, before_frame.height,
        format!("B {}MS", before_frame.t_ms), 0xff80_8080));
    for crop in &crops {
        let (pixels, w, h) = crop_pixels(&crop.frame, crop.rect);
        panels.push((pixels, w, h,
            format!("+{}MS", crop.frame.t_ms),
            if crop.transient { 0xff00_8cff } else { 0xffff_b000 }));
    }
    panels.push((final_frame.pixels.clone(), final_frame.width, final_frame.height,
        format!("F {}MS", final_frame.t_ms), 0xff00_c853));
    // Common panel height, shrunk until the stitched width fits max_dim.
    let mut panel_h = (max_dim / 3).clamp(200, 360);
    let panel_widths = |panel_h: usize| -> Vec<usize> {
        panels.iter().map(|(_, w, h, _, _)| {
            let scaled = (*w as f64 * panel_h as f64 / (*h).max(1) as f64).round() as usize;
            scaled.clamp(72, 320)
        }).collect()
    };
    loop {
        let widths = panel_widths(panel_h);
        let total: usize = widths.iter().sum::<usize>() + gap * (panels.len() + 1);
        if total <= max_dim || panel_h <= 140 { break; }
        panel_h = panel_h * 4 / 5;
    }
    let widths = panel_widths(panel_h);
    let width: usize = widths.iter().sum::<usize>() + gap * (panels.len() + 1);
    let height = panel_h + label_h + gap * 2;
    let mut canvas = vec![0xff18_1818u32; width * height];
    let mut x = gap;
    for (i, (pixels, w, h, label, border)) in panels.iter().enumerate() {
        let pw = widths[i];
        draw_label(&mut canvas, width, x + 2, gap + 2, label, 0xffff_ffff);
        let img = resize(pixels, *w, *h, pw, panel_h);
        let y0 = gap + label_h;
        for y in 0..panel_h {
            for px in 0..pw {
                let edge = px < 3 || y < 3 || px + 3 >= pw || y + 3 >= panel_h;
                canvas[(y0 + y) * width + x + px] = if edge { *border } else { img[y * pw + px] };
            }
        }
        x += pw + gap;
    }
    let mut events: Vec<String> = crops.iter().map(|crop| {
        let orig = crop.rect.to_original(&crop.frame);
        format!("{} t=+{}ms rect={},{},{}x{} changed_cells={} reason={}",
            if crop.transient { "transient_region" } else { "changed_region" },
            crop.frame.t_ms, orig.x, orig.y, orig.w, orig.h, crop.changed_cells, crop.reason)
    }).collect();
    if crops.iter().any(|c| c.transient) {
        events.push("transient_text_candidate: a changed region appeared then disappeared between before and final frames".into());
    }
    Some(Storyboard {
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
        if toast {
            for y in 260..292 { for x in 20..160 { pixels[y * w + x] = 0xff20_2020; } }
        }
        Frame::new(t_ms, pixels, w, h, 720, 1280)
    }

    #[test]
    fn transient_region_is_selected_and_stitched() {
        let before = frame(0, false, false);
        let mid = frame(400, true, false);
        let fin = frame(1400, false, false);
        let board = build(Some(&before), &[mid], &fin, 4, 960).expect("storyboard");
        assert_eq!(board.crops.len(), 1);
        assert!(board.crops[0].transient);
        assert!(board.width <= 960 && board.height <= 400, "{}x{}", board.width, board.height);
        assert!(board.events.iter().any(|e| e.contains("transient_region")));
        let orig = board.crops[0].rect.to_original(&board.crops[0].frame);
        assert!(orig.y > 800, "toast rect in original pixels: {orig:?}");
    }

    #[test]
    fn unchanged_sequence_has_no_storyboard() {
        let before = frame(0, false, false);
        let mid = frame(400, false, false);
        let fin = frame(900, false, false);
        assert!(build(Some(&before), &[mid], &fin, 4, 960).is_none());
        assert!(select_crops(Some(&before), &[], &fin, 4).is_empty());
    }

    #[test]
    fn navigation_transition_crop_and_cap() {
        let before = frame(0, false, false);
        let mut mids = Vec::new();
        for i in 0..10 {
            // Alternating full-screen changes: many candidates, cap wins.
            mids.push(frame(200 * (i + 1), i % 2 == 0, i % 2 == 1));
        }
        let fin = frame(2400, false, true);
        let crops = select_crops(Some(&before), &mids, &fin, 3);
        assert!(crops.len() <= 3, "cap respected: {}", crops.len());
        let board = build(Some(&before), &mids, &fin, 3, 720).expect("storyboard");
        assert!(board.width <= 720 + 40, "stitched width bounded: {}", board.width);
        assert!(board.crops.len() <= 3);
    }

    #[test]
    fn ocr_crop_upscales_small_regions() {
        let mid = frame(400, true, false);
        let (pixels, w, h) = ocr_crop(&mid, Rect { x: 20, y: 260, w: 140, h: 32 });
        assert_eq!(pixels.len(), w * h);
        assert!(w >= 420 && h >= 96, "upscaled for OCR: {w}x{h}");
    }
}
