<p align="center">
  <img src="assets/banner.svg" alt="Tinydroid: an entire Android emulator in 50 MB of RAM" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-2747FF" alt="License: Apache 2.0"></a>
  <img src="https://img.shields.io/badge/runs%20on-Windows%20%C2%B7%20Linux%20%C2%B7%20browser-2747FF" alt="Runs on Windows, Linux and in the browser">
  <img src="https://img.shields.io/badge/Android-11%20(API%2030)-2747FF" alt="Android 11, API 30">
</p>

**The same app on the same Android™ 11: 2,962 MB of RAM in Android Studio's emulator, 6 MB in Tinydroid.**

Tinydroid runs Android apps without running a phone. There is no emulated computer, no kernel to boot and nothing to switch on in the BIOS. Start it, drag an APK into the window, and use the app.

So it is not an emulator. It is a compatibility layer, like [Wine](https://www.winehq.org), but for Android apps.

| [Markor](https://f-droid.org/packages/net.gsantner.markor/) open on Android 11 | Android Studio's emulator | Tinydroid |
|---|---|---|
| Memory | 2,962 MB | 6 MB |
| On the disk | 3.2 GB | 120 MB |
| Virtualization | needed to be fast | not needed |

An app that somebody is using takes more than one that waits: 25 MB on average over 84 open-source apps, Android included. [How this was measured](docs/usage.md#measurements)

It is experimental. Most of the open-source apps we tried work, some do not: see [what works](#what-works).

## Get it

**Windows** (64-bit, Windows 10 1803 or newer): download the ZIP from [Releases](https://github.com/zhinea/tinydroid/releases), unpack it, run `tinydroid-v<version>.exe` and drag an APK into the window. The program is not signed, so Windows may ask once whether you trust it.

**Linux** (x86-64): unpack the `.tar.xz` from the same place or [build it](docs/building.md), then

    ./tinydroid --serve 8080 --net

and open http://localhost:8080. Several tabs may watch at once (up to 8
viewers): frames, sound and the AI panel are broadcast to all of them, input
is accepted from any tab, and a slow tab skips frames and then gets a full
refresh instead of disconnecting the others. If a connection does drop, the
page reconnects with exponential backoff and logs the close code in the
browser console; the server logs each viewer connect/close with its reason.
The AI sidebar (408px, collapsible, overlay on narrow windows) shows
connection/viewer count, run state, goal, a clean task checklist with check
chips, and Activity/Harness/Explore/Memory/Text Packet/Report tabs. Pause/Resume/Stop
and the answer box are state-aware: every click gets a server ack broadcast
to all tabs (`ai-control-ack`), Pause gates the next LLM call, batch
sub-action, watcher capture and ask-user wait, Stop prevents further
actions and saves the report, and the answer box only enables while the
agent is actually waiting for an answer. Phone Back/Home/Keyboard/Rotate/
Full-screen and the FPS selector ack with a toast instead of failing
silently when disconnected.

**Browser**: the same runtime as WebAssembly, slower, without a JIT. See [building.md](docs/building.md).

## For app developers

    adb connect localhost:5555
    adb install app-debug.apk
    adb logcat

Android Studio, Gradle, Flutter and React Native find the device like any other. On Linux, start it with `--adb` for that. `logcat`, `am instrument`, `run-as`, `forward` and `reverse` work, and your app reaches the computer as `10.0.2.2`, as in the official emulator. Only a debugger (JDWP) is missing so far. [More about adb](docs/usage.md#developing-with-adb)

## AI UI test

To launch the debuggable Contacts Manager app and run an AI-assisted UI test:

    tinydroid --app ContactsManager.apk --ai-package com.android.contacts --ai-vision --ai-consent-screenshots --ai-report ai-report.json ai "Open Contacts Manager and verify that the app title is visible"

Each AI step saves an annotated JPEG under `ai-screenshots/run-<timestamp>-<pid>-<sequence>/` by default, whether or not the model receives vision. Add `--ai-vision` to send those screenshots to a vision-capable model. Set `--ai-screenshot-dir DIR` to choose another parent directory.

An "Open <app>" task is deterministic: if a package is known from `--ai-package`/`package:` in config.yaml or from Turso app memory (`app_screens`/`app_runs` label match), TinyDroid launches it directly, waits for foreground and loading to settle, and marks the open task done with evidence, with no LLM call. If no package is known but the launcher tree/OCR shows the app label, it taps that selector deterministically before any LLM fallback. Each LLM step has a total budget (`llm_timeout_secs: 60` in config.yaml or `--ai-llm-timeout 60`, `llm_retries: 3` / `--ai-llm-retries 3`) covering all attempts; the isolated worker is killed at budget+5s, its request/attempt/response logs stream to the parent console, and the panel Thinking box shows waiting elapsed/budget/attempt. A timeout ends that step with a saved report naming step, task, model, endpoint and budget instead of hanging to the overall timeout. Output is capped by `llm_max_tokens: 2048` (`--ai-llm-max-tokens`); a reasoning model that spends it all thinking and returns `content: null` with `finish_reason: length` is retried concise JSON-only inside the same step budget (a tool call found in the reasoning text is used directly), and logs/reports carry a one-line reply summary instead of the raw provider body. `reasoning_effort: low` (`--ai-reasoning-effort low`) is only sent when configured, since some providers reject the field. LLM logs are one-line request/response summaries by default, with waiting status every 10s and no nested heartbeat quoting; `llm_verbose: true` (`--ai-verbose`) prints the full redacted bodies.

Network resilience: an LLM transport timeout/network error, HTTP 429 or 5xx after the step budget is `blocked_network`, not a failed task and no tool action has executed. TinyDroid saves a checkpoint (`tinydroid-ai-checkpoint.txt` beside `memory:` when configured, else beside the report or in the screenshot root) with goal, step, task, harness state/ledger, test value, last fingerprint/template, packet artifact, endpoint/model, network attempt and next retry time. It retries the same step with backoff (`llm_network_retries: 3`, `llm_network_backoff_secs: 15` doubling capped at 60s, `llm_network_max_wait_secs: 180`; CLI `--ai-llm-network-retries`, `--ai-llm-network-backoff-secs`, `--ai-llm-network-max-wait-secs`), respecting panel Pause/Stop and Retry now/Resume. Before retrying the LLM it recaptures the screen and re-runs the checker, so a task proven meanwhile advances with no LLM call and no repeated action. After a process restart, rerunning the same goal or adding `--ai-resume` detects the checkpoint, restores harness/task/test value, recaptures and checks first. The checkpoint is cleared on PASS or Stop; after max network rounds it is kept and the report/panel state stays `blocked_network`.


Every goal runs inside a generic sequential agent harness (TARGET-4, `host/src/ai_harness.rs`): the host owns memory and task state, the model only chooses the next action. The planner splits a goal on `;`/`then`, turns CRUD goals into generic create/read/update/delete item tasks with a run-unique test value (`TinyTest-<suffix>`, persisted across the app-launch re-exec), turns broad "test all features" goals into feature tasks from Turso explore memory (or generic exploration tasks when no memory exists), and otherwise uses generic templates (open, toggle, login/form, search, delete, create). Each task has an id, title, status (pending/active/passed/failed/blocked), instructions, inputs, preconditions, success checks, forbidden repeats, a per-task step budget, evidence and steps used. Only the active task is prompted or checked; the next task starts only after the active one passes, and failed/blocked stops the run with a clear report instead of looping.

Checks are generic, outcome-based and deterministic, evaluated by the host after every capture/action: `text_visible`, `text_gone`, `typed_value_visible` (exact typed value visible outside an input/editor/form), `typed_value_gone`, `screen_changed`, `screen_template_is/not`, `dialog_open/closed`, `assertion_passed`, `no_error_text`, `count_increased/decreased`, `detail_visible`, `success_text` (final or transient), `search_empty`, `authenticated_marker`, `state_changed`, `search_outcome` and `model_done_with_evidence` (grouped checks are any-of, ungrouped are all required). Action roles (entry, primary_submit, destructive, confirm, search, item, back, tab, toggle) are inferred from common verbs, position, typed state and screen transitions, but they are hints in the ledger only, never proof: no planner task requires `action_performed(role)`, so a mislabelled submit button cannot block a visibly created item. Screen kinds (list/form/detail/dialog/search_empty/unknown) come from structural signals (editable fields, repeated rows, search field, primary button, dialog buttons). No app-specific labels are baked into the planner or checker, so the same harness tests any debuggable app; a create/update task passes on the typed value visible off-form with the template changed and no error, cannot pass while its form is unchanged or after Back closes an unsaved editor, and a delete task passes on value gone, search-empty/empty state, or transient success text without repeated search/clear cycles. The checker runs before the per-task budget block: final outcome evidence at steps max+1 passes with a logged budget grace, and only missing evidence blocks as `blocked_unverifiable`.

Every LLM step gets a fresh structured context packet (system + packet + screenshot, no long chat history): goal, task checklist with statuses/checks, previous passed tasks with evidence, the active task instructions/inputs/checks/forbidden repeats, ledger entries for what was already done in the task, typed values, roles done, last action result, known screen memory, and the current screen tree/OCR/watcher summary. The ledger records every step (task id, before/after fingerprint and template, action, labels, typed values, roles, OCR/tree diff, evidence added, check results, progress/no_progress/regression) and is persisted in the resume state, the agent report JSON (`harness` field) and the browser panel Harness box. Repeated entry taps after submit evidence, search/clear cycles after destructive evidence, and the same action on the same screen with no new evidence are blocked before execution (`AI harness loop breaker: ...`). A filled form with a clearly labelled lower-screen primary submit button is tapped deterministically without an LLM call, and host-checked `assert_text`/`assert_gone` pass/fail is evidence/feedback, never fatal by itself.

Delta storyboard stitching runs on top of the watcher: changed intermediate frames sampled while waiting for stability are diffed against the before/final frames as connected regions, and the readable artifact stitches a large `BEFORE +0MS` panel, zoomed changed/transient crops labelled with relative timestamps (for example `+757MS TRANSIENT`), and a large `FINAL +2072MS` panel into `step-XXX-storyboard.jpg` beside the step screenshot. Duplicate full-screen intermediates are deduped: plain navigation is BEFORE + FINAL only, never the same list/screen twice, while small transient/dialog/validation bands are kept and zoomed. Layout wraps to a grid instead of shrinking panels into one tiny row, and the log records layout, panel labels/sizes, deduped count/reasons, artifact and model dimensions/bytes, and estimated pixels/tokens. The saved artifact uses the configured storyboard budget (default `max_dim: 1600`, `quality: 55`, `max_kb: 64`); the model-sent copy is compacted to at most 1024px / 32KB. Generic host events (`template_changed`, `text_appeared/disappeared`, `transient_text`, `dialog_opened/closed`, `loading_started/finished`, `value_visible_outside_input`, `error_text`, `no_change`) are derived from tree/OCR/tile diffs, transient crops get bounded OCR (max 3, respecting `ocr:` settings), and events feed the checker, ledger, compact context packet, panel and report. The adaptive image policy (`storyboard.send: auto|always|never`, default `auto`) logs `image=none|final|storyboard|final+storyboard` with reason/bytes/dimensions: auto sends the storyboard only for transient/ambiguous evidence, final+storyboard when stuck, the final frame otherwise, and no image when the screen is unchanged and tree/OCR text is sufficient. Coordinates always remain final-frame original pixels; the storyboard is evidence only and the prompt says never to tap storyboard coordinates. Config lives in the `storyboard:` section of config.yaml (`enabled`, `max_crops`, `max_dim`, `quality`, `max_kb`, `send`) or the `--ai-storyboard*` flags.

Delta recording bundle (no complete MP4, which would be expensive): every `ai` goal run writes `runs/<run-id>/` and every `explore` run writes `runs/explore-<timestamp>-<app>/recording/`, containing `recording.jsonl` (appended delta timeline), `manifest.json`, a self-contained `report.html` player (play/pause, scrub, speed, task/event/text filters, keyframe/storyboard/crop display, tap/type/swipe marker overlay, side panel with task/action/OCR diff/checker/thinking/tool; no CDN, works from `file://` with relative images), `frames/keyframe-*.jpg` (only first/template-change/task-pass captures), `crops/crop-*.jpg` (changed-region crops), `storyboards/`, `packets/step-*.txt` and `replay.jsonl`. Existing step screenshots/storyboards/packets/report paths are unchanged. Timeline events are appended only as delta (`run_started`, task started/passed/failed/blocked, `step_captured`, `screen_template_changed`, text appeared/gone, `transient_text`, `error_text`, loading/dialog, `action_executed` with coordinates/labels, `checker_evidence`, `llm_waiting`/`blocked_network`/`llm_retry`); unchanged watcher frames are a summarized `no_change` count, never one event per frame, and the appended timeline is never sent to the LLM. The 5fps watcher cheap tile/hash-diffs every frame; only changed regions (bounded by `recording.max_crops` per capture, at least 400ms apart) get full-resolution crop OCR with logged input dimensions, and only meaningful new text becomes a `transient_text` event; the stable keyframe still gets full OCR once. OCR mode/timeout/nonfatal behaviour is respected. The sidebar **Recording** tab shows status/event count/keyframes/crops/packets/no-change frames/estimated size/bundle and report paths. MP4/WebM/GIF is export-on-demand only: `recording.export: mp4|webm|gif` or `--recording-export mp4|webm|gif` writes an ffmpeg concat plan (`export-frames.txt`, `export-command.txt`) and runs ffmpeg if present, else logs install instructions and keeps the bundle; a normal run never needs ffmpeg. Config: `recording: enabled, dir, ocr_delta, max_crops, keyframe_quality, keyframe_max_kb, export` or `--ai-recording`/`--no-ai-recording`, `--recording-dir`, `--recording-export`, `--ai-recording-ocr-delta`/`--no-ai-recording-ocr-delta`, `--ai-recording-max-crops`. A typical 18-step run is roughly 0.5-2 MB of keyframes/crops/storyboards/packets instead of tens of MB of video.

OCR/tree/diff text packet (preview/shadow by default): every captured `ai` step also builds a compact synthetic element packet from the accessibility tree plus OCR words/boxes/confidence, storyboard transient events and harness checker state, for example `SCREEN template=... kind=list title="..."`, `E1 button "+ NEW" bounds=[...] center=[...] conf=0.96 source=ocr`, `DIFF from=template:form to=template:list`, text appeared/gone lines (volatile clock/RAM/cache/status masked), transient/error text, `value_visible_outside_input`, events, active-task check outcome, next hint, current image policy and estimated tokens. In the default `preview` mode this is output only, so it can be reviewed before any model-input change: the full packet is printed to the console between `BEGIN OCR TREE DIFF PREVIEW step N` and `END OCR TREE DIFF PREVIEW step N`, shown latest-first in the sidebar **Text Packet** tab with a PREVIEW badge, step/artifact/chars/estimated-token metadata and a Copy button (cached for late/multi viewers), saved non-fatally as `step-XXX-ocr-tree-diff.txt` beside the step screenshots/storyboard, and included in the agent report JSON as `text_packet_latest` plus per-step `text_packets` metadata and capped packet text. Preview does not alter the context packet or image policy. Config: `text_packet: mode: preview|off|on, max_elements, max_chars, log` in config.yaml (an existing config without the section defaults to preview) or `--ai-text-packet preview|off|on`, `--ai-text-packet-log`/`--no-ai-text-packet-log`, `--ai-text-packet-max-elements N`, `--ai-text-packet-max-chars N`. `on` is experimental and not the default: it appends the packet to the existing context packet while keeping the current image policy. `off` writes no packet artifact/panel/report entry.

The frame watcher is text-aware and framework-agnostic: view-tree/accessibility text plus 16x32 tile hashes decide whether a stable keyframe contains an important small change, so one changed digit is not treated as unchanged merely because the global image diff is tiny. An optional OCR fallback (`--ai-ocr auto|on|off|required`, default `auto`) runs an external tesseract-compatible executable on the stable keyframe when tree text is sparse or a local tile change could be text. If `tesseract` is not on PATH, auto/on modes log that once and continue with tree/tile/vision; install tesseract or set `ocr.command` in `config.yaml` to enable OCR text and boxes.

### Graph exploration (no LLM)

Start from one screen, mark every button as an edge, traverse the reachable
pages, and record every action:

    .\tinydroid.exe --serve 8080 --net --ai-package com.example.contacts_manager explore "Contacts manager"

Screen = node, button = edge. Edges are discovered deterministically from
the generic view/accessibility tree plus OCR words/boxes on the stable
watcher keyframe (OCR is forced in `auto`/`on`/`required` mode, so canvas
apps with an empty tree still get edges; no framework-specific code).
Traversal is depth-first over the frontier with Back/replay recovery, and
survives the app-launch process restart. Safe mode is on by default:
destructive (delete/logout/pay), caution (save/submit/send), external and
needs-input (form fields) edges are recorded as blocked/needs-input, not
tapped. No LLM key is needed.

Each run writes `runs/explore-<timestamp>-<app>/` with `graph.json`,
`manifest.json`, `events.jsonl`, `replay.jsonl`, `report.html`, node
screenshots under `nodes/` and before/after frames under `edges/`. Limits
and safety live in the `explore:` section of `config.yaml` or the
`--explore-*` flags (defaults: depth 4, nodes 30, actions 60, timeout
300s, launch timeout 30s, loading timeout 20s, no-new-template limit 12,
scroll limit 2 per template, 3 representative rows). Exploration waits out
generic Loading/Please wait/Fetching/Syncing screens before root or edge
discovery, filters title/header/loading OCR text out of tap edges, opens
search fields safely without typing, prioritises NEW/Add/Search/actions
over generic OCR rows and scroll, and stops with an explicit
`stop_reason` (`frontier_empty`, `saturated`, `no_new_node_streak`, caps,
timeout, `loading_timeout`, or `recovery_exhausted`) in the log, graph,
manifest and report. With `--ai-package`, exploration waits for the
target app's foreground activity to draw a meaningful frame and never roots
the graph on the launcher; clock/date/RAM/cache text is masked out of screen
identity, and recovery is bounded. The serve panel shows live
node/edge/coverage lines.

Exploration has persistent memory in the Turso/libSQL database named by
`memory:` in `config.yaml` (`explore.memory: true` by default). Every page
(template, fingerprint, title, labels, vector embedding, screenshot, done
state) and every button (stable edge key, selector, action, status, and
what happened when it was clicked: destination page, result, frames) is
stored in `app_screens` / `app_edges`, with per-run coverage in `app_runs`.
The next run loads that memory first: known pages are recognised by
fingerprint, template, or vector similarity; done buttons are skipped with
their known outcome logged (`done_from_memory`); only new, changed, or
unexplored buttons are clicked, so exploration does not loop repeating the
same operations. Logs and the report show pages done %, buttons done %,
skipped-from-memory and new-discovery counts. `--explore-fresh` ignores
loaded memory for one run without deleting the database;
`--explore-recheck` re-clicks known explored/no-op buttons;
`--no-explore-memory` disables persistent explore memory.

## How it fits into 50 MB

Emulators run a whole phone: a kernel, its drivers, some hundred processes. Tinydroid leaves the phone away and keeps what apps see of it.

- **One process.** The framework of AOSP 11 runs on an own virtual machine for DEX code with a JIT, next to the app.
- **ARM64 libraries** are translated to x86-64 while they run. There is no guest kernel: their system calls are answered by Tinydroid.
- **System services**, windows, text, OpenGL ES and video decoders are written anew in Rust and Java, and take memory only when an app uses them.
- **Memory that nobody touches** is packed after a moment and unpacked when it is needed again.

The details are in [an architecture document](docs/architecture.md).

## One device per computer

Tinydroid is made for trying and developing apps, so it cannot be used to run a farm of phones. This is part of the source code, not a setting:

- A computer runs one Tinydroid. Starting it again shows the window that is already open.
- `adb` and scripts can tap, type and read the views only in apps that you are developing (debuggable ones).
- It has no replacement for Google's services, no root, and says honestly that it is Tinydroid. Apps that insist on a certified phone will not run.

## What works

Apps made with Android's own views, Jetpack Compose, Flutter, React Native, web pages inside, or C and C++. OpenGL ES 3, video in H.264 and H.265, sound, files, the clipboard, split APKs, and the network.

Not there: camera, Bluetooth, Google Play and everything that needs it, 32-bit libraries. Heavy 3D games stutter without a graphics card. Web pages inside apps need Chrome or Chromium on the computer. [All limitations](docs/usage.md#limitations)

## Contributing

An app that does not work is the most useful report there is: its name, where to get it, and the log. [CONTRIBUTING.md](CONTRIBUTING.md) says how to build, test and send a change. Tinydroid speaks English and Indonesian so far, and [another language is one text file](CONTRIBUTING.md#translating). [Documentation](docs/)

## Support

Tinydroid is free. If you want to support its development, you can do that through [GitHub Sponsors](https://github.com/sponsors/zhinea).

A report about an app that fails, or a repair, helps just as much.

## License

[Apache License 2.0](LICENSE). Android's system files and some libraries belong to others and have their own licenses, listed in [NOTICE](NOTICE).

Android is a trademark of Google LLC. Tinydroid is an independent project and has no connection with Google.


Model `assert_text`/`assert_gone` actions are checked by the host against the current view tree plus OCR. A pass is recorded as harness task evidence and can advance the checker; a fail is fed back to the model and the run continues, failing the task only after three assertion failures. When Create lands directly on a detail screen showing the typed item, the outcome checker advances Create on the visible value alone and immediately advances Read on the same capture if the detail fields are visible.
