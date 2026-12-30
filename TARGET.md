# Tinydroid AI Assistant Target

Goal: built-in AI assistant in Tinydroid for automated testing of own debuggable apps.

## Harness needs
- Goal input
- View tree capture (UIAutomator XML, compact numbered elements, mask passwords)
- Screenshot (JPEG for vision, PNG on failure)
- LLM client (local OpenAI-compatible first, HTTPS later)
- Tool schema: tap, tap_element, long_press, swipe, type, key, wait, done, ask_user
- Executor only through Machine::robot() debuggable gate
- Loop: settle, capture, LLM, validate JSON, execute, repeat
- Max 25 steps, 120s timeout, loop detection, crash detection
- History: current screen + last 8-12 actions
- Stop/Pause, transcript log
- Replay script saving for CI, zero LLM calls on replay
- API key: env TINYDROID_AI_KEY, else vault sealed storage, never log

## Architecture (Antigravity analysis)
- New host/src/ai.rs, optional host/src/ai_http.rs. Assistant lives in host/, not core/.
- LLM on lazy worker thread, main loop does VM work.
- No HTTP/TLS/JSON crates today. MVP plain HTTP local LLM + hand-rolled JSON.
- Persist run state to storage/data/system/ai-session, resume after app switch.
- UI first: Linux --serve drawer in host/src/serve.html + WebSocket in host/src/serve.rs.
- Windows later: AI Test menu in host/src/win/window.rs.
- Capture: Machine::grab() screenshot, Access.dump() view tree via Adb thread.
- Execution: robot.touch/text/key only, never m.touch() directly.
- Script: ai "goal" command, --ai-endpoint --ai-model --ai-max-steps --ai-save.
- Safety: robot check every step, abort on non-debuggable foreground, coordinate clamping, prompt-injection framing, consent before remote screenshots.

## File changes
Create: host/src/ai.rs, host/src/ai_http.rs
Edit: host/src/main.rs, host/src/serve.rs, host/src/serve.html, host/src/vault.rs, lang/id.txt, later host/src/win/window.rs
No change: core/src/robot.rs, core/src/fw/view.rs, java/tinydroid/Access.java, web/

## MVP order
1. Text-only ai.rs, local HTTP LLM, env key, tools, guardrails
2. View tree via Adb dump, actions via Robot, screenshot on failure
3. Headless --script ai "goal" + --ai-save replay
4. --serve drawer UI + vault key
5. Vision JPEG, Windows panel, TLS


# TinyDroid AI Testing Target 2

Date: 30 Dec 2026
Current pushed: a7a3c73 partial ai_http.rs vision types.

## Done
- View tree text loop, robot gate actions, replay save
- ai_http: Message/ContentPart, JPEG base64, image_url body, consent check, JSON parsing, tests

## Remaining
1. Wire screenshot capture into ai.rs loop, send image each step with --ai-vision consent flag
2. Auto-launch --app APK / --ai-package to foreground, fail if launcher
3. ask_user wait for answer and resume, terminal and browser
4. Async HTTP worker thread, viewer keeps pumping, stop/pause responsive
5. Assertions: assert_text, assert_element, assert_gone, recorded pass/fail
6. Report JSON + human summary + exit code 0 pass, non-zero fail
7. Serve panel: goal, start/stop/pause, transcript, ask_user box, pass/fail
8. Replay assertions without LLM for CI
9. Vault key storage, broader redaction, consent prompt
10. Tests: parsing, compaction, report, replay, ask_user state
11. README exact Contacts Manager command
12. End-to-end verify on Windows with debuggable APK

## Order
Launch, vision wiring, ask_user, assertions/report, async, panel, replay, vault, docs, e2e.
Antigravity quota resets about 4 Jan 2027.
TinyDroid Testing Agent Target 3
Goal loop
Goal (natural language) -> Planner breaks into tasks -> Executor runs each task -> Verifier asserts -> Report pass/fail -> Memory update.
Task loop
Task: precondition, steps, assertion, retry limit.
Step: capture screenshot + view tree (tree may be empty for Flutter canvas, vision fallback), LLM picks one action, execute via robot debuggable gate, settle, capture again, check progress/loop/crash.
Database
Graph DB: nodes Screen, Element, Action, Task, Run, Bug. Edges: screen -action-> screen, task contains steps, run executed task, bug found on screen.
Vector DB: embeddings of screenshot, view tree text, goal/task text, failure summary. Search similar screens, past successful paths, known failures before LLM call.
Memory use
Before planning: retrieve similar goals/tasks and known screen graph.
During execution: if screen known, reuse proven action path, LLM only on unknown/changed screen.
After run: store screens, transitions, assertions, screenshots, result, replay script.
Agent components
Planner, Executor, Verifier, Memory (graph+vector), Reporter, Safety (debuggable only, max steps/time, consent for screenshots, stop/pause, ask_user).
Storage MVP
SQLite for graph tables + local vector index file. No external DB server first. Export JSON report and replay JSONL.
Build order
Vision fallback when tree empty
Task/assert/report structure
SQLite run/screen/action storage
Embeddings + similarity search
Planner using memory
Panel: goal, tasks, live steps, graph, report