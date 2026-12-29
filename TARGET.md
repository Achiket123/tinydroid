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
