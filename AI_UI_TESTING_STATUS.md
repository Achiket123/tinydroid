# TinyDroid AI UI Testing Status

Status as of 2026-12-29. This describes the current implementation, not a claim that an end-to-end Contacts Manager test has passed.

## Summary

TinyDroid has an experimental host-side AI automation loop. It can ask an OpenAI-compatible chat-completions endpoint for one UI action at a time, read a text representation of the current Android view tree, and execute actions through TinyDroid's robot interface. It does **not** capture or send screenshots to the model. The latest reported run reached an `ask_user` action while still on the TinyDroid launcher; it did not complete the requested Contacts Manager scenario.

## Implemented

- CLI configuration for the endpoint, model, action limit, replay saving, and replaying: `--ai-endpoint`, `--ai-model`, `--ai-max-steps`, `--ai-save`, and `--ai-replay`.
- An OpenAI-compatible chat-completions HTTP client in `host/src/ai_http.rs`. HTTPS endpoints are supported. When a key is present, remote plain-HTTP endpoints are refused; plain HTTP is allowed for loopback endpoints.
- Credential lookup in `host/src/ai.rs`: `TINYDROID_AI_KEY` environment variable first, then `TINYDROID_AI_KEY` in `.env` under the process's current working directory. The root `.env` is ignored by Git. There is no sealed vault integration.
- View-tree capture through `tinydroid.Look.aiViews`, implemented in `java/tinydroid/Look.java`. It exports visible view bounds, enabled/clickable/focus flags, roles, labels, and virtual accessibility nodes. Password values are redacted; capture is capped at 120 elements and 16,000 characters.
- Supported model actions: tap coordinates, tap an enabled tree element by ID, long press, swipe, type text, key press, wait, finish (`done`), or ask the user (`ask_user`).
- Actions are executed with `Machine::robot()`, coordinates are clamped to the device screen, and replay mode executes saved JSONL actions without calling the model.
- Bounds on an AI run: at most 25 steps (default 25), a 120-second elapsed-time limit, and repeated-action loop detection.
- With `--serve`, one startup `ai "GOAL"` command is accepted and run before the browser's regular interactive event loop. The serving path now pumps the viewer while the VM is settling between actions.
- The Java bridge and home APK were rebuilt, then copied into the selected downloaded Windows image to resolve the reported missing `Look.aiViews` method. Those external image files are not tracked as repository changes.

## How a run works

1. TinyDroid starts the Android runtime and makes any `--app FILE` APK available for this run.
2. The AI loop waits briefly, invokes `Look.aiViews` through the robot interface, and collects the resulting view-tree text.
3. It sends the goal, recent conversation, screen dimensions, and current view-tree text to the configured endpoint.
4. The model returns one JSON action. TinyDroid parses and validates it; `tap_element` IDs are resolved against the latest tree.
5. TinyDroid executes the action through `Machine::robot()`, settles the runtime, then captures a fresh tree for the next step.
6. `done` and `ask_user` print a result and end that AI run. `--ai-save` writes action JSONL suitable for later replay; it is not a full conversation transcript.

## Missing or incomplete

- **Screenshot/vision support:** No screenshot is captured or included in the HTTP request. The client sends each message as text, so a vision-capable model cannot see the screen through this implementation. The model only sees view-tree labels and geometry, which may omit custom-drawn, canvas, or otherwise inaccessible UI.
- **Automatic app launch:** `--app FILE` installs/lends an APK but does not bring that app to the foreground. The runtime can therefore start at the TinyDroid home screen, as in the latest reported run. There is no integrated package-name launch option for an AI goal.
- **Interactive `ask_user`:** `ask_user` prints a question and returns; it does not wait for terminal input or resume the same run. Typing a reply after the command prompt appears makes CMD treat it as a command. There is no browser-based answer/resume flow.
- **Live-run responsiveness:** The HTTP call is synchronous. While waiting for the model response, the VM/viewer pump does not run; a slow cloud response may make the browser view appear stalled or disconnected. The overall run timeout does not make the synchronous request asynchronous.
- **Test controls and reporting:** There is no AI panel with start/stop/pause controls, no persistent transcript UI, and no structured assertion/result format beyond the model's `done` summary. Crash handling is not an explicit AI-loop result/reporting path.
- **Secure credential storage:** The key can be read from an environment variable or plaintext `.env`; there is no encrypted vault. The key is not intentionally logged, but `.env` must remain local and uncommitted.
- **Cloud-data consent and redaction:** Only password values are specifically redacted from captured tree text. Other visible labels/text are sent to the configured model. There is no per-run consent prompt or broader sensitive-data filtering.
- **Robustness and verification:** The JSON parsing and model action protocol are minimal. The existing tests cover parsing, endpoint checks, replay-related helpers, and tree target resolution, but there is no completed automated end-to-end test against the Contacts Manager app.

## Last recorded validation

- `cargo test -p tinydroid --quiet` — 20 tests passed.
- `bash tools/dev/java.sh` — completed successfully.
- The Windows quick-profile host executable was rebuilt, and the selected downloaded image was updated with the rebuilt Java bridge/home artifacts.

These are the last validation results recorded during implementation; they are not a fresh run of the AI flow against Contacts Manager.

## Credential note

Use a newly rotated API key for future cloud runs. Do not copy API keys into this document, command history, logs, or committed files.
