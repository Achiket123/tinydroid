# TARGET-4: Generic Sequential Agent Harness

Status: implemented 31 Dec 2026. Code: `host/src/ai_harness.rs`, wired into
`host/src/ai.rs`. Panel: `host/src/serve.html` Harness box.

## Why

The model kept forgetting what it had done: it repeated create cycles,
searched/cleared after a delete had already succeeded, and declared done
without evidence. The fix is architectural, not a bigger prompt: the host
owns memory and task state, the model only chooses the next action.

TinyDroid is framework-agnostic and app-agnostic. No app-specific labels
(no CREATE CONTACT, no contact/record/email/phone/city assumptions) exist
in the production planner or checker. Any debuggable app is tested through
the same generic signals: Android view/accessibility tree, watcher
screenshots, vision, tile hashes, OCR fallback, graph exploration and
Turso memory. Framework-specific adapters are a later version.

## Design

### Task schema

Every goal becomes sequential tasks. Each task has:

- `id`, `title`, `status` (pending/active/passed/failed/blocked)
- `instructions`, `inputs` (test values), `preconditions`
- `success_checks`, `forbidden_repeats`
- `max_steps` (per-task budget), `steps_used`, `evidence`

Sequential gate: only the active task is prompted or checked. The next
task starts only after the active one passes. Failed/blocked stops the
run with a clear summary and report instead of looping.

### Generic checks (host checker, after every capture/action)

`text_visible`, `text_gone`, `typed_value_visible`, `typed_value_gone`,
`screen_changed`, `screen_template_is/not`, `dialog_open/closed`,
`assertion_passed`, `no_error_text`, `action_performed(role)`,
`count_increased/decreased`, `detail_visible`, `success_text`,
`search_empty`, `model_done_with_evidence`.

Ungrouped checks are all required; grouped checks are any-of. The checker
is deterministic host code. One capture can pass consecutive tasks (for
example create landing on detail also satisfies read).

### Action roles and screen kinds

Roles: entry, primary_submit, destructive, confirm, search, item, back,
tab, toggle, other. Inferred from common verbs, position, typed state,
target visibility and screen transitions. A form-to-off-form transition
with a typed value visible infers primary_submit even if the button label
was missed. A filled form with a clearly labelled lower-screen primary
submit button is tapped deterministically without an LLM call.

Screen kinds: list, form, detail, dialog, search_empty, unknown.
Classified from structural signals only: editable fields, repeated rows,
search field, primary button, dialog buttons, tree roles. A create task
cannot pass while its form is unchanged (typed value must be visible
off-form plus primary submit). A delete task passes on destructive action
plus success text, target gone, or search-empty.

Back after typing is resolved by destination: form still showing means
only the keyboard closed (evidence kept); list/detail/search-empty means
the form closed without saving (typed evidence for the task discarded,
refill required, prompt says do not press Back before saving).

### Planner

- Splits goals on `;` and ` then `.
- CRUD goals become generic create/read/update/delete item tasks with a
  run-unique test value (`TinyTest-<suffix>`, persisted in resume state),
  edited value, and text-visible/gone/screen checks. Not app labels.
- Broad feature goals use known feature screens from Turso explore memory
  (`app_screens`, depth <= 2) as feature tasks; with no memory they become
  generic exploration tasks instead of one giant unverifiable task.
- Templates: open (deterministic package/label launch, generic), toggle,
  login/form, search, delete, create, fallback model-done-with-evidence.

### Context packet (fresh every LLM step)

History is system + context packet + screenshot only. The packet carries:
goal, task checklist with statuses and checks, previous passed tasks with
evidence, active task instructions/inputs/preconditions/checks/pending
checks/forbidden repeats, ledger of what was already done in the active
task, typed values, roles done, last action result, known screen memory
(Turso similar screen / planner context), and the current screen
tree/OCR/watcher summary. Parse retries, loop-breaker blocks, assertion
results, done rejections and user answers ride in `last_action_result`
into the next packet.

### Ledger

Every executed action gets a ledger entry finalized on the next capture:
step, task id, before/after fingerprint and template, action summary,
labels, typed values, roles, OCR/tree diff summary, evidence added,
check results, and progress/no_progress/regression. The ledger is
persisted in the resume state (app-launch re-exec keeps it), in the agent
report JSON under `harness`, and shown in the panel Harness box with the
checklist, checks and evidence.

### Loop breaker and budgets

Blocked before execution: repeated entry tap after typed + primary-submit
evidence; repeated search/clear after destructive evidence with no new
evidence; same action on the same screen with no new evidence. Two blocks
fail the task as blocked. Per-task step budget exceeded also stops
clearly. Host-checked assertions are nonfatal: pass is evidence, fail is
feedback, three failures fail the task.

## Logs to expect

```text
AI harness: test_value="TinyTest-XXXXX" planned 5 sequential task(s), active 1/5
AI harness checklist: [>] 1/5 Open ... [active] steps 0/8 checks: ...
AI harness checklist: [ ] 2/5 Create: add a new item named exactly TinyTest-XXXXX and save it [pending] ...
AI deterministic open done: ...
AI harness: sequential gate advancing to task 2/5: Create: ...
AI harness context: step N task 2/5 packet_chars=... previous_passed=1 ledger_entries=... pending_checks=[...]
AI harness evidence: task 2/5 tap "NEW" role=entry typed="TinyTest-XXXXX" ...
AI harness ledger: step N task_2 list->form progress=progress ...
AI harness checker: task 2/5 check passed typed_value_visible(...) ...
AI harness checker: checker: task 2/5 ... checks satisfied [...] -> task 2/5 passed, sequential gate advances without LLM done
```

## Tests

Generic notes CRUD sequential gate, generic todo delete on
success/search-empty, settings toggle, login/form template, context
packet contains previous passed/forbidden/checks, ledger no-progress loop
blocked, resume encode/decode roundtrip, broad goal known-features vs
generic explore, structural screen classification. Contacts Manager is
only one live test case, not a code path.

## Kept from earlier targets

Explore graph mode, Turso/libSQL persistent app memory, proven-path
reuse, text-aware watcher, OCR fallback, config.yaml, LLM step budget and
isolated HTTP worker, deterministic open, batch tool calls, Thinking/
Calling panel. CLI unchanged.
