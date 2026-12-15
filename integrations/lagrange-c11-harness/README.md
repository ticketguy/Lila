# Lila C11 Harness on LagrangeCloud

This isolated experiment deploys the current C11 tool-execution harness from the Lila repository to LagrangeCloud as a **custom harness**.

It does not load ASI, download a model, call a model provider, or connect to a daemon on your personal computer. Each Lagrange run compiles and starts `native/lila-daemon-c11` inside that run's own sandbox using `--no-asi`. A small Python adapter speaks Lagrange's JSON-lines harness protocol and calls the daemon's authenticated loopback API.

## Exact scope

On current `main`, the native `lila_harness.c` has executable implementations for `sentinel_triage`, `file_read`, `file_list`, `file_write`, and `bash` / `run_command`. The policy table contains additional capability names, but their policy classification alone does not mean their C11 tool executor is implemented.

The smoke suite validates:

- Native C11 daemon starts with `asi_loaded=false`.
- Read-only `file_list`, `file_read`, and `sentinel_triage` execute through the real `lila_harness_invoke()` path.
- Policy classifications are correct for auto, approval, disabled, and unknown tools.
- The disabled `screen_capture` capability is denied.
- A test-only `file_write` is queued, rejects an incorrect OIA phrase, succeeds with an ephemeral test phrase, and rejects approval replay.
- A fixed `printf` command is approval-gated and executed through `lila_sandbox_exec()` without invoking a shell.
- The daemon exposes sandbox status and the harness trace ring records `ok`, `denied`, and `approval_pending` states.

The generated proof file `.lila-validation-artifacts/approval_probe.txt` is left in the run workspace as a Lagrange artifact.

## What this does not test

This stage does **not** validate the older Python `BoundedTaskOrchestrator` / `MultiAgentCoordinator`, its two-worker execution path, LilaCore's model-driven tool loop, or ASI inference. Those modules were present on the earlier Python implementation branch, not in the current C11 `main` tree. They require a separate test target; this smoke suite must not be presented as evidence that multi-agent orchestration works.

## Deploy

From the root of a checkout of this experiment branch:

```bash
lgr deploy
lgr chat lila-c11-harness-validation "Run the fixed Lila C11 harness smoke suite."
```

The custom harness makes no model calls, so no model-provider key is required. During the Lagrange beta, its documentation lists a $0 platform fee for sandbox compute on your own harness. This configuration disables improvement proposals for this first deterministic test; we should only enable the improvement loop after we have meaningful end-to-end agent runs.
