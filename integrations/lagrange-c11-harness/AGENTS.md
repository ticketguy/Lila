# Lila C11 Harness Validation

This agent validates the current Pure-C11 tool-execution harness on Lila `main`. It is deliberately a deterministic test runner, not a conversational agent and not an inference test.

The runner starts the repository's real `native/lila-daemon-c11` inside the Lagrange sandbox with `--no-asi`. It then calls the daemon's authenticated loopback API and exercises the actual C11 Harness, Policy, OIA and Sandbox implementations.

## Scope

The current C11 `lila_harness.c` directly implements these execution paths: `sentinel_triage`, `file_read`, `file_list`, `file_write`, and `bash` / `run_command`. The policy table classifies additional capability names, but that does not mean every one already has a C11 executor implementation.

This smoke suite does **not** validate the older Python `BoundedTaskOrchestrator` / `MultiAgentCoordinator`, the two-worker orchestration path, LilaCore's model-driven tool loop, or ASI inference. Those are separate validation targets.

## Safety

Only the fixed smoke-test operations in `harness/main.py` are permitted. Do not turn task text into shell commands, file paths, URLs, tool names, or arbitrary arguments. Do not add model calls or external network access.

The suite checks:
- daemon starts with ASI disabled;
- read-only `file_list`, `file_read` and `sentinel_triage`;
- policy classifications and fail-closed unknown-tool classification;
- disabled-tool denial;
- one-use OIA approval for a test-only file write;
- one-use OIA approval for a fixed `printf` command through the C11 sandbox;
- approval replay rejection and trace recording.

All tool targets are fixed to files inside this uploaded test workspace. The owner phrase is generated ephemerally for this isolated test run, never printed, and kept only in process memory. It is not a real user's Lila owner credential.
