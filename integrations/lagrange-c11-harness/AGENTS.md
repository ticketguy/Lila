# Lila C11 Harness Validation

This agent validates the current Pure-C11 harness in the Lila repository. It is deliberately a deterministic test runner, not a conversational agent and not an inference test.

The runner starts the repository's native `lila-daemon-c11` inside the same Lagrange sandbox with `--no-asi`. It then calls the daemon's authenticated loopback API and exercises the real C11 Harness, Policy, OIA and Sandbox implementations.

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
