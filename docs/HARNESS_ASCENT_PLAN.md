# Lila Harness Ascent Plan

**Goal:** A Pure-C11, bare-metal-capable harness that (1) closes every frontier harness gap, then (2) becomes a universal digital body: it can operate any device, create and modify any software, and act across the owner's digital world, so the remaining research frontier is the model itself.

**Constraints:**
- Pure C11, small memory, static/deterministic build profiles down to MCU (`LILA_TIER_MCU`), no Python or .NET in the runtime.
- Reuse existing TicketLabs engines through LilaHub ABI v1 (OIA, capabilities, skills, sandbox, sensa, vTalks, hub devices, Blue Knight, sentinel, ASI, relay).
- Model memory is paused for research. Ship a temporary **filesystem memory (Markdown)** behind a provider interface so a model-file memory backend can replace it later without touching the harness.
- Owner authority stays explicit. "Do anything" means every capability is reachable; it does not mean ambient authority. OIA and capability tokens govern execution.

**Companion document:** `docs/HARNESS_STUDY.html` (definition, frontier comparison, defect dossier). This plan is the build path.

**Started (2026-12-19):**
- `native/lila_runtime/rt_sha256.{h,c}` — first runtime-kit primitive (argument binding, seals).
- `native/lila_memory/` — Markdown memory engine, backend vtable, working state, tests. Design and Memory Fabric mapping: `docs/MEMORY_ENGINE_MD_DESIGN.md`.
- `native/lila_core/lila_transcript.{h,c}` — append-only typed transcript with OpenAI / Anthropic / ChatML renderers, JSONL persistence, compaction fold.
- `native/lila_harness/lila_registry.{h,c}` — tool spec registry, schema subset validation, SHA-256 arg digest, approval-gated single dispatcher, verifier hook.
- `native/lila_harness/lila_catalog.{h,c}` — single tool catalog (39 tools): schemas, effects, risk, modes, ISO requirements; OpenAI and Anthropic tool arrays now render from it in `lila_inference.c`; `hub_cmd` dropped, `file_write` and `memory_*` advertised.
- `native/lila_harness/lila_ui_frame.{h,c}` — typed frame store, snapshot freshness, mutation/observation verifiers for computer use (design in `docs/COMPUTER_USE_HARNESS_DESIGN.md`).
- Daemon wiring: `lila_daemon.c` opens the memory engine (`LILA_MOD_MEMORY` on the hub), injects a bounded `[MEMORY]` block into round-0 context, dispatches `memory_recall` / `memory_remember` / `memory_update` / `memory_forget`, and saves working state at the end of each run.
- Tests: `make -C native test-new` (memory 42, harness core 44, catalog 34, UI frame 23; all clean under ASan/UBSan). Existing `make -C native test` still passes. Not yet done: replacing the daemon dispatch switch and `cur_prompt` loop with the registry/transcript; live OS tools still use the old path.

---

## 1. Architectural shift

Today the harness is three pieces that do not agree: tool schemas live in `lila_inference.c`, dispatch lives in a 600-line if/else chain in `lila_daemon.c`, and policy lives in `lila_policy.c` and is only reached by the fallback branch. Context is a `cur_prompt` buffer overwritten every round.

The target is four engines with one contract each:

```mermaid
flowchart LR
    subgraph Brain["Brain (replaceable)"]
        M["Model / ASI / remote provider"]
    end

    subgraph Runtime["Harness Runtime (C11)"]
        TR["Transcript<br/>(append-only messages + working state)"]
        PB["Prompt Builder<br/>(per-provider, cacheable prefix)"]
        LR["Loop Controller<br/>(budgets, plan, recovery, steering)"]
        DP["Dispatcher<br/>(validate → policy → approve → run → verify → trace)"]
        RG["Tool Registry<br/>(single source: schema, policy, handler, postcondition)"]
        MA["Memory Engine<br/>(Markdown backend behind vtable)"]
        VR["Verifier Registry"]
        TS["Trace + Eval Store"]
    end

    subgraph Engines["LilaHub Engines + World"]
        OIA["OIA approvals"]
        SB["Sandbox broker"]
        CAP["Capabilities / Skills"]
        BK["Blue Knight UI + Devices"]
        SEN["Sensa / vTalks"]
        INF["Inference ABI"]
        WM["World Model"]
    end

    M --> LR
    LR --> PB
    PB --> M
    M -->|"typed tool calls"| DP
    DP <--> RG
    DP -->|"reads/writes memory"| MA
    DP --> VR
    DP --> TS
    LR <--> TR
    TR --> PB
    DP --> OIA
    DP --> SB
    CAP --> RG
    BK --> WM
    WM --> RG
    LR --> INF
```

The rule that replaces the current exception-filled switch: **every model-issued tool call enters through `Dispatcher`, is looked up in `Tool Registry`, validated, and authorized before any handler runs.** No inline special cases. A tool that is not in the registry is denied, not guessed.

```mermaid
sequenceDiagram
    participant L as Loop Controller
    participant P as Prompt Builder
    participant M as Model
    participant D as Dispatcher
    participant R as Registry
    participant K as Policy + OIA
    participant X as Executor / Sandbox
    participant V as Verifier
    participant T as Trace Store

    L->>P: assemble(transcript, budget, relevant tools)
    P->>M: prompt (stable prefix cached)
    M-->>L: assistant text + tool_calls[]
    L->>T: trace round (tokens, cache, calls)
    loop each call (can run in parallel when safe)
        L->>D: dispatch(call)
        D->>R: resolve(tool) + validate(args schema)
        D->>K: authorize(tool, canonical args, taint, mode)
        alt needs owner approval
            K-->>D: pending(approval_id, sha256(args))
            D-->>L: SUSPEND run
            Note over K,L: OIA decision resumes the same run with the stored result
        else allowed
            K-->>D: allowed
            D->>X: execute(args, isolation requirement)
            X-->>D: raw result
            D->>D: normalize, cap, spill excess to handle
            D->>V: verify(tool, args, result, state)
            V-->>D: verified | unverified | contradicted + evidence
            D->>T: trace (call, policy, result, evidence)
            D-->>L: tool result message
        end
    end
    L->>T: checkpoint transcript + working state
    L->>P: compaction if over budget
```

---

## 2. Substrate: shared C11 runtime kit

Before features, one small internal library kills a whole class of bugs (fixed `snprintf` buffers, truncated JSON, brittle string scans). Add `native/lila_runtime/` as a standalone, header-first engine:

| Module | Purpose | Bare-metal rule |
|---|---|---|
| `rt_buf` | growable byte builder with explicit `overflow` flag; never silently truncates | caller supplies fixed buffer + capacity on MCU |
| `rt_str` | string views (`{ptr,len}`), bounded copy, path join/normalize | zero allocation |
| `rt_json` | strict RFC 8259 tokenizer + small node pool writer; no recursion beyond depth 16 | node pool is a caller-provided array |
| `rt_schema` | subset validator for our tool schemas: type, required, enum, maxLength, patterns | fixed tables, no malloc |
| `rt_arena` / `rt_pool` | per-request arena; allocator hooks (`lila_alloc_fn`) | static arena on MCU |
| `rt_fs` | file read/write/atomic rename/list; POSIX, Win32, littlefs behind one interface | compiles out OS calls on MCU |
| `rt_sha256` | digest for approval binding, snapshots, trace chain | reuse existing implementation |
| `rt_time` / `rt_id` | monotonic ms, ISO-8601, run/step/call IDs | no wall clock required on MCU |

Everything in `lila_harness`, `lila_core`, and the new `lila_memory` uses this kit. No new raw `snprintf`-built JSON.

**Build tiers** (compile-time profile, same headers):

- `LILA_TIER_MCU`: no threads, no OS, no dynamic allocation; static registry table, static transcript ring; device tools only (GPIO, I2C, SPI, serial, sensors); compaction by fixed summary rule. The same dispatcher and policy code.
- `LILA_TIER_EDGE`: POSIX/Linux, files, threads optional, sandbox broker, local memory engine.
- `LILA_TIER_HOST`: full tool set, subagents, OS control via Blue Knight and companion, MCP, eval replay.

---

## 3. Tool Registry and Dispatcher (the single gate)

### 3.1 Registry entry

```c
typedef enum { LILA_EFFECT_READ = 1, LILA_EFFECT_WRITE, LILA_EFFECT_EXEC,
               LILA_EFFECT_NET, LILA_EFFECT_UI, LILA_EFFECT_DEVICE,
               LILA_EFFECT_MEMORY } LilaEffect;

typedef struct LilaToolSpec {
    const char        *id;              /* stable: "file.read", "process.shell" */
    uint32_t           version;
    const char        *schema_json;     /* JSON Schema subset, single source */
    uint32_t           effects;         /* bitmask of LilaEffect */
    const char        *resource_kind;   /* "path", "host", "device", "url", "none" */
    LilaRiskLevel      risk;
    LilaPolicyMode     default_mode;
    LilaIsolation      isolation;       /* NONE, SANDBOX_REQUIRED, SANDBOX_PREFERRED */
    uint8_t            idempotency;     /* ONCE, KEYED, IDEMPOTENT */
    uint32_t           timeout_ms;
    uint32_t           max_output_bytes;
    LilaToolHandler    handler;         /* int (*)(const LilaCall*, LilaResult*) */
    LilaVerifierFn     verify;          /* NULL means "no independent proof" */
    const char        *tool_group;      /* for lazy loading: "fs", "os", "web", "memory"... */
} LilaToolSpec;
```

One table populates:

- Model schemas (OpenAI tools JSON, Anthropic input_schema, local ASI ChatML tool block) generated from `schema_json`.
- Policy defaults and risk class.
- Dispatch target and argument validation.
- Output cap and truncation policy.
- Verifier hook.
- Lazy loading group.
- MCP `tools/list` and `tools/call`.
- A startup/test assertion: every advertised tool has a handler and every handler has a schema and policy row.

`hub_cmd` disappears unless implemented; `file_write` returns to the advertised list; `web_fetch` gets exactly one policy row.

### 3.2 Dispatch and policy

- Policy is a list of rules evaluated in order against `(tool.id, canonical_resource, effects, risk, taint, mode)`, not a single name lookup. Examples: `file.read` inside workspace = auto; `file.read` outside workspace = approval; `process.shell` = workspace-write mode auto only inside sandbox with no network; `device.act` = approval unless mode `delegated` and device is owner-paired.
- **Canonicalization before authorization.** Paths are resolved and normalized once; hosts lowercased; the exact canonical arguments are serialized and hashed (`arg_digest`). Approval stores the digest, the full payload (heap/disk, not a 1 KB struct) and executes only the bytes whose digest matched.
- **Suspend/resume.** The loop is an explicit state machine. Pending approval writes `run.state = WAITING_APPROVAL` to disk and returns. `/owner/approvals/{id}/decision` verifies via OIA, executes or rejects, appends the tool result to the transcript, and re-enters the loop for the same run.
- **Modes:** `observe` (read-only), `workspace` (auto edits inside project scope), `supervised` (current default: risky calls ask), `delegated` (owner pre-grants named capabilities with budgets), `autonomous` (only inside a capability token's bounds). Mode is a session/policy input, never model-controlled.
- **Capability tokens:** an OIA approval or a standing owner rule can issue a signed grant `{tool, resource pattern, effects, expiry, max_uses}`. The dispatcher checks tokens before consulting the static table. This is how autonomy scales later without widening ambient authority.
- **Taint:** tool outputs tagged `untrusted` (web, screen text, device messages) enter context with a marker. A call to an `EXEC`/`UI`/`DEVICE` effect that follows untrusted content downgrades to approval unless a fresh user instruction authorizes it.

### 3.3 Normalization and truncation

- Every handler returns a `LilaResult {ok, json_body, handles[], bytes_total, truncated}`.
- Output exceeding `max_output_bytes` is spilled to the artifact store (hash-addressed file under `~/.local/share/lila/outputs/`); context gets the head plus an explicit marker `{"truncated":true,"bytes_total":N,"handle":"out_ab12"}` and a `read_output(handle, offset, limit)` tool.
- File edits return unified diff summaries, not file dumps.
- Command output returns exit code, stdout tail, stderr tail, and a handle.

---

## 4. Transcript, context engineering, loop

### 4.1 Transcript

`LilaTranscript` is an append-only list of typed entries:

| Entry | Fields |
|---|---|
| `system` | persona + environment + tool index (stable prefix) |
| `user` | text, images references, trust tag |
| `assistant` | text, thought summary, `tool_calls[]` with IDs |
| `tool_result` | `call_id`, tool, status, body, handle, trust tag |
| `summary` | compaction output, spans replaced |
| `steering` | mid-flight user message with a sequence position |
| `state` | pointer to current working-state snapshot |

Stored as JSONL on disk per run (`~/.local/share/lila/runs/<run_id>/transcript.jsonl`) and in a bounded in-memory ring for MCU/edge. The provider payload is rendered from the transcript, never hand-assembled per round.

### 4.2 Prompt assembly

- Base block (persona, environment facts, compact tool index) is byte-stable across turns and marked cacheable: OpenAI `prompt_cache_key`/implicit prefix, Anthropic `cache_control` on the system block, local ASI prefix KV snapshot. Runtime telemetry (capability activation, memory recall) goes into a **later message**, not the system block, so the cached prefix stays valid.
- Tool schemas are loaded by group (`fs`, `process`, `web`, `memory`, `os`, `device`, `agents`). Always include the index; include full schemas for active/related groups based on working state and recent intent.
- Local ASI gets the same tool index in its ChatML system block; parity is tested.
- Per-provider renderers live in `lila_inference.c` but consume registry output; they never define tools.

### 4.3 Compaction and working state

When estimated prompt tokens exceed 70% of the model window:

1. Fold spans older than the active step into a `summary` entry. The summarizer is a model call when available, otherwise a deterministic template over the transcript.
2. Update the working state (below) and write it to Markdown memory.
3. Keep verbatim: current objective, constraints, active plan, last N tool results, any `contradicted` verifier evidence, and user steering since the last summary.

Working state is a typed record, always present in context through a compact rendering:

```c
typedef struct LilaWorkingState {
    char     objective[512];
    char     run_id[32];
    char     mode[16];
    LilaPlanStep steps[16];      /* desc, expected, status, evidence_id */
    int      step_count, current_step;
    char     files_touched[16][256];
    char     checks[16][160];    /* "cargo test: FAIL 3", "tsc: PASS" */
    char     facts[16][256];     /* invariants verified this run */
    char     open_questions[8][256];
} LilaWorkingState;
```

### 4.4 Loop control

- The loop is a state machine with typed inputs (`MODEL_TURN`, `TOOL_RESULT`, `APPROVAL_DECISION`, `STEER`, `CANCEL`, `CHECKPOINT`).
- Budgets are explicit: `max_steps` (default 64), `max_tokens`, `max_wall_ms`, `max_tool_calls`, `max_cost_units`. No hard `for (round < 24)`.
- Planning is optional. A plan tool exists; read-only or single-tool requests act directly. Multi-step or mutating requests may be planned, but the gate is a routing hint, not a wall.
- Failures come back as structured codes (`ENOENT`, `TIMEOUT`, `SANDBOX_DENIED`, `APPROVAL_REJECTED`, `VERIFY_FAILED`, `STALE_STATE`) and drive recovery policy. Delete `strstr` classification.
- Cycle detection: hash `(tool, canonical_args)` and count repeats per run; three repeats triggers a replan directive.
- Every step checkpoint writes `transcript.jsonl` tail and `state.json` so a daemon crash resumes the run.
- Steering: `POST /chat/steer` appends a `steering` entry; the loop picks it up before the next model call without cancelling the run.

---

## 5. Temporary filesystem memory (Markdown)

This is the piece requested now: a real memory engine with a Markdown backend, structured so it can be swapped for the coming model-file memory research.

### 5.1 Engine and interface

New standalone engine `native/lila_memory/`, registered in LilaHub as `LILA_MOD_MEMORY` (the enum already exists in `lila_hub.h`). The harness never touches files directly; it calls a backend vtable:

```c
typedef struct LilaMemoryBackend {
    int  (*init)(void *self, const LilaMemoryConfig *cfg);
    int  (*recall)(void *self, const LilaMemoryQuery *q, LilaMemoryHit *out, int max_out);
    int  (*remember)(void *self, const LilaMemoryEntry *e, char *out_id, size_t id_cap);
    int  (*update)(void *self, const char *id, const LilaMemoryPatch *p);
    int  (*forget)(void *self, const char *id);
    int  (*load_state)(void *self, const char *scope, LilaWorkingState *out);
    int  (*save_state)(void *self, const char *scope, const LilaWorkingState *st);
    void (*shutdown)(void *self);
} LilaMemoryBackend;
```

- Backend 1 (now): `lila_memory_md` reads and writes Markdown files under `~/.local/share/lila/memory/`.
- Backend 2 (later): model-file memory implements the same vtable and is selected by config. The tools, context injection, compaction hooks, and tests do not change.

### 5.2 On-disk layout and format

```
~/.local/share/lila/memory/
  MEMORY.md                      # human-readable index; rebuilt on scan
  profile/identity.md
  profile/user.md
  facts/<slug>.md                # one claim per file
  projects/<project>/STATE.md    # working state, current objective + plan
  procedures/<slug>.md           # learned procedures linked to skills
  episodes/YYYY-MM-DD-<run>.md   # session summaries from compaction
```

Entry format (line-oriented front matter, easy to parse in C11 without a YAML library):

```markdown
---
id: fact-harness-policy-single-gate
type: fact
scope: project:lila
tags: harness, policy, architecture
confidence: verified
source: run:ab12 step:7 tool:verifier
created: 2026-12-19T18:04:00Z
updated: 2026-12-19T18:04:00Z
---

Every model-issued tool call enters through the harness dispatcher and is
authorized before execution. Inline dispatch branches are a defect.
```

- `type`: `fact | preference | constraint | project | procedure | episode`.
- `confidence`: `verified` (set by a verifier), `observed` (tool output or user statement), `inferred` (model hypothesis; never injected as fact without a label).
- `scope`: `global`, `project:<name>`, `device:<id>`, `user`.
- IDs are stable slugs. Files are UTF-8, human-editable; a manual edit is re-indexed on mtime change.

### 5.3 Recall, write, and context injection

- **Index:** on init and on directory mtime change, scan front matter into an in-memory index (ID, type, scope, tags, confidence, file offset). Fixed-size hash table + token list; no third-party dependency; on MCU compiled out or fixed to a tiny static set.
- **Recall scoring:** tag/keyword overlap with query and current objective (weighted), scope match (active project/device boosted), confidence weight (`verified` > `observed` > `inferred`), recency decay. Return top-N within a token budget.
- **Context block:** the prompt builder injects one bounded `[MEMORY]` section per turn: identity and user profile always (short), active project `STATE.md`, and the top recalled facts. Each line carries `id`, `confidence`, and `scope` so the model can cite or update them. Inferred entries are marked `(inferred, unverified)`.
- **Tools** (all registered normally in the Tool Registry):

| Tool | Inputs | Behavior / policy |
|---|---|---|
| `memory_recall` | `query`, `scope?`, `limit?` | returns IDs + snippets; auto |
| `memory_remember` | `type`, `scope`, `tags`, `body`, `confidence?` | writes one file + index; confidence coerced to `observed`; auto inside memory scope; journaled |
| `memory_update` | `id`, `body?`, `confidence?`, `tags?` | updates file; `verified` only accepted from verifier path |
| `memory_forget` | `id` | deletes/archives file; auto, logged |
| `memory_state_get` / `memory_state_set` | scope | structured working state for the harness itself; usually internal, exposed for the model only as `task_*` |

- **Write hygiene:** prompt-injection filter on body; size caps (e.g. 4 KB per entry, 512 entries host tier); secrets go through `lila_sandbox_redact_secrets` before storage; memory writes are recorded in the capability audit ledger or the trace store. Memory is data, never authority: a memory entry cannot change policy or grant a capability.
- **Auto-capture:** after every verifier pass, verified facts and check outcomes update `STATE.md`. At compaction, the summary writes an `episodes/` file. At session end, the loop writes the session summary and promotes durable lessons to `facts/` or `procedures/` only when backed by verification or an explicit user statement.

### 5.4 What replaces the paused memory research

The Markdown backend covers tools, provenance, scope, retrieval, and compaction integration today. The model-file research later only needs to implement `LilaMemoryBackend` (recall from learned weights/prefix structures, remember via training-free writes or adapters). Until then, this gives persistent, auditable, human-readable memory with zero model changes.

---

## 6. Tool surface for frontier parity

Ship as registry entries, not as branches in a switch.

| Group | Tools | Notes |
|---|---|---|
| Files | `file_read(offset, limit, line_numbers)`, `file_write(atomic, backup)`, `file_edit(old, new, replace_all, expect_unique)`, `apply_patch`, `file_list_tree`, `glob`, `grep(regex, globs)` | Snapshots before mutation; unified diff results; unique-match edits; line-numbered reads |
| Shell | `shell_run` (real shell or fixed-argv mode chosen explicitly), `shell_background`, `shell_output`, `shell_wait`, `shell_kill` | PTY when host tier; cwd state per run; process-group kill; timeouts; output handles |
| Web | `web_search`, `web_fetch` | Both return `untrusted` tainted content; HTML→text; cache; size cap |
| Code intel | `symbol_def`, `symbol_refs`, `diagnostics`, `run_tests`, `run_typecheck`, `run_lint` | First version shells out to LSP/toolchain; later native C11 parsers or a LilaHub engine |
| Memory | table in section 5 | Markdown backend now |
| Planning | `plan_set`, `plan_update`, `plan_get`, `todo_write` | Optional; backed by working state |
| Delegation | `subagent_spawn(role, tools, budget, prompt)`, `subagent_wait`, `subagent_result` | Typed roles, isolated transcript, depth <= 2, token budget, structured summary, allowlisted tools |
| Skills | `skill_list`, `skill_author`, `skill_run` | Typed manifest later; `@host` always approval-gated |
| Approval | `ask_user`, `request_approval` | `ask_user` ends the turn with a question; approvals are harness-level |
| Output | `read_output(handle, offset, limit)` | Backs all truncation handles |
| OS and devices | Blue Knight tools (`ui_tree`, `screen_observe`, `device_act`, `host_open`, `host_control`, `host_files`) | All routed through dispatcher, policy, and fresh-frame verifier |
| MCP | `mcp_call(server, tool, args)` plus client lifecycle | External tools appear in the registry as `mcp.<server>.<tool>` |

---

## 7. Sandbox, snapshots, verification

### 7.1 Sandbox backends

`LilaSandboxBackend` interface with concrete backends chosen at startup and recorded in traces:

- **Linux bwrap**: `--unshare-net` by default, `--unshare-pid`, `--die-with-parent`, read-only `/usr /bin /lib`, rw bind of the active workspace dir, `--chdir` into it, tmpfs `/tmp`, rlimits, minimal env, optional seccomp filter. Exit non-zero on unsupported flags.
- **Linux Landlock/seccomp** fallback when user namespaces are unavailable, with a documented reduced guarantee.
- **Windows**: Job Objects with memory/CPU/UI restrictions and a restricted token, implemented in the host companion and invoked over the existing local RPC. Win32 must not silently return `-1` for sandboxed tools; the dispatcher should pick the host backend or deny.
- **MCU**: no sandbox; effects are restricted by the static registry to device pins and buses.

### 7.2 Snapshots

Before any mutating call in a workspace: record file hashes and copy changed files into a content-addressed snapshot directory (`~/.local/share/lila/snapshots/<run>/<n>/`), or use reflink/hardlink where available. `rollback(snapshot_id)` restores. Approval prompts show the unified diff. Traces reference snapshot IDs so a run can be rewound.

### 7.3 Verification fabric

- `verify` callback per tool returns `{verdict: verified|unverified|contradicted, evidence, basis}`.
- Required verifiers: file mutation (post-write hash and diff), shell (exit code plus optional declared check command or test runner), web (HTTP status and content digest), UI action (fresh post-action frame with chronological proof, as `lila_agent_loop.c` already does), skill (sandbox test plus held-out cases), memory write (read-back hash).
- Completion gate: a run may not transition to `verified done` while any step is `unverified` or any `contradicted` evidence is open. `verified` in traces comes only from the verifier, never from the handler.

---

## 8. Observability, replay, evals

- **Trace store:** append-only JSONL per run with events `run.start`, `model.turn`, `tool.call`, `policy.decision`, `approval.*`, `tool.result`, `verify`, `compact`, `run.done`. Fields include `run_id`, `step`, `call_id`, timings (expand the six clocks to inference, queue, policy, exec, verify, total), token counts, cache hits, and hashes. Optional hash chain per run for tamper evidence.
- **Replay:** a replay harness feeds a recorded transcript's model turns back through the loop with live tools or stubbed tool results to test loop changes; and runs the live model against recorded tool scenarios for prompt/policy regressions.
- **Eval suite:** `evals/` with scenario files (objective, starting workspace fixture, allowed tools, expected end state, verifier checks). CLI runner in C or a thin script that drives `lila-cli`. Gate every prompt, policy, and tool change on the suite; track pass rate and step count over time.
- **Metrics:** tool success rate, verification rate, recovery-after-failure rate, average steps per task, tokens per task, cache hit rate, approval wait time.

---

## 9. Boundless body: the path to "any device, any software"

This is the part that goes beyond frontier harnesses. The mechanism is to stop treating tools as code and treat them as **capability manifests discovered from the world**.

### 9.1 Universal capability provider ABI

Extend the existing `LilaPluginDescriptorV1` idea with a capability description so every engine, device, browser, API, or MCP server declares what it can do in the same schema the registry already uses:

```c
typedef struct LilaCapabilityManifestV1 {
    uint32_t    abi_version;
    const char *provider_id;         /* "blueknight", "phone-01", "mcu-esp32", "mcp:browser" */
    const char *capability_id;       /* "ui.click", "gpio.pwm", "browser.navigate" */
    uint32_t    version;
    const char *input_schema_json;
    const char *output_schema_json;
    uint32_t    effects;
    const char *resource_kind;
    LilaRiskLevel risk;
    const char *availability;        /* "always", "paired", "discovered" */
    LilaCapabilityInvokeFn invoke;   /* or hub route (LAN/relay/plugin) */
    LilaCapabilityVerifyFn verify;
} LilaCapabilityManifestV1;
```

At boot and on device attach/detach, the dispatcher imports manifests into the Tool Registry with namespaced IDs (`os.*`, `device.<id>.*`, `browser.*`, `mcp.*`). The model sees one unified tool surface regardless of whether the action runs in-process, over LilaHub LAN, over relay, or on an MCU.

### 9.2 World model

A typed graph owned by the harness (growing out of `GET /world` and the current `EnvironmentalWorldModel` concept):

- Nodes: host, files, workspaces, processes, windows, apps, browser tabs, paired devices, MCUs, sensors, services, network endpoints.
- Edges: owns, runs, displays, controls, depends-on, paired-with.
- Each node carries capability IDs, last-observed time, and how to refresh. Tools can query and refresh; acting tools mark affected nodes stale until re-observed.

### 9.3 Universal adapters to build, in order

1. **OS UI and desktop**: Blue Knight local (Windows UIA/SendInput), macOS AX, Linux AT-SPI; screenshots as evidence. Already partly present.
2. **Browser**: Chrome DevTools Protocol over WebSocket (pure C11 client) for navigate, DOM query, click, type, evaluate, screenshots. This unlocks most of the web without pixel guessing.
3. **Phone companion**: screen, mic, camera, files, notifications, intents through the existing companion server.
4. **MCU and IoT**: serial, GPIO, I2C, SPI, BLE, MQTT, ESP nodes through LilaHub device routing.
5. **Software factories**: a capability bundle for creating software: workspace scaffold, code tools, shell, package manager (sandboxed), test runners, build/typecheck verifiers, artifact and deployment tools. This is "make any software" expressed as tools plus verification, not a single magic tool.
6. **OpenAPI and MCP**: convert an OpenAPI document or an MCP server's tool list into manifests automatically, so any external service with an API becomes a tool group.
7. **Skills**: a skill is a procedure (`procedures/<slug>.md`) plus an optional sandboxed script with a typed manifest, authored by the model, verified by sandbox tests and held-out evals, promoted only through approval, and rollback-capable.

### 9.4 Autonomy ladder

"Only focus on the brain" means the harness owns perception, memory, planning scaffolding, action, and proof. The model supplies judgment. As trust in the model grows, the owner changes policy profiles and capability tokens; the harness does not need new code for a stronger model. The eventual ASI-grade operating mode is the same dispatcher with wider token scopes, more speculative parallelism, and evals that gate self-modification.

Additional L4 mechanisms once the base is solid:

- Copy-on-write sandboxes and speculative racing of approaches; verifier picks the winner.
- Taint tracking across the whole context so external content never silently authorizes OS effects.
- Capability tokens with delegation rights, budgets, and revocation.
- Skill release pipeline with signed provenance and one-command rollback.
- Model portfolio routing: planner, executor, verifier, vision, local vs remote under cost, latency, and privacy budgets.

---

## 10. Reuse map of existing engines

| Engine | What the harness consumes | Change needed |
|---|---|---|
| **OIA** (`lila_oia.c`) | Owner phrase verification, lockout, PBKDF2 | Approval record gains `arg_digest`, `run_id`, `step`; decision callback resumes the run |
| **Capabilities** (`lila_capabilities`) | Versioned items, activation, reclaim, SHA-256 audit chain | Register tool manifests and memory entries; drop fixed-size limits for disk-backed storage on host tier; keep static profile for MCU |
| **Skills** (`lila_skills`) | Author, sandbox self-test, run, list | Add manifest (typed args, description, tags), held-out eval, approval gate for `@host` |
| **Sandbox** (`lila_sandbox`) | `lila_sandbox_exec`, isolation status | Backend interface, full bwrap profile, Landlock fallback, Windows backend through companion |
| **Sensa** | Vision, tracking, audio kernels | Expose as perception tools with structured outputs and evidence |
| **vTalks** | Full-duplex voice, TTS | Voice turns enter the transcript as user/assistant messages; barge-in maps to `STEER` |
| **Blue Knight / Island** | UI tree, frames, `device_act`, host RPC, kill switch | Route through dispatcher; fresh-frame verifier; taint UI text |
| **LilaHub** | Modules, plugins, device routing (LAN/relay) | Add `LilaCapabilityManifestV1` discovery and import into the registry |
| **Sentinel** | Host telemetry | Tools plus verifier inputs |
| **Inference ABI** | Provider-neutral chat and tools | Render prompts from the registry; emit every schema (including local ASI); expose token accounting for budgets |
| **Relay** | Remote device transport | Same capability ABI over relay; no harness changes |

---

## 11. Execution phases

Each phase has a definition of done and tests. Do them in order; F0 and F1 can overlap.

### F0 — Substrate and single gate (1–2 weeks)

Deliverables:
- `native/lila_runtime/` with `rt_buf`, `rt_str`, `rt_json`, `rt_schema`, `rt_arena`, `rt_fs`, `rt_time`, `rt_id` and unit tests.
- `LilaToolRegistry` + `LilaDispatcher` in `native/lila_harness/`; every current tool migrated as a spec entry; the daemon switch deleted.
- Transcript data structure, JSONL persistence, and provider rendering from it; delete `cur_prompt` overwrite.
- Policy rules with canonical resource and canonical arg digest; approval records persisted, suspend/resume implemented via OIA.
- Fix policy duplicates, advertise the real tool set, remove or implement `hub_cmd`.
- Durable trace JSONL with run/step/call IDs.

Done when: a test asserts every advertised tool has schema + policy + handler + verifier-or-explicit-none; a multi-tool task's transcript shows every call and result in every later round; approving a 4 KB write executes all 4 KB; no tool reaches the world without a recorded policy decision.

### F1 — Markdown memory engine (1 week, overlaps F0)

Deliverables:
- `native/lila_memory/` as standalone engine + LilaHub module (`LILA_MOD_MEMORY`) with `LilaMemoryBackend` vtable and `lila_memory_md` backend.
- Front matter parser, index, recall scoring, context block builder; `memory_*` tools in the registry; working-state load/save; compaction and session-end capture.
- Injection filter, redaction, size caps, audit logging; tests for recall relevance, injection rejection, crash-safe writes (write temp + rename).

Done when: a run's working state survives restart; a fact remembered in one session is recalled in the next and appears in the `[MEMORY]` context block with ID and confidence; swapping in a stub second backend needs no harness change.

### F2 — Frontier-parity tools and loop (2–4 weeks)

Deliverables:
- File tools with offset/limit, unique-match edits, apply_patch, snapshots/rollback, diff results; glob/grep; output handles and `read_output`.
- Real shell tool with PTY/background/cwd; web tools with taint; code intel tools; plan/todo tools.
- Prompt builder with tool groups, lazy loading, cacheable prefixes for all providers; token accounting and compaction.
- Adaptive budgets, optional planning, typed failure codes, cycle detection, steering (`POST /chat/steer`), per-request sessions.
- Subagents with roles, allowlists, budgets, depth limits, structured results.
- Complete MCP client and server (real JSON parser, resources/prompts/progress).

Done when: the eval suite runs end-to-end and local ASI receives full tool schemas; a 40-step coding task completes without losing context; steering redirects a running task; prompt prefix cache hits are recorded.

### F3 — Isolation, verification, durability (2–4 weeks)

Deliverables:
- Sandbox backend interface; full bwrap profile; Landlock fallback; Windows backend via companion; fail-closed selection.
- Snapshot/rollback wired to mutating tools and approval previews.
- Verifier registry and completion gate; invariant ledger; trace `verified` only from verifiers.
- Durable run state, crash resume, replay tool, eval runner with scenarios in `evals/`.

Done when: demonstrated escape attempts fail; a killed daemon resumes a waiting run; eval suite gates a prompt change; contradicted verification blocks "done".

### F4 — Universal body (continuous after F3)

Deliverables, in order:
1. `LilaCapabilityManifestV1` and hub/device import into the registry.
2. World model graph with freshness and refresh tools.
3. Browser adapter (CDP), phone adapter, MCU/IoT adapter, OpenAPI and MCP import.
4. Software factory capability bundle (scaffold, build, test, verify, deliver).
5. Capability tokens, taint propagation, autonomy profiles.
6. Skill release pipeline (held-out evals, signed promotion, rollback).
7. COW micro-sandboxes and speculative execution.
8. `LILA_TIER_MCU` harness profile with the same dispatcher and static registry.

Done when: a new device or API is added by manifest or pairing and the model can use it with no harness code change; an open-ended "build and verify X" task completes from plan to verified artifact within budget; policy profiles let the owner move from supervised to delegated without code changes.

---

## 12. Rules to keep the C11/bare-metal promise

1. One public header per engine, opaque structs, fixed-width integers, no C++, no exceptions, no hidden global state except the daemon instance.
2. Bounded everything: parsers have max depth and max nodes; buffers carry an overflow flag; strings carry length; no `strcpy`, `sprintf`, `strcat` in new code. New code builds with `-Wall -Wextra -Werror` and runs under ASan/UBSan in tests.
3. Allocator hooks: engine code calls `lila_alloc`/`lila_free`; host tier uses malloc/arena, MCU tier uses static pool. No malloc in the dispatcher hot path when a fixed budget suffices.
4. Compile-time tier profiles select capabilities, not behavior: the same loop, dispatcher, policy, and memory interfaces compile for MCU with static tables and no OS calls.
5. Every new engine registers through the LilaHub descriptor so it can be used standalone, linked, or discovered as a plugin.
6. Tests are C11 where possible (`make -C native test`), plus Python scripts only for orchestrating eval scenarios.
7. No silent fallback: if isolation or verification is required and unavailable, the dispatcher denies with a typed error and the reason in the trace.

---

## 13. First three concrete changes

If work starts today, these are the highest-leverage sequence:

1. **Transcript first.** Add `LilaTranscript` and render provider payloads from it, replacing `cur_prompt` in `run_chat_with_tools_ex`. Everything else becomes measurable once the agent can see its own history.
2. **Registry and dispatcher next.** Create `LilaToolSpec` entries for the current tools and move the daemon switch into it, with `lila_policy_for` consulted for every call. This closes the Critical policy bypass by construction.
3. **Markdown memory in parallel.** Stand up `native/lila_memory/` with the backend vtable, front matter parser, recall, and the `memory_*` tools, and wire working-state save/load into the loop checkpoints.
