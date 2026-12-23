# Computer Use over the Harness: Design

**Problem:** computer use is messy because the harness is messy. The OS tools are dispatched inline in `lila_daemon.c`, bypass the policy kernel, carry string-encoded coordinates and a pipe-delimited batch mini-language, and their verification lives in special booleans inside the loop (`used_vision_act`, `prev_used_vision_act`, `post_act_frame_seen`) rather than in the harness. The agent loop should not know what a screen is. Computer use should be a typed capability engine over the same registry, dispatcher, transcript, policy, and verifier that every other tool uses.

---

## 1. Target shape

```mermaid
flowchart LR
    Loop["Loop Controller"] -->|"tool calls"| Disp["Dispatcher"]
    Disp --> Reg["Registry: screen.observe / ui.inspect / ui.act / host.*"]
    Reg --> Policy["Policy + taint + capability tokens"]
    Policy --> Drv["LilaUiDriver interface"]
    Drv --> Win["win32_uia (Island / host agent)"]
    Drv --> Lnx["atspi_linux"]
    Drv --> Mac["ax_macos"]
    Drv --> Web["browser_cdp"]
    Drv --> Phn["phone companion"]
    Drv --> Mock["mock driver (tests)"]
    Drv --> World["World state + frame store"]
    World --> Ver["Verifier: fresh frame, dhash, sha256, postcondition"]
    Ver --> Disp
    World --> PB["Prompt builder: compact screen context"]
    PB --> Loop
```

The loop sees normal tool results and normal verifier verdicts. No OS-specific branches.

## 2. Driver interface

```c
typedef struct LilaUiElement {
    char     el_id[16];          /* "el_7", valid for snapshot_seq only */
    char     role[48];
    char     name[192];
    int      x, y, w, h;
    uint32_t patterns;           /* bitmask: invoke, value, scroll, toggle... */
    uint8_t  enabled, focused, selected;
} LilaUiElement;

typedef struct LilaUiDriver {
    const char *name;            /* "win32_uia", "atspi", "ax", "cdp", "phone", "mock" */
    int  (*observe)(void *ctx, const char *device_id, const char *target,
                    LilaFrame *frame_out);                 /* capture frame + dhash + sha256 */
    int  (*inspect)(void *ctx, const char *device_id, const char *target,
                    uint64_t snapshot_seq, LilaUiElement *out, int max_out,
                    char *summary_json, size_t summary_cap);
    int  (*act)(void *ctx, const char *device_id, const LilaUiAction *action,
                char *out_json, size_t out_cap);
    void (*shutdown)(void *ctx);
} LilaUiDriver;
```

- Drivers are registered like engines in LilaHub; the active driver per device is chosen by the world model. The existing Windows UIA / `SendInput` code moves behind `win32_uia` unchanged in behavior.
- Coordinates and element IDs are **typed JSON fields**, never CSV or pipe strings.
- `el_id` references a specific `snapshot_seq`. Resolving an `el_id` against a newer or older snapshot is rejected with `STALE_SNAPSHOT`.

## 3. Tools

| Tool id | Effects | Args (JSON schema subset) | Notes |
|---|---|---|---|
| `screen.observe` | READ | `{target?: "full"\|"window:<title>"\|"device:<id>", include_tree?: bool, include_image?: bool}` | Captures frame, computes dhash64 + sha256, stores in artifact store under a handle, returns `{frame_seq, ts_ms, dhash64, sha256, width, height, handle, fg_window, tree_digest}`. Full tree goes to `ui.inspect` paging. |
| `ui.inspect` | READ | `{snapshot_seq, role?, name?, window?, offset?, limit?}` | Returns typed `LilaUiElement[]` filtered and paginated; text is tagged `untrusted`. |
| `ui.act` | UI | `{action: "click"\|"double_click"\|"right_click"\|"move"\|"drag"\|"scroll"\|"key"\|"type"\|"invoke"\|"clipboard_set"\|"clipboard_get", element_id?, x?, y?, text?, keys?, delta_x?, delta_y?, to_x?, to_y?, steps?: [{...}]}` | One typed action or a typed `steps[]` batch. Runs through the driver after policy. |
| `host.open` | UI | `{target}` | Launches an app, file, or URL; approval per policy profile. |
| `host.window` | UI | `{action: "focus"\|"minimize"\|"maximize"\|"close"\|"list"\|"swap", title?}` | Window-list results are structured. |
| `host.input` | UI | `{device_id, ...}` | Keyboard/media/volume with typed enums. |

All of these are `LilaToolSpec` entries with schemas, default modes, isolation, and verifiers. The daemon's inline `device_act` / `ui_tree` / `screen_observe` / `host_control` / `host_open` / `ui_control` branches are deleted when these replace them.

## 4. Observation model and freshness

Every observation produces a `LilaFrame`:

```c
typedef struct LilaFrame {
    uint64_t seq;          /* monotonic; the freshness anchor */
    uint64_t ts_ms;
    uint64_t dhash64;      /* 9x8 luma perceptual hash (existing lila_act) */
    uint8_t  sha256[32];   /* exact frame digest */
    int      width, height;
    uint32_t changed_pct;  /* vs previous frame */
    char     handle[64];   /* artifact store handle for the image */
    char     fg_window[192];
    char     device_id[48];
} LilaFrame;
```

Rules:
- A frame is **fresh** for an action only when `frame.seq` was captured after the action was dispatched (`ts_ms > action_ts_ms`) or explicitly requested by the next turn after the action.
- A mutating `ui.act` is verified only by a fresh frame or an explicit postcondition check (for example: foreground window equals target; element state flipped; `changed_pct > 0` or dhash hamming distance above threshold).
- A click acknowledgement is never verification. The existing `agent_loop` rule ("fresh post-action evidence required") generalizes into the verifier registry.
- `ui.act` rejects element-based actions when the referenced snapshot is stale or the element's bounds no longer match the latest tree within tolerance.

## 5. Computer-use verifier

Registered on `ui.act` and `host.*` as the tool's `verify` hook:

1. Compare `latest_frame.seq` to action start. No newer frame → `unverified` (`fresh_post_action_frame_required`).
2. Compare dhash64 / sha256 against the pre-action frame. For mutating actions where no change is expected to be visible (for example clipboard set), use a specific check instead.
3. Optional expected postcondition from the step: `{fg_window: "...", title_contains: "...", element_visible: "..."}`.
4. Verdicts: `verified` (evidence includes frame seq, dhash distance, window title), `unverified` (no fresh frame or no change), `contradicted` (screen unchanged after an action that must change it, or window/title mismatch).
5. Frames and tree snapshots are written to the trace store by handle, so a run can be replayed from its screenshots.

## 6. Prompt context without tool spam

The prompt builder injects a compact `[SCREEN]` block derived from the latest snapshot, not a raw tree dump:

- device id, frame_seq, ts_ms, fg_window, dimensions, `changed` flag
- top N actionable elements (name, role, bounds, patterns), budgeted
- handles for full tree and image, fetched with `ui.inspect` / `screen.observe` only when needed
- attached image only when the model/provider is vision-capable and the task involves visual content

All screen text and UI element names are tagged `LilaTrust: untrusted` when inserted into the transcript. A UI/exec/device action that follows untrusted content without a fresh owner instruction is downgraded to approval by the dispatcher's taint rule.

## 7. Human safety controls (keep, then extend)

Keep and move behind the driver wrapper:
- Double-Esc emergency kill switch (`lila_act_kill`).
- Human input priority window (1500 ms yield after last physical input).
- Dry-run preview mode.
- Scoped-window / private-window filter.

Extend:
- Rate limit per device (for example max N mutating actions per second) enforced in the dispatcher, not the driver.
- Every mutating call records `{before_frame, after_frame, action, arg_digest}` in the trace.
- Policy profiles: `observe` allows only READ tools; `supervised` asks before UI actions that follow untrusted content or leave the scoped window; `delegated` allows pre-approved action sequences with a budget.
- Approval prompt includes the action preview, target element/window, and before-frame thumbnail handle.

## 8. Migration steps

1. Add `LilaUiDriver` + `win32_uia` wrapper around the existing host RPC calls; add a `mock` driver for tests.
2. Add registry specs for `screen.observe`, `ui.inspect`, `ui.act`, `host.open`, `host.window`; route them through the dispatcher. Delete the inline branches.
3. Move `LilaFrame` and snapshot storage into the harness world state; expose compact `[SCREEN]` context from the prompt builder.
4. Register the UI verifier and remove `used_vision_act` / `post_act_frame_seen` booleans from the daemon loop; keep `LilaAgentTask` generic.
5. Tests with the mock driver: stale snapshot rejected, fresh frame verifies, unchanged screen contradicts, taint forces approval, kill switch blocks, batch executes atomically with per-step traces.

## 9. Definition of done

- No OS tool is dispatched outside the registry/dispatcher.
- A UI action without a fresh post-action frame cannot be marked verified.
- The daemon loop contains no `screen`, `ui_`, `device_act`, or `window` special cases.
- A scripted mock scenario (open window, click element, type, observe change) passes entirely through the generic harness path.
