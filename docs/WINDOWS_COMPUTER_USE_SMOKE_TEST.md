# Windows computer-use smoke test

This checklist must be run on a real, interactive Windows desktop session. A successful cross-compile does not verify desktop focus, cursor placement, SendInput delivery, or UI Automation provider behavior.

## Build

From the repository root:

```powershell
cd native
make win32
```

Launch `lila_island.exe` and connect it to a running Lila daemon. Keep a separate test application in the foreground; do not use a production account or an app with irreversible actions.

## UI Automation

1. Open Notepad and run `ui_tree` on the foreground window.
2. Confirm each returned element includes `invoke` and `scroll` booleans alongside its stable `id` and observation sequence.
3. Choose a visible button/menu element whose `invoke` value is true. Run `device_act` with target `local:invoke` and content `el_N`. Confirm the UIA action receipt and then inspect the resulting screen/tree.
4. Open a long page in a browser. Choose a scroll container whose `scroll` value is true and run `device_act` with target `local:uia_scroll` and content `el_N|down|large`. Confirm the page position changes. Repeat with `up|small`.
5. Refresh `ui_tree`, then attempt an action with an element reference from the previous observation. It must fail closed with a stale-reference message.
6. Try an element without the requested pattern. The action must return a clear unavailable-pattern error; it must not silently fall back to an ungrounded click.

## Mouse and keyboard regression

Use a harmless test window (Notepad is sufficient):

1. Use `local:move` to move to a visible target. Confirm the actual cursor location is within the 2-pixel verification tolerance.
2. Use `local:click`, `local:double_click`, and `local:right_click`. Confirm every down/up event reports the expected `SendInput` count and that no button remains held after a partial failure.
3. Drag-select a short text range. Confirm the cursor reaches the intended end point and the selection matches.
4. Scroll with `local:scroll` and confirm the visible content changes.
5. Type a short disposable string, then send a key chord. Confirm the focused control receives it.
6. Bring Lila's own chat window to the foreground and retry a mutating local action. It must be rejected by the focus guard.
7. Repeat the first five cases with a second app and after changing foreground windows. Stale element references must never be reused.

## Completion evidence

For each case, record:

- OS build, Zig version, Lila commit SHA, app and foreground window title.
- Tool target/content, action ID, result status, and error text if any.
- Cursor position before/after, expected and actual `SendInput` event counts.
- UIA observation ID and runtime ID availability, pattern capability flags, and before/after screenshot.
- Whether the expected state was observed and whether the agent asked for any user intervention.

Do not mark the Windows runtime validation complete from a successful build alone. Attach the desktop run log and screenshots to the PR.
