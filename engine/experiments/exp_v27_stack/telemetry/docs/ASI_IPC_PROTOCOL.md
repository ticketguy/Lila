# ASI Headless IPC Transport Protocol (`asi-control-host`)

**Binary:** `source/engine/experiments/exp_v27_stack/telemetry/build/asi-control-host`

## 1. Dual-Channel Architecture

`asi-control-host` strictly separates the **Control Plane** (request/response JSON lines) from the **Telemetry Plane** (asynchronous versioned NDJSON stream drained by a dedicated background `pthread` from `AsiTelBus`).

### Mode A: Stdio + Dedicated Telemetry FD (recommended for subprocess embedding)
```bash
asi-control-host --telemetry-fd 3 --model-root /path/to/models --level LIGHT
```
- **Control IN:** `stdin` (1 JSON command per line)
- **Control OUT:** `stdout` (1 JSON response per line, strictly synchronized)
- **Telemetry OUT:** FD `3` (or `stderr` if FD 3 is not open) — versioned NDJSON `schema_version: "1.0"`

### Mode B: Dual Unix Domain Sockets (recommended for Outerflow live attach/reconnect)
```bash
asi-control-host --control-sock /tmp/asi_ctrl.sock --telemetry-sock /tmp/asi_tel.sock --model-root /path/to/models
```
- **Control Socket:** Accepts control connections, reads JSON-line commands, writes JSON-line responses.
- **Telemetry Socket:** Dedicated `O_NONBLOCK` stream (`MSG_NOSIGNAL | MSG_DONTWAIT`). Supports client reconnects; if a consumer is slow or disconnected, the pump drops wire writes rather than ever blocking inference, and emits a `DROPPED_SUMMARY` line when ring or wire drops occur:
  ```json
  {"schema_version":"1.0","event_type":"DROPPED_SUMMARY","ring_dropped_total":12,"ring_dropped_delta":12,"wire_drops":0}
  ```

### Mode C: Outerflow Bridge Mode (`--format outerflow`)
Connects directly to Outerflow's `bridge/outerflow-connect.mjs` (`ws://127.0.0.1:8787`):
```bash
# 1. Start headless ASI control & telemetry host
./build/asi-control-host \
  --control-sock /tmp/asi_ctrl.sock \
  --telemetry-sock /tmp/asi_tel.sock \
  --format outerflow --level DETAILED \
  --model-root ../models \
  --preload-model ../models/qwen35_08b_v27_vm.asi

# 2. Attach Outerflow's Local Bridge on :8787
node /home/ticket/workspaces/outerflow/source/bridge/outerflow-connect.mjs \
  --port 8787 --host 0.0.0.0 \
  --telemetry-socket /tmp/asi_tel.sock \
  --control-socket /tmp/asi_ctrl.sock
```
- Emits `outerflow.tel.v1` telemetry frames (`schema`, `engine`, `session_id`, `seq`, `dropped_events`, `signals: { name: { value, unit, status, note? } }`).
- Handles Outerflow's `outerflow.ctrl.v1` control commands (`type: "control"`, `request_id`, `cmd`, `args`), including `handshake`, replying with `type: "handshake"` (command/signal catalog) + `type: "control_response"`.

## 2. NDJSON Event Envelope (`schema_version: "1.0"`)
```json
{
  "schema_version": "1.0",
  "abi_version": 1,
  "seq": 42,
  "ts_ns": 1234567890123,
  "dur_ns": 1420000,
  "session_id": 1,
  "token_idx": 3,
  "layer_idx": 12,
  "event_type": "LAYER_EXEC",
  "category": 32,
  "level": "DETAILED",
  "provenance": "measured",
  "status": 0,
  "data": { ... }
}
```
