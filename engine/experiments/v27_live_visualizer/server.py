#!/usr/bin/env python3
import glob
import json
import os
import re
import struct
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKER_V27 = os.path.join(BASE_DIR, "asi_live_worker_v27")
WORKER_V26 = os.path.join(BASE_DIR, "asi_live_worker_v26")
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "..", ".."))
VM_CLI = os.path.join(REPO_ROOT, "source", "engine", "experiments", "exp_v27_stack", "layer23_vm_planner", "asi-v27-vm-cli")
EXP_DIR = os.path.join(BASE_DIR, "experiments")
os.makedirs(EXP_DIR, exist_ok=True)

RE_PROF_TOK = re.compile(
    r"\[PROF token pos=(\d+)\]\s+total=([\d.]+)\s+ms\s+\|\s+dn_proj=([\d.]+)\s+ssm=([\d.]+)\s+fa_proj=([\d.]+)\s+fa_gqa=([\d.]+)\s+ffn=([\d.]+)\s+norm=([\d.]+)\s+lm_head=([\d.]+)"
)
RE_PROF_CHUNK = re.compile(
    r"\[PROF chunk B=(\d+) pos=(\d+) spec=(\d+)\]\s+total=([\d.]+)\s+ms\s+\(mm=([\d.]+)\s+conv=([\d.]+)\s+ssm=([\d.]+)\s+attn=([\d.]+)\s+norm=([\d.]+)\s+lm=([\d.]+)\)"
)
RE_SPEC_STATS = re.compile(
    r"\[ASI SPEC STATS\]\s+eval_calls=(\d+)\s+cache_hits=(\d+)\s+batches=(\d+)\s+drafted=(\d+)\s+accepted=(\d+)\s+misses=(\d+)"
)
RE_LMHEAD_STATS = re.compile(
    r"\[ASI LMHEAD STATS\]\s+mode=(\S+)\s+K=(\d+)\s+build_ms=([\d.]+)\s+sketch_mb=([\d.]+).*?calls=(\d+)\s+spec_calls=(\d+)\s+avg_s1_ms=([\d.]+)\s+avg_s2_ms=([\d.]+)\s+avg_cands=([\d.]+)"
)

def parse_asi_header(path):
    info = {"n_layers": 0, "hidden": 0, "inter": 0, "vocab": 0, "has_graph": False, "has_sieve": False}
    try:
        with open(path, "rb") as f:
            hdr = f.read(64)
            if len(hdr) < 64:
                return info
            magic, ver, arch_id, flags, n_sec, _, total_sz, sec_off = struct.unpack("<IIIIIIQQ", hdr[:40])
            if magic != 0x41534921:
                return info
            f.seek(sec_off)
            for _ in range(n_sec):
                sec = f.read(32)
                if len(sec) < 32:
                    break
                stype, sflags, soff, ssize, scrc = struct.unpack("<IIQQQ", sec)
                if stype == 0x01 and ssize >= 96:
                    cur = f.tell()
                    f.seek(soff)
                    cfg = f.read(96)
                    vals = struct.unpack("<IIIIIIIIIIfffIIIIIII16s", cfg)
                    info["n_layers"] = vals[1]
                    info["hidden"] = vals[2]
                    info["inter"] = vals[3]
                    info["vocab"] = vals[7]
                    f.seek(cur)
                elif stype == 0x0F:
                    info["has_graph"] = True
                elif stype == 0x11:
                    info["has_sieve"] = True
    except OSError:
        pass
    return info

def discover_models():
    paths = []
    for pat in [
        os.path.join(REPO_ROOT, "models", "*.asi"),
        os.path.join(REPO_ROOT, "source", "engine", "experiments", "**", "models", "*.asi"),
    ]:
        paths.extend(glob.glob(pat, recursive=True))
    out = []
    seen = set()
    for p in sorted(paths):
        rp = os.path.realpath(p)
        if rp in seen or not os.path.isfile(rp):
            continue
        seen.add(rp)
        sz_mib = os.path.getsize(rp) / (1024.0 * 1024.0)
        meta = parse_asi_header(rp)
        out.append({
            "name": os.path.basename(rp),
            "path": rp,
            "mib": round(sz_mib, 1),
            "n_layers": meta["n_layers"],
            "hidden": meta["hidden"],
            "inter": meta["inter"],
            "vocab": meta["vocab"],
            "has_graph": meta["has_graph"],
            "has_sieve": meta["has_sieve"],
        })
    return out

def next_exp_id():
    existing = glob.glob(os.path.join(EXP_DIR, "EXP-*.json"))
    nums = []
    for p in existing:
        m = re.search(r"EXP-(\d+)\.json$", p)
        if m:
            nums.append(int(m.group(1)))
    n = (max(nums) + 1) if nums else 1
    return f"EXP-{n:03d}"

def list_experiments():
    items = []
    for p in sorted(glob.glob(os.path.join(EXP_DIR, "EXP-*.json")), reverse=True)[:50]:
        try:
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            items.append({
                "id": d.get("id"),
                "timestamp": d.get("timestamp"),
                "engine": d.get("engine"),
                "model_name": d.get("model_name"),
                "mode": d.get("mode"),
                "spec": d.get("spec"),
                "n_gen": d.get("summary", {}).get("n_gen", 0),
                "decode_tps": d.get("summary", {}).get("decode_tps", 0),
                "ttft_ms": d.get("summary", {}).get("ttft_ms", 0),
                "total_ms": d.get("summary", {}).get("total_ms", 0),
                "rss_mib": d.get("summary", {}).get("rss_mib", 0),
                "accept_pct": d.get("spec_stats", {}).get("accept_pct"),
            })
        except Exception:
            pass
    return items

def parse_engine_line(line):
    if line.startswith("{"):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return None
    m = RE_PROF_TOK.search(line)
    if m:
        return {
            "type": "prof_token", "pos": int(m.group(1)), "total_ms": float(m.group(2)),
            "dn_proj": float(m.group(3)), "ssm": float(m.group(4)), "fa_proj": float(m.group(5)),
            "fa_gqa": float(m.group(6)), "ffn": float(m.group(7)), "norm": float(m.group(8)),
            "lm_head": float(m.group(9))
        }
    m = RE_PROF_CHUNK.search(line)
    if m:
        return {
            "type": "prof_chunk", "B": int(m.group(1)), "pos": int(m.group(2)), "spec": int(m.group(3)),
            "total_ms": float(m.group(4)), "mm": float(m.group(5)), "conv": float(m.group(6)),
            "ssm": float(m.group(7)), "attn": float(m.group(8)), "norm": float(m.group(9)),
            "lm": float(m.group(10))
        }
    m = RE_SPEC_STATS.search(line)
    if m:
        drafted = int(m.group(4))
        accepted = int(m.group(5))
        return {
            "type": "spec_stats",
            "eval_calls": int(m.group(1)), "cache_hits": int(m.group(2)), "batches": int(m.group(3)),
            "drafted": drafted, "accepted": accepted, "misses": int(m.group(6)),
            "accept_pct": round(100.0 * accepted / drafted, 2) if drafted > 0 else 0.0
        }
    m = RE_LMHEAD_STATS.search(line)
    if m:
        return {
            "type": "lmhead_stats", "mode": m.group(1), "K": int(m.group(2)),
            "build_ms": float(m.group(3)), "sketch_mb": float(m.group(4)),
            "calls": int(m.group(5)), "spec_calls": int(m.group(6)),
            "avg_s1_ms": float(m.group(7)), "avg_s2_ms": float(m.group(8)), "avg_cands": float(m.group(9))
        }
    return None

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_json(self, code, obj):
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            with open(os.path.join(BASE_DIR, "index.html"), "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/models":
            self.send_json(200, discover_models())
            return

        if parsed.path == "/api/experiments":
            self.send_json(200, list_experiments())
            return

        if parsed.path.startswith("/api/experiments/"):
            exp_id = os.path.basename(parsed.path)
            if not re.match(r"^EXP-\d+$", exp_id):
                self.send_error(400)
                return
            fp = os.path.join(EXP_DIR, f"{exp_id}.json")
            if not os.path.isfile(fp):
                self.send_error(404)
                return
            with open(fp, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path in ("/api/stream", "/api/verify_sieve"):
            q = parse_qs(parsed.query)
            model = q.get("model", [""])[0]
            prompt = q.get("prompt", ["Hello"])[0]
            mode = q.get("mode", ["fast"])[0]
            spec = q.get("spec", ["1"])[0]
            max_tok = q.get("max_tokens", ["32"])[0]
            chat = q.get("chat", ["1"])[0]
            engine = q.get("engine", ["v2.7"])[0]
            temp = q.get("temp", ["0.0"])[0]
            save_exp = q.get("save", ["1"])[0]

            if not model or not os.path.isfile(model):
                self.send_error(400, "Invalid model path")
                return

            worker = WORKER_V26 if engine == "v2.6" else WORKER_V27
            cmd = [
                worker,
                "--model", model,
                "--prompt", prompt,
                "--max-tokens", max_tok,
                "--mode", mode,
                "--spec", spec,
                "--threads", "2",
                "--chat", chat,
                "--temp", temp,
            ]
            if parsed.path == "/api/verify_sieve":
                cmd.append("--verify-sieve")

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            record = {
                "id": None,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "engine": engine,
                "model_name": os.path.basename(model),
                "model_path": model,
                "prompt": prompt,
                "mode": mode,
                "spec": int(spec),
                "meta": {},
                "tokens": [],
                "prof_tokens": [],
                "spec_stats": {},
                "lmhead_stats": {},
                "summary": {},
            }

            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for raw in proc.stdout:
                    line = raw.strip()
                    if not line:
                        continue
                    evt = parse_engine_line(line)
                    if not evt:
                        continue
                    t = evt.get("type")
                    if t == "meta":
                        record["meta"] = evt
                    elif t == "token":
                        # Store compact token record (trim top50 to top10 in saved trace to keep JSON fast)
                        compact = dict(evt)
                        if "top50" in compact:
                            compact["top50"] = compact["top50"][:10]
                        record["tokens"].append(compact)
                    elif t == "prof_token":
                        record["prof_tokens"].append(evt)
                    elif t == "spec_stats":
                        record["spec_stats"] = evt
                    elif t == "lmhead_stats":
                        record["lmhead_stats"] = evt
                    elif t == "done":
                        record["summary"] = evt

                    msg = f"data: {json.dumps(evt)}\n\n".encode("utf-8")
                    self.wfile.write(msg)
                    self.wfile.flush()

                if parsed.path == "/api/stream" and save_exp == "1" and record["summary"].get("n_gen", 0) > 0:
                    exp_id = next_exp_id()
                    record["id"] = exp_id
                    with open(os.path.join(EXP_DIR, f"{exp_id}.json"), "w", encoding="utf-8") as f:
                        json.dump(record, f, indent=2)
                    saved_evt = {"type": "exp_saved", "id": exp_id}
                    self.wfile.write(f"data: {json.dumps(saved_evt)}\n\n".encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            return

        if parsed.path == "/api/vm_run":
            q = parse_qs(parsed.query)
            model = q.get("model", [""])[0]
            prompt = q.get("prompt", ["Explain CPU caches:"])[0]
            budget = q.get("budget", ["2048"])[0]
            max_tok = q.get("max_tokens", ["8"])[0]
            batch = q.get("batch", ["1"])[0]

            if not os.path.isfile(VM_CLI):
                self.send_error(404, "asi-v27-vm-cli not built yet")
                return
            if not model or not os.path.isfile(model):
                self.send_error(400, "Invalid model path")
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            cmd = [
                VM_CLI, model,
                "--prompt", prompt,
                "--max-tokens", max_tok,
                "--ram-budget-mb", budget,
                "--batch", batch,
                "--threads", "2",
                "--check-pagecache",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for raw in proc.stdout:
                    line = raw.strip()
                    if not line:
                        continue
                    evt = {"type": "vm_log", "line": line}
                    if line.startswith("PLANNER "):
                        kv = {}
                        for part in line.split()[1:]:
                            if "=" in part:
                                k, v = part.split("=", 1)
                                kv[k] = v.rstrip("%")
                        evt = {"type": "vm_planner", "data": kv}
                    elif line.startswith("VM "):
                        kv = {}
                        for part in line.split()[1:]:
                            if "=" in part:
                                k, v = part.split("=", 1)
                                kv[k] = v
                        evt = {"type": "vm_stats", "data": kv}
                    elif line.startswith("TEXT:"):
                        evt = {"type": "vm_text", "text": line[5:]}
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                if proc.poll() is None:
                    proc.terminate()
            return

        self.send_error(404)

if __name__ == "__main__":
    port = 8766
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"ASI v2.7 Research & Content Control Centre listening on http://localhost:{port}", flush=True)
    srv.serve_forever()
