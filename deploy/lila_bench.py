#!/usr/bin/env python3
"""Six-Clock Replay & Outerflow Benchmark CLI for Lila Blue Knight."""

from __future__ import annotations

import argparse
import json
import math
import os
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

CLOCK_FIELDS = (
    "observe_ms",
    "transport_ms",
    "infer_ms",
    "dispatch_ms",
    "app_resp_ms",
    "feedback_ms",
)

DEFAULT_JSONL_PATH = "~/.local/share/lila/runs/blue_knight.jsonl"


def percentile(sorted_vals: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile from a pre-sorted list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f))


def load_records_from_file(path: str) -> list[dict[str, Any]]:
    """Read clock records from a JSONL file."""
    expanded = os.path.expanduser(path)
    if not os.path.isfile(expanded):
        raise FileNotFoundError(f"JSONL file not found: {expanded}")
    records: list[dict[str, Any]] = []
    with open(expanded, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                print(
                    f"warning: skipping malformed JSON at {expanded}:{lineno}: {exc}",
                    file=sys.stderr,
                )
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records


def load_records_from_url(
    url: str,
    token: str = "",
    insecure: bool = False,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Fetch clock records from a Lila daemon HTTP/HTTPS endpoint."""
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")

    parsed = urllib.parse.urlparse(url)
    ctx = None
    if parsed.scheme == "https":
        is_loopback = parsed.hostname in ("127.0.0.1", "localhost", "::1")
        if insecure or is_loopback:
            ctx = ssl._create_unverified_context()

    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        body = resp.read().decode("utf-8")

    payload = json.loads(body)
    if isinstance(payload, dict) and isinstance(payload.get("clocks"), list):
        return [item for item in payload["clocks"] if isinstance(item, dict)]
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    raise ValueError("Unexpected JSON payload shape from clock endpoint")


def summarize_clocks(records: list[dict[str, Any]], source: str) -> dict[str, Any]:
    """Compute count, ok-rate, p50, p95, and max for all six clocks."""
    total_count = len(records)
    ok_count = sum(1 for r in records if bool(r.get("ok", False)))
    overall_ok_rate = (ok_count / total_count) if total_count > 0 else 0.0

    clocks_summary: dict[str, dict[str, Any]] = {}
    for field in CLOCK_FIELDS:
        vals: list[float] = []
        field_ok = 0
        for rec in records:
            raw_val = rec.get(field)
            if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                vals.append(float(raw_val))
                if bool(rec.get("ok", False)):
                    field_ok += 1
        vals.sort()
        cnt = len(vals)
        clocks_summary[field] = {
            "count": cnt,
            "ok_rate": round((field_ok / cnt) if cnt > 0 else 0.0, 6),
            "p50": round(percentile(vals, 50.0), 3),
            "p95": round(percentile(vals, 95.0), 3),
            "max": round(vals[-1] if vals else 0.0, 3),
        }

    return {
        "source": source,
        "count": total_count,
        "ok_count": ok_count,
        "ok_rate": round(overall_ok_rate, 6),
        "clocks": clocks_summary,
    }


def format_table(summary: dict[str, Any]) -> str:
    """Format the six-clock summary as a clean human-readable table."""
    lines = [
        f"Six-Clock Benchmark (source: {summary['source']})",
        f"Records: {summary['count']} | OK: {summary['ok_count']}/{summary['count']} "
        f"({summary['ok_rate'] * 100.0:.1f}%)",
        "",
        f"{'Clock':<14} {'Count':>7} {'OK Rate':>9} {'p50 (ms)':>11} {'p95 (ms)':>11} {'Max (ms)':>11}",
        "-" * 68,
    ]
    for field in CLOCK_FIELDS:
        stats = summary["clocks"][field]
        lines.append(
            f"{field:<14} {stats['count']:>7d} {stats['ok_rate'] * 100.0:>8.1f}% "
            f"{stats['p50']:>11.2f} {stats['p95']:>11.2f} {stats['max']:>11.2f}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Six-Clock Replay & Outerflow Benchmark CLI for Lila Blue Knight."
    )
    parser.add_argument(
        "--file",
        "-f",
        default=DEFAULT_JSONL_PATH,
        help=f"Path to blue_knight.jsonl (default: {DEFAULT_JSONL_PATH})",
    )
    parser.add_argument(
        "--url",
        default="",
        help="Optional daemon clocks URL (e.g. https://127.0.0.1:8765/harness/clocks)",
    )
    parser.add_argument(
        "--token",
        default="",
        help="Optional Bearer token for --url (defaults to LILA_TOKEN env var if set)",
    )
    parser.add_argument(
        "--insecure",
        "-k",
        action="store_true",
        help="Skip TLS certificate verification for --url",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output for Outerflow",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    token = args.token or os.environ.get("LILA_TOKEN", "")

    try:
        if args.url:
            source = args.url
            records = load_records_from_url(
                args.url, token=token, insecure=args.insecure
            )
        else:
            source = os.path.expanduser(args.file)
            records = load_records_from_file(args.file)
    except (FileNotFoundError, urllib.error.URLError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = summarize_clocks(records, source=source)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_table(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
