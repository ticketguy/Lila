#!/usr/bin/env python3
"""Save plain-English progress while an existing native tuning run continues.

This observes an existing run. It neither starts model workers nor changes
their settings or measurements. Calendar time is only a label; the checkpoint
interval uses a monotonic clock.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from engine.experiments.research_checkpoint import checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--checkpoint-seconds", type=float, default=600)
    args = parser.parse_args()
    if min(args.poll_seconds, args.checkpoint_seconds) <= 0:
        parser.error("Intervals must be positive")
    source = args.tuning.resolve()
    # Keep the lock for the observer's lifetime. A second observer cannot add
    # duplicate journal entries for the same running search.
    with source.with_name(source.name + ".journal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last_stage = None
        last_saved = time.monotonic()
        while True:
            record = json.loads(source.read_text())
            stage = (record["status"], tuple(record["completed_stages"]))
            rows = list(record["configurations"].values())
            done = sum(bool(row.get("screening")) for row in rows)
            repeats = sum(len(row.get("confirmation", [])) for row in rows)
            print(f"C++ settings completed: {done}; repeat measurements: {repeats}; "
                  f"search status: {record['status']}", flush=True)
            if stage != last_stage or time.monotonic() - last_saved >= args.checkpoint_seconds:
                if record["status"] == "complete":
                    event = "cpp_settings_selected"
                    note = ("The C++ setting search has finished. Its fastest measured generation, "
                            "guess-ahead and prompt-reading settings are saved separately. These "
                            "small setting tests choose the controls; they do not establish an ASI "
                            "speed win. The next step is the fresh 15-round comparison.")
                elif record["status"] == "running":
                    event = "cpp_search_progress"
                    note = ("The original C++ engine is still being tested to find strong settings "
                            "for this laptop and model, including its own guess-ahead methods. "
                            "Each completed measurement is saved. The working ASI engine and "
                            "its separate experiment have not been replaced.")
                else:
                    event = "cpp_search_stopped"
                    note = ("The C++ setting search stopped. Its saved measurements and status "
                            "remain available. This is not a completed final speed comparison.")
                folder = checkpoint(event, note, [], tuning=source)
                print("Journal saved: " + str(folder.relative_to(ROOT)), flush=True)
                last_stage, last_saved = stage, time.monotonic()
            if record["status"] != "running":
                return 0 if record["status"] == "complete" else 1
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
