#!/usr/bin/env python3
"""Archive evidence and append a research checkpoint without running inference."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
JOURNAL = ROOT / "paper/ASI_RESEARCH_JOURNAL.md"
SUMMARY = ROOT / "paper/ASI_RESEARCH_STATUS.md"


def write_json(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def relative(path: Path, parent: Path) -> str:
    import os
    return os.path.relpath(path, parent)


def checkpoint(event: str, note: str, evidence: list[Path],
               tuning: Path | None = None, comparison: Path | None = None) -> Path:
    now = datetime.now(timezone.utc)
    destination = ROOT / "paper/research" / now.date().isoformat()
    destination.mkdir(parents=True, exist_ok=True)
    sequence = len(list(destination.glob("checkpoint_*/metadata.json"))) + 1
    slug = re.sub(r"[^a-z0-9]+", "_", event.lower()).strip("_")[:70] or "checkpoint"
    folder = destination / f"checkpoint_{sequence:03d}_{slug}"
    folder.mkdir()
    paths = list(dict.fromkeys([*evidence, *([tuning] if tuning else []), *([comparison] if comparison else [])]))
    copied = []
    documents = {}
    for index, source in enumerate(paths):
        source = source.resolve()
        data = source.read_bytes()
        target = folder / f"evidence_{index:02d}_{source.name}"
        target.write_bytes(data)
        copied.append({"source": str(source), "copy": str(target.relative_to(ROOT)),
                       "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)})
        if source.suffix == ".json":
            documents[str(source)] = json.loads(data)
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    fingerprints = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
        "engine/asi/liblila_asi.so", "engine/asi/asi_arch.c", "engine/runtime/q4k.h")}
    parity_note = "Fresh model-answer checks still need to be recorded for the active candidate."
    parity_path = ROOT / "engine/experiments/spec_verify/build/model_parity.json"
    candidate_path = ROOT / "engine/experiments/spec_verify/build/liblila_asi_candidate.so"
    saved_parity_matches = False
    if parity_path.is_file() and candidate_path.is_file():
        parity = json.loads(parity_path.read_text())
        manifest = parity.get("candidate_manifest", {})
        expected_candidate = manifest.get("artifacts", {}).get("liblila_asi_candidate.so", {}).get("sha256")
        saved_parity_matches = (parity.get("all_passed") is True and
            expected_candidate == hashlib.sha256(candidate_path.read_bytes()).hexdigest() and
            manifest.get("working_fingerprints") == fingerprints)
        if saved_parity_matches:
            count = sum(row["total_logits_compared"] for row in parity["runs"])
            parity_note = (f"The saved ASI checks compared {count / 1e6:.1f} million scoring numbers with working ASI. "
                "They matched exactly on the tested languages, random-sampling run and saved-state checks, using one and two CPU workers.")
    progress: dict[str, Any] = {}
    if tuning:
        record = documents[str(tuning.resolve())]
        rows = list(record["configurations"].values())
        progress["tuning"] = {"status": record["status"], "completed_stages": record["completed_stages"],
            "screened_configurations": sum(bool(row["screening"]) for row in rows),
            "failed_configurations": sum("error" in row for row in rows),
            "confirmation_measurements": sum(len(row.get("confirmation", [])) for row in rows),
            "output_identity_failures": sum(row.get("exact_reference_ids") is False for row in rows)}
    if comparison:
        record = documents[str(comparison.resolve())]
        progress["comparison"] = {"status": record["status"], "required_blocks": record["config"]["n_blocks"],
            "completed_blocks": sum(len(block["results"]) == len(record["profiles"]) for block in record["blocks"]),
            "adoption_gate": record.get("adoption_gate"), "error": record.get("error")}
    meta = {"event": event, "note": note, "recorded_at_host_utc": now.isoformat(),
            "timestamp_limit": "Host clock drift exists; native performance durations use steady_clock",
            "source_git_commit": git, "working_fingerprints": fingerprints,
            "saved_model_parity_matches_current_libraries": saved_parity_matches,
            "novelty_status": "unverified", "progress": progress, "evidence": copied}
    write_json(folder / "metadata.json", meta)
    title = event.replace("_", " ").capitalize()
    stage_names = {"cores": "CPU worker settings", "features": "engine settings",
        "batches": "prompt group sizes", "lookup-modes": "guessing methods",
        "lookup-combinations": "combined guessing methods", "lookup-refinement": "guess length settings",
        "lookup-execution": "CPU settings for guessing", "confirmation": "repeat checks"}
    explanation = ""
    if "tuning" in progress:
        value = progress["tuning"]
        stages = ", ".join(stage_names.get(name, name) for name in value["completed_stages"]) or "none yet"
        explanation += (f"We have tested {value['screened_configurations']} different C++ settings so far. "
            f"{value['failed_configurations']} settings did not run successfully. "
            f"Completed stages: {stages}. We have collected {value['confirmation_measurements']} repeat measurements. "
            "These setting tests help choose the opponent; they are not the final proof of a speed win.\n\n")
        if value["output_identity_failures"]:
            explanation += (f"{value['output_identity_failures']} settings produced different tokens from their ordinary C++ comparison. "
                "Those differences remain recorded. We are not calling them proof of equal quality.\n\n")
    if "comparison" in progress:
        value = progress["comparison"]
        explanation += f"The final comparison has {value['completed_blocks']} of {value['required_blocks']} complete rounds.\n\n"
        if value["adoption_gate"]:
            explanation += ("The decision is to keep working ASI.\n\n" if value["adoption_gate"]["decision"] == "RETAIN_WORKING"
                else "The experiment qualifies for further checks before replacement.\n\n")
    entry = f"\n### {now.isoformat()} — {title}\n\n{note}\n\n{explanation}"
    entry += f"[Saved evidence and file fingerprints]({relative(folder / 'metadata.json', JOURNAL.parent)}).\n"
    with JOURNAL.open("a") as stream:
        stream.write(entry)
    status = "# ASI research status\n\n"
    status += f"Last update: {now.isoformat()} — {title}. The computer's calendar clock has changed during testing.\n\n"
    status += "We are testing whether ASI can generate text faster by stopping useless dictionary calculations after an earlier guess is proved wrong. All languages stay available; this needs no training or changed model weights.\n\n"
    status += "Your working ASI remains preserved. The experiment is separate. Its speed benefit and whether the idea is new must be established by evidence.\n\n"
    status += note + "\n\n"
    status += explanation
    if "comparison" not in progress:
        status += "The final 15-run comparison against selected C++ settings has not started.\n\n"
    status += (parity_note + " Some C++ guess-ahead checks changed tokens; those failures stay recorded. Speed alone does not prove equal quality.\n\n"
               "Still open: wider quality and ordinary-text tests, checking whether this exact idea is new, more models and processors, outside reproduction, saved prompt state and loading tools only when needed.\n\n"
               f"[Detailed research journal](ASI_RESEARCH_JOURNAL.md) · [Latest evidence snapshot]({relative(folder / 'metadata.json', SUMMARY.parent)}) · [Roadmap](ROADMAP.md)\n")
    temporary = SUMMARY.with_suffix(".md.tmp")
    temporary.write_text(status)
    temporary.replace(SUMMARY)
    return folder


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", required=True)
    notes = parser.add_mutually_exclusive_group(required=True)
    notes.add_argument("--note")
    notes.add_argument("--note-file", type=Path)
    parser.add_argument("--evidence", action="append", type=Path, default=[])
    parser.add_argument("--tuning", type=Path)
    parser.add_argument("--comparison", type=Path)
    args = parser.parse_args()
    print(checkpoint(args.event, args.note_file.read_text() if args.note_file else args.note,
                     args.evidence, args.tuning, args.comparison))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
