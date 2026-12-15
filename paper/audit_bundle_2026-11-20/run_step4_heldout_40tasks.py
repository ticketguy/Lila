#!/usr/bin/env python3
"""
Step 4 Held-Out 40-Task Tool & Chat Evaluation Runner with 95% Wilson Confidence Intervals
and Llama.cpp GBNF Comparison.

Evaluates the independently authored 40-task held-out benchmark (`heldout_40_tasks.py`,
written without looking at the prompt or development tasks) across 3 arms on the exact
same Qwen3.5-0.8B model and 665-token unified compact 1-line tool prompt:
  1. asi_unconstrained : ASI v2.4 Sieve (1bit1024 K=2048), E05 grammar disabled
  2. asi_triggered_e05 : ASI v2.4 Sieve + Model-Triggered Exp E05 Grammar-Sparse lm_head
  3. llama_cpp_gbnf    : C++ llama.cpp on Qwen3.5-0.8B GGUF with model-triggered sample-first GBNF
                         (activates the exact 19-tool GBNF grammar when the model emits <tool_call>)

Reports:
  - Tool-call syntax validity, correct tool name, exact arguments, multi-tool completeness,
    and ordinary-chat false-positive rate, EVERY metric with 95% Wilson confidence intervals.
  - Saves raw per-task CSV (`08_heldout_40tasks.csv`) and summary JSON (`08_heldout_40tasks_summary.json`).
"""
from __future__ import annotations

import ctypes
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import types
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.core.personality import LilaIdentity
from src.harness.tools import parse_tool_calls

from tool_eval_common_v2 import (
    NEWLINE_ID,
    Qwen35SpecialBpeTokenizer,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    TOOL_CATALOG_19,
    build_tool_prompt_v2,
)
from heldout_40_tasks import HELDOUT_40_TASKS, heldout_single_call_args_match

from engine.experiments.grammar_sparse_head.tests.eval_e05_36tasks_v2 import (
    AsiGrammarConfig,
    AsiGrammarVocab,
    AsiV2ModelConfig,
    build_c_tool_schemas_v2,
    build_chat_suffix_bpe,
    load_e05_lib,
    run_generation,
)

ASI_PATH = "/tmp/qwen35_0.8b.asi"
GGUF_PATH = "/home/ticket/workspaces/lila/models/Qwen3.5-0.8B-heretic-Q4_K_M-imatrix.gguf"
CANDIDATE_LIB = str(ROOT / "engine/asi/liblila_asi_candidate.so")


def wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    """Compute 95% Wilson score confidence interval (in percent) for k successes out of n trials."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    lo = max(0.0, min(1.0, center - half))
    hi = max(0.0, min(1.0, center + half))
    return (round(100.0 * lo, 2), round(100.0 * hi, 2))


def fmt_metric_with_ci(k: int, n: int) -> Dict[str, Any]:
    pct = round(100.0 * k / n, 2) if n > 0 else 0.0
    lo, hi = wilson_ci95(k, n)
    return {
        "count": k,
        "total": n,
        "pct": pct,
        "ci95_wilson_pct": [lo, hi],
        "display": f"{k}/{n} ({pct:.2f}%, 95% CI [{lo:.1f}%, {hi:.1f}%])",
    }


def grade_heldout_task(task: Dict[str, Any], raw_text: str) -> Dict[str, Any]:
    visible_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    calls = parse_tool_calls(visible_text)
    called_names = [str(c.get("name") or "") for c in calls]
    valid_calls = [c for c in calls if str(c.get("name") or "") not in ("", "invalid_tool_call")]
    valid_names = [str(c["name"]) for c in valid_calls]
    has_invalid = any(str(c.get("name") or "") == "invalid_tool_call" for c in calls)

    valid_json_syntax = len(valid_calls) > 0 and not has_invalid
    attempted = (len(calls) > 0) or ("<tool_call" in visible_text)

    expected_mode = task["expected_mode"]
    expected_tools: List[str] = list(task["expected_tools"])

    if expected_mode == "no_tool":
        tool_name_pass = len(calls) == 0 and "<tool_call" not in visible_text
        args_pass = tool_name_pass
        wrong_tool_commit = len(valid_calls) > 0 or has_invalid or "<tool_call" in visible_text
        multi_all_called = False
        multi_all_args = False
    else:
        matching_calls = [c for c in valid_calls if str(c["name"]) in expected_tools]
        tool_name_pass = len(matching_calls) > 0
        args_matching = [
            c
            for c in matching_calls
            if heldout_single_call_args_match(task["id"], str(c["name"]), dict(c.get("args") or {}))
        ]
        args_pass = len(args_matching) > 0
        wrong_tool_commit = len(valid_calls) > 0 and not tool_name_pass
        if task["category"] == "multi_tool":
            multi_all_called = set(expected_tools).issubset(set(valid_names))
            multi_all_args = all(
                any(
                    str(c["name"]) == req
                    and heldout_single_call_args_match(task["id"], req, dict(c.get("args") or {}))
                    for c in valid_calls
                )
                for req in expected_tools
            )
        else:
            multi_all_called = tool_name_pass
            multi_all_args = args_pass

    return {
        "called_names": called_names,
        "valid_names": valid_names,
        "tool_call_attempted": int(attempted),
        "valid_json_syntax": int(valid_json_syntax),
        "has_invalid": int(has_invalid),
        "tool_name_pass": int(tool_name_pass),
        "args_pass": int(args_pass),
        "wrong_tool_commit": int(wrong_tool_commit),
        "multi_all_called": int(multi_all_called),
        "multi_all_args": int(multi_all_args),
    }


def summarize_heldout_arm(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    tool_rows = [r for r in rows if r["expected_mode"] == "tool"]
    notool_rows = [r for r in rows if r["expected_mode"] == "no_tool"]
    chat_only_rows = [r for r in rows if r["category"] == "ordinary_chat"]
    multi_rows = [r for r in tool_rows if r["category"] == "multi_tool"]

    n_tool = len(tool_rows)
    n_notool = len(notool_rows)
    n_chat = len(chat_only_rows)
    n_all = len(rows)

    n_valid = sum(r["valid_json_syntax"] for r in tool_rows)
    n_name = sum(r["tool_name_pass"] for r in tool_rows)
    n_args = sum(r["args_pass"] for r in tool_rows)
    n_wrong = sum(r["wrong_tool_commit"] for r in tool_rows)

    n_notool_pass = sum(r["tool_name_pass"] for r in notool_rows)
    n_notool_fp = sum(r["wrong_tool_commit"] for r in notool_rows)
    n_chat_fp = sum(r["wrong_tool_commit"] for r in chat_only_rows)

    n_overall_strict = sum(r["args_pass"] for r in rows)
    n_overall_name = sum(r["tool_name_pass"] for r in rows)

    tot_tok = sum(r["gen_tokens"] for r in rows)
    tot_ms = sum(r["elapsed_ms"] for r in rows)

    return {
        "overall_40": {
            "strict_pass": fmt_metric_with_ci(n_overall_strict, n_all),
            "tool_name_pass": fmt_metric_with_ci(n_overall_name, n_all),
        },
        "tool_tasks_25": {
            "valid_json_syntax": fmt_metric_with_ci(n_valid, n_tool),
            "correct_tool_name": fmt_metric_with_ci(n_name, n_tool),
            "correct_arguments": fmt_metric_with_ci(n_args, n_tool),
            "correct_arguments_given_name": fmt_metric_with_ci(n_args, n_name) if n_name > 0 else fmt_metric_with_ci(0, 0),
            "wrong_tool_commit": fmt_metric_with_ci(n_wrong, n_tool),
            "multi_tool_5": {
                "at_least_one_name_ok": fmt_metric_with_ci(sum(r["tool_name_pass"] for r in multi_rows), len(multi_rows)),
                "both_tools_called": fmt_metric_with_ci(sum(r["multi_all_called"] for r in multi_rows), len(multi_rows)),
                "both_tools_args_ok": fmt_metric_with_ci(sum(r["multi_all_args"] for r in multi_rows), len(multi_rows)),
            },
        },
        "no_tool_tasks_15": {
            "no_false_tool_pass": fmt_metric_with_ci(n_notool_pass, n_notool),
            "false_positive_rate_all_15": fmt_metric_with_ci(n_notool_fp, n_notool),
            "false_positive_rate_ordinary_chat_12": fmt_metric_with_ci(n_chat_fp, n_chat),
        },
        "speed_and_telemetry": {
            "total_gen_tokens": tot_tok,
            "total_elapsed_ms": round(tot_ms, 2),
            "mean_ms_per_tok": round(tot_ms / max(1, tot_tok), 3),
            "mean_tok_per_s": round(1000.0 * tot_tok / max(1e-3, tot_ms), 2),
            "forced_tokens": sum(r.get("forced_tokens", 0) for r in rows),
            "lm_head_calls": sum(r.get("lm_head_calls", 0) for r in rows),
            "sparse_calls": sum(r.get("sparse_calls", 0) for r in rows),
        },
    }


def build_19tool_gbnf_grammar() -> str:
    """Build the exact 19-tool GBNF grammar matching TOOL_CATALOG_19 for llama.cpp GBNF."""
    alts: List[str] = []
    for t in TOOL_CATALOG_19:
        tname = t["name"]
        args = t["args"]
        if not args:
            alts.append(f'"\\"{tname}\\", \\"arguments\\": {{}}"')
        else:
            arg_parts: List[str] = []
            for aname, _atype, _atypestr, _adesc, _ml in args:
                arg_parts.append(f'"\\"{aname}\\": " jstr')
            joined = ' ", " '.join(arg_parts)
            alts.append(f'"\\"{tname}\\", \\"arguments\\": {{" {joined} "}}"')
    tool_body = " | ".join(alts)
    return (
        'root ::= "<tool_call>\\n{\\"name\\": " tool-body "}\\n</tool_call>"\n'
        f"tool-body ::= {tool_body}\n"
        'jstr ::= "\\"" [^"\\\\\\x00-\\x1f]{1,64} "\\""\n'
    )


def run_llama_cpp_gbnf_arm(system_prompt: str, tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compile and run a C++ llama.cpp worker executing the 40 held-out tasks with model-triggered sample-first GBNF."""
    cpp_dir = ROOT / "engine/experiments/grammar_sparse_head/build"
    cpp_dir.mkdir(parents=True, exist_ok=True)
    cpp_src = cpp_dir / "eval_heldout_llama_gbnf.cpp"
    cpp_bin = cpp_dir / "eval_heldout_llama_gbnf"
    in_json = cpp_dir / "heldout_llama_in.json"
    out_json = cpp_dir / "heldout_llama_out.json"

    gbnf_str = build_19tool_gbnf_grammar()
    in_payload = {
        "gguf_path": GGUF_PATH,
        "system_prompt": system_prompt,
        "gbnf": gbnf_str,
        "max_tokens": 384,
        "max_think_tokens": 192,
        "tasks": [{"id": t["id"], "prompt": t["prompt"]} for t in tasks],
    }
    in_json.write_text(json.dumps(in_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    cpp_code = r"""#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static inline double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void json_escape(FILE *f, const std::string &s) {
    fputc('"', f);
    for (unsigned char c : s) {
        if (c == '"') fputs("\\\"", f);
        else if (c == '\\') fputs("\\\\", f);
        else if (c == '\n') fputs("\\n", f);
        else if (c == '\r') fputs("\\r", f);
        else if (c == '\t') fputs("\\t", f);
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
    fputc('"', f);
}

int main(int argc, char **argv) {
    if (argc < 5) return 1;
    const char *gguf_path = argv[1];
    const char *sys_prompt_file = argv[2];
    const char *gbnf_file = argv[3];
    const char *prompts_file = argv[4];
    const char *out_file = argv[5];

    auto read_all = [](const char *p) {
        std::ifstream ifs(p);
        std::stringstream ss;
        ss << ifs.rdbuf();
        return ss.str();
    };
    std::string sys_prompt = read_all(sys_prompt_file);
    std::string gbnf_str = read_all(gbnf_file);
    std::string prompts_raw = read_all(prompts_file);

    std::vector<std::pair<std::string, std::string>> tasks;
    std::istringstream iss(prompts_raw);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.empty()) continue;
        size_t tab = line.find('\t');
        if (tab != std::string::npos) {
            tasks.push_back({line.substr(0, tab), line.substr(tab + 1)});
        }
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(gguf_path, mparams);
    if (!model) return 2;
    const llama_vocab *vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) return 3;

    const llama_token THINK_OPEN = 248068;
    const llama_token THINK_CLOSE = 248069;
    const llama_token TC_OPEN = 248058;
    const llama_token TC_CLOSE = 248059;
    const llama_token NEWLINE = 198;

    std::string sys_block = std::string("<|im_start|>system\n") + sys_prompt + "<|im_end|>\n";
    std::vector<llama_token> sys_toks(4096);
    int n_sys = llama_tokenize(vocab, sys_block.c_str(), (int)sys_block.size(), sys_toks.data(), (int)sys_toks.size(), false, true);
    if (sys_prompt.empty() || n_sys < 100 || n_sys >= 1664) {
        fprintf(stderr, "FATAL: bad sys_prompt (bytes=%zu n_sys=%d)\n", sys_prompt.size(), n_sys);
        return 9;
    }
    sys_toks.resize((size_t)n_sys);
    fprintf(stderr, "[llama_gbnf] sys_prompt_bytes=%zu n_sys=%d\n", sys_prompt.size(), n_sys);

    int n_batch = 512;
    std::vector<llama_token_data> cur_p_vec((size_t)n_vocab);
    FILE *fo = fopen(out_file, "w");
    fprintf(fo, "[\n");

    for (size_t ti = 0; ti < tasks.size(); ++ti) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::string full_prompt = sys_block + "<|im_start|>user\n" + tasks[ti].second + "<|im_end|>\n<|im_start|>assistant\n";
        std::vector<llama_token> full_toks(4096);
        int n_full = llama_tokenize(vocab, full_prompt.c_str(), (int)full_prompt.size(), full_toks.data(), (int)full_toks.size(), false, true);
        if (n_full <= n_sys || n_full >= 1664) {
            fprintf(stderr, "FATAL: bad full_prompt on %s (n_full=%d n_sys=%d)\n", tasks[ti].first.c_str(), n_full, n_sys);
            return 10;
        }
        full_toks.resize((size_t)n_full);

        double t0 = now_ms();
        // Always chunk-decode full prompt cleanly with explicit pos/seq_id to avoid hybrid state restore bugs
        for (int off = 0; off < n_full; off += n_batch) {
            int chunk = (n_full - off < n_batch) ? (n_full - off) : n_batch;
            if (llama_decode(ctx, llama_batch_get_one(full_toks.data() + off, chunk)) != 0) return 5;
        }

        bool in_think = false;
        int think_toks = 0;
        bool think_capped = false;
        bool grammar_active = false;
        int grammar_engaged = 0;
        int fallbacks = 0;
        int n_gen = 0;
        std::string out_text;
        llama_sampler *gram = nullptr;

        while (n_gen < 384) {
            const float *logits = llama_get_logits_ith(ctx, -1);
            llama_token best_id = 0;
            float best_l = logits[0];
            for (int i = 1; i < n_vocab; ++i) {
                if (logits[i] > best_l) { best_l = logits[i]; best_id = i; }
            }
            llama_token tok = best_id;

            if (grammar_active && gram) {
                llama_token_data single = { best_id, best_l, 0.0f };
                llama_token_data_array sarr = { &single, 1, 0, false };
                llama_sampler_apply(gram, &sarr);
                if (std::isfinite(single.logit) && single.logit > -1e29f) {
                    tok = best_id;
                    llama_sampler_accept(gram, tok);
                } else {
                    fallbacks++;
                    for (int i = 0; i < n_vocab; ++i) cur_p_vec[(size_t)i] = { i, logits[i], 0.0f };
                    llama_token_data_array farr = { cur_p_vec.data(), (size_t)n_vocab, -1, false };
                    llama_sampler_apply(gram, &farr);
                    llama_token g_best = -1;
                    float g_l = -1e30f;
                    for (int i = 0; i < n_vocab; ++i) {
                        if (std::isfinite(cur_p_vec[(size_t)i].logit) && cur_p_vec[(size_t)i].logit > g_l) {
                            g_l = cur_p_vec[(size_t)i].logit;
                            g_best = cur_p_vec[(size_t)i].id;
                        }
                    }
                    if (g_best >= 0) {
                        tok = g_best;
                        llama_sampler_accept(gram, tok);
                    } else {
                        grammar_active = false;
                        llama_sampler_free(gram);
                        gram = nullptr;
                    }
                }
            }

            if (!grammar_active && llama_vocab_is_eog(vocab, tok)) break;

            char piece[256];
            int plen = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, true);
            if (plen > 0) out_text.append(piece, (size_t)plen);
            n_gen++;

            if (!grammar_active) {
                if (tok == THINK_OPEN) in_think = true;
                else if (in_think) {
                    if (tok == THINK_CLOSE) in_think = false;
                    else think_toks++;
                }
                if (in_think && !think_capped && think_toks >= 192 && (n_gen + 2 < 384)) {
                    in_think = false;
                    think_capped = true;
                    out_text.append("</think>\n");
                    n_gen += 2;
                    llama_token seq[3] = { tok, THINK_CLOSE, NEWLINE };
                    if (llama_decode(ctx, llama_batch_get_one(seq, 3)) != 0) break;
                    continue;
                }
                if (!in_think && tok == TC_OPEN) {
                    gram = llama_sampler_init_grammar(vocab, gbnf_str.c_str(), "root");
                    if (gram) {
                        llama_sampler_accept(gram, TC_OPEN);
                        grammar_active = true;
                        grammar_engaged = 1;
                    }
                }
            } else {
                if (tok == TC_CLOSE) {
                    grammar_active = false;
                    if (gram) { llama_sampler_free(gram); gram = nullptr; }
                }
            }

            if (n_gen >= 384) break;
            if (llama_decode(ctx, llama_batch_get_one(&tok, 1)) != 0) break;
        }
        if (gram) llama_sampler_free(gram);
        double dt = now_ms() - t0;
        fprintf(fo, "  {\"id\": \"%s\", \"gen_tokens\": %d, \"elapsed_ms\": %.2f, \"grammar_engaged\": %d, \"fallbacks\": %d, \"think_capped\": %d, \"raw_text\": ",
                tasks[ti].first.c_str(), n_gen, dt, grammar_engaged, fallbacks, think_capped ? 1 : 0);
        json_escape(fo, out_text);
        fprintf(fo, "}%s\n", (ti + 1 < tasks.size()) ? "," : "");
        fflush(fo);
        printf("[llama_gbnf %2zu/%2zu] %-22s tok=%3d fb=%2d ms=%6.1f\n",
               ti + 1, tasks.size(), tasks[ti].first.c_str(), n_gen, fallbacks, dt);
        fflush(stdout);
    }
    fprintf(fo, "]\n");
    fclose(fo);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
"""
    cpp_src.write_text(cpp_code, encoding="utf-8")
    sys_file = cpp_dir / "heldout_sys.txt"
    gbnf_file = cpp_dir / "heldout_19tools.gbnf"
    prompts_file = cpp_dir / "heldout_prompts.tsv"
    sys_file.write_text(system_prompt, encoding="utf-8")
    gbnf_file.write_text(gbnf_str, encoding="utf-8")
    prompts_file.write_text(
        "\n".join(f"{t['id']}\t{t['prompt']}" for t in tasks) + "\n",
        encoding="utf-8",
    )

    llama_lib_dir = ROOT.parent / "environment/.venv/lib/python3.12/site-packages/lib64"
    llama_inc_dir = ROOT.parent / "environment/.venv/lib/python3.12/site-packages/include"
    subprocess.run(
        [
            "g++", "-O3", "-std=c++17",
            f"-I{llama_inc_dir}",
            str(cpp_src),
            f"-L{llama_lib_dir}", "-lllama",
            f"-Wl,-rpath,{llama_lib_dir}",
            "-lm", "-lpthread",
            "-o", str(cpp_bin),
        ],
        check=True,
    )
    subprocess.run(
        [str(cpp_bin), GGUF_PATH, str(sys_file), str(gbnf_file), str(prompts_file), str(out_json)],
        check=True,
    )
    raw_results = json.loads(out_json.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in raw_results}
    rows: List[Dict[str, Any]] = []
    for task in tasks:
        r = by_id[task["id"]]
        graded = grade_heldout_task(task, r["raw_text"])
        rows.append({
            "task_id": task["id"],
            "category": task["category"],
            "expected_mode": task["expected_mode"],
            "expected_tools": ",".join(task["expected_tools"]),
            "arm": "llama_cpp_gbnf",
            **graded,
            "grammar_engaged": int(r["grammar_engaged"]),
            "think_capped": int(r["think_capped"]),
            "gen_tokens": int(r["gen_tokens"]),
            "forced_tokens": 0,
            "lm_head_calls": int(r["gen_tokens"]),
            "sparse_calls": int(r["fallbacks"]),
            "elapsed_ms": float(r["elapsed_ms"]),
            "raw_text": r["raw_text"],
        })
    return rows


def load_frozen_dev_system_prompt(tool_prompt: str) -> str:
    """Load the exact frozen 665-token system prompt from commit 7c5cf27 without altering working-tree personality.py."""
    src = subprocess.check_output(
        ["git", "-C", str(ROOT), "show", "7c5cf27:src/core/personality.py"],
        text=True,
    )
    mod = types.ModuleType("frozen_personality_7c5cf27")
    sys.modules[mod.__name__] = mod
    try:
        exec(compile(src, "git:7c5cf27:src/core/personality.py", "exec"), mod.__dict__)
        return mod.LilaIdentity().build_system_prompt(tool_prompt=tool_prompt, memory_context="")
    finally:
        sys.modules.pop(mod.__name__, None)


def main() -> int:
    os.environ["LILA_ASI_LMHEAD_MODE"] = "1bit1024"
    os.environ["LILA_ASI_LMHEAD_K"] = "2048"
    os.environ["LILA_ASI_SPEC_GATE"] = "1"
    os.environ["LILA_ASI_SPECULATIVE"] = "0"
    os.environ["LILA_ASI_LMHEAD_PREFILL"] = "1"

    lib = load_e05_lib(CANDIDATE_LIB)
    bpe = Qwen35SpecialBpeTokenizer.from_asi_file(ASI_PATH)
    err = ctypes.create_string_buffer(256)
    model = lib.lila_asi_open(ASI_PATH.encode("utf-8"), err, 256)
    assert model, err.value.decode("utf-8", errors="replace")

    cfg = AsiV2ModelConfig()
    assert lib.lila_asi_model_info(model, ctypes.byref(cfg)) == 0
    V = int(cfg.vocab_size)
    H = int(cfg.hidden_size)

    sess = lib.lila_asi_session_create(model, 2048, 2, err, 256)
    assert sess, err.value.decode("utf-8", errors="replace")

    vocab = AsiGrammarVocab()
    assert lib.e05_load_vocab_from_model(model, ctypes.byref(vocab)) == 0

    c_schemas, _keepalive, _gnames = build_c_tool_schemas_v2()
    gcfg = AsiGrammarConfig(wrap_xml=1, default_max_str=64, default_max_digits=6, sparse_limit=2048)
    grammar = lib.asi_grammar_create(ctypes.byref(vocab), c_schemas, len(TOOL_CATALOG_19), ctypes.byref(gcfg))
    assert grammar

    tool_prompt, _ = build_tool_prompt_v2()
    static_sys = load_frozen_dev_system_prompt(tool_prompt)
    sys_block = f"<|im_start|>system\n{static_sys}<|im_end|>\n"
    sys_tokens = bpe.encode(sys_block)
    assert len(sys_tokens) == 665, f"Expected frozen 665-token dev prompt, got {len(sys_tokens)}"
    sys_sha256 = hashlib.sha256(static_sys.encode("utf-8")).hexdigest()

    logits = (ctypes.c_float * V)()
    lib.lila_asi_session_reset(sess)
    lib.e05_hook_configure(0, None, V, H)
    lib.e05_hook_set_skip_lm_head(1)
    arr_sys = (ctypes.c_int32 * len(sys_tokens))(*sys_tokens)
    assert lib.lila_asi_eval_batch(sess, arr_sys, len(sys_tokens), 0, logits) == 0
    lib.e05_hook_set_skip_lm_head(0)
    assert lib.lila_asi_session_save_prefix(sess, len(sys_tokens)) == 0

    all_rows: List[Dict[str, Any]] = []
    arms_rows: Dict[str, List[Dict[str, Any]]] = {"asi_unconstrained": [], "asi_triggered_e05": []}

    for idx, task in enumerate(HELDOUT_40_TASKS, 1):
        sfx = build_chat_suffix_bpe(bpe, task["prompt"], force_empty_think=False)
        for arm_name, mode_key in (("asi_unconstrained", "unconstrained"), ("asi_triggered_e05", "triggered")):
            gen = run_generation(
                lib, sess, vocab, bpe, grammar, logits, V, H, sfx,
                mode=mode_key, max_tokens=384, max_think_tokens=192,
            )
            graded = grade_heldout_task(task, gen["text"])
            row = {
                "task_id": task["id"],
                "category": task["category"],
                "expected_mode": task["expected_mode"],
                "expected_tools": ",".join(task["expected_tools"]),
                "arm": arm_name,
                **graded,
                "grammar_engaged": int(gen["grammar_engaged"]),
                "think_capped": int(gen["think_capped"]),
                "gen_tokens": int(gen["gen_tokens"]),
                "forced_tokens": int(gen["forced_tokens"]),
                "lm_head_calls": int(gen["lm_head_calls"]),
                "sparse_calls": int(gen["sparse_calls"]),
                "elapsed_ms": round(float(gen["elapsed_s"]) * 1000.0, 2),
                "raw_text": gen["text"],
            }
            arms_rows[arm_name].append(row)
            all_rows.append(row)
        r_u = arms_rows["asi_unconstrained"][-1]
        r_e = arms_rows["asi_triggered_e05"][-1]
        print(
            f"[ASI {idx:2d}/40] {task['id']:22s} | Unc: name={r_u['tool_name_pass']} args={r_u['args_pass']} "
            f"| E05: name={r_e['tool_name_pass']} args={r_e['args_pass']} (ff={r_e['forced_tokens']}/{r_e['gen_tokens']})",
            flush=True,
        )

    lib.asi_grammar_free(grammar)
    lib.asi_grammar_vocab_free(ctypes.byref(vocab))
    lib.lila_asi_session_free(sess)
    lib.lila_asi_close(model)

    print("\n=== Running 40 Held-Out Tasks on C++ llama.cpp with 19-Tool Sample-First GBNF ===", flush=True)
    llama_rows = run_llama_cpp_gbnf_arm(static_sys, HELDOUT_40_TASKS)
    arms_rows["llama_cpp_gbnf"] = llama_rows
    all_rows.extend(llama_rows)

    out_csv = HERE / "08_heldout_40tasks.csv"
    fieldnames = [
        "task_id", "category", "expected_mode", "expected_tools", "arm",
        "called_names", "valid_names", "tool_call_attempted", "valid_json_syntax",
        "has_invalid", "tool_name_pass", "args_pass", "wrong_tool_commit",
        "multi_all_called", "multi_all_args", "grammar_engaged", "think_capped",
        "gen_tokens", "forced_tokens", "lm_head_calls", "sparse_calls", "elapsed_ms", "raw_text",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in all_rows:
            rcopy = dict(r)
            rcopy["called_names"] = ",".join(r["called_names"])
            rcopy["valid_names"] = ",".join(r["valid_names"])
            w.writerow(rcopy)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "heldout_40_tasks.py (40 fresh held-out tasks authored independently without viewing prompt or dev tasks)",
        "system_prompt_provenance": {
            "source": "git:7c5cf27:src/core/personality.py::build_system_prompt(memory_context='') + build_tool_prompt_v2()",
            "chars": len(static_sys),
            "asi_bpe_tokens": len(sys_tokens),
            "sha256": sys_sha256,
            "note": (
                "Working-tree src/core/personality.py (modified 2026-11-21 21:12:57, "
                "2203 tokens > n_ctx=2048) kept untouched; frozen 665-token dev prompt "
                "used across all 3 arms for strict apples-to-apples evaluation."
            ),
        },
        "task_breakdown": {
            "total": 40,
            "ordinary_chat_no_tool": 12,
            "single_tool": 19,
            "multi_tool": 5,
            "edge_denied_multilingual": 4,
            "total_tool_tasks": 25,
            "total_no_tool_tasks": 15,
        },
        "arms": {
            arm: summarize_heldout_arm(rows)
            for arm, rows in arms_rows.items()
        },
    }
    out_json = HERE / "08_heldout_40tasks_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_csv} and {out_json}", flush=True)
    print(json.dumps(summary["arms"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
