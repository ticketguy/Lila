#!/usr/bin/env python3
"""Build the isolated Exp E03 lm_head_candidate ASI library and test suite."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENGINE = ROOT / "engine"

EXPECTED = {
    "engine/asi/asi_arch.c": "995717e12932f968d35e9c80bb8091bf0408fa1aac301d6287f98a4b254eb728",
    "engine/runtime/q4k.h": "b077c81c4337472eb7c1a7dd4e83aedf9389ec29d8a2f1ea1c88146b990f4578",
    "engine/asi/liblila_asi.so": "c3a468f080cbf6c594e46fa46edef09dc6578f900753ed70b2a627eb4e7e0c3d",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError("Patch anchor changed or is ambiguous: " + old[:120])
    return source.replace(old, new, 1)


def patched_arch(source: str) -> str:
    # 1. Include candidate header and thread-pool dispatch adapter
    source = replace_once(
        source,
        '#include "q4k.h"',
        '#include "q4k.h"\n'
        '#include "lila_lm_head_candidate.h"\n\n'
        'static void lhc_asi_dispatch(void *pool_opaque, LilaLhcTaskFn fn, void *ctx)\n'
        '{\n'
        '    AsiThreadPool *pool = (AsiThreadPool *)pool_opaque;\n'
        '    if (pool) asi_pool_run(pool, fn, ctx);\n'
        '    else fn(0, 1, ctx);\n'
        '}',
    )

    # 2. Extend AsiArchSession with lm_head_candidate & spec_gate state
    source = replace_once(
        source,
        "    uint64_t stat_misses;\n};",
        "    uint64_t stat_misses;\n"
        "    LilaLhcMode lmhead_mode;\n"
        "    uint32_t lmhead_k;\n"
        "    int lmhead_prefill;\n"
        "    int lmhead_stats;\n"
        "    LilaLhcIndex *lmhead_idx;\n"
        "    LilaLhcWorkspace *lmhead_ws;\n"
        "    int spec_gate;\n"
        "    uint32_t spec_consec_misses;\n"
        "    uint32_t spec_cooldown;\n"
        "    uint64_t stat_spec_gate_skips;\n"
        "};",
    )

    # 3. Free candidate resources and emit optional diagnostics in qwen35_free_session
    source = replace_once(
        source,
        "    asi_pool_destroy(s->pool);",
        "    if (s->spec_stats && s->spec_gate && s->stat_eval_calls > 0)\n"
        "    {\n"
        "        fprintf(stderr, \"[ASI SPEC GATE] gate=1 skips=%llu\\n\",\n"
        "                (unsigned long long)s->stat_spec_gate_skips);\n"
        "    }\n"
        "    if (s->lmhead_stats && s->lmhead_idx && s->lmhead_ws)\n"
        "    {\n"
        "        LilaLhcInfo linfo;\n"
        "        LilaLhcStats lstats;\n"
        "        if (lila_lhc_get_info(s->lmhead_idx, &linfo) == 0 &&\n"
        "            lila_lhc_get_stats(s->lmhead_ws, &lstats) == 0)\n"
        "        {\n"
        "            double calls = (double)(lstats.eval_calls + lstats.spec_eval_calls);\n"
        "            double avg_s1 = (calls > 0.0) ? (lstats.stage1_ms_sum / calls) : 0.0;\n"
        "            double avg_s2 = (calls > 0.0) ? (lstats.stage2_ms_sum / calls) : 0.0;\n"
        "            double avg_cands = (calls > 0.0) ? ((double)lstats.total_candidates_eval / calls) : 0.0;\n"
        "            fprintf(stderr,\n"
        "                    \"[ASI LMHEAD STATS] mode=%s K=%u build_ms=%.2f sketch_mb=%.2f ws_kb=%.1f extra_rss_mb=%.2f \"\n"
        "                    \"calls=%llu spec_calls=%llu avg_s1_ms=%.2f avg_s2_ms=%.2f avg_cands=%.1f\\n\",\n"
        "                    lila_lhc_mode_name(linfo.mode), s->lmhead_k, linfo.build_ms,\n"
        "                    (double)linfo.total_sketch_bytes / (1024.0 * 1024.0),\n"
        "                    (double)lila_lhc_workspace_bytes(s->lmhead_ws) / 1024.0,\n"
        "                    (double)linfo.extra_rss_bytes / (1024.0 * 1024.0),\n"
        "                    (unsigned long long)lstats.eval_calls,\n"
        "                    (unsigned long long)lstats.spec_eval_calls,\n"
        "                    avg_s1, avg_s2, avg_cands);\n"
        "        }\n"
        "    }\n"
        "    lila_lhc_workspace_free(s->lmhead_ws);\n"
        "    lila_lhc_free(s->lmhead_idx);\n"
        "    asi_pool_destroy(s->pool);",
    )

    # 4. Reset spec_gate counters in qwen35_reset_state and qwen35_restore_prefix
    source = replace_once(
        source,
        "    s->prompt_len = 0;\n    s->fail_gen++;\n    if (s->fail_gen == 0)",
        "    s->prompt_len = 0;\n"
        "    s->spec_consec_misses = 0;\n"
        "    s->spec_cooldown = 0;\n"
        "    s->fail_gen++;\n    if (s->fail_gen == 0)",
    )
    source = replace_once(
        source,
        "    s->spec_start_pos = 0;\n    s->fail_gen++;\n    if (s->fail_gen == 0)",
        "    s->spec_start_pos = 0;\n"
        "    s->spec_consec_misses = 0;\n"
        "    s->spec_cooldown = 0;\n"
        "    s->fail_gen++;\n    if (s->fail_gen == 0)",
    )

    # 5. Parse candidate env vars in qwen35_init_session
    source = replace_once(
        source,
        "    s->fail_gen = 1;\n    s->pool = asi_pool_create((int)s->n_threads);",
        "    s->lmhead_mode = lila_lhc_parse_mode(getenv(\"LILA_ASI_LMHEAD_MODE\"));\n"
        "    s->lmhead_k = (uint32_t)asi_env_int(\"LILA_ASI_LMHEAD_K\", 1024, 1, NULL);\n"
        "    s->lmhead_prefill = asi_env_int(\"LILA_ASI_LMHEAD_PREFILL\", 0, 0, NULL) ? 1 : 0;\n"
        "    const char *lhs = getenv(\"LILA_ASI_LMHEAD_STATS\");\n"
        "    s->lmhead_stats = (lhs && lhs[0] != '\\0' && strcmp(lhs, \"0\") != 0) ? 1 : 0;\n"
        "    s->spec_gate = asi_env_int(\"LILA_ASI_SPEC_GATE\", 0, 0, NULL) ? 1 : 0;\n"
        "    s->fail_gen = 1;\n    s->pool = asi_pool_create((int)s->n_threads);",
    )

    # 6. Build coarse lm_head index & pre-allocate workspace at end of qwen35_init_session
    source = replace_once(
        source,
        "            if (!s->kv_states[i].k_cache || !s->kv_states[i].v_cache)\n"
        "            {\n"
        "                qwen35_free_session(s);\n"
        "                return -1;\n"
        "            }\n"
        "        }\n"
        "    }\n\n"
        "    *out_session = s;\n"
        "    return 0;\n}",
        "            if (!s->kv_states[i].k_cache || !s->kv_states[i].v_cache)\n"
        "            {\n"
        "                qwen35_free_session(s);\n"
        "                return -1;\n"
        "            }\n"
        "        }\n"
        "    }\n\n"
        "    if (s->lmhead_mode != LILA_LHC_MODE_OFF)\n"
        "    {\n"
        "        const AsiV2TensorEntry *lm_head = s->output_weight ? s->output_weight : s->token_embd;\n"
        "        if (lm_head && lm_head->quant_type == 14 &&\n"
        "            !(lm_head->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK) &&\n"
        "            c->hidden_size == 1024u && c->vocab_size > 0u)\n"
        "        {\n"
        "            if (s->lmhead_k > c->vocab_size) s->lmhead_k = c->vocab_size;\n"
        "            asi_pool_begin(s->pool);\n"
        "            s->lmhead_idx = lila_lhc_build_q6k_pool(\n"
        "                s->lmhead_mode, tensor_data(cart, lm_head), c->vocab_size, c->hidden_size,\n"
        "                (const float *)tensor_data(cart, s->output_norm), lhc_asi_dispatch, s->pool);\n"
        "            asi_pool_end(s->pool);\n"
        "            s->lmhead_ws = lila_lhc_workspace_create(\n"
        "                c->vocab_size, s->lmhead_k, s->n_threads, 1u + ASI_SPEC_MAX_K);\n"
        "            if (!s->lmhead_idx || !s->lmhead_ws)\n"
        "            {\n"
        "                snprintf(err_buf, err_cap, \"failed to build lm_head_candidate index\");\n"
        "                qwen35_free_session(s);\n"
        "                return -1;\n"
        "            }\n"
        "            if (s->lmhead_stats || asi_runtime_config()->profile)\n"
        "            {\n"
        "                LilaLhcInfo linfo;\n"
        "                if (lila_lhc_get_info(s->lmhead_idx, &linfo) == 0)\n"
        "                {\n"
        "                    fprintf(stderr,\n"
        "                            \"[ASI LMHEAD INIT] mode=%s K=%u build_ms=%.2f sketch_mb=%.2f ws_kb=%.1f extra_rss_mb=%.2f\\n\",\n"
        "                            lila_lhc_mode_name(linfo.mode), s->lmhead_k, linfo.build_ms,\n"
        "                            (double)linfo.total_sketch_bytes / (1024.0 * 1024.0),\n"
        "                            (double)lila_lhc_workspace_bytes(s->lmhead_ws) / 1024.0,\n"
        "                            (double)linfo.extra_rss_bytes / (1024.0 * 1024.0));\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n\n"
        "    *out_session = s;\n"
        "    return 0;\n}",
    )

    # 7. Hook two-stage lm_head into qwen35_forward_token
    source = replace_once(
        source,
        "    const AsiV2TensorEntry *lm_head = s->output_weight ? s->output_weight : s->token_embd;\n"
        "    int rc = matvec_tensor_pool(s->pool, cart, lm_head, out_logits, sc->x_norm, s->fp32_ref);",
        "    const AsiV2TensorEntry *lm_head = s->output_weight ? s->output_weight : s->token_embd;\n"
        "    int rc = (s->lmhead_idx && s->lmhead_ws)\n"
        "                 ? lila_lhc_forward_pool(s->lmhead_idx, s->lmhead_ws, lhc_asi_dispatch, s->pool,\n"
        "                                         tensor_data(cart, lm_head), sc->x_norm, out_logits, s->fp32_ref)\n"
        "                 : matvec_tensor_pool(s->pool, cart, lm_head, out_logits, sc->x_norm, s->fp32_ref);",
    )

    # 8. Hook two-stage lm_head into qwen35_forward_chunk_ex (spec_mode or optional prefill)
    source = replace_once(
        source,
        "        if (!spec_mode)\n"
        "        {\n"
        "            rmsnorm(s->scratch.x_norm, xb + (size_t)(B - 1) * H, on_w, H, c->rms_norm_eps);\n"
        "            rc = matvec_tensor_pool(s->pool, cart, lm_head, out_last_logits, s->scratch.x_norm, s->fp32_ref);\n"
        "        }\n"
        "        else if (!s->fp32_ref && lm_head->quant_type == 14 &&\n"
        "                 !(lm_head->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK))\n"
        "        {\n"
        "            asi_norm_quant_pool(s->pool, xb, NULL, xnb, qx_h, on_w, B, H, c->rms_norm_eps, 0, 1, 1);\n"
        "            rc = matmul_batch_q8k_split_pool(s->pool, cart, lm_head, out_last_logits, out_spec_logits,\n"
        "                                             qx_h, (int)B, bpr_h);\n"
        "        }",
        "        if (!spec_mode)\n"
        "        {\n"
        "            rmsnorm(s->scratch.x_norm, xb + (size_t)(B - 1) * H, on_w, H, c->rms_norm_eps);\n"
        "            rc = (s->lmhead_prefill && s->lmhead_idx && s->lmhead_ws)\n"
        "                     ? lila_lhc_forward_pool(s->lmhead_idx, s->lmhead_ws, lhc_asi_dispatch, s->pool,\n"
        "                                             tensor_data(cart, lm_head), s->scratch.x_norm, out_last_logits, s->fp32_ref)\n"
        "                     : matvec_tensor_pool(s->pool, cart, lm_head, out_last_logits, s->scratch.x_norm, s->fp32_ref);\n"
        "        }\n"
        "        else if (s->lmhead_idx && s->lmhead_ws && B <= 4u)\n"
        "        {\n"
        "            asi_norm_quant_pool(s->pool, xb, NULL, xnb, s->fp32_ref ? NULL : qx_h, on_w, B, H,\n"
        "                                c->rms_norm_eps, 0, 1, !s->fp32_ref);\n"
        "            rc = lila_lhc_forward_spec_pool(s->lmhead_idx, s->lmhead_ws, lhc_asi_dispatch, s->pool,\n"
        "                                            tensor_data(cart, lm_head), xnb,\n"
        "                                            s->fp32_ref ? NULL : qx_h, B,\n"
        "                                            out_last_logits, out_spec_logits, s->fp32_ref);\n"
        "        }\n"
        "        else if (!s->fp32_ref && lm_head->quant_type == 14 &&\n"
        "                 !(lm_head->layout_flags & ASI_TENSOR_LAYOUT_AVX2_REPACK))\n"
        "        {\n"
        "            asi_norm_quant_pool(s->pool, xb, NULL, xnb, qx_h, on_w, B, H, c->rms_norm_eps, 0, 1, 1);\n"
        "            rc = matmul_batch_q8k_split_pool(s->pool, cart, lm_head, out_last_logits, out_spec_logits,\n"
        "                                             qx_h, (int)B, bpr_h);\n"
        "        }",
    )

    # 9. Add confidence-gated speculation helper and hook into qwen35_forward_speculative
    source = replace_once(
        source,
        "    uint32_t k = qwen35_propose_draft(s, token_id, pos, batch_toks + 1, max_k);\n"
        "    if (k == 0)\n"
        "    {\n"
        "        return qwen35_forward_token(s, token_id, pos, out_logits);\n"
        "    }",
        "    int draft_kind = 0;\n"
        "    uint32_t k = 0;\n"
        "    if (s->spec_gate)\n"
        "    {\n"
        "        uint32_t start = s->history_valid_from;\n"
        "        if (pos > start && pos + 1u < s->max_ctx)\n"
        "        {\n"
        "            uint32_t avail_ctx = s->max_ctx - (pos + 1u);\n"
        "            uint32_t lim_k = (max_k < avail_ctx) ? max_k : avail_ctx;\n"
        "            const int32_t *hist = s->token_history;\n"
        "            int32_t prev_tok = hist[pos - 1u];\n"
        "            if (s->cart->config.vocab_size == 248320u && token_id == 248068 &&\n"
        "                !spec_fail_has(s, prev_tok, token_id, 271))\n"
        "            {\n"
        "                if (k < lim_k) batch_toks[1u + k++] = 271;\n"
        "                if (k < lim_k) batch_toks[1u + k++] = 248069;\n"
        "                if (k < lim_k) batch_toks[1u + k++] = 271;\n"
        "                draft_kind = 1;\n"
        "            }\n"
        "            else if (s->spec_cooldown > 0u)\n"
        "            {\n"
        "                s->spec_cooldown--;\n"
        "                s->stat_spec_gate_skips++;\n"
        "            }\n"
        "            else\n"
        "            {\n"
        "                for (uint32_t L = 4u; L >= 3u && k == 0u; --L)\n"
        "                {\n"
        "                    if (pos - start < L) continue;\n"
        "                    uint32_t m_min = start + L - 1u;\n"
        "                    for (uint32_t m = pos - 1u; m >= m_min; --m)\n"
        "                    {\n"
        "                        int match = 1;\n"
        "                        for (uint32_t d = 0; d < L; ++d)\n"
        "                        {\n"
        "                            if (hist[m - d] != hist[pos - d]) { match = 0; break; }\n"
        "                        }\n"
        "                        if (match && (pos - m) >= 2u)\n"
        "                        {\n"
        "                            int32_t cand0 = hist[m + 1u];\n"
        "                            if (!spec_fail_has(s, prev_tok, token_id, cand0))\n"
        "                            {\n"
        "                                uint32_t avail = pos - m;\n"
        "                                uint32_t take = (avail < lim_k) ? avail : lim_k;\n"
        "                                for (uint32_t j = 0; j < take; ++j)\n"
        "                                    batch_toks[1u + j] = hist[m + 1u + j];\n"
        "                                k = take;\n"
        "                                draft_kind = 2;\n"
        "                                break;\n"
        "                            }\n"
        "                        }\n"
        "                        if (m == m_min) break;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    else\n"
        "    {\n"
        "        k = qwen35_propose_draft(s, token_id, pos, batch_toks + 1, max_k);\n"
        "    }\n"
        "    if (k == 0)\n"
        "    {\n"
        "        return qwen35_forward_token(s, token_id, pos, out_logits);\n"
        "    }",
    )

    source = replace_once(
        source,
        "    s->stat_accepted += m;\n"
        "    s->spec_start_pos = pos + 1u;",
        "    if (s->spec_gate && draft_kind == 2)\n"
        "    {\n"
        "        if (m == 0u)\n"
        "        {\n"
        "            s->spec_consec_misses++;\n"
        "            s->spec_cooldown = (s->spec_consec_misses >= 4u) ? 16u : (1u << s->spec_consec_misses);\n"
        "        }\n"
        "        else if (m < 2u && k >= 2u)\n"
        "        {\n"
        "            s->spec_consec_misses++;\n"
        "            s->spec_cooldown = (s->spec_consec_misses >= 4u) ? 8u : (1u << (s->spec_consec_misses - 1u));\n"
        "        }\n"
        "        else\n"
        "        {\n"
        "            s->spec_consec_misses = 0u;\n"
        "            s->spec_cooldown = 0u;\n"
        "        }\n"
        "    }\n"
        "    s->stat_accepted += m;\n"
        "    s->spec_start_pos = pos + 1u;",
    )
    return source


def run(command: list[str], log: Path) -> None:
    print("Building " + log.stem, flush=True)
    result = subprocess.run(command, cwd=ENGINE, capture_output=True, text=True)
    log.write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("Build failed: " + str(log) + "\n" + result.stderr[-6000:])
    if result.stderr.strip():
        print(result.stderr, end="")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=HERE / "build")
    parser.add_argument("--cc", default="gcc")
    parser.add_argument("--sanitize", action="store_true", help="Build test binary with ASan and UBSan")
    args = parser.parse_args()

    for name, expected in EXPECTED.items():
        if digest(ROOT / name) != expected:
            raise RuntimeError("Working baseline changed: " + name)

    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)

    frozen = build / "liblila_asi_working.so"
    if not frozen.exists():
        shutil.copy2(ROOT / "engine/asi/liblila_asi.so", frozen)
    if digest(frozen) != EXPECTED["engine/asi/liblila_asi.so"]:
        raise RuntimeError("Frozen baseline changed")

    arch = build / "asi_arch.c"
    arch.write_text(patched_arch((ENGINE / "asi/asi_arch.c").read_text()))

    includes = ["-I", str(ENGINE / "runtime"), "-I", str(ENGINE / "asi"),
                "-I", str(HERE / "include"), "-I", str(HERE / "src")]
    isa = ["-march=native"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        isa += ["-mavx2", "-mfma", "-mf16c"]
    flags = ["-O3", *isa, "-Wall", "-Wextra", "-std=c11", "-pthread", "-fPIC", *includes]

    obj = build / "lm_head_candidate.o"
    run([args.cc, *flags, "-Wno-unknown-pragmas", "-c", str(HERE / "src/lm_head_candidate.c"), "-o", str(obj)],
        build / "candidate_object.log")

    archive = build / "liblila_lm_head_candidate.a"
    run(["ar", "rcs", str(archive), str(obj)], build / "candidate_static.log")

    candidate = build / "liblila_asi_candidate.so"
    command = [
        args.cc, *flags, "-fopenmp", "-shared", "-D_GNU_SOURCE",
        str(ENGINE / "asi/asi_v2.c"), str(arch), str(ENGINE / "asi/lila_asi.c"),
        str(archive), "-lm", "-lpthread", "-fopenmp", "-Wl,-z,noexecstack",
        "-o", str(candidate),
    ]
    run(command, build / "candidate_build.log")

    test_flags = list(flags)
    if args.sanitize:
        test_flags = [f for f in flags if f != "-O3"] + [
            "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"
        ]
    test_bin = build / "test_lm_head_candidate"
    run([
        args.cc, *test_flags, "-D_GNU_SOURCE",
        str(HERE / "tests/test_lm_head_candidate.c"),
        str(HERE / "src/lm_head_candidate.c"),
        str(ENGINE / "asi/asi_v2.c"),
        str(ENGINE / "asi/lila_asi.c"),
        str(arch),
        "-lm", "-lpthread", "-fopenmp", "-o", str(test_bin),
    ], build / "test_build.log")

    inputs = [p for folder in (ENGINE / "asi", ENGINE / "runtime") for p in folder.glob("*.h")]
    inputs += [ENGINE / "asi/asi_v2.c", ENGINE / "asi/asi_arch.c", ENGINE / "asi/lila_asi.c",
               *HERE.glob("*.py"), *HERE.glob("src/*"), *HERE.glob("include/*"), *HERE.glob("tests/*")]
    manifest = {
        "experiment": "E03: Two-stage coarse-to-fine full-vocabulary lm_head + confidence-gated speculation",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "compiler": subprocess.check_output([args.cc, "--version"], text=True).splitlines()[0],
        "compile_command": command,
        "working_fingerprints": EXPECTED,
        "sources": {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(inputs)) if p.is_file()},
        "generated_arch_sha256": digest(arch),
        "artifacts": {p.name: {"path": str(p), "sha256": digest(p)}
                      for p in (candidate, frozen, archive, test_bin)},
        "sanitizer_tests": args.sanitize,
    }
    (build / "candidate_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Isolated E03 candidate: " + str(candidate), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
