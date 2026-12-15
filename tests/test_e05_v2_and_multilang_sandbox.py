"""Verification tests for E05 v2 (live 54+ tools, auto-discovery, optional args,
enum choices, unbounded multi-line/escaped/UTF-8 strings) and multi-language M3 sandbox."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from src.core.asi_backend import AsiRuntime
from src.harness.extended_tools import register_extended_tools
from src.harness.isolation import list_available_sandbox_languages
from src.harness.system_tools import register_all_system_tools
from src.harness.tools import Tool, ToolArg, ToolResult, get_registry


CANDIDATE_SO = Path(__file__).resolve().parents[1] / "engine" / "asi" / "liblila_asi_candidate.so"
CART_PATH = Path("/tmp/qwen35_0.8b.asi")


def _walk_text_through_e05(tc: unittest.TestCase, rt: AsiRuntime, text: str) -> int:
    """Encode `text` with real Qwen3.5 BPE + accept_token through `rt._e05_grammar`."""
    g = rt._e05_grammar
    tc.assertIsNotNone(g)
    rt._lib.asi_grammar_reset(g)

    tok_ids = rt.tokenizer.encode(text)
    tc.assertTrue(len(tok_ids) > 0, f"Tokenizer produced 0 tokens for {text!r}")

    steps = 0
    for tid in tok_ids:
        rc = rt._lib.asi_grammar_accept_token(g, int(tid))
        if rc != 0:
            raw_piece = rt.tokenizer.decode([tid])
            for ch in raw_piece:
                sub_ids = rt.tokenizer.encode(ch)
                for sid in sub_ids:
                    tc.assertEqual(
                        rt._lib.asi_grammar_accept_token(g, int(sid)),
                        0,
                        f"Failed accepting sub-token {sid} ({ch!r}) in {text!r}",
                    )
                    steps += 1
        else:
            steps += 1
    tc.assertEqual(
        rt._lib.asi_grammar_is_complete(g),
        1,
        f"Grammar did not reach accepting state for: {text!r}",
    )
    return steps


class TestE05V2AndMultilangSandbox(unittest.TestCase):
    def test_e05_v2_live_boot_all_54_tools_and_dynamic_auto_pickup(self) -> None:
        self.assertTrue(CANDIDATE_SO.is_file(), f"Missing {CANDIDATE_SO}")
        self.assertTrue(CART_PATH.is_file(), f"Missing {CART_PATH}")

        prev_lib = os.environ.get("LILA_ASI_LIB")
        prev_dis = os.environ.get("LILA_ASI_DISABLE_E05")
        os.environ["LILA_ASI_LIB"] = str(CANDIDATE_SO)
        os.environ.pop("LILA_ASI_DISABLE_E05", None)
        try:
            reg = get_registry()
            if not reg.get("file_read"):
                register_all_system_tools()
            if not reg.get("wifi_scan"):
                register_extended_tools()
            initial_tools = reg.all()
            self.assertGreaterEqual(len(initial_tools), 54)

            names = sorted(t.name for t in initial_tools)
            self.assertIn("web_search", names[32:])
            self.assertIn("web_fetch", names[32:])
            self.assertIn("task_create", names[32:])
            self.assertIn("wifi_scan", names[32:])
            self.assertIn("usb_list", names[32:])

            rt = AsiRuntime(str(CART_PATH), n_ctx=512, n_threads=2, lib_path=str(CANDIDATE_SO))
            try:
                self.assertTrue(rt._supports_e05)
                ready = rt._ensure_e05_grammar_locked()
                self.assertTrue(ready, "E05 failed to boot on live ToolRegistry!")
                self.assertIsNotNone(rt._e05_grammar)
                self.assertEqual(len(rt._e05_tool_sig), len(initial_tools))

                # 1. Tools past #32 (web_search, wifi_scan) work cleanly
                _walk_text_through_e05(
                    self,
                    rt,
                    '<tool_call>\n{"name": "web_search", "arguments": {"query": "ASI grammar sparse head"}}\n</tool_call>',
                )
                _walk_text_through_e05(
                    self,
                    rt,
                    '<tool_call>\n{"name": "wifi_scan", "arguments": {}}\n</tool_call>',
                )

                # 2. Optional arguments can be omitted or selectively included (computer_act has 10 optional args)
                _walk_text_through_e05(
                    self,
                    rt,
                    '<tool_call>\n{"name": "computer_act", "arguments": {"action_kind": "click", "x": 420, "y": 300}}\n</tool_call>',
                )
                _walk_text_through_e05(
                    self,
                    rt,
                    '<tool_call>\n{"name": "computer_act", "arguments": {"action_kind": "key_combo", "keys": "ctrl+s"}}\n</tool_call>',
                )

                # 3. Unbounded multi-line Python code (>220 chars, quotes, newlines, UTF-8) in sandbox_run
                multiline_py = (
                    '<tool_call>\n{"name": "sandbox_run", "arguments": {'
                    '"code": "import math\\n\\ndef solve(xs):\\n    \\"\\"\\"Compute UTF-8 \\u03b1/\\u03b2 sum.\\"\\"\\"\\n'
                    '    total = sum(x * 2 for x in xs)\\n    print(f\\"result={total}\\")\\n    return total\\n", '
                    '"language": "python", '
                    '"test_code": "assert solve([1, 2, 3]) == 12\\n"'
                    '}}\n</tool_call>'
                )
                self.assertGreater(len(multiline_py), 220)
                _walk_text_through_e05(self, rt, multiline_py)

                # 4. compose_workflow and delegate_subtasks with nested escaped JSON strings
                workflow_call = (
                    '<tool_call>\n{"name": "compose_workflow", "arguments": {'
                    '"workflow_json": "{\\"workflow_id\\": \\"w1\\", \\"steps\\": [{\\"id\\": \\"s1\\", \\"tool\\": \\"current_time\\"}]}"}}\n</tool_call>'
                )
                _walk_text_through_e05(self, rt, workflow_call)
                subtask_call = (
                    '<tool_call>\n{"name": "delegate_subtasks", "arguments": {'
                    '"tasks_json": "[{\\"task_id\\": \\"t1\\", \\"role\\": \\"auditor\\", \\"objective\\": \\"check status\\"}]"}}\n</tool_call>'
                )
                _walk_text_through_e05(self, rt, subtask_call)

                # 5. Dynamic 55th tool registration auto-refreshes E05 signature & DFA
                old_sig = rt._e05_tool_sig
                reg.register(
                    Tool(
                        name="zzz_dynamic_synthesized_tool",
                        description="Dynamically synthesized M10 capability tool",
                        args=[
                            ToolArg("script", "string", "Multi-line script", required=True),
                            ToolArg("mode", "string", "Execution mode", required=False, choices=["fast", "strict"]),
                        ],
                        execute=lambda script, mode="fast": ToolResult(True, script),
                        category="custom",
                    )
                )
                try:
                    self.assertTrue(rt._ensure_e05_grammar_locked())
                    self.assertNotEqual(rt._e05_tool_sig, old_sig)
                    self.assertTrue(any(t_name == "zzz_dynamic_synthesized_tool" for t_name, _ in rt._e05_tool_sig))

                    _walk_text_through_e05(
                        self,
                        rt,
                        '<tool_call>\n{"name": "zzz_dynamic_synthesized_tool", "arguments": {"script": "echo \\"dynamic ok\\"\\n"}}\n</tool_call>',
                    )
                    _walk_text_through_e05(
                        self,
                        rt,
                        '<tool_call>\n{"name": "zzz_dynamic_synthesized_tool", "arguments": {"script": "x=1", "mode": "strict"}}\n</tool_call>',
                    )
                finally:
                    reg._tools.pop("zzz_dynamic_synthesized_tool", None)
            finally:
                rt.close()
        finally:
            if prev_lib is None:
                os.environ.pop("LILA_ASI_LIB", None)
            else:
                os.environ["LILA_ASI_LIB"] = prev_lib
            if prev_dis is not None:
                os.environ["LILA_ASI_DISABLE_E05"] = prev_dis

    def test_multilang_m3_sandbox_all_installed_runtimes(self) -> None:
        avail = list_available_sandbox_languages()
        for expected in ("python", "bash", "sh", "c", "cpp", "perl", "awk", "sql"):
            self.assertIn(expected, avail, f"Expected language {expected} to be available on host (found: {avail})")

        reg = get_registry()
        if not reg.get("file_read"):
            register_all_system_tools()
        sandbox_tool = reg.get("sandbox_run")
        self.assertIsNotNone(sandbox_tool)

        # 1. Python
        res_py = sandbox_tool.execute(
            code="def hyp(a, b):\n    return (a*a + b*b) ** 0.5\n",
            language="python",
            test_code="assert hyp(3, 4) == 5.0\nprint('PY_OK')",
        )
        self.assertTrue(res_py.success, res_py.error)
        self.assertIn("PY_OK", res_py.output)
        self.assertEqual(res_py.data["backend_used"], "linux-namespaces")

        # 2. C (compiled with gcc inside M3 namespace sandbox with /tmp tmpfs)
        res_c = sandbox_tool.execute(
            code=(
                "#include <stdio.h>\n"
                "#include <math.h>\n"
                "int main(void) {\n"
                "    printf(\"C_OK:%d\\n\", (int)sqrt(144.0));\n"
                "    return 0;\n"
                "}\n"
            ),
            language="c",
        )
        self.assertTrue(res_c.success, f"{res_c.error}\n{res_c.output}")
        self.assertIn("C_OK:12", res_c.output)

        # 3. C++17 (compiled with g++ inside M3 namespace sandbox)
        res_cpp = sandbox_tool.execute(
            code=(
                "#include <iostream>\n"
                "#include <vector>\n"
                "#include <numeric>\n"
                "int main() {\n"
                "    std::vector<int> v = {10, 20, 30, 40};\n"
                "    std::cout << \"CPP_OK:\" << std::accumulate(v.begin(), v.end(), 0) << std::endl;\n"
                "    return 0;\n"
                "}\n"
            ),
            language="cpp",
        )
        self.assertTrue(res_cpp.success, f"{res_cpp.error}\n{res_cpp.output}")
        self.assertIn("CPP_OK:100", res_cpp.output)

        # 4. Bash
        res_bash = sandbox_tool.execute(
            code="arr=(3 6 9)\nsum=$(( arr[0] + arr[1] + arr[2] ))\necho \"BASH_OK:$sum\"\n",
            language="bash",
        )
        self.assertTrue(res_bash.success, res_bash.error)
        self.assertIn("BASH_OK:18", res_bash.output)

        # 5. POSIX sh
        res_sh = sandbox_tool.execute(
            code="echo \"SH_OK:$((7 * 8))\"\n",
            language="sh",
        )
        self.assertTrue(res_sh.success, res_sh.error)
        self.assertIn("SH_OK:56", res_sh.output)

        # 6. Perl
        res_pl = sandbox_tool.execute(
            code="my $s = 0; $s += $_ for (1..10); print \"PERL_OK:$s\\n\";\n",
            language="perl",
        )
        self.assertTrue(res_pl.success, res_pl.error)
        self.assertIn("PERL_OK:55", res_pl.output)

        # 7. AWK
        res_awk = sandbox_tool.execute(
            code="{ sum += $2 } END { print \"AWK_OK:\" sum }",
            language="awk",
            test_code="a 15\nb 25\nc 35\n",
        )
        self.assertTrue(res_awk.success, res_awk.error)
        self.assertIn("AWK_OK:75", res_awk.output)

        # 8. SQL (in-memory SQLite inside M3 sandbox)
        res_sql = sandbox_tool.execute(
            code=(
                "CREATE TABLE items(name TEXT, qty INT);\n"
                "INSERT INTO items VALUES ('bolt', 12), ('nut', 30);\n"
                "SELECT name, qty FROM items WHERE qty > 20;"
            ),
            language="sql",
        )
        self.assertTrue(res_sql.success, res_sql.error)
        self.assertIn("nut\t30", res_sql.output)

        # 9. Unsupported language fails closed with clear message
        res_bad = sandbox_tool.execute(code="print(1)", language="cobol99")
        self.assertFalse(res_bad.success)
        self.assertIn("Unsupported sandbox language", res_bad.error or "")

        # 10. Supported language whose runtime is not installed fails closed with available runtimes list
        if "rust" not in avail:
            res_missing = sandbox_tool.execute(code="fn main() {}", language="rust")
            self.assertFalse(res_missing.success)
            self.assertIn("not installed on this host", res_missing.error or "")
            self.assertIn("Currently available sandbox runtimes:", res_missing.error or "")


if __name__ == "__main__":
    unittest.main()
