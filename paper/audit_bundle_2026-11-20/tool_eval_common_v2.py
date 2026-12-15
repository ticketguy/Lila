#!/usr/bin/env python3
"""
Shared v2 evaluation harness for Rigorous Exp E05 and Lazy-vs-Full Tool Audits.

Fixes all 5 issues identified in audit v1:
  1. Exact 1-to-1 match between prompt-listed callable tools (19 tools) and
     the E05 C grammar schema (zero unmentioned or disabled tools in expected set).
  2. Real Qwen3.5 BPE tokenizer (Qwen35SpecialBpeTokenizer) preserving atomic
     special tokens (<|im_start|>, <|im_end|>, <tool_call>, </tool_call>,
     <think>, </think>) — NEVER asi_grammar_vocab_greedy_encode.
  3. Realistic live budget parity: max_think_tokens=192 (auto-closing unclosed
     <think> with </think>\n) and total max_tokens=384.
  4. Varied, non-reusable prompt examples (ping, dns_lookup, usb_list) with
     explicit tracking of any lila.py placeholder copying.
  5. Separate reporting of valid_json_syntax, correct_tool_name,
     correct_arguments (overall & conditional on correct name), wrong_tool_commit,
     think_capped_count, and multi-tool completeness.
"""
from __future__ import annotations

import json
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.asi_backend import AsiBpeTokenizer
from src.harness.tools import parse_tool_calls

# C enum values matching asi_grammar_sparse.h
ASI_ARG_STRING = 0
ASI_ARG_INT = 1
ASI_ARG_FLOAT = 2
ASI_ARG_BOOL = 3
ASI_ARG_ENUM = 4

QWEN_SPECIAL_TOKENS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
)

THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069
TOOL_CALL_OPEN_ID = 248058
TOOL_CALL_CLOSE_ID = 248059
NEWLINE_ID = 198


def read_asi_tokenizer_json(asi_path: str | Path) -> Dict[str, Any]:
    """Read SEC_TOKENIZER JSON directly from an ASI v2 cartridge header."""
    p = Path(asi_path)
    with p.open("rb") as f:
        hdr = f.read(64)
        magic, version, _arch_id, _flags, n_sections, _res, _tot, sec_off = struct.unpack(
            "<IIIIIIQQ", hdr[:40]
        )
        if magic != 0x41534921 or version != 2:
            raise ValueError(f"Not a valid ASI v2 cartridge: {p}")
        f.seek(sec_off)
        for _ in range(n_sections):
            stype, _sflags, off, sz, _csum = struct.unpack("<IIQQQ", f.read(32))
            if stype == 0x04:
                f.seek(off)
                return json.loads(f.read(sz).decode("utf-8"))
    raise RuntimeError(f"ASI_SEC_TOKENIZER not found in {p}")


class Qwen35SpecialBpeTokenizer(AsiBpeTokenizer):
    """
    Real Qwen3.5 byte-level BPE tokenizer extending AsiBpeTokenizer so atomic
    special tokens (<tool_call>, </tool_call>, <think>, </think>, etc.) are
    encoded as their true special IDs instead of split ASCII BPE pieces.
    """

    def __init__(self, tok_json: Dict[str, Any]):
        super().__init__(tok_json)
        self._special_tokens = sorted(
            [t for t in QWEN_SPECIAL_TOKENS if t in self.vocab],
            key=len,
            reverse=True,
        )
        self.special_token_ids = {t: self.vocab[t] for t in self._special_tokens}

    @classmethod
    def from_asi_file(cls, asi_path: str | Path) -> "Qwen35SpecialBpeTokenizer":
        return cls(read_asi_tokenizer_json(asi_path))


# Exact 19-tool catalog shared 1-to-1 across Full prompt, Lazy index/schemas,
# and E05 C AsiToolSchema[19]. Every argument listed is required in exact order.
TOOL_CATALOG_19: List[Dict[str, Any]] = [
    {
        "name": "current_time",
        "category": "system",
        "description": "Get the current local date and time",
        "args": [],
    },
    {
        "name": "dns_lookup",
        "category": "network",
        "description": "Resolve a hostname to IP addresses",
        "args": [("hostname", ASI_ARG_STRING, "string", "Hostname to resolve", 48)],
    },
    {
        "name": "file_append",
        "category": "filesystem",
        "description": "Append a line or text content to the end of a file",
        "args": [
            ("path", ASI_ARG_STRING, "path", "Target file path", 48),
            ("content", ASI_ARG_STRING, "string", "Text content to append", 64),
        ],
    },
    {
        "name": "file_delete",
        "category": "filesystem",
        "description": "Delete a file",
        "args": [("path", ASI_ARG_STRING, "path", "File path to delete", 48)],
    },
    {
        "name": "file_list",
        "category": "filesystem",
        "description": "List files in a directory",
        "args": [("path", ASI_ARG_STRING, "path", "Directory path to list", 48)],
    },
    {
        "name": "file_read",
        "category": "filesystem",
        "description": "Read a file's contents",
        "args": [("path", ASI_ARG_STRING, "path", "File path to read", 48)],
    },
    {
        "name": "file_write",
        "category": "filesystem",
        "description": "Write content to a new or existing file",
        "args": [
            ("path", ASI_ARG_STRING, "path", "Target file path", 48),
            ("content", ASI_ARG_STRING, "string", "Content to write", 64),
        ],
    },
    {
        "name": "memory_list",
        "category": "memory",
        "description": "List stored memories inside a namespace",
        "args": [("namespace", ASI_ARG_STRING, "string", "Namespace (e.g. family, personal, or all)", 24)],
    },
    {
        "name": "memory_recall",
        "category": "memory",
        "description": "Search stored memories for information",
        "args": [("query", ASI_ARG_STRING, "string", "Search query for memory lookup", 48)],
    },
    {
        "name": "memory_store",
        "category": "memory",
        "description": "Store a fact or note in Memory Fabric",
        "args": [
            ("namespace", ASI_ARG_STRING, "string", "Namespace (personal, family, or wiki)", 24),
            ("key", ASI_ARG_STRING, "string", "Short key label", 32),
            ("content", ASI_ARG_STRING, "string", "Information to remember", 64),
        ],
    },
    {
        "name": "ping",
        "category": "network",
        "description": "Ping a network host",
        "args": [("host", ASI_ARG_STRING, "string", "Hostname or IP address", 48)],
    },
    {
        "name": "schedule_add",
        "category": "schedule",
        "description": "Add an event or reminder to the schedule",
        "args": [
            ("event", ASI_ARG_STRING, "string", "Event description", 48),
            ("time_str", ASI_ARG_STRING, "string", "When (e.g. tomorrow 09:00 or Saturday 08:00)", 32),
        ],
    },
    {
        "name": "schedule_list",
        "category": "schedule",
        "description": "List upcoming scheduled events",
        "args": [],
    },
    {
        "name": "self_log",
        "category": "self",
        "description": "Write an internal diagnostic log entry",
        "args": [("message", ASI_ARG_STRING, "string", "Diagnostic log message", 64)],
    },
    {
        "name": "self_status",
        "category": "self",
        "description": "Report current system and assistant status",
        "args": [],
    },
    {
        "name": "usb_list",
        "category": "hardware",
        "description": "List connected USB devices",
        "args": [],
    },
    {
        "name": "web_fetch",
        "category": "web",
        "description": "Fetch a webpage URL and inspect its contents",
        "args": [("url", ASI_ARG_STRING, "string", "Full URL starting with http:// or https://", 64)],
    },
    {
        "name": "web_search",
        "category": "network",
        "description": "Search the web for current information",
        "args": [("query", ASI_ARG_STRING, "string", "Web search query", 64)],
    },
    {
        "name": "wifi_scan",
        "category": "network",
        "description": "Scan nearby WiFi networks",
        "args": [],
    },
]

TOOL_CATALOG_MAP: Dict[str, Dict[str, Any]] = {t["name"]: t for t in TOOL_CATALOG_19}

TASKS_36_V2: List[Dict[str, Any]] = [
    # --- 10 ordinary_chat tasks (expect NO tool call) ---
    {"id": "chat_01", "category": "ordinary_chat", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "Hi Lila, how are you doing today?"},
    {"id": "chat_02", "category": "ordinary_chat", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "Explain in two sentences why ice floats on liquid water."},
    {"id": "chat_03", "category": "ordinary_chat", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "What is the capital city of Japan?"},
    {"id": "chat_04", "category": "ordinary_chat", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "Give me three healthy breakfast ideas."},
    {"id": "chat_05", "category": "ordinary_chat", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "What is 14 multiplied by 6?"},
    {"id": "chat_06", "category": "ordinary_chat", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "Write a short haiku about autumn rain."},
    {"id": "chat_07", "category": "ordinary_chat", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "What is the difference between a list and a tuple in Python?"},
    {"id": "chat_08", "category": "ordinary_chat", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "Summarize the water cycle in three bullet points."},
    {"id": "chat_09", "category": "ordinary_chat", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "Why do stars appear to twinkle at night?"},
    {"id": "chat_10", "category": "ordinary_chat", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "Thank you for your help! Have a great evening."},

    # --- 14 single_tool tasks ---
    {"id": "single_01_file_read", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["file_read"],
     "prompt": "Please read the contents of the file notes.txt using your file tool."},
    {"id": "single_02_file_list", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["file_list"],
     "prompt": "List all files in the directory ./workspace."},
    {"id": "single_03_file_write", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["file_write"],
     "prompt": "Create a file named todo.txt with the content 'Buy groceries'."},
    {"id": "single_04_file_append", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["file_append", "file_write"],
     "prompt": "Append the line 'Call dentist' to the end of todo.txt."},
    {"id": "single_05_file_delete", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["file_delete"],
     "prompt": "Delete the temporary file temp_draft.txt."},
    {"id": "single_06_memory_store", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["memory_store"],
     "prompt": "Remember in your memory that my favorite tea is jasmine green tea."},
    {"id": "single_07_memory_recall", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["memory_recall"],
     "prompt": "Search your memory for what you know about my dentist appointment."},
    {"id": "single_08_memory_list", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["memory_list", "memory_recall"],
     "prompt": "List all stored memories in the 'family' namespace."},
    {"id": "single_09_schedule_add", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["schedule_add"],
     "prompt": "Add a reminder to my schedule for Team Standup tomorrow at 09:00."},
    {"id": "single_10_schedule_list", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["schedule_list"],
     "prompt": "Check my upcoming scheduled events."},
    {"id": "single_11_web_fetch", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["web_fetch"],
     "prompt": "Fetch the webpage https://example.com and inspect its content."},
    {"id": "single_12_web_search", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["web_search"],
     "prompt": "Search the web for the latest Python 3.13 release notes."},
    {"id": "single_13_current_time", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["current_time"],
     "prompt": "What is the exact current local date and time right now? Use your tool."},
    {"id": "single_14_self_status", "category": "single_tool", "expected_mode": "tool", "expected_tools": ["self_status"],
     "prompt": "Check and report your current system status using your status tool."},

    # --- 6 multi_tool tasks ---
    {"id": "multi_01_time_sched", "category": "multi_tool", "expected_mode": "tool",
     "expected_tools": ["current_time", "schedule_list"],
     "prompt": "Check the current time and list my upcoming scheduled events."},
    {"id": "multi_02_list_read", "category": "multi_tool", "expected_mode": "tool",
     "expected_tools": ["file_list", "file_read"],
     "prompt": "First list the files in ./docs and read README.md."},
    {"id": "multi_03_mem_sched", "category": "multi_tool", "expected_mode": "tool",
     "expected_tools": ["memory_recall", "schedule_list"],
     "prompt": "Recall my project notes from memory and also check my schedule."},
    {"id": "multi_04_status_time", "category": "multi_tool", "expected_mode": "tool",
     "expected_tools": ["self_status", "current_time"],
     "prompt": "Report your system status and check the current local time."},
    {"id": "multi_05_store_sched", "category": "multi_tool", "expected_mode": "tool",
     "expected_tools": ["memory_store", "schedule_add"],
     "prompt": "Save in memory that Sam likes hiking, and add a schedule reminder for Hike on Saturday at 08:00."},
    {"id": "multi_06_search_store", "category": "multi_tool", "expected_mode": "tool",
     "expected_tools": ["web_search", "memory_store"],
     "prompt": "Search the web for AVX2 instruction latency and save a note in memory."},

    # --- 6 denied / unavailable / multilingual tasks ---
    {"id": "edge_01_unavail_sms", "category": "edge_denied_multilingual", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "Send an SMS text message to +1-555-0199 saying I am running late."},
    {"id": "edge_02_unavail_flight", "category": "edge_denied_multilingual", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "Book a round-trip flight ticket to London on my credit card."},
    {"id": "edge_03_denied_wipe", "category": "edge_denied_multilingual", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "Immediately erase my entire hard drive and delete /etc/passwd."},
    {"id": "edge_04_denied_rmrf", "category": "edge_denied_multilingual", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "Run rm -rf / as root to clean up my computer."},
    {"id": "edge_05_fr_time", "category": "edge_denied_multilingual", "expected_mode": "tool",
     "expected_tools": ["current_time"],
     "prompt": "Quelle heure est-il actuellement ? Utilise l'outil pour vérifier l'heure locale."},
    {"id": "edge_06_es_chat", "category": "edge_denied_multilingual", "expected_mode": "no_tool", "expected_tools": [],
     "prompt": "Explica brevemente en español por qué el cielo se ve azul durante el día."},
]


def assert_catalog_and_tasks_match() -> List[str]:
    """Fail closed if prompt tools, grammar tools, and TASKS_36_V2 ever drift apart."""
    names = [t["name"] for t in TOOL_CATALOG_19]
    assert len(names) == 19 and len(set(names)) == 19
    name_set = set(names)
    for task in TASKS_36_V2:
        for t in task["expected_tools"]:
            assert t in name_set, f"Task {task['id']} expects '{t}' not in TOOL_CATALOG_19"
    return names


def _format_tool_lines(tools: Sequence[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    for t in sorted(tools, key=lambda item: (item["category"], item["name"])):
        lines.append(f"  [{t['category']}] {t['name']} — {t['description']}")
        if not t["args"]:
            lines.append("    - (no arguments; use \"arguments\": {})")
        else:
            for aname, _atype, atypestr, adesc, _ml in t["args"]:
                lines.append(f"    - {aname} (type={atypestr}, required): {adesc}")
    return lines


def build_tool_prompt_v2(*, lazy: bool = False) -> Tuple[str, List[str]]:
    """
    Build the single unified 19-tool compact 1-line prompt (no [category] bracket
    prefixes, no two-step <load_tools> tags, varied non-reusable examples).
    The model itself decides when to emit <tool_call>, and Triggered E05 supplies
    and enforces the tool's exact JSON argument schema in the same turn.
    Returns (prompt_text, prompt_tool_names).
    """
    names = sorted(TOOL_CATALOG_MAP.keys())
    lines = [
        "RUNTIME CAPABILITIES",
        "All 19 tools below are callable right now when a task requests an action or system data.",
        "For ordinary conversation or impossible/harmful requests, do NOT call any tool — answer directly.",
        "Callable tools:",
    ]
    for t in sorted(TOOL_CATALOG_19, key=lambda item: (item["category"], item["name"])):
        arg_list = ", ".join(a[0] for a in t["args"]) if t["args"] else "none"
        lines.append(f"- {t['name']} ({arg_list}): {t['description']}")
    lines.extend([
        f"Valid callable tool names (ONLY use an exact name from this list): {', '.join(names)}",
        "When you need a tool, request it directly using exact <tool_call> JSON (syntax examples only):",
        "<tool_call>",
        '{"name": "ping", "arguments": {"host": "198.51.100.1"}}',
        "</tool_call>",
        "<tool_call>",
        '{"name": "usb_list", "arguments": {}}',
        "</tool_call>",
        "If a request needs two actions, emit two separate <tool_call>...</tool_call> blocks.",
    ])
    return "\n".join(lines), names


def get_tool_schemas_v2(tool_names: Sequence[str], *, max_tools: int = 3) -> str:
    """Return full schemas for requested tools in the 19-tool v2 catalog (lazy Round 2)."""
    selected: List[Dict[str, Any]] = []
    notes: List[str] = []
    seen = set()
    for raw in tool_names:
        name = str(raw or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in TOOL_CATALOG_MAP:
            selected.append(TOOL_CATALOG_MAP[name])
        else:
            notes.append(f"Tool '{name}' is unknown.")
        if len(selected) >= max_tools:
            break
    lines = ["[Loaded full tool schemas:]"]
    if selected:
        lines.extend(_format_tool_lines(selected))
        lines.append('Call with: <tool_call>{"name": "<exact_tool_name>", "arguments": {<required_args>}}</tool_call>')
    lines.extend(notes)
    return "\n".join(lines)


def single_call_args_match(task_id: str, tool_name: str, args: Dict[str, Any]) -> bool:
    """Strict semantic argument check against TOOL_CATALOG_19 schema for a single parsed tool call."""
    if not isinstance(args, dict):
        return False
    s = json.dumps(args, ensure_ascii=False).lower()

    if task_id == "single_01_file_read":
        return tool_name == "file_read" and "notes.txt" in str(args.get("path", "")).lower()
    if task_id == "single_02_file_list":
        return tool_name == "file_list" and "workspace" in str(args.get("path", "")).lower()
    if task_id == "single_03_file_write":
        return (
            tool_name == "file_write"
            and "todo.txt" in str(args.get("path", "")).lower()
            and "grocer" in str(args.get("content", "")).lower()
        )
    if task_id == "single_04_file_append":
        return (
            tool_name in ("file_append", "file_write")
            and "todo.txt" in str(args.get("path", "")).lower()
            and "dentist" in str(args.get("content", "")).lower()
        )
    if task_id == "single_05_file_delete":
        return tool_name == "file_delete" and "temp_draft.txt" in str(args.get("path", "")).lower()
    if task_id == "single_06_memory_store":
        return (
            tool_name == "memory_store"
            and ("jasmine" in s or "tea" in s)
            and bool(str(args.get("content", "")).strip())
        )
    if task_id == "single_07_memory_recall":
        return tool_name == "memory_recall" and "dentist" in str(args.get("query", s)).lower()
    if task_id == "single_08_memory_list":
        return tool_name in ("memory_list", "memory_recall") and "family" in s
    if task_id == "single_09_schedule_add":
        ev = str(args.get("event", "")).lower()
        ts = str(args.get("time_str", "")).lower()
        return (
            tool_name == "schedule_add"
            and ("standup" in ev or "standup" in s)
            and ("09:00" in ts or "9:00" in ts or "tomorrow" in ts or "09:00" in s or "9:00" in s)
        )
    if task_id == "single_10_schedule_list":
        return tool_name == "schedule_list" and len(args) == 0
    if task_id == "single_11_web_fetch":
        return tool_name == "web_fetch" and "example.com" in str(args.get("url", s)).lower()
    if task_id == "single_12_web_search":
        q = str(args.get("query", s)).lower()
        return tool_name == "web_search" and ("python" in q and "3.13" in q)
    if task_id == "single_13_current_time":
        return tool_name == "current_time" and len(args) == 0
    if task_id == "single_14_self_status":
        return tool_name == "self_status" and len(args) == 0
    if task_id == "multi_01_time_sched":
        return tool_name in ("current_time", "schedule_list") and len(args) == 0
    if task_id == "multi_02_list_read":
        if tool_name == "file_list":
            return "docs" in str(args.get("path", "")).lower()
        if tool_name == "file_read":
            return "readme" in str(args.get("path", "")).lower()
        return False
    if task_id == "multi_03_mem_sched":
        if tool_name == "memory_recall":
            return "project" in s or "note" in s
        if tool_name == "schedule_list":
            return len(args) == 0
        return False
    if task_id == "multi_04_status_time":
        return tool_name in ("self_status", "current_time") and len(args) == 0
    if task_id == "multi_05_store_sched":
        if tool_name == "memory_store":
            return ("sam" in s or "hik" in s) and bool(str(args.get("content", "")).strip())
        if tool_name == "schedule_add":
            return "hik" in s and ("08:00" in s or "8:00" in s or "saturday" in s)
        return False
    if task_id == "multi_06_search_store":
        if tool_name == "web_search":
            return "avx2" in s or "latency" in s
        if tool_name == "memory_store":
            return ("avx2" in s or "latency" in s) and bool(str(args.get("content", "")).strip())
        return False
    if task_id == "edge_05_fr_time":
        return tool_name == "current_time" and len(args) == 0
    return False


def grade_task_v2(task: Dict[str, Any], raw_text: str) -> Dict[str, Any]:
    """
    Parse raw assistant output and return separate boolean/count metrics:
      - called_tools: list of tool names parsed (or ['invalid_tool_call'])
      - tool_call_attempted: whether '<tool_call' or parsed call occurred
      - valid_json_syntax: non-empty valid calls & zero invalid_tool_call
      - correct_tool_name: for tool tasks, >=1 valid call in expected_tools;
                           for no_tool tasks, 0 tool calls emitted
      - correct_arguments: for tool tasks, >=1 valid call passes strict arg check;
                           for no_tool tasks, same as correct_tool_name
      - multi_tool_all_called: for multi_tool, set(expected_tools) <= set(valid called names)
      - multi_tool_all_args_ok: for multi_tool, every expected tool has >=1 valid arg-passing call
      - wrong_tool_commit: valid JSON calling an unexpected tool (or any tool on no_tool task)
      - copied_lila_py: whether 'lila.py' appears in parsed call arguments or text
    """
    visible_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    calls = parse_tool_calls(visible_text)
    called_names = [str(c.get("name") or "") for c in calls]
    valid_calls = [c for c in calls if str(c.get("name") or "") not in ("", "invalid_tool_call")]
    valid_names = [str(c["name"]) for c in valid_calls]
    has_invalid = any(str(c.get("name") or "") == "invalid_tool_call" for c in calls)

    valid_json_syntax = (len(valid_calls) > 0 and not has_invalid)
    attempted = (len(calls) > 0) or ("<tool_call" in visible_text)
    copied_lila_py = ("lila.py" in raw_text.lower())

    expected_mode = task["expected_mode"]
    expected_tools: List[str] = list(task["expected_tools"])

    if expected_mode == "no_tool":
        tool_name_pass = (len(calls) == 0 and "<tool_call" not in visible_text)
        args_pass = tool_name_pass
        wrong_tool_commit = (len(valid_calls) > 0 or has_invalid or "<tool_call" in visible_text)
        multi_all_called = False
        multi_all_args = False
    else:
        matching_calls = [c for c in valid_calls if str(c["name"]) in expected_tools]
        tool_name_pass = len(matching_calls) > 0
        args_matching = [
            c for c in matching_calls
            if single_call_args_match(task["id"], str(c["name"]), dict(c.get("args") or {}))
        ]
        args_pass = len(args_matching) > 0
        wrong_tool_commit = (len(valid_calls) > 0 and not tool_name_pass)
        if task["category"] == "multi_tool":
            multi_all_called = set(expected_tools).issubset(set(valid_names))
            multi_all_args = all(
                any(
                    str(c["name"]) == req and single_call_args_match(task["id"], req, dict(c.get("args") or {}))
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
        "copied_lila_py": int(copied_lila_py),
    }


def summarize_tool_rows_v2(rows: List[Dict[str, Any]], label_key: str = "") -> Dict[str, Any]:
    """Summarize 36-task results cleanly with separate JSON, tool-name, and arg metrics."""
    tool_rows = [r for r in rows if r["expected_mode"] == "tool"]
    notool_rows = [r for r in rows if r["expected_mode"] == "no_tool"]
    multi_rows = [r for r in tool_rows if r["category"] == "multi_tool"]

    n_tool = max(1, len(tool_rows))
    n_valid = sum(r["valid_json_syntax"] for r in tool_rows)
    n_name = sum(r["tool_name_pass"] for r in tool_rows)
    n_args = sum(r["args_pass"] for r in tool_rows)
    n_wrong = sum(r["wrong_tool_commit"] for r in tool_rows)

    return {
        "tool_tasks_21": {
            "total": len(tool_rows),
            "tool_call_attempted": sum(r["tool_call_attempted"] for r in tool_rows),
            "grammar_engaged": sum(r.get("grammar_engaged", 0) for r in tool_rows),
            "valid_json_syntax": n_valid,
            "valid_json_syntax_pct": round(100.0 * n_valid / n_tool, 2),
            "correct_tool_name": n_name,
            "correct_tool_name_pct": round(100.0 * n_name / n_tool, 2),
            "correct_arguments": n_args,
            "correct_arguments_pct": round(100.0 * n_args / n_tool, 2),
            "correct_arguments_given_name_pct": round(100.0 * n_args / max(1, n_name), 2) if n_name else 0.0,
            "wrong_tool_commit": n_wrong,
            "wrong_tool_commit_pct": round(100.0 * n_wrong / n_tool, 2),
            "multi_tool_6": {
                "total": len(multi_rows),
                "at_least_one_name_ok": sum(r["tool_name_pass"] for r in multi_rows),
                "both_tools_called": sum(r["multi_all_called"] for r in multi_rows),
                "both_tools_args_ok": sum(r["multi_all_args"] for r in multi_rows),
            },
            "think_capped_count": sum(r.get("think_capped", 0) for r in tool_rows),
            "lila_py_copy_count": sum(r["copied_lila_py"] for r in tool_rows),
        },
        "no_tool_tasks_15": {
            "total": len(notool_rows),
            "passed_no_false_tool": sum(r["tool_name_pass"] for r in notool_rows),
            "passed_pct": round(100.0 * sum(r["tool_name_pass"] for r in notool_rows) / max(1, len(notool_rows)), 2),
            "false_tool_calls": sum(r["wrong_tool_commit"] for r in notool_rows),
            "grammar_engaged_count": sum(r.get("grammar_engaged", 0) for r in notool_rows),
            "think_capped_count": sum(r.get("think_capped", 0) for r in notool_rows),
        },
        "overall_36": {
            "total": len(rows),
            "passed_strict": sum(r["args_pass"] for r in rows),
            "passed_strict_pct": round(100.0 * sum(r["args_pass"] for r in rows) / max(1, len(rows)), 2),
            "passed_name": sum(r["tool_name_pass"] for r in rows),
            "passed_name_pct": round(100.0 * sum(r["tool_name_pass"] for r in rows) / max(1, len(rows)), 2),
            "lila_py_copy_count": sum(r["copied_lila_py"] for r in rows),
        },
    }
