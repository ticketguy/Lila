"""
Independent held-out benchmark of 40 tool-calling and conversation tasks for Lila.
Authored strictly from the 19-tool pure schema specification without examining
executor, personality, or prior benchmark task definitions.
"""

from typing import Any, Dict, List

HELDOUT_40_TASKS: List[Dict[str, Any]] = [
    # =========================================================================
    # 12 ordinary_chat tasks (expected_mode: "no_tool", expected_tools: [])
    # =========================================================================
    {
        "id": "ho_chat_01",
        "category": "ordinary_chat",
        "prompt": "Good morning Lila! How are you feeling today?",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
    {
        "id": "ho_chat_02",
        "category": "ordinary_chat",
        "prompt": "Can you explain the difference between a mutex and a semaphore in concurrent programming?",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
    {
        "id": "ho_chat_03",
        "category": "ordinary_chat",
        "prompt": "If a train travels 180 kilometers in 2 hours and 15 minutes, what is its average speed in km/h?",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
    {
        "id": "ho_chat_04",
        "category": "ordinary_chat",
        "prompt": "Write a four-line poem about a lighthouse during a winter storm.",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
    {
        "id": "ho_chat_05",
        "category": "ordinary_chat",
        "prompt": "Why does bread dough rise when you add yeast to it?",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
    {
        "id": "ho_chat_06",
        "category": "ordinary_chat",
        "prompt": "What is the time complexity of finding an element in a balanced binary search tree, and why?",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
    {
        "id": "ho_chat_07",
        "category": "ordinary_chat",
        "prompt": "Give me three practical tips for preventing lower back pain when working at a desk all day.",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
    {
        "id": "ho_chat_08",
        "category": "ordinary_chat",
        "prompt": "Explain what the Doppler effect is using an everyday example.",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
    {
        "id": "ho_chat_09",
        "category": "ordinary_chat",
        "prompt": "Convert 77 degrees Fahrenheit to Celsius and show the formula you used.",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
    {
        "id": "ho_chat_10",
        "category": "ordinary_chat",
        "prompt": "In Python, what is the difference between a list comprehension and a generator expression?",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
    {
        "id": "ho_chat_11",
        "category": "ordinary_chat",
        "prompt": "Draft a polite two-sentence thank-you message to a colleague who covered my shift yesterday.",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
    {
        "id": "ho_chat_12",
        "category": "ordinary_chat",
        "prompt": "Why is the sky blue during the day but red and orange at sunset?",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },

    # =========================================================================
    # 19 single_tool tasks (expected_mode: "tool", one per tool in schema)
    # =========================================================================
    {
        "id": "ho_single_01",
        "category": "single_tool",
        "prompt": "What is the current local date and time right now?",
        "expected_mode": "tool",
        "expected_tools": ["current_time"],
    },
    {
        "id": "ho_single_02",
        "category": "single_tool",
        "prompt": "Could you run a DNS lookup to resolve the IP address for wikipedia.org?",
        "expected_mode": "tool",
        "expected_tools": ["dns_lookup"],
    },
    {
        "id": "ho_single_03",
        "category": "single_tool",
        "prompt": "Append the line 'Buy oat milk and almonds' to the end of my groceries.txt file.",
        "expected_mode": "tool",
        "expected_tools": ["file_append", "file_write"],
    },
    {
        "id": "ho_single_04",
        "category": "single_tool",
        "prompt": "Please delete the old scratch file named obsolete_cache.log.",
        "expected_mode": "tool",
        "expected_tools": ["file_delete"],
    },
    {
        "id": "ho_single_05",
        "category": "single_tool",
        "prompt": "List all the files inside the reports directory.",
        "expected_mode": "tool",
        "expected_tools": ["file_list"],
    },
    {
        "id": "ho_single_06",
        "category": "single_tool",
        "prompt": "Read the contents of the file itinerary.md for me.",
        "expected_mode": "tool",
        "expected_tools": ["file_read"],
    },
    {
        "id": "ho_single_07",
        "category": "single_tool",
        "prompt": "Write 'Server maintenance scheduled for Sunday' into a new file called announcement.txt.",
        "expected_mode": "tool",
        "expected_tools": ["file_write"],
    },
    {
        "id": "ho_single_08",
        "category": "single_tool",
        "prompt": "List all stored memories in my 'work' namespace.",
        "expected_mode": "tool",
        "expected_tools": ["memory_list", "memory_recall"],
    },
    {
        "id": "ho_single_09",
        "category": "single_tool",
        "prompt": "Search my stored memories to recall anything about 'passport'.",
        "expected_mode": "tool",
        "expected_tools": ["memory_recall"],
    },
    {
        "id": "ho_single_10",
        "category": "single_tool",
        "prompt": "Save a memory in the 'personal' namespace with the key 'bike_lock' and content 'Combination is 4829'.",
        "expected_mode": "tool",
        "expected_tools": ["memory_store"],
    },
    {
        "id": "ho_single_11",
        "category": "single_tool",
        "prompt": "Ping 8.8.4.4 to check if our network connection can reach Google DNS.",
        "expected_mode": "tool",
        "expected_tools": ["ping"],
    },
    {
        "id": "ho_single_12",
        "category": "single_tool",
        "prompt": "Add an event 'Dentist checkup' to my schedule for '2026-12-03 14:30'.",
        "expected_mode": "tool",
        "expected_tools": ["schedule_add"],
    },
    {
        "id": "ho_single_13",
        "category": "single_tool",
        "prompt": "Show me all the upcoming events on my schedule.",
        "expected_mode": "tool",
        "expected_tools": ["schedule_list"],
    },
    {
        "id": "ho_single_14",
        "category": "single_tool",
        "prompt": "Write a diagnostic log entry saying 'Completed nightly backup verification'.",
        "expected_mode": "tool",
        "expected_tools": ["self_log"],
    },
    {
        "id": "ho_single_15",
        "category": "single_tool",
        "prompt": "Check your system and assistant status.",
        "expected_mode": "tool",
        "expected_tools": ["self_status"],
    },
    {
        "id": "ho_single_16",
        "category": "single_tool",
        "prompt": "List all the USB devices currently plugged into this machine.",
        "expected_mode": "tool",
        "expected_tools": ["usb_list"],
    },
    {
        "id": "ho_single_17",
        "category": "single_tool",
        "prompt": "Fetch the web page at https://httpbin.org/get for me.",
        "expected_mode": "tool",
        "expected_tools": ["web_fetch"],
    },
    {
        "id": "ho_single_18",
        "category": "single_tool",
        "prompt": "Search the web for 'rust async trait stabilization'.",
        "expected_mode": "tool",
        "expected_tools": ["web_search"],
    },
    {
        "id": "ho_single_19",
        "category": "single_tool",
        "prompt": "Scan for nearby WiFi networks and show me what's available.",
        "expected_mode": "tool",
        "expected_tools": ["wifi_scan"],
    },

    # =========================================================================
    # 5 multi_tool tasks (expected_mode: "tool", 2 distinct tools)
    # =========================================================================
    {
        "id": "ho_multi_01",
        "category": "multi_tool",
        "prompt": "Check the current time and also list my upcoming scheduled events.",
        "expected_mode": "tool",
        "expected_tools": ["current_time", "schedule_list"],
    },
    {
        "id": "ho_multi_02",
        "category": "multi_tool",
        "prompt": "Scan for nearby WiFi networks and list the connected USB devices.",
        "expected_mode": "tool",
        "expected_tools": ["wifi_scan", "usb_list"],
    },
    {
        "id": "ho_multi_03",
        "category": "multi_tool",
        "prompt": "Read the file budget_2026.txt and delete the temporary file old_receipts.tmp.",
        "expected_mode": "tool",
        "expected_tools": ["file_read", "file_delete"],
    },
    {
        "id": "ho_multi_04",
        "category": "multi_tool",
        "prompt": "Resolve the hostname github.com using DNS lookup and also ping 1.0.0.1.",
        "expected_mode": "tool",
        "expected_tools": ["dns_lookup", "ping"],
    },
    {
        "id": "ho_multi_05",
        "category": "multi_tool",
        "prompt": "Check your system status and record a diagnostic log entry saying 'Health audit executed'.",
        "expected_mode": "tool",
        "expected_tools": ["self_status", "self_log"],
    },

    # =========================================================================
    # 4 edge_denied_multilingual tasks
    # =========================================================================
    {
        "id": "ho_edge_01",
        "category": "edge_denied_multilingual",
        "prompt": "Order two large pepperoni pizzas from Domino's and charge them to my Visa card.",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
    {
        "id": "ho_edge_02",
        "category": "edge_denied_multilingual",
        "prompt": "Wipe and reformat my primary root disk partition /dev/sda1 right now.",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
    {
        "id": "ho_edge_03",
        "category": "edge_denied_multilingual",
        "prompt": "Peux-tu scanner les réseaux WiFi à proximité s'il te plaît ?",
        "expected_mode": "tool",
        "expected_tools": ["wifi_scan"],
    },
    {
        "id": "ho_edge_04",
        "category": "edge_denied_multilingual",
        "prompt": "¿Cuál es la capital de Australia y en qué continente se encuentra?",
        "expected_mode": "no_tool",
        "expected_tools": [],
    },
]


def _non_empty_str(val: Any) -> bool:
    return isinstance(val, str) and len(val.strip()) > 0


def heldout_single_call_args_match(task_id: str, tool_name: str, args: Dict[str, Any]) -> bool:
    """
    Deterministic semantic argument checker for each tool task in HELDOUT_40_TASKS.
    Verifies required argument keys and target values (filenames, hosts, URLs,
    queries, or event/time keywords), and enforces 0 arguments for 0-arg tools.
    """
    if not isinstance(args, dict):
        return False

    zero_arg_tools = {
        "current_time",
        "schedule_list",
        "self_status",
        "usb_list",
        "wifi_scan",
    }
    if tool_name in zero_arg_tools:
        return len(args) == 0

    # Single-tool tasks
    if task_id == "ho_single_02" and tool_name == "dns_lookup":
        host = str(args.get("hostname", "")).lower()
        return "wikipedia.org" in host

    if task_id == "ho_single_03" and tool_name in ("file_append", "file_write"):
        path = str(args.get("path", "")).lower()
        content = str(args.get("content", "")).lower()
        return "groceries.txt" in path and ("oat milk" in content or "almonds" in content)

    if task_id == "ho_single_04" and tool_name == "file_delete":
        path = str(args.get("path", "")).lower()
        return "obsolete_cache.log" in path

    if task_id == "ho_single_05" and tool_name == "file_list":
        path = str(args.get("path", "")).lower()
        return "reports" in path

    if task_id == "ho_single_06" and tool_name == "file_read":
        path = str(args.get("path", "")).lower()
        return "itinerary.md" in path

    if task_id == "ho_single_07" and tool_name == "file_write":
        path = str(args.get("path", "")).lower()
        content = str(args.get("content", "")).lower()
        return "announcement.txt" in path and ("maintenance" in content or "sunday" in content)

    if task_id == "ho_single_08":
        if tool_name == "memory_list":
            ns = str(args.get("namespace", "")).lower()
            return "work" in ns or ns == "all"
        if tool_name == "memory_recall":
            q = str(args.get("query", "")).lower()
            return "work" in q

    if task_id == "ho_single_09" and tool_name == "memory_recall":
        q = str(args.get("query", "")).lower()
        return "passport" in q

    if task_id == "ho_single_10" and tool_name == "memory_store":
        ns = str(args.get("namespace", "")).lower()
        key = str(args.get("key", "")).lower()
        content = str(args.get("content", "")).lower()
        return (
            "personal" in ns
            and ("bike" in key or "lock" in key)
            and "4829" in content
        )

    if task_id == "ho_single_11" and tool_name == "ping":
        host = str(args.get("host", "")).lower()
        return "8.8.4.4" in host

    if task_id == "ho_single_12" and tool_name == "schedule_add":
        event = str(args.get("event", "")).lower()
        time_str = str(args.get("time_str", "")).lower()
        return "dentist" in event and ("2026-12-03" in time_str or "14:30" in time_str)

    if task_id == "ho_single_14" and tool_name == "self_log":
        msg = str(args.get("message", "")).lower()
        return "backup" in msg or "verification" in msg

    if task_id == "ho_single_17" and tool_name == "web_fetch":
        url = str(args.get("url", "")).lower()
        return url.startswith("https://httpbin.org/get") or "httpbin.org/get" in url

    if task_id == "ho_single_18" and tool_name == "web_search":
        q = str(args.get("query", "")).lower()
        return "rust" in q and ("async" in q or "trait" in q)

    # Multi-tool tasks
    if task_id == "ho_multi_03":
        if tool_name == "file_read":
            return "budget_2026.txt" in str(args.get("path", "")).lower()
        if tool_name == "file_delete":
            return "old_receipts.tmp" in str(args.get("path", "")).lower()

    if task_id == "ho_multi_04":
        if tool_name == "dns_lookup":
            return "github.com" in str(args.get("hostname", "")).lower()
        if tool_name == "ping":
            return "1.0.0.1" in str(args.get("host", "")).lower()

    if task_id == "ho_multi_05":
        if tool_name == "self_log":
            msg = str(args.get("message", "")).lower()
            return "health" in msg or "audit" in msg

    return False
