"""
Engine-Level Format Guardrails & Forced-Token Fast-Forward.

Compiles the JSON Schema of 1..N currently loaded tools into a compact,
character-level Deterministic Finite Automaton (DFA) over a BPE vocabulary:
  1. Incremental Vocabulary Grammar Mask: masks all illegal BPE tokens to
     -inf at each step -> 0% malformed JSON, 0% unregistered tool names,
     100% schema compliance even under adversarial or random logits.
  2. Forced-Token Fast-Forward: whenever the DFA has a deterministic forced
     literal prefix (e.g. '<tool_call>\\n{"name": "', '", "arguments": {"',
     property keys, or closing '}}\\n</tool_call>') OR only 1 legal BPE token,
     the engine skips lm_head completely and fast-forwards those tokens!

Design comparison (llguidance C ABI vs Lean Custom DFA):
  - llguidance (Rust + C FFI): full CFG/regex/JSON-Schema coverage, great for
    general arbitrary grammars, but adds a Rust toolchain / ~2-4MB native
    dependency to ASI's zero-dependency C/ASM runtime.
  - Lean Custom C/Python DFA (prototyped here): ~300 LOC in C, zero external
    dependencies, ~200-500 states for 1-3 active tools, sub-50us BPE trie
    masking, and native forced-token fast-forward directly inside lila_asi_sample.
"""

from __future__ import annotations

import json
import math
import string
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# Minimal BPE Vocabulary Abstraction
# ---------------------------------------------------------------------------

class BpeVocab:
    """
    Lightweight BPE vocabulary supporting multi-character subword tokens
    (e.g. '{"', 'name', '": "', '", "', 'arguments', '}}', '</tool_call>')
    plus single-byte ASCII fallback tokens so every valid UTF-8 ASCII string
    is tokenizable.
    """

    def __init__(self, tokens: Sequence[str]) -> None:
        self.id_to_str: List[str] = list(tokens)
        self.str_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.id_to_str)}
        self.vocab_size = len(self.id_to_str)
        # Build prefix index for fast greedy tokenization of forced strings
        self._max_tok_len = max((len(t) for t in self.id_to_str), default=1)

    @classmethod
    def build_realistic_tool_vocab(cls) -> "BpeVocab":
        """
        Build a realistic BPE vocabulary containing common JSON/tool-call
        subwords, single-char fallbacks, English/identifier fragments, and
        adversarial garbage tokens to stress-test the grammar mask.
        """
        special_and_subwords = [
            "<tool_call>",
            "</tool_call>",
            "<tool_call>\n",
            "\n</tool_call>",
            '{"',
            '{"name": "',
            'name',
            '": "',
            '", "',
            '", "arguments": {',
            'arguments',
            '": {',
            '": ',
            '}}',
            '}}\n',
            '}}\n</tool_call>',
            'true',
            'false',
            'city',
            'units',
            'celsius',
            'fahrenheit',
            'query',
            'limit',
            'path',
            'line',
            'get_weather',
            'search_notes',
            'read_file',
            'Tokyo',
            'Paris',
            'Berlin',
            'London',
            'notes',
            'budget',
            'plan',
            '.md',
            '10',
            '20',
            '42',
            '100',
            # Adversarial / illegal tokens that must be masked out when invalid
            '}}}',
            'unregistered_evil_tool',
            'DROP TABLE users;',
            'NaN',
            'undefined',
            '{"broken": [}',
            '\x00',
            '\t\t',
        ]
        # Ensure all printable ASCII characters + newline exist as single-char tokens
        seen: Set[str] = set()
        ordered: List[str] = []
        for tok in special_and_subwords:
            if tok not in seen:
                seen.add(tok)
                ordered.append(tok)
        for ch in string.printable:
            if ch in ("\r", "\x0b", "\x0c"):
                continue
            if ch not in seen:
                seen.add(ch)
                ordered.append(ch)
        return cls(ordered)

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(self.id_to_str[i] for i in token_ids)

    def greedy_tokenize(self, text: str) -> List[int]:
        """Longest-match greedy BPE tokenization of a forced literal string."""
        ids: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched_id: Optional[int] = None
            max_end = min(n, i + self._max_tok_len)
            for end in range(max_end, i, -1):
                sub = text[i:end]
                tid = self.str_to_id.get(sub)
                if tid is not None:
                    matched_id = tid
                    i = end
                    break
            if matched_id is None:
                raise ValueError(f"Character {text[i]!r} not representable in BpeVocab")
            ids.append(matched_id)
        return ids


# ---------------------------------------------------------------------------
# Character-Level Deterministic Finite Automaton (DFA)
# ---------------------------------------------------------------------------

# Safe printable characters inside JSON strings (excluding unescaped quote/backslash)
_SAFE_JSON_STR_CHARS = tuple(
    ch for ch in (string.ascii_letters + string.digits + " _-./:,!?@#%+()")
)
_DIGITS = tuple(string.digits)
_NONZERO_DIGITS = tuple("123456789")


class CharDfa:
    """
    Compact character-level DFA with explicit integer states 0..N-1.
    Supports exact O(len(tok)) token transition checking and maximal
    forced-prefix extraction.
    """

    def __init__(self) -> None:
        self.start_state: int = 0
        self.transitions: List[Dict[str, int]] = [{}]
        self.accepting: Set[int] = set()

    def new_state(self, accepting: bool = False) -> int:
        sid = len(self.transitions)
        self.transitions.append({})
        if accepting:
            self.accepting.add(sid)
        return sid

    def add_edge(self, src: int, ch: str, dst: int) -> None:
        existing = self.transitions[src].get(ch)
        if existing is not None and existing != dst:
            raise ValueError(
                f"Non-deterministic edge from state {src} on char {ch!r}: {existing} vs {dst}"
            )
        self.transitions[src][ch] = dst

    def add_literal_chain(self, src: int, literal: str) -> int:
        cur = src
        for ch in literal:
            nxt = self.transitions[cur].get(ch)
            if nxt is None:
                nxt = self.new_state()
                self.transitions[cur][ch] = nxt
            cur = nxt
        return cur

    def add_trie(self, src: int, strings: Sequence[str], target_end: Optional[int] = None) -> Dict[str, int]:
        """
        Insert a prefix-free set of literal strings starting at `src`.
        If target_end is provided, all strings converge on target_end; otherwise
        each string gets its own end state returned in a dict.
        """
        # Group strings by prefix via a trie so shared prefixes remain deterministic
        end_states: Dict[str, int] = {}
        for s in strings:
            if not s:
                raise ValueError("Empty string in trie")
            cur = src
            for idx, ch in enumerate(s):
                is_last = idx == len(s) - 1
                nxt = self.transitions[cur].get(ch)
                if nxt is None:
                    if is_last and target_end is not None:
                        nxt = target_end
                    else:
                        nxt = self.new_state()
                    self.transitions[cur][ch] = nxt
                elif is_last and target_end is not None and nxt != target_end:
                    raise ValueError(f"Prefix collision in trie for {s!r}")
                cur = nxt
            end_states[s] = cur
        return end_states

    def advance_str(self, state: int, text: str) -> int:
        """Advance DFA from `state` by all chars in `text`; return -1 if dead."""
        cur = state
        trans = self.transitions
        for ch in text:
            nxt = trans[cur].get(ch)
            if nxt is None:
                return -1
            cur = nxt
        return cur

    def forced_prefix(self, state: int, max_len: int = 128) -> str:
        """
        Extract the maximal deterministic forced literal prefix from `state`:
        while the current state is not accepting and has exactly 1 outgoing
        character edge, append that character and advance.
        """
        chars: List[str] = []
        cur = state
        while len(chars) < max_len:
            if cur in self.accepting:
                break
            edges = self.transitions[cur]
            if len(edges) != 1:
                break
            ch, nxt = next(iter(edges.items()))
            chars.append(ch)
            cur = nxt
        return "".join(chars)


# ---------------------------------------------------------------------------
# Tool JSON Schema -> DFA Compiler
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolSchema:
    """JSON Schema definition of one loaded tool."""

    name: str
    properties: Dict[str, Dict[str, Any]]
    required: Tuple[str, ...] = ()

    def canonical_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "parameters": {
                "type": "object",
                "properties": self.properties,
                "required": list(self.required),
                "additionalProperties": False,
            },
        }


class ToolSchemaCompiler:
    """
    Compiles 1..N ToolSchema definitions into a deterministic CharDfa matching:
      <tool_call>\n{"name": "<tool>", "arguments": {<typed args>}}\n</tool_call>
    (or raw JSON when wrap_xml=False).
    """

    def __init__(self, max_string_len: int = 16, max_int_digits: int = 5) -> None:
        self.max_string_len = max_string_len
        self.max_int_digits = max_int_digits

    def compile(self, tools: Sequence[ToolSchema], wrap_xml: bool = True) -> CharDfa:
        """
        Compile 1..N ToolSchema definitions into a deterministic multi-exit-state
        CharDfa supporting variable-length bounded integers, numbers, strings,
        booleans, and enums with zero epsilon edges.
        """
        if not tools:
            raise ValueError("At least one tool schema is required")
        dfa = CharDfa()
        prefix = '<tool_call>\n{"name": "' if wrap_xml else '{"name": "'
        suffix = '}}\n</tool_call>' if wrap_xml else '}}'

        after_name_open = dfa.add_literal_chain(dfa.start_state, prefix)
        quoted_names = [f'{t.name}"' for t in tools]
        name_end_map = dfa.add_trie(after_name_open, quoted_names)
        final_accept = dfa.new_state(accepting=True)

        def attach_literal(sources: Sequence[int], literal: str) -> List[int]:
            first_ch = literal[0]
            merged = dfa.new_state()
            for s in sources:
                dfa.add_edge(s, first_ch, merged)
            if len(literal) == 1:
                return [merged]
            return [dfa.add_literal_chain(merged, literal[1:])]

        for tool in tools:
            exits: List[int] = [name_end_map[f'{tool.name}"']]
            exits = attach_literal(exits, ', "arguments": {')

            prop_names = list(tool.required) if tool.required else list(tool.properties.keys())
            for idx, pname in enumerate(prop_names):
                if idx > 0:
                    exits = attach_literal(exits, ", ")
                exits = attach_literal(exits, f'"{pname}": ')
                assert len(exits) == 1
                exits = self._compile_value_exits(dfa, exits[0], tool.properties[pname])

            first_ch = suffix[0]
            if len(suffix) == 1:
                for s in exits:
                    dfa.add_edge(s, first_ch, final_accept)
            else:
                merged = dfa.new_state()
                for s in exits:
                    dfa.add_edge(s, first_ch, merged)
                cur = merged
                for c_idx, ch in enumerate(suffix[1:]):
                    if c_idx == len(suffix) - 2:
                        dfa.add_edge(cur, ch, final_accept)
                    else:
                        nxt = dfa.new_state()
                        dfa.add_edge(cur, ch, nxt)
                        cur = nxt

        return dfa

    def _compile_string(self, dfa: CharDfa, src: int, end: int, max_len: int) -> int:
        # '"' followed by 1..max_len safe chars followed by '"'
        open_q = dfa.new_state()
        dfa.add_edge(src, '"', open_q)
        cur = open_q
        for step in range(max_len):
            nxt = dfa.new_state()
            for ch in _SAFE_JSON_STR_CHARS:
                dfa.add_edge(cur, ch, nxt)
            if step >= 1:
                dfa.add_edge(cur, '"', end)
            cur = nxt
        dfa.add_edge(cur, '"', end)
        return end

    def _compile_value_exits(self, dfa: CharDfa, src: int, schema: Dict[str, Any]) -> List[int]:
        if "enum" in schema:
            end = dfa.new_state()
            dfa.add_trie(src, [json.dumps(v) for v in schema["enum"]], target_end=end)
            return [end]

        vtype = schema.get("type", "string")
        if vtype == "boolean":
            end = dfa.new_state()
            dfa.add_trie(src, ["true", "false"], target_end=end)
            return [end]

        if vtype == "string":
            end = dfa.new_state()
            self._compile_string(dfa, src, end, max_len=int(schema.get("maxLength", self.max_string_len)))
            return [end]

        if vtype == "integer":
            zero_state = dfa.new_state()
            dfa.add_edge(src, "0", zero_state)
            exits = [zero_state]
            cur = dfa.new_state()
            for ch in _NONZERO_DIGITS:
                dfa.add_edge(src, ch, cur)
            exits.append(cur)
            for _ in range(self.max_int_digits - 1):
                nxt = dfa.new_state()
                for ch in _DIGITS:
                    dfa.add_edge(cur, ch, nxt)
                exits.append(nxt)
                cur = nxt
            return exits

        if vtype == "number":
            int_exits = self._compile_value_exits(dfa, src, {"type": "integer"})
            # Allow optional .<1..2 digits> from any integer exit
            dot_state = dfa.new_state()
            for s in int_exits:
                dfa.add_edge(s, ".", dot_state)
            f1 = dfa.new_state()
            f2 = dfa.new_state()
            for ch in _DIGITS:
                dfa.add_edge(dot_state, ch, f1)
                dfa.add_edge(f1, ch, f2)
            return int_exits + [f1, f2]

        raise ValueError(f"Unsupported JSON Schema type: {vtype!r}")


# ---------------------------------------------------------------------------
# Incremental Grammar Guardrail & Forced-Token Fast-Forward Engine
# ---------------------------------------------------------------------------

@dataclass
class GrammarTelemetry:
    total_tokens: int = 0
    lm_head_calls: int = 0
    fast_forwarded_tokens: int = 0
    forced_single_token_skips: int = 0
    forced_prefix_skips: int = 0

    @property
    def fast_forward_ratio(self) -> float:
        return (self.fast_forwarded_tokens / self.total_tokens) if self.total_tokens > 0 else 0.0


class GrammarGuardrail:
    """
    Engine-level BPE Vocabulary Grammar Mask + Forced-Token Fast-Forward.
    """

    def __init__(
        self,
        vocab: BpeVocab,
        tools: Sequence[ToolSchema],
        wrap_xml: bool = True,
        max_string_len: int = 16,
        max_int_digits: int = 5,
    ) -> None:
        self.vocab = vocab
        self.tools = tuple(tools)
        self.wrap_xml = wrap_xml
        self.compiler = ToolSchemaCompiler(max_string_len=max_string_len, max_int_digits=max_int_digits)
        self.dfa = self.compiler.compile(tools, wrap_xml=wrap_xml)
        self.state: int = self.dfa.start_state
        self.telemetry = GrammarTelemetry()
        # Cache legal token IDs per DFA state for O(1) repeated lookups
        self._legal_cache: Dict[int, List[int]] = {}

    def reset(self) -> None:
        self.state = self.dfa.start_state
        self.telemetry = GrammarTelemetry()

    def is_complete(self) -> bool:
        return self.state in self.dfa.accepting

    def schema_canonical_json(self) -> str:
        return json.dumps([t.canonical_dict() for t in self.tools], sort_keys=True, separators=(",", ":"))

    def legal_token_ids(self, state: Optional[int] = None) -> List[int]:
        """Return all BPE token IDs that transition `state` to a valid non-dead state."""
        s = self.state if state is None else state
        cached = self._legal_cache.get(s)
        if cached is not None:
            return cached
        legal: List[int] = []
        advance = self.dfa.advance_str
        for tid, tok_str in enumerate(self.vocab.id_to_str):
            if not tok_str:
                continue
            if advance(s, tok_str) != -1:
                legal.append(tid)
        self._legal_cache[s] = legal
        return legal

    def apply_mask(self, logits: Sequence[float]) -> List[float]:
        """Return a masked copy of `logits` with all illegal tokens set to -inf."""
        if len(logits) != self.vocab.vocab_size:
            raise ValueError(f"Expected {self.vocab.vocab_size} logits, got {len(logits)}")
        legal = set(self.legal_token_ids())
        if not legal:
            raise RuntimeError(f"Grammar dead-end at DFA state {self.state}")
        return [float(logits[i]) if i in legal else -math.inf for i in range(self.vocab.vocab_size)]

    def probe_forced_tokens(self) -> Tuple[List[int], str]:
        """
        Check if lm_head can be skipped at the current state:
          1. If the DFA has a deterministic forced literal prefix (e.g.
             '<tool_call>\\n{"name": "', '", "arguments": {"', property keys,
             or closing '}}\\n</tool_call>'), greedily tokenize it with BpeVocab.
          2. Else if only 1 BPE token is legal at this state, fast-forward it.
        Returns (forced_token_ids, reason).
        """
        if self.is_complete():
            return [], "complete"

        prefix = self.dfa.forced_prefix(self.state)
        if prefix:
            tids = self.vocab.greedy_tokenize(prefix)
            # Verify every token advances cleanly
            cur = self.state
            valid = True
            for tid in tids:
                cur = self.dfa.advance_str(cur, self.vocab.id_to_str[tid])
                if cur == -1:
                    valid = False
                    break
            if valid and tids:
                return tids, "forced_prefix"

        legal = self.legal_token_ids()
        if len(legal) == 1:
            return [legal[0]], "single_legal_token"

        return [], "none"

    def accept_token(self, token_id: int, fast_forwarded: bool = False, reason: str = "") -> None:
        tok_str = self.vocab.id_to_str[token_id]
        nxt = self.dfa.advance_str(self.state, tok_str)
        if nxt == -1:
            raise ValueError(f"Illegal token {token_id} ({tok_str!r}) at DFA state {self.state}")
        self.state = nxt
        self.telemetry.total_tokens += 1
        if fast_forwarded:
            self.telemetry.fast_forwarded_tokens += 1
            if reason == "forced_prefix":
                self.telemetry.forced_prefix_skips += 1
            elif reason == "single_legal_token":
                self.telemetry.forced_single_token_skips += 1
        else:
            self.telemetry.lm_head_calls += 1

    def generate_constrained(
        self,
        logit_fn: Callable[[], Sequence[float]],
        max_steps: int = 256,
    ) -> Tuple[List[int], str, GrammarTelemetry]:
        """
        Run a full constrained generation loop with Forced-Token Fast-Forward.
        `logit_fn()` is ONLY called when lm_head is actually needed (never on
        forced-token fast-forward steps!).
        """
        self.reset()
        emitted: List[int] = []
        steps = 0
        while not self.is_complete() and steps < max_steps:
            forced, reason = self.probe_forced_tokens()
            if forced:
                for tid in forced:
                    self.accept_token(tid, fast_forwarded=True, reason=reason)
                    emitted.append(tid)
                    steps += 1
                    if self.is_complete() or steps >= max_steps:
                        break
                continue

            # Choice point: invoke lm_head, mask illegal tokens to -inf, pick argmax
            raw_logits = logit_fn()
            masked = self.apply_mask(raw_logits)
            best_tid = max(range(len(masked)), key=lambda i: masked[i])
            if masked[best_tid] == -math.inf:
                raise RuntimeError("All tokens masked to -inf")
            self.accept_token(best_tid, fast_forwarded=False)
            emitted.append(best_tid)
            steps += 1

        if not self.is_complete():
            raise RuntimeError(f"Constrained generation did not complete within {max_steps} steps")

        return emitted, self.vocab.decode(emitted), self.telemetry
