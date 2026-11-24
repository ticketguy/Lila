"""Lila's explicit OIA-to-Harness composition and proof adapter.

This module is application integration, not part of reusable OIA. Harness
continues to issue challenges and independently verifies evidence before its
existing continuation, grant-consumption and dispatch lifecycle.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import threading
import time
from urllib.parse import urlparse

from src.harness.approval_authentication import (
    ApprovalDecisionResponse,
    OwnerDecision,
    approval_proof_message,
)
from src.harness.approval_continuation import (
    ApprovalContinuationService,
    OwnerAuthenticationSecret,
)
from src.harness.capabilities import (
    LEGACY_CAPABILITY_IDS,
    CapabilityRegistry,
    tool_to_manifest,
)
from src.harness.file_targets import (
    FileReadExecutionTargetAdapter,
    describe_file_target,
)
from src.harness.pending_invocations import (
    PendingInvocationRegistry,
    TargetBindingResolverRegistry,
)
from src.harness.permissions import resolve_file_list_scope
from src.harness.world_model import translate_user_path
from src.oia import (
    AuthenticationChallenge,
    AuthenticationRequest,
    OIAError,
    OwnerAuthenticationService,
)


_DISPLAY_BEARER_RE = re.compile(r"(?i)\bbearer\s+\S+")
_DISPLAY_SECRET_RE = re.compile(r"(?i)\b(password|passwd|token|api[_-]?key|secret)\s*[:=]\s*([^\s,;]+)")
_DISPLAY_URL_CREDS_RE = re.compile(r"(://)[^/@\s]+:[^/@\s]+@")
_DISPLAY_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")


def _safe_display_str(value: object, limit: int = 220) -> str:
    """Normalize and redact a metadata string so ApprovalApi._display_metadata_is_safe accepts it."""
    text = _DISPLAY_BEARER_RE.sub("Bearer [REDACTED]", str(value or ""))
    text = _DISPLAY_SECRET_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", text)
    text = _DISPLAY_URL_CREDS_RE.sub(r"\1[REDACTED]@", text)
    text = _DISPLAY_JWT_RE.sub("[REDACTED TOKEN]", text)
    text = "".join(ch if (ch in "\t\n" or ord(ch) >= 32) else " " for ch in text)
    return text.strip()[:limit]


class _ProcessPlaceholderSecretProvider:
    """Fail-closed boot key; the owner key is supplied only per OIA response."""

    def __init__(self, key_id: str):
        self._credential = OwnerAuthenticationSecret(key_id, secrets.token_bytes(32))

    def get_owner_authentication_secret(self) -> OwnerAuthenticationSecret:
        return self._credential


class _HarnessProofMessageEncoder:
    """Retain Harness's established Step 4 proof bytes and challenge binding."""

    def __init__(self, harness_challenge):
        self._challenge = harness_challenge

    def encode(self, challenge: AuthenticationChallenge, response: str) -> bytes:
        original = self._challenge
        if (
            challenge.challenge_id != original.challenge_id
            or challenge.key_id != original.key_id
            or challenge.context_id != original.invocation_id
            or challenge.context_digest != original.operation_digest
            or challenge.challenge_material != original.challenge_material
            or challenge.issued_at_monotonic != original.issued_at_monotonic
            or challenge.expires_at_monotonic != original.expires_at_monotonic
        ):
            raise OIAError("owner_authentication.challenge_binding_mismatch")
        try:
            decision = OwnerDecision(response)
        except ValueError:
            raise OIAError("owner_authentication.response_invalid") from None
        return approval_proof_message(original, decision)


def _authentication_request(approval_request):
    challenge = approval_request.challenge
    return AuthenticationRequest(
        challenge=AuthenticationChallenge(
            challenge_id=challenge.challenge_id,
            key_id=challenge.key_id,
            context_id=challenge.invocation_id,
            context_digest=challenge.operation_digest,
            challenge_material=challenge.challenge_material,
            issued_at_monotonic=challenge.issued_at_monotonic,
            expires_at_monotonic=challenge.expires_at_monotonic,
            purpose="harness.approval_decision",
        ),
        allowed_responses=(OwnerDecision.APPROVE.value, OwnerDecision.REJECT.value),
    ), _HarnessProofMessageEncoder(challenge)


@dataclass(frozen=True)
class _ComputerUseGrant:
    token: str
    invocation_id: str
    action_kind: str
    capture_id: str
    expires_at: float


class OiaComputerUseApprovalGate:
    """Fail-closed OIA grant gate for computer_act and screen_capture dispatch.

    Tokens are HMAC-bound per process to (invocation_id, action_kind, capture_id),
    issued only for verified OIA approval decisions, and burned on first check.
    """

    def __init__(self, *, default_ttl_s: float = 60.0, capacity: int = 128) -> None:
        self._key = secrets.token_bytes(32)
        self._lock = threading.RLock()
        self._grants: dict[str, _ComputerUseGrant] = {}
        self._local = threading.local()
        self._default_ttl_s = max(1.0, float(default_ttl_s))
        self._capacity = max(1, int(capacity))

    def _prune_locked(self, now: float) -> None:
        expired = [tok for tok, grant in self._grants.items() if grant.expires_at <= now]
        for tok in expired:
            self._grants.pop(tok, None)

    def _sign_token(self, nonce: str, invocation_id: str, action_kind: str, capture_id: str) -> str:
        msg = f"{nonce}:{invocation_id}:{action_kind}:{capture_id}".encode("utf-8")
        sig = hmac.new(self._key, msg, hashlib.sha256).hexdigest()
        return f"oia-cu:{nonce}:{sig}"

    def issue_token(
        self,
        *,
        action_kind: str,
        capture_id: str = "",
        invocation_id: str = "",
        ttl_s: float | None = None,
    ) -> str:
        kind = str(action_kind or "").strip().lower()
        cap = str(capture_id or "").strip()
        inv = str(invocation_id or "").strip()
        if not kind:
            raise ValueError("action_kind must be non-empty.")
        ttl = self._default_ttl_s if ttl_s is None else max(0.05, float(ttl_s))
        nonce = secrets.token_hex(16)
        token = self._sign_token(nonce, inv, kind, cap)
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            while len(self._grants) >= self._capacity:
                oldest = next(iter(self._grants))
                self._grants.pop(oldest, None)
            self._grants[token] = _ComputerUseGrant(
                token=token,
                invocation_id=inv,
                action_kind=kind,
                capture_id=cap,
                expires_at=now + ttl,
            )
        return token

    def revoke_token(self, token: str | None) -> None:
        if not isinstance(token, str) or not token:
            return
        with self._lock:
            self._grants.pop(token, None)

    def current_dispatch_token(self) -> str | None:
        tok = getattr(self._local, "dispatch_token", None)
        return tok if isinstance(tok, str) and tok else None

    @contextmanager
    def dispatch_context(
        self,
        *,
        invocation_id: str,
        action_kind: str,
        capture_id: str = "",
    ):
        tok = self.issue_token(
            action_kind=action_kind,
            capture_id=capture_id,
            invocation_id=invocation_id,
        )
        prev = getattr(self._local, "dispatch_token", None)
        self._local.dispatch_token = tok
        try:
            yield tok
        finally:
            self._local.dispatch_token = prev
            self.revoke_token(tok)

    def authorize(
        self,
        *,
        action_kind: object = None,
        capture_id: str = "",
        approval_token: str | None = None,
        params: object = None,
        **kw,
    ) -> bool:
        if not isinstance(approval_token, str) or not approval_token.strip():
            return False
        tok = approval_token.strip()
        parts = tok.split(":", 2)
        if len(parts) != 3 or parts[0] != "oia-cu" or not parts[1]:
            return False
        kind = (
            action_kind.value
            if hasattr(action_kind, "value")
            else str(action_kind or "").strip().lower()
        )
        cap = str(capture_id or "").strip()
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            grant = self._grants.get(tok)
            if grant is None:
                return False
            expected = self._sign_token(parts[1], grant.invocation_id, grant.action_kind, grant.capture_id)
            if not hmac.compare_digest(tok, expected):
                return False
            if grant.action_kind != kind:
                return False
            if grant.capture_id and grant.capture_id != cap:
                return False
            self._grants.pop(tok, None)
            return True


def _respond_with_evidence(service, evidence, verifier_key):
    response = ApprovalDecisionResponse(
        challenge_id=evidence.challenge_id,
        key_id=evidence.key_id,
        invocation_id=evidence.context_id,
        operation_digest=evidence.context_digest,
        decision=OwnerDecision(evidence.response),
        proof=evidence.proof,
    )
    gate = getattr(service, "_computer_use_approval_gate", None)
    if gate is not None and evidence.response == OwnerDecision.APPROVE.value:
        try:
            pending_req = service.get_request(evidence.context_id)
        except Exception:
            pending_req = None
        if pending_req is not None:
            cap_id = pending_req.invocation.capability_id
            exec_args = pending_req.invocation.execution_arguments
            if cap_id == LEGACY_CAPABILITY_IDS.get("computer_act"):
                action_kind = str(exec_args.get("action_kind") or "").strip().lower()
                capture_id = str(exec_args.get("capture_id") or "").strip()
                with gate.dispatch_context(
                    invocation_id=evidence.context_id,
                    action_kind=action_kind,
                    capture_id=capture_id,
                ):
                    return service.respond(response, _owner_secret=verifier_key)
            if cap_id == LEGACY_CAPABILITY_IDS.get("screen_capture"):
                with gate.dispatch_context(
                    invocation_id=evidence.context_id,
                    action_kind="screen_capture",
                    capture_id="",
                ):
                    return service.respond(response, _owner_secret=verifier_key)
    # Harness independently verifies this proof and the exact live request.
    # Only then does its pre-existing continuation consume and dispatch.
    return service.respond(response, _owner_secret=verifier_key)


def authenticate_typed_decision(
    owner: OwnerAuthenticationService,
    service: ApprovalContinuationService,
    invocation_id: str,
    phrase: str,
    decision: str,
):
    request = service.get_request(invocation_id)
    oia_request, encoder = _authentication_request(request)
    return owner.authenticate(
        oia_request,
        phrase,
        response=decision,
        proof_encoder=encoder,
        source="typed",
        consumer=lambda evidence, key: _respond_with_evidence(service, evidence, key),
    )


def authenticate_spoken_decision(
    owner: OwnerAuthenticationService,
    service: ApprovalContinuationService,
    invocation_id: str,
    transcript: str,
):
    request = service.get_request(invocation_id)
    oia_request, encoder = _authentication_request(request)
    return owner.authenticate_spoken(
        oia_request,
        transcript,
        proof_encoder=encoder,
        consumer=lambda evidence, key: _respond_with_evidence(service, evidence, key),
    )


class _CapabilityPromotionProofEncoder:
    """Bind OIA owner proof bytes to a specific capability candidate ID and SHA-256 digest."""

    def __init__(
        self,
        capability_id: str,
        source_digest: str,
        challenge_id: str,
        key_id: str,
    ) -> None:
        self._capability_id = capability_id
        self._source_digest = source_digest
        self._challenge_id = challenge_id
        self._key_id = key_id

    def encode(self, challenge: AuthenticationChallenge, response: str) -> bytes:
        if (
            challenge.challenge_id != self._challenge_id
            or challenge.key_id != self._key_id
            or challenge.context_id != self._capability_id
            or challenge.context_digest != self._source_digest
            or challenge.purpose != "capability.promote"
        ):
            raise OIAError("owner_authentication.challenge_binding_mismatch")
        if response != OwnerDecision.APPROVE.value:
            raise OIAError("owner_authentication.response_invalid")
        payload = {
            "domain": "lila.capability.promote.v1",
            "challenge_id": challenge.challenge_id,
            "key_id": challenge.key_id,
            "capability_id": self._capability_id,
            "source_digest": self._source_digest,
            "challenge_material": challenge.challenge_material.hex(),
            "response": response,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def authenticate_capability_promotion(
    owner: OwnerAuthenticationService,
    *,
    capability_id: str,
    source_digest: str,
    phrase: str,
    promote_fn,
):
    """Require cryptographic OIA owner proof before promoting a capability candidate."""
    profile = owner.owner_profile()
    if profile is None:
        raise OIAError("owner_authentication.not_enrolled")
    if (
        not isinstance(phrase, str)
        or not 1 <= len(phrase) <= 512
        or not str(capability_id or "").strip()
        or not str(source_digest or "").strip()
    ):
        raise OIAError("owner_authentication.request_invalid")

    now = time.monotonic()
    challenge_id = f"cap-prom-{secrets.token_hex(12)}"
    challenge = AuthenticationChallenge(
        challenge_id=challenge_id,
        key_id=profile.key_id,
        context_id=capability_id,
        context_digest=source_digest,
        challenge_material=secrets.token_bytes(32),
        issued_at_monotonic=now,
        expires_at_monotonic=now + 60.0,
        purpose="capability.promote",
    )
    request = AuthenticationRequest(
        challenge=challenge,
        allowed_responses=(OwnerDecision.APPROVE.value,),
    )
    encoder = _CapabilityPromotionProofEncoder(
        capability_id,
        source_digest,
        challenge_id,
        profile.key_id,
    )

    def _verify_and_promote(evidence, verifier_key):
        if time.monotonic() > challenge.expires_at_monotonic:
            raise OIAError("owner_authentication.challenge_expired")
        if (
            evidence.challenge_id != challenge_id
            or evidence.key_id != profile.key_id
            or evidence.context_id != capability_id
            or evidence.context_digest != source_digest
            or evidence.response != OwnerDecision.APPROVE.value
        ):
            raise OIAError("owner_authentication.proof_binding_mismatch")
        expected_proof = hmac.new(
            bytes(verifier_key),
            encoder.encode(challenge, OwnerDecision.APPROVE.value),
            "sha256",
        ).digest()
        if not hmac.compare_digest(evidence.proof, expected_proof):
            raise OIAError("owner_authentication.proof_invalid")
        return promote_fn({
            "oia_verified": True,
            "challenge_id": challenge_id,
            "key_id": profile.key_id,
            "source_digest": source_digest,
            "proof_sha256": hashlib.sha256(evidence.proof).hexdigest(),
        })

    return owner.authenticate(
        request,
        phrase,
        response=OwnerDecision.APPROVE.value,
        proof_encoder=encoder,
        source="typed",
        consumer=_verify_and_promote,
    )


def build_approval_service(
    owner_authentication,
    tool_registry,
    *,
    computer_use_approval_gate: OiaComputerUseApprovalGate | None = None,
):
    """Build the boot's Harness continuation from its registered tool set."""
    profile = owner_authentication.owner_profile()
    if profile is None:
        return None

    capabilities = CapabilityRegistry()
    target_resolvers = TargetBindingResolverRegistry()
    from src.harness.security_targets import register_security_target, SecurityExecutionTargetAdapter
    from src.harness.capabilities import NATIVE_SECURITY_CAPABILITY_IDS
    security_adapters = {}
    for tool in tool_registry.all():
        manifest = tool_to_manifest(tool)
        capabilities.register(manifest)
        if register_security_target(manifest, tool, target_resolvers):
            if tool.name in {"config_safety_check", "read_safety_report", "connect_findings", "analyze_public_metadata", "analyze_repository_archive", "investigation_graph", "export_investigation"}:
                security_adapters[NATIVE_SECURITY_CAPABILITY_IDS[tool.name]] = SecurityExecutionTargetAdapter(getattr(tool, "_native_security_provider", None))
            continue

        # Only these legacy capabilities currently have reviewed target and
        # display semantics. Every other approval fails closed until its own
        # resolver is reviewed; a digest of arbitrary arguments is not a target.
        if tool.name in {"file_read", "file_list"}:
            def resolve(_manifest, validated, execution, *, name=tool.name):
                raw_path = execution.get("path", validated.get("path", "."))
                if not isinstance(raw_path, str) or not raw_path.strip():
                    return None
                if name == "file_read":
                    try:
                        descriptor = describe_file_target(raw_path)
                    except Exception:
                        return None
                    descriptor["display"] = {
                        "reviewed": True,
                        "action": "Read file contents",
                        "target": descriptor["canonical_location"],
                        "values": {},
                    }
                    return descriptor
                try:
                    path = Path(raw_path).expanduser().resolve(strict=True)
                    metadata = path.stat()
                except (OSError, RuntimeError, ValueError):
                    return None
                expected_kind = "directory"
                if not path.is_dir():
                    return None
                display = {
                    "reviewed": True,
                    "action": "List directory entries",
                    "target": str(path),
                    "values": {},
                }
                if name == "file_list":
                    pattern = validated.get("pattern", "*")
                    if not isinstance(pattern, str) or len(pattern) > 128:
                        return None
                    try:
                        _root, matches = resolve_file_list_scope(path, pattern)
                    except Exception:
                        return None
                    objects = []
                    for item in matches[:200]:
                        info = item.stat()
                        objects.append({
                            "canonical_location": str(item),
                            "device": int(info.st_dev),
                            "inode": int(info.st_ino),
                            "mode": int(info.st_mode),
                            "size": int(info.st_size),
                            "mtime_ns": int(info.st_mtime_ns),
                        })
                    display["values"] = {
                        "pattern": pattern,
                        "matched_locations": [item["canonical_location"] for item in objects],
                    }
                else:
                    objects = []
                return {
                    "target_type": expected_kind,
                    "canonical_location": str(path),
                    "parent_location": str(path.parent),
                    "device": int(metadata.st_dev),
                    "inode": int(metadata.st_ino),
                    "mode": int(metadata.st_mode),
                    "size": int(metadata.st_size),
                    "mtime_ns": int(metadata.st_mtime_ns),
                    "ctime_ns": int(metadata.st_ctime_ns),
                    "objects": objects,
                    "resolver_version": "1",
                    "display": display,
                }

            target_resolvers.register(
                manifest,
                resolver_id=f"lila.target.{tool.name}.v1",
                target_required=True,
                target_kind=("filesystem.file" if tool.name == "file_read"
                             else "filesystem.directory"),
                resolver=resolve,
            )
        elif tool.name == "bash":
            def resolve_process(_manifest, validated, execution):
                command = execution.get("command", validated.get("command"))
                executable = shutil.which("bash")
                if not isinstance(command, str) or not command or executable is None:
                    return None
                try:
                    shell = Path(executable).resolve(strict=True)
                    metadata = shell.stat()
                except OSError:
                    return None
                cmd_sha = hashlib.sha256(command.encode("utf-8")).hexdigest()
                loc = f"bash:{cmd_sha[:16]}"
                return {
                    "target_type": "process.command",
                    "canonical_location": loc,
                    "executable": str(shell),
                    "executable_device": int(metadata.st_dev),
                    "executable_inode": int(metadata.st_ino),
                    "executable_mtime_ns": int(metadata.st_mtime_ns),
                    "command_sha256": cmd_sha,
                    "resolver_version": "2",
                    "display": {
                        "reviewed": True,
                        "action": "Execute shell command",
                        "target": loc,
                        "values": {
                            "executable": str(shell),
                            "command_preview": _safe_display_str(command, 200),
                            "command_sha256": cmd_sha,
                        },
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.process.bash.v1",
                target_required=True,
                target_kind="process.command",
                resolver=resolve_process,
            )
        elif tool.name in {"file_write", "file_append", "file_patch", "rollback_file_backup", "file_delete"}:
            def resolve_file_mutation(_manifest, validated, execution, *, name=tool.name):
                raw_path = execution.get("path", validated.get("path"))
                if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
                    return None
                norm = translate_user_path(raw_path.strip())
                requested = Path(os.path.expanduser(norm))
                if ".." in requested.parts:
                    return None
                try:
                    resolved = (requested if requested.is_absolute() else Path.cwd() / requested).resolve(strict=False)
                except (OSError, RuntimeError, ValueError):
                    return None
                loc = str(resolved)
                actions = {
                    "file_write": "Write or update file",
                    "file_append": "Append to file",
                    "file_patch": "Patch file contents",
                    "rollback_file_backup": "Restore file from backup",
                    "file_delete": "Delete file",
                }
                exists = resolved.exists()
                values = {"file_name": resolved.name, "exists": exists}
                if "content" in validated:
                    values["write_bytes"] = len(str(validated.get("content") or "").encode("utf-8", errors="ignore"))
                if "target" in validated:
                    values["search_preview"] = _safe_display_str(validated.get("target"), 120)
                identity: dict[str, object] = {
                    "target_type": "filesystem.file_mutation",
                    "canonical_location": loc,
                    "parent_location": str(resolved.parent),
                    "exists": exists,
                    "resolver_version": "2",
                    "display": {
                        "reviewed": True,
                        "action": actions.get(name, f"Modify file ({name})"),
                        "target": loc,
                        "values": values,
                    },
                }
                try:
                    if exists:
                        st = resolved.lstat()
                        identity["device"] = int(st.st_dev)
                        identity["inode"] = int(st.st_ino)
                        identity["mode"] = int(st.st_mode)
                        identity["size"] = int(st.st_size)
                        identity["mtime_ns"] = int(st.st_mtime_ns)
                        identity["ctime_ns"] = int(st.st_ctime_ns)
                    elif resolved.parent.exists():
                        pst = resolved.parent.stat()
                        identity["parent_device"] = int(pst.st_dev)
                        identity["parent_inode"] = int(pst.st_ino)
                except OSError:
                    return None
                return identity

            target_resolvers.register(
                manifest,
                resolver_id=f"lila.target.{tool.name}.v1",
                target_required=True,
                target_kind="filesystem.file_mutation",
                resolver=resolve_file_mutation,
            )
        elif tool.name == "schedule_add":
            def resolve_schedule(_manifest, validated, execution):
                ev = _safe_display_str(execution.get("event", validated.get("event")), 160)
                when = _safe_display_str(execution.get("time_str", validated.get("time_str")), 100)
                if not ev or not when:
                    return None
                loc = f"schedule:{ev[:100]}"
                return {
                    "target_type": "schedule.entry",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Add scheduled reminder",
                        "target": loc,
                        "values": {"event": ev, "when": when},
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.schedule_add.v1",
                target_required=True,
                target_kind="schedule.entry",
                resolver=resolve_schedule,
            )
        elif tool.name == "notify_user":
            def resolve_notify(_manifest, validated, execution):
                title = _safe_display_str(execution.get("title", validated.get("title")) or "Lila", 100) or "Lila"
                summary = _safe_display_str(execution.get("message", validated.get("message")), 200)
                loc = f"notify:{title[:80]}"
                return {
                    "target_type": "interaction.notification",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Show desktop notification",
                        "target": loc,
                        "values": {"title": title, "summary": summary},
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.notify_user.v1",
                target_required=True,
                target_kind="interaction.notification",
                resolver=resolve_notify,
            )
        elif tool.name == "set_volume":
            def resolve_volume(_manifest, validated, execution):
                raw_lvl = execution.get("level", validated.get("level", 50))
                try:
                    lvl = max(0, min(100, int(raw_lvl)))
                except (TypeError, ValueError):
                    return None
                loc = f"audio:volume:{lvl}"
                return {
                    "target_type": "system.audio",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Set audio volume",
                        "target": loc,
                        "values": {"level": lvl},
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.set_volume.v1",
                target_required=True,
                target_kind="system.audio",
                resolver=resolve_volume,
            )
        elif tool.name in {"clipboard_set", "clipboard_get"}:
            def resolve_clipboard(_manifest, validated, execution, *, name=tool.name):
                loc = "clipboard:local"
                vals = {"operation": name}
                if name == "clipboard_set":
                    vals["bytes"] = len(str(validated.get("content") or "").encode("utf-8", errors="ignore"))
                return {
                    "target_type": "system.clipboard",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Write clipboard" if name == "clipboard_set" else "Read clipboard",
                        "target": loc,
                        "values": vals,
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id=f"lila.target.{tool.name}.v1",
                target_required=True,
                target_kind="system.clipboard",
                resolver=resolve_clipboard,
            )
        elif tool.name == "http_request":
            def resolve_http(_manifest, validated, execution):
                raw_url = str(execution.get("url", validated.get("url")) or "").strip()
                method = str(execution.get("method", validated.get("method", "GET")) or "GET").upper()
                if not raw_url:
                    return None
                url_clean = _safe_display_str(raw_url, 220)
                loc = f"{method} {url_clean}"[:240]
                return {
                    "target_type": "network.http",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Send HTTP request",
                        "target": loc,
                        "values": {"method": method, "url": url_clean},
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.http_request.v1",
                target_required=True,
                target_kind="network.http",
                resolver=resolve_http,
            )
        elif tool.name == "ssh_exec":
            def resolve_ssh(_manifest, validated, execution):
                host = _safe_display_str(execution.get("host", validated.get("host")), 120)
                user = _safe_display_str(execution.get("user", validated.get("user", "root")) or "root", 64)
                cmd = execution.get("command", validated.get("command"))
                if not host or not isinstance(cmd, str) or not cmd:
                    return None
                loc = f"ssh://{user}@{host}"
                return {
                    "target_type": "network.ssh",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Run remote SSH command",
                        "target": loc,
                        "values": {
                            "host": host,
                            "user": user,
                            "command_preview": _safe_display_str(cmd, 180),
                        },
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.ssh_exec.v1",
                target_required=True,
                target_kind="network.ssh",
                resolver=resolve_ssh,
            )
        elif tool.name == "request_owner_approval":
            def resolve_owner_request(_manifest, validated, execution):
                act = _safe_display_str(execution.get("action", validated.get("action")), 160)
                tgt = _safe_display_str(execution.get("target", validated.get("target")), 180)
                why = _safe_display_str(execution.get("reason", validated.get("reason")), 220)
                if not act or not tgt or not why:
                    return None
                loc = f"oia:{tgt}"[:200]
                return {
                    "target_type": "oia.owner_request",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": act,
                        "target": loc,
                        "values": {
                            "requested_action": act,
                            "target_label": tgt,
                            "reason": why,
                        },
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.request_owner_approval.v1",
                target_required=True,
                target_kind="oia.owner_request",
                resolver=resolve_owner_request,
            )
        elif tool.name == "tcp_connect":
            def resolve_tcp_connect(_manifest, validated, execution):
                host = _safe_display_str(execution.get("host", validated.get("host")), 160)
                try:
                    port = int(execution.get("port", validated.get("port")))
                    timeout = int(execution.get("timeout", validated.get("timeout", 5)))
                except (TypeError, ValueError):
                    return None
                if not host or not (1 <= port <= 65535):
                    return None
                send_bytes = len(str(execution.get("data", validated.get("data", "")) or "").encode("utf-8", errors="ignore"))
                loc = f"tcp://{host}:{port}"[:220]
                return {
                    "target_type": "network.tcp",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Open TCP connection",
                        "target": loc,
                        "values": {"host": host, "port": port, "send_bytes": send_bytes, "timeout": timeout},
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.tcp_connect.v1",
                target_required=True,
                target_kind="network.tcp",
                resolver=resolve_tcp_connect,
            )
        elif tool.name == "udp_send":
            def resolve_udp_send(_manifest, validated, execution):
                host = _safe_display_str(execution.get("host", validated.get("host")), 160)
                try:
                    port = int(execution.get("port", validated.get("port")))
                except (TypeError, ValueError):
                    return None
                if not host or not (1 <= port <= 65535):
                    return None
                send_bytes = len(str(execution.get("data", validated.get("data", "")) or "").encode("utf-8", errors="ignore"))
                loc = f"udp://{host}:{port}"[:220]
                return {
                    "target_type": "network.udp",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Send UDP datagram",
                        "target": loc,
                        "values": {"host": host, "port": port, "send_bytes": send_bytes},
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.udp_send.v1",
                target_required=True,
                target_kind="network.udp",
                resolver=resolve_udp_send,
            )
        elif tool.name == "tcp_listen":
            def resolve_tcp_listen(_manifest, validated, execution):
                try:
                    port = int(execution.get("port", validated.get("port")))
                    timeout = int(execution.get("timeout", validated.get("timeout", 10)))
                except (TypeError, ValueError):
                    return None
                if not (1 <= port <= 65535):
                    return None
                loc = f"tcp://0.0.0.0:{port}"
                return {
                    "target_type": "network.tcp_listen",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Listen on TCP port",
                        "target": loc,
                        "values": {"port": port, "timeout": timeout},
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.tcp_listen.v1",
                target_required=True,
                target_kind="network.tcp_listen",
                resolver=resolve_tcp_listen,
            )
        elif tool.name == "wifi_connect":
            def resolve_wifi_connect(_manifest, validated, execution):
                ssid = _safe_display_str(execution.get("ssid", validated.get("ssid")), 128)
                if not ssid:
                    return None
                auth_configured = bool(execution.get("password", validated.get("password", "")))
                loc = f"wifi:{ssid}"[:160]
                return {
                    "target_type": "network.wifi",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Connect to WiFi network",
                        "target": loc,
                        "values": {"ssid": ssid, "auth_configured": auth_configured},
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.wifi_connect.v1",
                target_required=True,
                target_kind="network.wifi",
                resolver=resolve_wifi_connect,
            )
        elif tool.name == "gpio_write":
            def resolve_gpio_write(_manifest, validated, execution):
                try:
                    pin = int(execution.get("pin", validated.get("pin")))
                    value = int(execution.get("value", validated.get("value")))
                except (TypeError, ValueError):
                    return None
                if pin < 0 or value not in (0, 1):
                    return None
                loc = f"gpio:{pin}"
                return {
                    "target_type": "hardware.gpio",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Write GPIO pin",
                        "target": loc,
                        "values": {"pin": pin, "value": value},
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.gpio_write.v1",
                target_required=True,
                target_kind="hardware.gpio",
                resolver=resolve_gpio_write,
            )
        elif tool.name == "gpio_read":
            def resolve_gpio_read(_manifest, validated, execution):
                try:
                    pin = int(execution.get("pin", validated.get("pin")))
                except (TypeError, ValueError):
                    return None
                if pin < 0:
                    return None
                loc = f"gpio:{pin}"
                return {
                    "target_type": "hardware.gpio",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Read GPIO pin",
                        "target": loc,
                        "values": {"pin": pin},
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.gpio_read.v1",
                target_required=True,
                target_kind="hardware.gpio",
                resolver=resolve_gpio_read,
            )
        elif tool.name == "i2c_transfer":
            def resolve_i2c(_manifest, validated, execution):
                try:
                    bus = int(execution.get("bus", validated.get("bus")))
                    addr = int(execution.get("addr", validated.get("addr")))
                    read_len = int(execution.get("read_len", validated.get("read_len", 0)))
                except (TypeError, ValueError):
                    return None
                if not (0 <= bus <= 255 and 0 <= addr <= 127 and read_len >= 0):
                    return None
                raw_write = str(execution.get("write", validated.get("write", "")) or "").strip()
                write_bytes = len(raw_write) // 2 if raw_write else 0
                loc = f"i2c:{bus}:0x{addr:02x}"
                return {
                    "target_type": "hardware.i2c",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Perform I2C bus transfer",
                        "target": loc,
                        "values": {"bus": bus, "addr": addr, "write_bytes": write_bytes, "read_len": read_len},
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.i2c_transfer.v1",
                target_required=True,
                target_kind="hardware.i2c",
                resolver=resolve_i2c,
            )
        elif tool.name == "spi_transfer":
            def resolve_spi(_manifest, validated, execution):
                device = _safe_display_str(execution.get("device", validated.get("device", "/dev/spidev0.0")) or "/dev/spidev0.0", 160)
                if not device or "\x00" in device:
                    return None
                try:
                    speed = int(execution.get("speed", validated.get("speed", 1000000)))
                except (TypeError, ValueError):
                    return None
                raw_data = str(execution.get("data", validated.get("data", "")) or "").strip()
                data_bytes = len(raw_data) // 2 if raw_data else 0
                loc = f"spi:{device}"[:200]
                return {
                    "target_type": "hardware.spi",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Perform SPI bus transfer",
                        "target": loc,
                        "values": {"device": device, "data_bytes": data_bytes, "speed": speed},
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.spi_transfer.v1",
                target_required=True,
                target_kind="hardware.spi",
                resolver=resolve_spi,
            )
        elif tool.name in {"serial_write", "serial_read"}:
            def resolve_serial(_manifest, validated, execution, *, name=tool.name):
                port = _safe_display_str(execution.get("port", validated.get("port")), 160)
                if not port or "\x00" in port:
                    return None
                try:
                    baud = int(execution.get("baud", validated.get("baud", 9600)))
                except (TypeError, ValueError):
                    return None
                loc = f"serial:{port}"[:200]
                values: dict[str, object] = {"port": port, "baud": baud}
                if name == "serial_write":
                    values["write_bytes"] = len(str(execution.get("data", validated.get("data", "")) or "").encode("utf-8", errors="ignore"))
                    action = "Write to serial port"
                else:
                    values["timeout"] = int(execution.get("timeout", validated.get("timeout", 2)))
                    action = "Read from serial port"
                return {
                    "target_type": "hardware.serial",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": action,
                        "target": loc,
                        "values": values,
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id=f"lila.target.{tool.name}.v1",
                target_required=True,
                target_kind="hardware.serial",
                resolver=resolve_serial,
            )
        elif tool.name == "screen_capture":
            def resolve_screen_capture(_manifest, validated, execution):
                scope = _safe_display_str(execution.get("scope", validated.get("scope", "window")) or "window", 32).lower()
                label = _safe_display_str(execution.get("target_label", validated.get("target_label", "desktop")) or "desktop", 120) or "desktop"
                out_path = _safe_display_str(execution.get("output_path", validated.get("output_path", "/tmp/lila_screen.png")), 180)
                gesture = str(execution.get("owner_gesture_id", validated.get("owner_gesture_id", "")) or "").strip()
                loc = f"screen:{scope}:{label}"[:220]
                return {
                    "target_type": "perception.screen",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Capture screen contents",
                        "target": loc,
                        "values": {
                            "scope": scope,
                            "target_label": label,
                            "output_path": out_path,
                            "gesture_bound": bool(gesture),
                        },
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.screen_capture.v1",
                target_required=True,
                target_kind="perception.screen",
                resolver=resolve_screen_capture,
            )
        elif tool.name == "computer_observe":
            def resolve_computer_observe(_manifest, validated, execution):
                scope = _safe_display_str(execution.get("scope", validated.get("scope", "window")) or "window", 32).lower()
                label = _safe_display_str(execution.get("target_label", validated.get("target_label", "desktop")) or "desktop", 120) or "desktop"
                gesture = str(execution.get("owner_gesture_id", validated.get("owner_gesture_id", "")) or "").strip()
                loc = f"observe:{scope}:{label}"[:220]
                return {
                    "target_type": "perception.screen",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Observe screen state",
                        "target": loc,
                        "values": {
                            "scope": scope,
                            "target_label": label,
                            "gesture_bound": bool(gesture),
                        },
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.computer_observe.v1",
                target_required=True,
                target_kind="perception.screen",
                resolver=resolve_computer_observe,
            )
        elif tool.name == "computer_act":
            def resolve_computer_act(_manifest, validated, execution):
                kind = _safe_display_str(execution.get("action_kind", validated.get("action_kind")), 40).lower()
                if not kind:
                    return None
                cap_id = _safe_display_str(execution.get("capture_id", validated.get("capture_id", "")) or "unbound", 120) or "unbound"
                loc = f"ui:{kind}:{cap_id}"[:220]
                values: dict[str, object] = {"action_kind": kind, "capture_id": cap_id}
                x = execution.get("x", validated.get("x"))
                y = execution.get("y", validated.get("y"))
                if x is not None:
                    values["x"] = int(x)
                if y is not None:
                    values["y"] = int(y)
                button = _safe_display_str(execution.get("button", validated.get("button", "")), 24)
                if kind == "click" and button:
                    values["button"] = button
                    values["clicks"] = int(execution.get("clicks", validated.get("clicks", 1)) or 1)
                win = _safe_display_str(execution.get("window", validated.get("window", "")), 120)
                if win:
                    values["window"] = win
                keys = _safe_display_str(execution.get("keys", validated.get("keys", "")), 80)
                if keys:
                    values["keys"] = keys
                raw_text = execution.get("text", validated.get("text", ""))
                if raw_text:
                    values["text_length"] = len(str(raw_text))
                return {
                    "target_type": "interaction.ui",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": f"Execute UI action ({kind})",
                        "target": loc,
                        "values": values,
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.computer_act.v1",
                target_required=True,
                target_kind="interaction.ui",
                resolver=resolve_computer_act,
            )
        elif tool.name == "compose_workflow":
            def resolve_compose_workflow(_manifest, validated, execution):
                raw_wf = execution.get("workflow_json", validated.get("workflow_json"))
                if not isinstance(raw_wf, str) or not raw_wf.strip() or len(raw_wf) > 65536:
                    return None
                try:
                    wf = json.loads(raw_wf)
                except Exception:
                    return None
                if not isinstance(wf, dict):
                    return None
                wf_id = _safe_display_str(wf.get("workflow_id"), 80)
                wf_name = _safe_display_str(wf.get("name"), 120)
                steps = wf.get("steps")
                if not wf_id or not wf_name or not isinstance(steps, list) or not steps:
                    return None
                wf_sha = hashlib.sha256(raw_wf.encode("utf-8")).hexdigest()
                step_tools = [
                    _safe_display_str(step.get("tool_name"), 64)
                    for step in steps[:16]
                    if isinstance(step, dict) and step.get("tool_name")
                ]
                loc = f"workflow:{wf_id}:{wf_sha[:12]}"[:220]
                return {
                    "target_type": "harness.workflow",
                    "canonical_location": loc,
                    "workflow_sha256": wf_sha,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Execute composite workflow",
                        "target": loc,
                        "values": {
                            "workflow_id": wf_id,
                            "name": wf_name,
                            "step_count": len(steps),
                            "step_tools": step_tools,
                            "workflow_sha256": wf_sha,
                        },
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.compose_workflow.v1",
                target_required=True,
                target_kind="harness.workflow",
                resolver=resolve_compose_workflow,
            )
        elif tool.name == "open_url":
            def resolve_open_url(_manifest, validated, execution):
                raw_url = execution.get("url", validated.get("url"))
                if not isinstance(raw_url, str):
                    return None
                raw_url = raw_url.strip()
                if not raw_url or any(ch.isspace() or ord(ch) < 32 for ch in raw_url):
                    return None
                parsed = urlparse(raw_url)
                if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
                    return None
                browser = str(execution.get("browser", validated.get("browser", "default")) or "default").strip().lower()
                if browser not in {"default", "chrome", "edge", "firefox"}:
                    return None
                target_os = str(execution.get("target_os", validated.get("target_os", "auto")) or "auto").strip().lower()
                if target_os not in {"auto", "windows", "linux"}:
                    return None
                url_sha = hashlib.sha256(raw_url.encode("utf-8")).hexdigest()
                loc = f"url:{parsed.scheme.lower()}://{parsed.netloc}{parsed.path}"[:220]
                return {
                    "target_type": "interaction.browser_url",
                    "canonical_location": loc,
                    "url_sha256": url_sha,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Open URL in browser",
                        "target": loc,
                        "values": {
                            "browser": browser,
                            "target_os": target_os,
                            "host": parsed.netloc,
                            "url_sha256": url_sha,
                        },
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.open_url.v1",
                target_required=True,
                target_kind="interaction.browser_url",
                resolver=resolve_open_url,
            )
        elif tool.name == "open_app":
            def resolve_open_app(_manifest, validated, execution):
                raw_app = execution.get("app", validated.get("app"))
                if not isinstance(raw_app, str):
                    return None
                raw_app = raw_app.strip()
                if not raw_app or re.search(r"[;&|`$><\r\n]", raw_app):
                    return None
                raw_args = execution.get("args", validated.get("args", ""))
                if raw_args is None:
                    raw_args = ""
                if not isinstance(raw_args, str):
                    return None
                raw_args = raw_args.strip()
                if raw_args and re.search(r"[;&|`$><\r\n]", raw_args):
                    return None
                target_os = str(execution.get("target_os", validated.get("target_os", "auto")) or "auto").strip().lower()
                if target_os not in {"auto", "windows", "linux"}:
                    return None
                loc = f"app:{target_os}:{raw_app.lower()}"[:180]
                return {
                    "target_type": "process.launch_application",
                    "canonical_location": loc,
                    "resolver_version": "1",
                    "display": {
                        "reviewed": True,
                        "action": "Launch desktop application",
                        "target": loc,
                        "values": {
                            "app": _safe_display_str(raw_app, 120),
                            "args_preview": _safe_display_str(raw_args, 120),
                            "target_os": target_os,
                        },
                    },
                }

            target_resolvers.register(
                manifest,
                resolver_id="lila.target.open_app.v1",
                target_required=True,
                target_kind="process.launch_application",
                resolver=resolve_open_app,
            )
        # Note: `power_action` intentionally stays without a reviewed resolver so
        # `test_daemon_target_presentation.py` keeps verifying fail-closed behavior.

    pending = PendingInvocationRegistry(
        capabilities=capabilities,
        target_resolvers=target_resolvers,
        lifetime_seconds=120.0,
    )
    service = ApprovalContinuationService(
        pending_registry=pending,
        owner_secret_provider=_ProcessPlaceholderSecretProvider(profile.key_id),
        challenge_lifetime_seconds=60.0,
        execution_target_adapters={
            LEGACY_CAPABILITY_IDS["file_read"]: FileReadExecutionTargetAdapter(),
            **security_adapters,
        },
    )
    service._computer_use_approval_gate = computer_use_approval_gate
    return service
