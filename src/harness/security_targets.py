"""Harness-owned exact target bindings for native security operations.

OIA authenticates owner decisions. These functions describe and lease targets;
they never dispatch a security operation or grant authority during discovery.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .capabilities import NATIVE_SECURITY_CAPABILITY_IDS
from .file_targets import FileTargetError, describe_file_target, open_verified_file


def _digest(value) -> str:
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(value).hexdigest()


def _snapshot(provider, investigation_id: str) -> tuple[str, int]:
    digest, count = hashlib.sha256(), 0
    for offset in range(0, 10000000, 500):
        items = provider.workspace.list_items(investigation_id, limit=500, offset=offset)
        for item in items:
            digest.update(json.dumps(item.to_dict(), sort_keys=True, separators=(",", ":")).encode())
            digest.update(b"\n")
        count += len(items)
        if len(items) < 500:
            break
    else:
        raise FileTargetError("security.snapshot_resource_limit")
    for offset in range(0, 10000000, 500):
        rows = provider.workspace.list_relations(investigation_id, limit=500, offset=offset)
        digest.update(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())
        if len(rows) < 500:
            break
    last = 0
    while True:
        rows = provider.workspace.list_artifacts(investigation_id, limit=500, after_id=last)
        digest.update(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())
        if len(rows) < 500:
            break
        last = rows[-1]["artifact_id"]
    digest.update(json.dumps(provider.workspace.get_checkpoint(investigation_id), sort_keys=True).encode())
    return digest.hexdigest(), count


@dataclass(frozen=True)
class EvidenceSnapshotLease:
    investigation_id: str


class SecurityExecutionTargetAdapter:
    def __init__(self, provider):
        self.provider = provider

    @contextmanager
    def open_target(self, invocation):
        identity = invocation.target_binding.identity
        if identity.get("target_type") == "filesystem.file":
            with open_verified_file(identity) as lease:
                yield lease
        elif identity.get("target_type") == "security.evidence_snapshot":
            if self.provider is None or self.provider.closed:
                raise FileTargetError("security.provider_unavailable")
            inv_id = identity["investigation_id"]
            digest, _ = _snapshot(self.provider, inv_id)
            if digest != identity["snapshot_sha256"]:
                raise FileTargetError("security.evidence_snapshot_changed")
            yield EvidenceSnapshotLease(inv_id)
        else:
            yield None


def register_security_target(manifest, tool, target_resolvers) -> bool:
    if tool.name not in NATIVE_SECURITY_CAPABILITY_IDS:
        return False
    name = tool.name
    provider = getattr(tool, "_native_security_provider", None)
    if name == "safety_tools_status":
        target_resolvers.register(manifest, resolver_id="lila.target.security_status.v1", target_required=False)
        return True

    def resolve(_manifest, validated, execution):
        args = execution
        if name == "research_profiles":
            if provider is None:
                return None
            from security_intel.engines.profile_engine import validate_username
            username = validate_username(args.get("username"), provider.policy)
            return {"target_type":"security.public_username", "canonical_location":"username:"+username,
                    "resolver_version":"1", "display":{"reviewed":True,"action":"Research public profile candidates",
                        "target":username,"values":{"platforms":args.get("platforms") or "reviewed catalog",
                                                      "deadline_seconds":args.get("total_seconds",120)}}}
        if name in {"config_safety_check", "read_safety_report", "analyze_public_metadata", "analyze_repository_archive"} and args.get("file_path"):
            descriptor = describe_file_target(args["file_path"])
            descriptor["display"] = {"reviewed":True, "action":"Analyze approved file", "target":descriptor["canonical_location"],
                                      "values":{"bytes":descriptor["size"], "operation":name}}
            return descriptor
        if name in {"public_research", "public_intelligence", "dns_intelligence", "derive_domain_candidates"}:
            raw = args.get("target")
            if not isinstance(raw, str) or provider is None:
                return None
            if args.get("domains") == "media":
                return None  # byte-oriented metadata operation gets its own lease
            subject = raw.split("/", 1)[0] if name == "public_intelligence" and "://" not in raw else raw
            target = provider.policy.validate_target(subject, tool_name=name)
            return {"target_type":"security.public_subject", "canonical_location":target, "resolver_version":"1",
                    "display":{"reviewed":True, "action":"Collect public intelligence", "target":target,
                               "values":{"areas":args.get("domains", ""), "max_depth":args.get("max_depth",1)}}}
        if name in {"connect_findings", "investigation_graph", "export_investigation"}:
            if provider is None:
                return None
            inv_id = args.get("investigation_id") or provider.evidence_store.default_investigation_id
            digest, count = _snapshot(provider, inv_id)
            return {"target_type":"security.evidence_snapshot", "canonical_location":"investigation:" + inv_id,
                    "investigation_id":inv_id, "snapshot_sha256":digest, "resolver_version":"1",
                    "display":{"reviewed":True, "action":"Correlate investigation evidence", "target":inv_id,
                               "values":{"observations":count, "snapshot_sha256":digest}}}
        if name == "evaluate_prompt_boundaries":
            evaluator = provider.adversarial_evaluator if provider else None
            if evaluator is None:
                raise ValueError("No inference-only evaluation target is configured")
            return {"target_type":"security.evaluation_target", "canonical_location":evaluator.target_id,
                    "configuration_sha256":_digest(provider.configuration_snapshot()), "resolver_version":"1",
                    "display":{"reviewed":True, "action":"Evaluate disposable prompt boundaries", "target":evaluator.target_id,
                               "values":{"scenarios":args.get("scenarios") or "reviewed native corpus", "seconds":args.get("deadline_seconds",120)}}}
        if name in {"discover_scoped_services", "assess_http_configuration", "validate_scoped_security", "retest_http_configuration"}:
            engine = provider.assessment_engine if provider else None
            if engine is None or not engine.enabled:
                raise ValueError("Controlled assessment is disabled or unconfigured")
            from urllib.parse import urlsplit
            if name == "discover_scoped_services":
                hosts = [x.strip() for x in args["targets"].split(",") if x.strip()]
                ports = [int(x) for x in args.get("ports", "").split(",") if x.strip()] or list(engine.scope.ports)
                if not 1 <= len(hosts) <= 32 or len(hosts)*len(ports) > engine.limits.max_requests:
                    raise ValueError("Assessment target/port budget exceeded")
                for host in hosts:
                    for port in ports:
                        engine._authorize("tcp_services", host, port)
                location = ",".join(hosts)
            elif name == "retest_http_configuration":
                saved = provider._load_host_record(args["receipt_id"], expected_kind="assessment")
                location = saved["private_url"]
                if not location or saved["scope_digest"] != engine.policy_digest:
                    raise ValueError("Retest conditions unavailable or scope changed")
                engine._url("http_configuration", location)
            elif name == "assess_http_configuration":
                location = args["url"]
                engine._url("http_configuration", location)
            else:
                check, location = args["check"], args.get("target", "")
                if check == "access_control":
                    case_id = args.get("case_id", "")
                    cases = getattr(engine, "access_cases", ())
                    if case_id not in cases:
                        raise ValueError("Unknown host-configured access-control case")
                    location = "case:" + case_id
                elif check in {"cors", "virtual_hosts"}:
                    engine._url("http_cors" if check == "cors" else "virtual_hosts", location)
                    if check == "virtual_hosts":
                        parsed = urlsplit(location)
                        for host in args.get("candidates", "").split(","):
                            engine._authorize("virtual_hosts", host.strip(), parsed.port or (443 if parsed.scheme == "https" else 80))
                elif check in {"snmp_system", "netbios_status"}:
                    engine._authorize(check, location, 161 if check == "snmp_system" else 137)
                    if check == "snmp_system" and args.get("credential_ref") not in engine.credential_refs:
                        raise ValueError("Unknown private credential reference")
                else:
                    raise ValueError("Unknown controlled validator")
            return {"target_type":"security.controlled_assessment", "canonical_location":location,
                    "scope_digest":engine.policy_digest, "input_sha256":_digest(validated), "resolver_version":"1",
                    "display":{"reviewed":True, "action":name.replace("_", " "), "target":location,
                               "values":{"scope_digest":engine.policy_digest,"inputs":validated}}}
        if name in {"extract_public_entities", "manage_investigation", "assess_advisory_applicability", "analyze_defensive_evidence", "plan_config_remediation"}:
            if len(json.dumps(validated).encode()) > 2097152:
                raise ValueError("Native input limit exceeded")
            digest = _digest(validated)
            return {"target_type":"security.supplied_content", "canonical_location":"content:sha256:"+digest,
                    "content_sha256":digest, "resolver_version":"1",
                    "display":{"reviewed":True,"action":name.replace("_", " "),"target":"SHA-256 " + digest,
                               "values":{"operation":name}}}
        key = {"prompt_safety_check":"text", "config_safety_check":"content", "read_safety_report":"report_json"}.get(name)
        if key is None:
            return None
        content = args.get(key, "")
        if not isinstance(content, str) or len(content.encode()) > 2097152:
            return None
        if not content and not (name == "prompt_safety_check" and args.get("run_regression")):
            return None
        digest = _digest(content.encode())
        return {"target_type":"security.supplied_content", "canonical_location":"content:sha256:" + digest,
                "content_sha256":digest, "resolver_version":"1",
                "display":{"reviewed":True, "action":"Analyze supplied content", "target":"SHA-256 " + digest,
                           "values":{"bytes":len(content.encode()), "operation":name}}}

    target_resolvers.register(manifest, resolver_id="lila.target.security_input.v1",
                              target_required=True, target_kind="security.analysis_input", resolver=resolve)
    return True
