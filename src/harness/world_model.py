"""
Environmental World Model — Live resource & relationship graph for Lila.

Maintains typed nodes (machine, os, service, device, network, filesystem) and
directed relationships, supports pluggable environment probes (including a safe
default local host/OS/filesystem/USB-serial prober), structured hardware/MCU
discovery, progressive capability disclosure, and JSON-safe serialization.
"""

from __future__ import annotations

import inspect
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


VALID_NODE_KINDS = frozenset({
    "machine",
    "os",
    "service",
    "device",
    "network",
    "filesystem",
})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip().lower()).strip("-")
    return cleaned or "unnamed"


@dataclass
class EnvironmentNode:
    """A resource or entity in the environmental world model."""

    node_id: str
    kind: str
    name: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    capabilities: List[str] = field(default_factory=list)
    updated_utc: str = field(default_factory=_utc_now_iso)

    def __post_init__(self) -> None:
        if not self.node_id or not isinstance(self.node_id, str):
            raise ValueError("EnvironmentNode.node_id must be a non-empty string.")
        if self.kind not in VALID_NODE_KINDS:
            raise ValueError(
                f"Invalid node kind '{self.kind}'. Must be one of: {sorted(VALID_NODE_KINDS)}"
            )
        if not self.name or not isinstance(self.name, str):
            raise ValueError("EnvironmentNode.name must be a non-empty string.")
        self.attributes = dict(self.attributes or {})
        self.capabilities = list(dict.fromkeys(str(c) for c in (self.capabilities or [])))
        if not self.updated_utc:
            self.updated_utc = _utc_now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "name": self.name,
            "attributes": dict(self.attributes),
            "capabilities": list(self.capabilities),
            "updated_utc": self.updated_utc,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EnvironmentNode":
        return cls(
            node_id=data["node_id"],
            kind=data["kind"],
            name=data["name"],
            attributes=dict(data.get("attributes") or {}),
            capabilities=list(data.get("capabilities") or []),
            updated_utc=data.get("updated_utc") or _utc_now_iso(),
        )


@dataclass
class EnvironmentEdge:
    """A directed relationship between two environment nodes."""

    src_id: str
    rel: str
    dst_id: str

    def __post_init__(self) -> None:
        if not self.src_id or not self.rel or not self.dst_id:
            raise ValueError("EnvironmentEdge requires non-empty src_id, rel, and dst_id.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "src_id": self.src_id,
            "rel": self.rel,
            "dst_id": self.dst_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EnvironmentEdge":
        return cls(
            src_id=data["src_id"],
            rel=data["rel"],
            dst_id=data["dst_id"],
        )


def _detect_usb_serial_ports() -> List[Dict[str, Any]]:
    """Safely detect attached USB/serial ports without failing if none exist."""
    detected: List[Dict[str, Any]] = []
    seen_ports: set[str] = set()

    # 1. Try pyserial if available.
    try:
        import serial.tools.list_ports  # type: ignore

        for port in serial.tools.list_ports.comports():
            dev = getattr(port, "device", None)
            if not dev or dev in seen_ports:
                continue
            seen_ports.add(dev)
            detected.append({
                "port": dev,
                "description": getattr(port, "description", "") or "",
                "hwid": getattr(port, "hwid", "") or "",
                "vid": getattr(port, "vid", None),
                "pid": getattr(port, "pid", None),
                "manufacturer": getattr(port, "manufacturer", None),
            })
    except Exception:
        pass

    # 2. Fallback scan of common POSIX USB-serial device paths.
    try:
        dev_dir = Path("/dev")
        if dev_dir.exists() and dev_dir.is_dir():
            for pattern in ("ttyUSB*", "ttyACM*", "cu.usb*"):
                for match in sorted(dev_dir.glob(pattern)):
                    port_str = str(match)
                    if port_str in seen_ports:
                        continue
                    seen_ports.add(port_str)
                    detected.append({
                        "port": port_str,
                        "description": "POSIX USB-serial device",
                        "hwid": "",
                    })
    except Exception:
        pass

    return detected


def _is_wsl_runtime() -> tuple[bool, str]:
    """Return (is_wsl, distro_name) without external subprocesses."""
    distro = os.environ.get("WSL_DISTRO_NAME", "").strip()
    if distro:
        return True, distro
    try:
        proc_ver = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
        if "microsoft" in proc_ver or "wsl" in proc_ver:
            return True, os.environ.get("WSL_DISTRO_NAME", "WSL")
    except OSError:
        pass
    return False, ""


def _detect_wsl_and_host_folders() -> Dict[str, Any]:
    """Discover native OS user folders and (when on WSL) mounted Windows drives/profile folders."""
    is_wsl, wsl_distro = _is_wsl_runtime()
    system_name = platform.system() or sys.platform
    home_dir = Path.home()
    cwd = Path.cwd()

    native_folders: Dict[str, str] = {"home": str(home_dir), "workspace": str(cwd)}
    for folder_name in ("Desktop", "Downloads", "Documents"):
        candidate = home_dir / folder_name
        if candidate.is_dir():
            native_folders[folder_name.lower()] = str(candidate)

    wsl_drives: List[str] = []
    windows_profile: Dict[str, str] = {}
    if is_wsl:
        mnt_root = Path("/mnt")
        if mnt_root.is_dir():
            try:
                for entry in sorted(mnt_root.iterdir(), key=lambda p: p.name):
                    if len(entry.name) == 1 and entry.name.isalpha() and entry.is_dir():
                        wsl_drives.append(str(entry))
            except OSError:
                pass

        users_dir = Path("/mnt/c/Users")
        if users_dir.is_dir():
            ignored = {"public", "default", "default user", "all users", "defaultuser0"}
            candidates: List[Path] = []
            try:
                for entry in users_dir.iterdir():
                    if entry.is_dir() and entry.name.lower() not in ignored:
                        candidates.append(entry)
            except OSError:
                candidates = []

            linux_user = (os.environ.get("USER") or os.environ.get("USERNAME") or "").casefold()

            def _profile_score(profile_dir: Path) -> tuple[int, float]:
                name_match = 2 if (linux_user and profile_dir.name.casefold() == linux_user) else 0
                has_downloads = 1 if (profile_dir / "Downloads").is_dir() else 0
                mtime = 0.0
                for sub in ("Downloads", "Desktop", "Documents"):
                    sub_path = profile_dir / sub
                    try:
                        if sub_path.is_dir():
                            mtime = max(mtime, sub_path.stat().st_mtime)
                    except OSError:
                        pass
                return (name_match + has_downloads, mtime)

            if candidates:
                best = max(candidates, key=_profile_score)
                windows_profile["windows_home"] = str(best)
                for folder_name in ("Desktop", "Downloads", "Documents"):
                    sub = best / folder_name
                    if sub.is_dir():
                        windows_profile[f"windows_{folder_name.lower()}"] = str(sub)

    known_folders = dict(native_folders)
    known_folders.update(windows_profile)
    # Friendly aliases prefer the live Windows folder under WSL when Linux home lacks files/folder
    for folder_name in ("downloads", "desktop", "documents"):
        win_path = windows_profile.get(f"windows_{folder_name}")
        lin_path = native_folders.get(folder_name)
        if win_path and (not lin_path or not any(Path(lin_path).iterdir())):
            known_folders[f"primary_{folder_name}"] = win_path
        elif lin_path:
            known_folders[f"primary_{folder_name}"] = lin_path
        elif win_path:
            known_folders[f"primary_{folder_name}"] = win_path

    return {
        "system": system_name,
        "is_wsl": is_wsl,
        "wsl_distro": wsl_distro,
        "native_home": str(home_dir),
        "cwd": str(cwd),
        "native_folders": native_folders,
        "windows_folders": windows_profile,
        "known_folders": known_folders,
        "wsl_drives": wsl_drives,
    }


_WINDOWS_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")


def translate_user_path(
    raw_path: str,
    world_model: Optional["EnvironmentalWorldModel"] = None,
) -> str:
    """Resolve Windows drive paths and friendly folder names safely without bypassing '..' checks."""
    if not isinstance(raw_path, str):
        return raw_path
    stripped = raw_path.strip()
    if not stripped or "\x00" in stripped:
        return raw_path

    # Preserve '..' traversal so security checks keep rejecting it.
    if ".." in Path(stripped.replace("\\", "/")).parts:
        return raw_path

    is_wsl, _ = _is_wsl_runtime()
    if is_wsl:
        win_match = _WINDOWS_DRIVE_RE.match(stripped)
        if win_match:
            drive = win_match.group(1).lower()
            rest = win_match.group(2).replace("\\", "/").lstrip("/")
            return f"/mnt/{drive}/{rest}" if rest else f"/mnt/{drive}"

    # Check if raw_path literally exists as-is before applying friendly folder aliases.
    try:
        expanded = Path(stripped).expanduser()
        if expanded.exists():
            return str(expanded)
    except (OSError, RuntimeError, ValueError):
        pass

    alias_key = re.sub(r"\s+", " ", stripped.rstrip("/\\").casefold())
    alias_map = {
        "download": "primary_downloads",
        "downloads": "primary_downloads",
        "download folder": "primary_downloads",
        "downloads folder": "primary_downloads",
        "my downloads": "primary_downloads",
        "desktop": "primary_desktop",
        "desktop folder": "primary_desktop",
        "documents": "primary_documents",
        "document": "primary_documents",
        "docs": "primary_documents",
        "documents folder": "primary_documents",
        "home": "home",
        "home folder": "home",
        "windows home": "windows_home",
        "windows downloads": "windows_downloads",
        "windows desktop": "windows_desktop",
        "windows documents": "windows_documents",
    }
    target_key = alias_map.get(alias_key)
    if target_key:
        folders: Dict[str, Any] = {}
        if world_model is not None:
            for fs_node in world_model.list_nodes(kind="filesystem"):
                kf = fs_node.attributes.get("known_folders")
                if isinstance(kf, dict):
                    folders.update(kf)
        if target_key not in folders:
            folders.update(_detect_wsl_and_host_folders().get("known_folders") or {})
        resolved = folders.get(target_key)
        if isinstance(resolved, str) and resolved:
            return resolved

    return raw_path


def default_local_environment_probe(world: "EnvironmentalWorldModel") -> Dict[str, Any]:
    """Safe default probe for local host, OS, filesystem, WSL/Windows folders, and USB-serial devices."""
    hostname = platform.node() or "localhost"
    machine_id = f"machine:{_slugify(hostname)}"
    os_id = f"os:{_slugify(platform.system() or sys.platform)}"
    fs_id = f"fs:{_slugify(hostname)}-root"
    host_info = _detect_wsl_and_host_folders()

    world.upsert_node(
        EnvironmentNode(
            node_id=machine_id,
            kind="machine",
            name=hostname,
            attributes={
                "hostname": hostname,
                "arch": platform.machine() or "unknown",
                "cpu_count": os.cpu_count() or 1,
                "python_version": platform.python_version(),
                "is_wsl": host_info["is_wsl"],
            },
            capabilities=["inspect_host", "run_process", "discover_devices"],
        )
    )

    world.upsert_node(
        EnvironmentNode(
            node_id=os_id,
            kind="os",
            name=f"{platform.system()} {platform.release()}".strip()
            + (f" (WSL: {host_info['wsl_distro']})" if host_info["is_wsl"] and host_info["wsl_distro"] else ""),
            attributes={
                "system": platform.system(),
                "release": platform.release(),
                "version": platform.version(),
                "platform": sys.platform,
                "is_wsl": host_info["is_wsl"],
                "wsl_distro": host_info["wsl_distro"],
                "wsl_drives": host_info["wsl_drives"],
            },
            capabilities=["process_exec", "env_read", "filesystem_access"],
        )
    )
    world.add_edge(machine_id, "runs_os", os_id)

    cwd = host_info["cwd"]
    world.upsert_node(
        EnvironmentNode(
            node_id=fs_id,
            kind="filesystem",
            name=cwd,
            attributes={
                "cwd": cwd,
                "sep": os.sep,
                "native_home": host_info["native_home"],
                "known_folders": host_info["known_folders"],
                "windows_folders": host_info["windows_folders"],
                "wsl_drives": host_info["wsl_drives"],
            },
            capabilities=["file_read", "file_write", "dir_list"],
        )
    )
    world.add_edge(machine_id, "mounts", fs_id)

    usb_ports = _detect_usb_serial_ports()
    for port_info in usb_ports:
        port = port_info["port"]
        dev_id = f"device:serial:{_slugify(port)}"
        world.upsert_node(
            EnvironmentNode(
                node_id=dev_id,
                kind="device",
                name=port_info.get("description") or port,
                attributes={
                    "transport": "usb_serial",
                    "port": port,
                    **{k: v for k, v in port_info.items() if v not in (None, "")},
                },
                capabilities=["serial_open", "serial_read", "serial_write"],
            )
        )
        world.add_edge(machine_id, "attached_device", dev_id)

    return {
        "machine_id": machine_id,
        "os_id": os_id,
        "fs_id": fs_id,
        "is_wsl": host_info["is_wsl"],
        "usb_serial_count": len(usb_ports),
    }


_PROBE_TIMEOUT_SECONDS = 1.5
_LSUSB_RE = re.compile(
    r"^Bus\s+(\d+)\s+Device\s+(\d+):\s+ID\s+([0-9a-fA-F]{4}):([0-9a-fA-F]{4})\s*(.*)$"
)


def _run_probe_command(argv: List[str], timeout: float = _PROBE_TIMEOUT_SECONDS) -> Optional[str]:
    """Run a local discovery CLI safely with a short timeout; return stdout or None."""
    exe = shutil.which(argv[0])
    if not exe:
        return None
    clamped_timeout = min(max(float(timeout), 0.1), _PROBE_TIMEOUT_SECONDS)
    try:
        proc = subprocess.run(
            [exe, *argv[1:]],
            capture_output=True,
            text=True,
            timeout=clamped_timeout,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout or ""
    except Exception:
        return None


def _infer_mcu_arch(description: str) -> str:
    lowered = description.lower()
    if any(k in lowered for k in ("esp32", "esp8266")):
        return "xtensa/riscv"
    if any(k in lowered for k in ("atmega", "arduino uno", "arduino mega", "avr")):
        return "avr"
    if any(k in lowered for k in ("rp2040", "pico")):
        return "arm-cortex-m0+"
    if any(k in lowered for k in ("stm32", "teensy", "cortex", "samd")):
        return "arm-cortex-m"
    return "mcu"


def _detect_lsusb_devices() -> List[Dict[str, Any]]:
    """Parse `lsusb` output on Linux without failing if absent or timed out."""
    if not sys.platform.startswith("linux") and not shutil.which("lsusb"):
        return []
    stdout = _run_probe_command(["lsusb"])
    if not stdout:
        return []
    devices: List[Dict[str, Any]] = []
    for line in stdout.splitlines():
        match = _LSUSB_RE.match(line.strip())
        if not match:
            continue
        bus, dev, vid, pid, desc = match.groups()
        desc_clean = desc.strip()
        if "root hub" in desc_clean.lower():
            continue
        devices.append({
            "bus": bus,
            "device": dev,
            "vid": vid.lower(),
            "pid": pid.lower(),
            "model": desc_clean or f"USB {vid}:{pid}",
        })
    return devices


def _detect_adb_devices() -> List[Dict[str, Any]]:
    """Parse `adb devices -l` output if `adb` is installed."""
    stdout = _run_probe_command(["adb", "devices", "-l"])
    if not stdout:
        return []
    devices: List[Dict[str, Any]] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if (
            not line
            or line.startswith("List of devices attached")
            or line.startswith("*")
        ):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        serial, state = parts[0], parts[1]
        kv: Dict[str, str] = {}
        for token in parts[2:]:
            if ":" in token:
                k, v = token.split(":", 1)
                kv[k] = v
        model = (kv.get("model") or kv.get("product") or serial).replace("_", " ")
        dev_tag = kv.get("device", "").lower()
        if "x86_64" in dev_tag or "x86_64" in model.lower():
            arch = "x86_64"
        elif "x86" in dev_tag:
            arch = "x86"
        elif state == "device":
            arch = "arm64"
        else:
            arch = "unknown"
        devices.append({
            "serial": serial,
            "state": state,
            "model": model,
            "arch": arch,
            "product": kv.get("product", ""),
            "device": kv.get("device", ""),
            "transport_id": kv.get("transport_id", ""),
        })
    return devices


def _detect_mtp_and_usb_mounts() -> List[Dict[str, Any]]:
    """Safely scan common Linux MTP/USB storage mount directories."""
    mounts: List[Dict[str, Any]] = []
    seen: set[str] = set()
    roots: List[Tuple[Path, str]] = [
        (Path("/media"), "usb_storage"),
        (Path("/mnt"), "usb_storage"),
        (Path("/run/media"), "usb_storage"),
    ]
    try:
        uid = os.getuid() if hasattr(os, "getuid") else None
        if uid is not None:
            roots.append((Path(f"/run/user/{uid}/gvfs"), "mtp"))
    except Exception:
        pass

    for root, default_transport in roots:
        try:
            if not root.exists() or not root.is_dir():
                continue
            for entry in sorted(root.iterdir()):
                if not entry.is_dir():
                    continue
                # /media/<user>/<volume> or /run/media/<user>/<volume>
                if root in (Path("/media"), Path("/run/media")):
                    try:
                        sub_entries = [p for p in sorted(entry.iterdir()) if p.is_dir()]
                    except Exception:
                        sub_entries = []
                    targets = sub_entries or [entry]
                else:
                    targets = [entry]
                for target in targets:
                    path_str = str(target)
                    if path_str in seen:
                        continue
                    seen.add(path_str)
                    is_mtp = "mtp" in target.name.lower() or default_transport == "mtp"
                    mounts.append({
                        "mount_path": path_str,
                        "model": target.name,
                        "transport": "mtp" if is_mtp else "usb_storage",
                    })
        except Exception:
            continue
    return mounts


def default_usb_phone_and_mcu_probe(world: "EnvironmentalWorldModel") -> Dict[str, Any]:
    """
    Safely probe attached USB devices (`lsusb`), Android phones (`adb devices -l`),
    MTP/USB storage mounts, and serial MCUs (`/dev/ttyUSB*`, `/dev/ttyACM*`).

    Uses short timeouts (<= 1.5s) and never fails when tools or devices are absent.
    Exposes read-only/inspection capabilities while noting OIA approval requirements
    for write/shell/flash actions.
    """
    machines = world.list_nodes(kind="machine")
    machine_id = (
        machines[0].node_id
        if machines
        else f"machine:{_slugify(platform.node() or 'localhost')}"
    )
    discovered_ids: List[str] = []

    usb_devices = _detect_lsusb_devices()
    for usb in usb_devices:
        node_id = f"device:usb:{usb['bus']}-{usb['device']}-{usb['vid']}-{usb['pid']}"
        model = usb["model"]
        is_mcu_like = any(
            kw in model.lower()
            for kw in ("arduino", "esp32", "ch340", "cp210", "ftdi", "stm32", "pico", "rp2040", "teensy", "serial", "uart")
        )
        arch = _infer_mcu_arch(model) if is_mcu_like else "unknown"
        caps = ["device.inspect", "usb.status"]
        if is_mcu_like:
            caps.append("serial.read")
        world.upsert_node(
            EnvironmentNode(
                node_id=node_id,
                kind="device",
                name=model,
                attributes={
                    "transport": "usb",
                    "serial": "",
                    "model": model,
                    "arch": arch,
                    "vid": usb["vid"],
                    "pid": usb["pid"],
                    "bus": usb["bus"],
                    "device": usb["device"],
                    "oia_approval_required_for": ["usb.write", "firmware.flash", "shell.exec"],
                },
                capabilities=caps,
            )
        )
        world.add_edge(machine_id, "attached_device", node_id)
        discovered_ids.append(node_id)

    adb_devices = _detect_adb_devices()
    for phone in adb_devices:
        node_id = f"device:adb:{_slugify(phone['serial'])}"
        world.upsert_node(
            EnvironmentNode(
                node_id=node_id,
                kind="device",
                name=phone["model"],
                attributes={
                    "transport": "adb",
                    "serial": phone["serial"],
                    "model": phone["model"],
                    "arch": phone["arch"],
                    "state": phone["state"],
                    "product": phone["product"],
                    "oia_approval_required_for": ["adb.shell", "adb.install", "adb.push", "adb.write"],
                },
                capabilities=["device.inspect", "adb.status"],
            )
        )
        world.add_edge(machine_id, "attached_device", node_id)
        discovered_ids.append(node_id)

    mounts = _detect_mtp_and_usb_mounts()
    for mount in mounts:
        node_id = f"device:mount:{_slugify(mount['mount_path'])}"
        world.upsert_node(
            EnvironmentNode(
                node_id=node_id,
                kind="device",
                name=mount["model"],
                attributes={
                    "transport": mount["transport"],
                    "serial": "",
                    "model": mount["model"],
                    "arch": "storage",
                    "mount_path": mount["mount_path"],
                    "oia_approval_required_for": ["storage.write", "storage.delete"],
                },
                capabilities=["device.inspect", "storage.read"],
            )
        )
        world.add_edge(machine_id, "attached_device", node_id)
        discovered_ids.append(node_id)

    serial_ports = _detect_usb_serial_ports()
    for port_info in serial_ports:
        port = port_info["port"]
        node_id = f"device:serial:{_slugify(port)}"
        desc = port_info.get("description") or port
        world.upsert_node(
            EnvironmentNode(
                node_id=node_id,
                kind="device",
                name=desc,
                attributes={
                    "transport": "usb_serial",
                    "serial": port_info.get("serial_number") or "",
                    "model": desc,
                    "arch": _infer_mcu_arch(desc),
                    "port": port,
                    "oia_approval_required_for": ["serial.write", "firmware.flash"],
                    **{k: v for k, v in port_info.items() if v not in (None, "")},
                },
                capabilities=["device.inspect", "serial.read"],
            )
        )
        world.add_edge(machine_id, "attached_device", node_id)
        discovered_ids.append(node_id)

    win_pnp: list[dict[str, Any]] = []
    if shutil.which("powershell.exe"):
        raw = _run_probe_command(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | "
                "Where-Object { $_.Class -in @('Ports','WPD','AndroidUsbDeviceClass','MODEM') } | "
                "Select-Object -First 20 Class,FriendlyName,InstanceId | ConvertTo-Json -Compress",
            ],
            timeout=1.5,
        )
        if raw:
            try:
                parsed = json.loads(raw)
                win_pnp = parsed if isinstance(parsed, list) else [parsed]
            except Exception:
                win_pnp = []
    for pnp in win_pnp:
        if not isinstance(pnp, dict):
            continue
        inst = str(pnp.get("InstanceId") or "").strip()
        fname = str(pnp.get("FriendlyName") or inst or "windows-device").strip()
        pnp_class = str(pnp.get("Class") or "").strip()
        if not inst:
            continue
        node_id = f"device:winpnp:{_slugify(inst[:48])}"
        is_phone = pnp_class in {"WPD", "AndroidUsbDeviceClass"}
        world.upsert_node(
            EnvironmentNode(
                node_id=node_id,
                kind="device",
                name=fname,
                attributes={
                    "transport": "windows_pnp",
                    "pnp_class": pnp_class,
                    "instance_id": inst,
                    "model": fname,
                    "arch": "arm64" if is_phone else _infer_mcu_arch(fname),
                    "oia_approval_required_for": ["device.write", "adb.shell", "firmware.flash"],
                },
                capabilities=["device.inspect", "usb.status"] + (["serial.read"] if pnp_class == "Ports" else []),
            )
        )
        world.add_edge(machine_id, "attached_device", node_id)
        discovered_ids.append(node_id)

    return {
        "usb_devices": len(usb_devices),
        "adb_devices": len(adb_devices),
        "storage_mounts": len(mounts),
        "serial_ports": len(serial_ports),
        "windows_pnp_devices": len(win_pnp),
        "serial_mcus": len(serial_ports),
        "device_ids": discovered_ids,
    }


class EnvironmentalWorldModel:
    """Live resource & relationship graph with probing, device discovery, and disclosure."""

    def __init__(self, register_default_probes: bool = True) -> None:
        self._nodes: Dict[str, EnvironmentNode] = {}
        self._edges: Dict[Tuple[str, str, str], EnvironmentEdge] = {}
        self._probes: Dict[str, Callable[..., Any]] = {}
        self._last_refresh_errors: Dict[str, str] = {}

        if register_default_probes:
            self.register_probe("local_host", default_local_environment_probe)
            self.register_probe("usb_phone_mcu", default_usb_phone_and_mcu_probe)

    # ------------------------------------------------------------------
    # Graph management
    # ------------------------------------------------------------------
    def upsert_node(self, node: EnvironmentNode) -> EnvironmentNode:
        self._nodes[node.node_id] = node
        return node

    def get_node(self, node_id: str) -> Optional[EnvironmentNode]:
        return self._nodes.get(node_id)

    def remove_node(self, node_id: str) -> bool:
        if node_id not in self._nodes:
            return False
        del self._nodes[node_id]
        self._edges = {
            k: e for k, e in self._edges.items()
            if e.src_id != node_id and e.dst_id != node_id
        }
        return True

    def list_nodes(self, kind: Optional[str] = None) -> List[EnvironmentNode]:
        nodes = list(self._nodes.values())
        if kind is not None:
            if kind not in VALID_NODE_KINDS:
                raise ValueError(f"Invalid node kind '{kind}'.")
            nodes = [n for n in nodes if n.kind == kind]
        return nodes

    def add_edge(self, src_id: str, rel: str, dst_id: str) -> EnvironmentEdge:
        edge = EnvironmentEdge(src_id=src_id, rel=rel, dst_id=dst_id)
        self._edges[(edge.src_id, edge.rel, edge.dst_id)] = edge
        return edge

    def get_edges(
        self,
        src_id: Optional[str] = None,
        rel: Optional[str] = None,
        dst_id: Optional[str] = None,
    ) -> List[EnvironmentEdge]:
        result: List[EnvironmentEdge] = []
        for edge in self._edges.values():
            if src_id is not None and edge.src_id != src_id:
                continue
            if rel is not None and edge.rel != rel:
                continue
            if dst_id is not None and edge.dst_id != dst_id:
                continue
            result.append(edge)
        return result

    def neighbors(
        self,
        node_id: str,
        rel: Optional[str] = None,
        direction: str = "out",
    ) -> List[EnvironmentNode]:
        if direction not in ("out", "in", "both"):
            raise ValueError("direction must be 'out', 'in', or 'both'")
        neighbor_ids: List[str] = []
        for edge in self._edges.values():
            if rel is not None and edge.rel != rel:
                continue
            if direction in ("out", "both") and edge.src_id == node_id:
                neighbor_ids.append(edge.dst_id)
            if direction in ("in", "both") and edge.dst_id == node_id:
                neighbor_ids.append(edge.src_id)
        seen: set[str] = set()
        nodes: List[EnvironmentNode] = []
        for nid in neighbor_ids:
            if nid not in seen and nid in self._nodes:
                seen.add(nid)
                nodes.append(self._nodes[nid])
        return nodes

    # ------------------------------------------------------------------
    # Probing & Device Discovery
    # ------------------------------------------------------------------
    def register_probe(self, name: str, probe_fn: Callable[..., Any]) -> None:
        if not name or not callable(probe_fn):
            raise ValueError("Probe requires a non-empty name and callable probe_fn.")
        self._probes[name] = probe_fn

    def refresh(self) -> Dict[str, Any]:
        """Run all registered probes safely and return a summary report."""
        results: Dict[str, Any] = {}
        self._last_refresh_errors = {}

        for name, probe_fn in self._probes.items():
            try:
                sig = inspect.signature(probe_fn)
                params = [
                    p for p in sig.parameters.values()
                    if p.kind in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                ]
                has_varargs = any(
                    p.kind == inspect.Parameter.VAR_POSITIONAL
                    for p in sig.parameters.values()
                )
                if params or has_varargs:
                    out = probe_fn(self)
                else:
                    out = probe_fn()

                if isinstance(out, dict):
                    for raw_node in out.get("nodes", []):
                        node = (
                            raw_node
                            if isinstance(raw_node, EnvironmentNode)
                            else EnvironmentNode.from_dict(raw_node)
                        )
                        self.upsert_node(node)
                    for raw_edge in out.get("edges", []):
                        edge = (
                            raw_edge
                            if isinstance(raw_edge, EnvironmentEdge)
                            else EnvironmentEdge.from_dict(raw_edge)
                        )
                        self.add_edge(edge.src_id, edge.rel, edge.dst_id)
                    for dev_spec in out.get("devices", []):
                        self.discover_device(dev_spec)

                results[name] = {"status": "ok", "output": out}
            except Exception as exc:
                self._last_refresh_errors[name] = str(exc)
                results[name] = {"status": "error", "error": str(exc)}

        return results

    def discover_device(self, device_spec: Dict[str, Any]) -> EnvironmentNode:
        """
        Register or update a hardware/MCU/peripheral device from a structured spec.

        Supports fields such as: node_id/device_id, name, arch, memory, interfaces,
        gpio, firmware, port, supported_ops/capabilities, host_id/parent_id.
        """
        if not isinstance(device_spec, dict):
            raise ValueError("device_spec must be a dictionary.")

        name = str(device_spec.get("name") or device_spec.get("model") or "unknown-device")
        raw_id = device_spec.get("node_id") or device_spec.get("device_id") or device_spec.get("id")
        node_id = str(raw_id) if raw_id else f"device:{_slugify(name)}"

        supported_ops = (
            device_spec.get("supported_ops")
            or device_spec.get("capabilities")
            or []
        )
        capabilities = [str(op) for op in supported_ops]

        known_meta_keys = {
            "arch",
            "memory",
            "interfaces",
            "gpio",
            "firmware",
            "port",
            "protocol",
            "baudrate",
            "vendor",
            "model",
            "board",
        }
        attributes: Dict[str, Any] = {}
        for key in known_meta_keys:
            if key in device_spec and device_spec[key] is not None:
                attributes[key] = device_spec[key]

        reserved = {"node_id", "device_id", "id", "name", "supported_ops", "capabilities", "host_id", "parent_id"}
        for key, value in device_spec.items():
            if key not in reserved and key not in attributes:
                attributes[key] = value

        node = EnvironmentNode(
            node_id=node_id,
            kind="device",
            name=name,
            attributes=attributes,
            capabilities=capabilities,
        )
        self.upsert_node(node)

        host_id = device_spec.get("host_id") or device_spec.get("parent_id")
        if not host_id:
            machines = self.list_nodes(kind="machine")
            if machines:
                host_id = machines[0].node_id
        if host_id:
            self.add_edge(str(host_id), "attached_device", node.node_id)

        return node

    # ------------------------------------------------------------------
    # Progressive Capability Disclosure
    # ------------------------------------------------------------------
    def query_possible_operations(
        self,
        node_id: str,
        include_related: bool = False,
    ) -> Dict[str, Any]:
        """
        Progressively disclose operations available on `node_id` (and optionally
        directly connected nodes when `include_related=True`).
        """
        node = self._nodes.get(node_id)
        if node is None:
            raise KeyError(f"Unknown environment node: '{node_id}'")

        operations: List[Dict[str, Any]] = []
        for cap in node.capabilities:
            op_entry: Dict[str, Any] = {
                "name": cap,
                "target": node.node_id,
                "kind": node.kind,
                "source": "direct",
            }
            if node.kind == "device":
                op_entry["device_context"] = {
                    k: node.attributes[k]
                    for k in ("arch", "interfaces", "gpio", "firmware", "port")
                    if k in node.attributes
                }
            operations.append(op_entry)

        related_nodes: List[Dict[str, Any]] = []
        if include_related:
            for edge in self.get_edges(src_id=node_id):
                dst = self._nodes.get(edge.dst_id)
                if dst is None:
                    continue
                related_nodes.append({
                    "node_id": dst.node_id,
                    "rel": edge.rel,
                    "kind": dst.kind,
                    "name": dst.name,
                    "capabilities": list(dst.capabilities),
                })
                for cap in dst.capabilities:
                    operations.append({
                        "name": cap,
                        "target": dst.node_id,
                        "kind": dst.kind,
                        "source": f"related:{edge.rel}",
                    })

        return {
            "node_id": node.node_id,
            "kind": node.kind,
            "name": node.name,
            "capabilities": list(node.capabilities),
            "operations": operations,
            "related_nodes": related_nodes,
        }

    def prompt_summary(self, max_chars: int = 900) -> str:
        """Return a concise, factual live system map for Lila's prompt context."""
        machines = self.list_nodes(kind="machine")
        oses = self.list_nodes(kind="os")
        filesystems = self.list_nodes(kind="filesystem")
        devices = self.list_nodes(kind="device")

        lines: List[str] = []
        if machines:
            m = machines[0]
            lines.append(
                f"- Machine: {m.name} ({m.attributes.get('arch', '?')}, "
                f"{m.attributes.get('cpu_count', '?')} CPUs)"
            )
        if oses:
            o = oses[0]
            wsl_note = ""
            if o.attributes.get("is_wsl"):
                drives = ", ".join(o.attributes.get("wsl_drives") or [])
                wsl_note = f" | Running in WSL; Windows drives mounted: {drives or 'none'}"
            lines.append(f"- OS runtime: {o.name}{wsl_note}")
        if filesystems:
            fs = filesystems[0]
            attrs = fs.attributes or {}
            lines.append(f"- Workspace: {attrs.get('cwd', fs.name)}")
            if attrs.get("native_home"):
                lines.append(f"- Linux/OS home: {attrs['native_home']}")
            win_folders = attrs.get("windows_folders") or {}
            if isinstance(win_folders, dict) and win_folders:
                win_parts = [
                    f"{k.replace('windows_', '')}={v}"
                    for k, v in sorted(win_folders.items())
                ]
                lines.append("- Windows folders: " + "; ".join(win_parts))
            else:
                known = attrs.get("known_folders") or {}
                std_parts = [
                    f"{k}={v}"
                    for k, v in sorted(known.items())
                    if k in {"downloads", "desktop", "documents"}
                ]
                if std_parts:
                    lines.append("- Standard folders: " + "; ".join(std_parts))
        if devices:
            dev_names = [d.name for d in devices[:6]]
            extra = f" (+{len(devices) - 6} more)" if len(devices) > 6 else ""
            lines.append("- Attached devices: " + ", ".join(dev_names) + extra)

        text = "\n".join(lines).strip()
        return text[:max_chars]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "nodes": [n.to_dict() for n in self._nodes.values()],
            "edges": [e.to_dict() for e in self._edges.values()],
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        register_default_probes: bool = False,
    ) -> "EnvironmentalWorldModel":
        model = cls(register_default_probes=register_default_probes)
        for raw_node in data.get("nodes", []):
            model.upsert_node(EnvironmentNode.from_dict(raw_node))
        for raw_edge in data.get("edges", []):
            edge = EnvironmentEdge.from_dict(raw_edge)
            model.add_edge(edge.src_id, edge.rel, edge.dst_id)
        return model
