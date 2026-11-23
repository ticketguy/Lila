"""Phase 4 Computer-Use Adapter built over M7 VisualPerceptionBroker.

Enforces fail-closed invariants:
- Observation registers transient captures via VisualPerceptionBroker (VISION_OBSERVE).
- Consequential UI actions (CLICK, TYPE_TEXT, KEY_COMBO, FOCUS_WINDOW) require:
  1. A non-empty, fresh capture_id revalidated for COMPUTER_INTERACTION.
  2. An explicit approval_gate that approves the provided approval_token.
  3. A configured input_backend to execute the action.
- Post-action visual verification captures/verifies updated screen state when
  post-action observation inputs or a capture_backend + gesture token are provided.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import inspect
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Callable, Optional

from .visual_perception import (
    CaptureScope,
    PerceptionCapability,
    TransientScreenObservation,
    VisualPerceptionBroker,
)


class ComputerActionKind(str, Enum):
    OBSERVE = "observe"
    CLICK = "click"
    TYPE_TEXT = "type_text"
    KEY_COMBO = "key_combo"
    FOCUS_WINDOW = "focus_window"


CONSEQUENTIAL_ACTIONS = frozenset(
    {
        ComputerActionKind.CLICK,
        ComputerActionKind.TYPE_TEXT,
        ComputerActionKind.KEY_COMBO,
        ComputerActionKind.FOCUS_WINDOW,
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ScreenObservation:
    capture_id: str
    width: int
    height: int
    ocr_text: str = ""
    ui_elements: list[dict[str, Any]] = field(default_factory=list)
    timestamp_utc: str = field(default_factory=_utc_now_iso)
    target_label: str = ""
    image_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "capture_id": self.capture_id,
            "width": self.width,
            "height": self.height,
            "ocr_text": self.ocr_text,
            "ui_elements": list(self.ui_elements),
            "timestamp_utc": self.timestamp_utc,
            "target_label": self.target_label,
            "image_digest": self.image_digest,
        }


@dataclass(frozen=True)
class ComputerActionResult:
    success: bool
    action_kind: ComputerActionKind
    capture_id: str
    verified: bool
    action_result: Any = None
    post_capture_id: Optional[str] = None
    screen_changed: Optional[bool] = None
    post_observation: Optional[ScreenObservation] = None
    timestamp_utc: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "action_kind": self.action_kind.value,
            "capture_id": self.capture_id,
            "verified": self.verified,
            "action_result": self.action_result,
            "post_capture_id": self.post_capture_id,
            "screen_changed": self.screen_changed,
            "post_observation": self.post_observation.to_dict() if self.post_observation else None,
            "timestamp_utc": self.timestamp_utc,
        }


class ComputerUseAdapter:
    """Fail-closed adapter for screen observation and approved UI interaction."""

    def __init__(
        self,
        broker: Optional[VisualPerceptionBroker] = None,
        *,
        approval_gate: Optional[Any] = None,
        capture_backend: Optional[Any] = None,
        input_backend: Optional[Any] = None,
    ) -> None:
        self._broker = broker if broker is not None else VisualPerceptionBroker()
        self._approval_gate = approval_gate
        self._capture_backend = capture_backend
        self._input_backend = input_backend
        self._observations: dict[str, ScreenObservation] = {}

    @property
    def broker(self) -> VisualPerceptionBroker:
        return self._broker

    def get_observation(self, capture_id: str) -> Optional[ScreenObservation]:
        return self._observations.get(capture_id)

    def observe_screen(
        self,
        *,
        initiator: str = "owner_gesture",
        owner_gesture_id: Optional[str] = None,
        scope: CaptureScope = CaptureScope.WINDOW,
        target_label: str = "desktop",
        image_bytes: Optional[bytes] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        ocr_text: Optional[str] = None,
        ui_elements: Optional[list[dict[str, Any]]] = None,
        ttl_s: Optional[float] = None,
        require_signed_token: bool = True,
        **backend_kwargs: Any,
    ) -> ScreenObservation:
        """Capture or record screen state and register it with VisualPerceptionBroker (VISION_OBSERVE)."""
        payload: dict[str, Any] = {}
        if image_bytes is None and self._capture_backend is not None:
            payload = self._invoke_capture_backend(
                scope=scope,
                target_label=target_label,
                **backend_kwargs,
            )
            image_bytes = payload.get("image_bytes")
            if width is None:
                width = payload.get("width")
            if height is None:
                height = payload.get("height")
            if ocr_text is None:
                ocr_text = payload.get("ocr_text", "")
            if ui_elements is None:
                ui_elements = payload.get("ui_elements", [])
            if target_label == "desktop" and payload.get("target_label"):
                target_label = str(payload["target_label"])

        if image_bytes is None:
            raise ValueError("image_bytes is required when no capture_backend provides screen bytes.")
        if width is None or height is None:
            raise ValueError("width and height are required for screen observation.")

        transient_obs = self._broker.capture_explicit(
            initiator=initiator,
            owner_gesture_id=owner_gesture_id,
            scope=scope,
            target_label=target_label,
            image_bytes=image_bytes,
            width=int(width),
            height=int(height),
            ttl_s=ttl_s,
            require_signed_token=require_signed_token,
        )
        # Register/verify VISION_OBSERVE capability on the fresh capture.
        self._broker.observe_vision_metadata(transient_obs.capture_id)
        resolved_ocr = (ocr_text or "").strip()
        if resolved_ocr:
            self._broker.extract_ocr_uia_text(transient_obs.capture_id, uia_text=resolved_ocr)
        else:
            ocr_result = self._broker.extract_ocr_uia_text(transient_obs.capture_id)
            resolved_ocr = str(ocr_result.get("extracted_text") or "").strip()

        observation = ScreenObservation(
            capture_id=transient_obs.capture_id,
            width=transient_obs.width,
            height=transient_obs.height,
            ocr_text=resolved_ocr,
            ui_elements=list(ui_elements or []),
            timestamp_utc=_utc_now_iso(),
            target_label=transient_obs.target_label,
            image_digest=transient_obs.image_digest,
        )
        self._observations[observation.capture_id] = observation
        return observation

    def execute_action(
        self,
        action_kind: ComputerActionKind | str,
        *,
        capture_id: Optional[str],
        approval_token: Optional[str] = None,
        expected_digest: Optional[str] = None,
        post_action_gesture_id: Optional[str] = None,
        post_capture_scope: CaptureScope = CaptureScope.WINDOW,
        post_target_label: str = "desktop",
        **action_params: Any,
    ) -> ComputerActionResult:
        """Execute a computer-use action after failing closed on capture freshness and approval."""
        kind = (
            action_kind
            if isinstance(action_kind, ComputerActionKind)
            else ComputerActionKind(str(action_kind).lower())
        )

        if not capture_id or not isinstance(capture_id, str) or not capture_id.strip():
            raise PermissionError("Missing capture_id; cannot execute computer-use action without a fresh observation.")

        if kind == ComputerActionKind.OBSERVE:
            transient_obs = self._broker.revalidate_for_action(
                capture_id,
                PerceptionCapability.VISION_OBSERVE,
                expected_digest=expected_digest,
            )
            obs = self._observations.get(capture_id)
            return ComputerActionResult(
                success=True,
                action_kind=kind,
                capture_id=transient_obs.capture_id,
                verified=True,
                action_result={"capture": transient_obs.to_public_dict()},
                post_capture_id=transient_obs.capture_id,
                screen_changed=False,
                post_observation=obs,
            )

        # Consequential UI actions: revalidate capture for COMPUTER_INTERACTION first.
        pre_transient: TransientScreenObservation = self._broker.revalidate_for_action(
            capture_id,
            PerceptionCapability.COMPUTER_INTERACTION,
            expected_digest=expected_digest,
        )
        self._require_approval(kind, capture_id=capture_id, approval_token=approval_token, action_params=action_params)

        if self._input_backend is None:
            raise RuntimeError("No input_backend configured for computer-use action execution.")

        action_result = self._invoke_input_backend(kind, **action_params)
        post_obs, screen_changed = self._verify_post_action(
            pre_transient=pre_transient,
            post_action_gesture_id=post_action_gesture_id,
            scope=post_capture_scope,
            target_label=post_target_label,
        )
        return ComputerActionResult(
            success=True,
            action_kind=kind,
            capture_id=capture_id,
            verified=True,
            action_result=action_result,
            post_capture_id=post_obs.capture_id if post_obs else None,
            screen_changed=screen_changed,
            post_observation=post_obs,
        )

    def _require_approval(
        self,
        action_kind: ComputerActionKind,
        *,
        capture_id: str,
        approval_token: Optional[str],
        action_params: dict[str, Any],
    ) -> None:
        if action_kind not in CONSEQUENTIAL_ACTIONS:
            return
        if self._approval_gate is None:
            raise PermissionError(
                f"approval_gate is absent; consequential action {action_kind.value!r} denied (fail-closed)."
            )
        if not approval_token or not isinstance(approval_token, str) or not approval_token.strip():
            raise PermissionError(
                f"approval_token is required for consequential action {action_kind.value!r} (fail-closed)."
            )

        decision = self._call_approval_gate(
            action_kind=action_kind,
            capture_id=capture_id,
            approval_token=approval_token.strip(),
            params=dict(action_params),
        )
        approved = decision.get("approved") if isinstance(decision, dict) else getattr(decision, "approved", decision)
        if not bool(approved):
            raise PermissionError(
                f"approval_gate denied consequential action {action_kind.value!r}."
            )

    def _call_approval_gate(self, **kwargs: Any) -> Any:
        gate = self._approval_gate
        for method_name in ("authorize", "verify", "check", "approve"):
            method = getattr(gate, method_name, None)
            if callable(method):
                return self._invoke_flexible(method, **kwargs)
        if callable(gate):
            return self._invoke_flexible(gate, **kwargs)
        raise PermissionError("Configured approval_gate is not callable and has no authorize/verify/check method.")

    def _invoke_capture_backend(self, **kwargs: Any) -> dict[str, Any]:
        backend = self._capture_backend
        fn = getattr(backend, "capture", None) if not callable(backend) else backend
        if not callable(fn):
            raise RuntimeError("Configured capture_backend is not callable and has no capture() method.")
        result = self._invoke_flexible(fn, **kwargs)
        if isinstance(result, dict):
            return result
        if isinstance(result, ScreenObservation):
            return {
                "image_bytes": b"screen",
                "width": result.width,
                "height": result.height,
                "ocr_text": result.ocr_text,
                "ui_elements": result.ui_elements,
                "target_label": result.target_label,
            }
        raise TypeError(f"Unsupported capture_backend return type: {type(result).__name__}")

    def _invoke_input_backend(self, action_kind: ComputerActionKind, **action_params: Any) -> Any:
        backend = self._input_backend
        fn = getattr(backend, "execute", None) if not callable(backend) else backend
        if not callable(fn):
            raise RuntimeError("Configured input_backend is not callable and has no execute() method.")
        return fn(action_kind, **action_params)

    def _verify_post_action(
        self,
        *,
        pre_transient: TransientScreenObservation,
        post_action_gesture_id: Optional[str],
        scope: CaptureScope,
        target_label: str,
    ) -> tuple[Optional[ScreenObservation], Optional[bool]]:
        if self._capture_backend is None or not post_action_gesture_id:
            return None, None
        post_obs = self.observe_screen(
            initiator="owner_gesture",
            owner_gesture_id=post_action_gesture_id,
            scope=scope,
            target_label=target_label,
        )
        pre_obs = self._observations.get(pre_transient.capture_id)
        changed = post_obs.image_digest != pre_transient.image_digest
        if not changed and pre_obs is not None:
            changed = (
                post_obs.ocr_text != pre_obs.ocr_text
                or post_obs.ui_elements != pre_obs.ui_elements
            )
        return post_obs, changed

    @staticmethod
    def _invoke_flexible(fn: Callable[..., Any], **kwargs: Any) -> Any:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return fn(**kwargs)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return fn(**kwargs)
        accepted = {k: v for k, v in kwargs.items() if k in params}
        return fn(**accepted)


def _is_wsl() -> bool:
    """Return True when running inside Windows Subsystem for Linux."""
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    return "microsoft" in platform.release().lower()


def _find_powershell() -> Optional[str]:
    """Locate powershell.exe / powershell for Windows or WSL->Windows interop."""
    for candidate in ("powershell.exe", "powershell"):
        found = shutil.which(candidate)
        if found:
            return found
    wsl_ps = Path("/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
    if wsl_ps.exists():
        return str(wsl_ps)
    return None


def _parse_png_dimensions(image_bytes: bytes) -> tuple[int, int]:
    """Extract (width, height) from a PNG IHDR chunk, or (0, 0) if unrecognized."""
    if len(image_bytes) >= 24 and image_bytes[:8] == b"\x89PNG\r\n\x1a\n" and image_bytes[12:16] == b"IHDR":
        width, height = struct.unpack(">II", image_bytes[16:24])
        return int(width), int(height)
    return 0, 0


class NativeScreenCaptureBackend:
    """Cross-platform native screen capture backend for Linux (X11/Wayland) and WSL->Windows."""

    def __init__(
        self,
        timeout_seconds: float = 10.0,
        *,
        prefer_windows: Optional[bool] = None,
    ) -> None:
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.prefer_windows = prefer_windows

    def _use_windows_interop(self) -> bool:
        if self.prefer_windows is not None:
            return self.prefer_windows
        if platform.system() == "Windows":
            return True
        if _is_wsl() and _find_powershell() is not None:
            return True
        return False

    def build_linux_command(
        self,
        output_path: str,
        *,
        region: Optional[tuple[int, int, int, int]] = None,
    ) -> tuple[str, list[str]]:
        """Select an available Linux screenshot tool and return (tool_name, argv)."""
        wayland = bool(os.environ.get("WAYLAND_DISPLAY"))
        x11 = bool(os.environ.get("DISPLAY"))
        if not wayland and not x11:
            raise RuntimeError("No display server available (DISPLAY and WAYLAND_DISPLAY are unset).")

        candidates: list[str] = (
            ["grim", "scrot", "gnome-screenshot", "import"]
            if wayland
            else ["scrot", "gnome-screenshot", "import", "grim"]
        )
        for tool in candidates:
            binary = shutil.which(tool)
            if not binary:
                continue
            if tool == "grim":
                if region is not None:
                    x, y, w, h = region
                    return tool, [binary, "-g", f"{int(x)},{int(y)} {int(w)}x{int(h)}", "-t", "png", output_path]
                return tool, [binary, "-t", "png", output_path]
            if tool == "scrot":
                if region is not None:
                    x, y, w, h = region
                    return tool, [binary, "-a", f"{int(x)},{int(y)},{int(w)},{int(h)}", "-o", output_path]
                return tool, [binary, "-o", output_path]
            if tool == "gnome-screenshot":
                return tool, [binary, "-f", output_path]
            if tool == "import":
                if region is not None:
                    x, y, w, h = region
                    return tool, [binary, "-window", "root", "-crop", f"{int(w)}x{int(h)}+{int(x)}+{int(y)}", output_path]
                return tool, [binary, "-window", "root", output_path]

        raise RuntimeError(
            "No supported Linux screen capture tool found (tried grim, scrot, gnome-screenshot, import)."
        )

    def build_windows_command(
        self,
        *,
        region: Optional[tuple[int, int, int, int]] = None,
    ) -> list[str]:
        """Build a bounded PowerShell command capturing the Windows desktop via System.Drawing.Bitmap."""
        ps_bin = _find_powershell()
        if not ps_bin:
            raise RuntimeError("powershell.exe is not available for Windows screen capture.")

        if region is not None:
            rx, ry, rw, rh = (int(v) for v in region)
            bounds_expr = (
                f"$bounds = New-Object System.Drawing.Rectangle {rx}, {ry}, {rw}, {rh}"
            )
        else:
            bounds_expr = "$bounds = [System.Windows.Forms.SystemInformation]::VirtualScreen"

        ps_script = "; ".join(
            [
                "Add-Type -AssemblyName System.Windows.Forms,System.Drawing",
                bounds_expr,
                "$bmp = New-Object System.Drawing.Bitmap $bounds.Width, $bounds.Height",
                "$g = [System.Drawing.Graphics]::FromImage($bmp)",
                "$g.CopyFromScreen($bounds.Location, [System.Drawing.Point]::Empty, $bounds.Size)",
                "$ms = New-Object System.IO.MemoryStream",
                "$bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)",
                "$g.Dispose(); $bmp.Dispose()",
                "$b64 = [Convert]::ToBase64String($ms.ToArray()); $ms.Dispose()",
                "@{width=$bounds.Width;height=$bounds.Height;png_base64=$b64} | ConvertTo-Json -Compress",
            ]
        )
        return [ps_bin, "-NoProfile", "-NonInteractive", "-Command", ps_script]

    def capture(
        self,
        *,
        scope: CaptureScope = CaptureScope.WINDOW,
        target_label: str = "desktop",
        region: Optional[tuple[int, int, int, int]] = None,
    ) -> dict[str, Any]:
        """Capture screen bytes and metadata with bounded timeouts."""
        if self._use_windows_interop():
            return self._capture_windows(target_label=target_label, region=region)
        return self._capture_linux(target_label=target_label, region=region)

    def _capture_linux(
        self,
        *,
        target_label: str,
        region: Optional[tuple[int, int, int, int]],
    ) -> dict[str, Any]:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            tool, argv = self.build_linux_command(tmp_path, region=region)
            try:
                proc = subprocess.run(
                    argv,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"Screen capture timed out after {self.timeout_seconds}s ({tool})."
                ) from exc
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
                raise RuntimeError(f"Linux screen capture failed ({tool}): {detail}")
            image_bytes = Path(tmp_path).read_bytes()
            if not image_bytes:
                raise RuntimeError(f"Linux screen capture ({tool}) produced empty image.")
            width, height = _parse_png_dimensions(image_bytes)
            if width <= 0 or height <= 0:
                width, height = (region[2], region[3]) if region else (1920, 1080)
            return {
                "image_bytes": image_bytes,
                "width": width,
                "height": height,
                "target_label": target_label or "desktop",
                "backend": f"linux:{tool}",
            }
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def _capture_windows(
        self,
        *,
        target_label: str,
        region: Optional[tuple[int, int, int, int]],
    ) -> dict[str, Any]:
        desktop_exe = Path("/mnt/c/Users/USER/AppData/Local/LilaDesktop/VoiceInput/app/Lila.Desktop.exe")
        if desktop_exe.is_file():
            win_tmp_dir = Path("/mnt/c/Users/USER/AppData/Local/Temp")
            win_tmp_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_posix = tempfile.mkstemp(prefix="lila-cap-", suffix=".png", dir=str(win_tmp_dir))
            os.close(fd)
            win_path = "C:\\Users\\USER\\AppData\\Local\\Temp\\" + Path(tmp_posix).name
            cmd = [str(desktop_exe), "--capture-screen", win_path]
            if region is not None:
                rx, ry, rw, rh = [int(v) for v in region]
                cmd.extend([str(rx), str(ry), str(rw), str(rh)])
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                try:
                    os.unlink(tmp_posix)
                except OSError:
                    pass
                raise RuntimeError(
                    f"Windows screen capture timed out after {self.timeout_seconds}s."
                ) from exc
            try:
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
                    raise RuntimeError(f"Windows screen capture failed: {detail}")
                if not Path(tmp_posix).is_file() or Path(tmp_posix).stat().st_size == 0:
                    raise RuntimeError("Windows screen capture produced an empty PNG file.")
                image_bytes = Path(tmp_posix).read_bytes()
                raw_out = (proc.stdout or "").strip()
                meta = json.loads(raw_out) if raw_out.startswith("{") else {}
                width = int(meta.get("width") or 0)
                height = int(meta.get("height") or 0)
                if width <= 0 or height <= 0:
                    width, height = _png_dimensions(image_bytes)
                return {
                    "image_bytes": image_bytes,
                    "width": width,
                    "height": height,
                    "target_label": target_label or "desktop",
                    "backend": "windows:lila-desktop",
                }
            finally:
                try:
                    os.unlink(tmp_posix)
                except OSError:
                    pass

        argv = self.build_windows_command(region=region)
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Windows screen capture timed out after {self.timeout_seconds}s."
            ) from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
            raise RuntimeError(f"Windows screen capture failed: {detail}")
        try:
            payload = json.loads((proc.stdout or "").strip())
            image_bytes = base64.b64decode(payload["png_base64"])
            width = int(payload["width"])
            height = int(payload["height"])
        except Exception as exc:
            raise RuntimeError(f"Invalid Windows screen capture response: {exc}") from exc
        return {
            "image_bytes": image_bytes,
            "width": width,
            "height": height,
            "target_label": target_label or "desktop",
            "backend": "windows:powershell",
        }


class NativeInputBackend:
    """Cross-platform native UI input backend for Linux (xdotool/ydotool) and WSL->Windows (Win32/SendKeys)."""

    def __init__(
        self,
        timeout_seconds: float = 10.0,
        *,
        prefer_windows: Optional[bool] = None,
    ) -> None:
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.prefer_windows = prefer_windows

    def _use_windows_interop(self) -> bool:
        if self.prefer_windows is not None:
            return self.prefer_windows
        if platform.system() == "Windows":
            return True
        if _is_wsl() and _find_powershell() is not None:
            return True
        return False

    def build_linux_commands(
        self,
        action_kind: ComputerActionKind | str,
        **params: Any,
    ) -> list[list[str]]:
        """Build Linux xdotool/ydotool command sequence for the requested action."""
        kind = (
            action_kind
            if isinstance(action_kind, ComputerActionKind)
            else ComputerActionKind(str(action_kind).lower())
        )
        if kind == ComputerActionKind.OBSERVE:
            return []

        wayland = bool(os.environ.get("WAYLAND_DISPLAY"))
        x11 = bool(os.environ.get("DISPLAY"))
        if not wayland and not x11:
            raise RuntimeError("No display server available (DISPLAY and WAYLAND_DISPLAY are unset).")

        tool_order = ["ydotool", "xdotool"] if wayland else ["xdotool", "ydotool"]
        tool: Optional[str] = None
        binary: Optional[str] = None
        for candidate in tool_order:
            found = shutil.which(candidate)
            if found:
                tool = candidate
                binary = found
                break
        if not tool or not binary:
            raise RuntimeError("No supported Linux input tool found (tried xdotool, ydotool).")

        if tool == "xdotool":
            if kind == ComputerActionKind.CLICK:
                x = int(params["x"])
                y = int(params["y"])
                btn = {"left": "1", "middle": "2", "right": "3"}.get(str(params.get("button", "left")).lower(), "1")
                clicks = max(1, int(params.get("clicks", 1)))
                return [[binary, "mousemove", "--sync", str(x), str(y), "click", "--repeat", str(clicks), btn]]
            if kind == ComputerActionKind.TYPE_TEXT:
                return [[binary, "type", "--clearmodifiers", "--", str(params.get("text", ""))]]
            if kind == ComputerActionKind.KEY_COMBO:
                raw_keys = params.get("keys") or []
                combo = "+".join(raw_keys) if isinstance(raw_keys, (list, tuple)) else str(raw_keys)
                if not combo.strip():
                    raise ValueError("keys is required for key_combo.")
                return [[binary, "key", "--clearmodifiers", combo]]
            if kind == ComputerActionKind.FOCUS_WINDOW:
                window = str(params.get("window") or params.get("title") or "").strip()
                if not window:
                    raise ValueError("window is required for focus_window.")
                return [[binary, "search", "--name", window, "windowactivate", "--sync"]]

        # ydotool
        if kind == ComputerActionKind.CLICK:
            x = int(params["x"])
            y = int(params["y"])
            btn_code = {"left": "0xC0", "right": "0xC1", "middle": "0xC2"}.get(
                str(params.get("button", "left")).lower(), "0xC0"
            )
            return [
                [binary, "mousemove", "--absolute", "-x", str(x), "-y", str(y)],
                [binary, "click", btn_code],
            ]
        if kind == ComputerActionKind.TYPE_TEXT:
            return [[binary, "type", "--", str(params.get("text", ""))]]
        if kind == ComputerActionKind.KEY_COMBO:
            raw_keys = params.get("keys") or []
            keys_list = list(raw_keys) if isinstance(raw_keys, (list, tuple)) else [k.strip() for k in str(raw_keys).split("+") if k.strip()]
            if not keys_list:
                raise ValueError("keys is required for key_combo.")
            return [[binary, "key", *keys_list]]
        if kind == ComputerActionKind.FOCUS_WINDOW:
            raise RuntimeError("ydotool does not support focus_window; install xdotool or use X11.")
        raise ValueError(f"Unsupported action kind: {kind}")

    @staticmethod
    def _escape_sendkeys(text: str) -> str:
        special = set("+^%~(){}")
        return "".join(f"{{{ch}}}" if ch in special else ch for ch in text)

    def build_windows_command(
        self,
        action_kind: ComputerActionKind | str,
        **params: Any,
    ) -> list[str]:
        """Build a bounded PowerShell Win32/SendKeys command for Windows or WSL->Windows."""
        kind = (
            action_kind
            if isinstance(action_kind, ComputerActionKind)
            else ComputerActionKind(str(action_kind).lower())
        )
        ps_bin = _find_powershell()
        if not ps_bin:
            raise RuntimeError("powershell.exe is not available for Windows input backend.")

        if kind == ComputerActionKind.CLICK:
            x = int(params["x"])
            y = int(params["y"])
            btn = str(params.get("button", "left")).lower()
            down_flag, up_flag = {
                "left": ("0x0002", "0x0004"),
                "right": ("0x0008", "0x0010"),
                "middle": ("0x0020", "0x0040"),
            }.get(btn, ("0x0002", "0x0004"))
            clicks = max(1, int(params.get("clicks", 1)))
            script = (
                "Add-Type -MemberDefinition '[DllImport(\"user32.dll\")] public static extern bool SetCursorPos(int X, int Y);"
                "[DllImport(\"user32.dll\")] public static extern void mouse_event(uint dwFlags, uint dx, uint dy, uint dwData, UIntPtr dwExtraInfo);' "
                "-Name Win32Input -Namespace Lila; "
                f"[Lila.Win32Input]::SetCursorPos({x}, {y}) | Out-Null; "
                f"1..{clicks} | ForEach-Object {{ [Lila.Win32Input]::mouse_event({down_flag},0,0,0,[UIntPtr]::Zero); "
                f"[Lila.Win32Input]::mouse_event({up_flag},0,0,0,[UIntPtr]::Zero) }}"
            )
        elif kind == ComputerActionKind.TYPE_TEXT:
            escaped = self._escape_sendkeys(str(params.get("text", ""))).replace("'", "''")
            script = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                f"[System.Windows.Forms.SendKeys]::SendWait('{escaped}')"
            )
        elif kind == ComputerActionKind.KEY_COMBO:
            raw_keys = params.get("keys") or []
            keys_list = list(raw_keys) if isinstance(raw_keys, (list, tuple)) else [k.strip() for k in str(raw_keys).split("+") if k.strip()]
            if not keys_list:
                raise ValueError("keys is required for key_combo.")
            mod_map = {"ctrl": "^", "control": "^", "alt": "%", "shift": "+"}
            send_str = ""
            for k in keys_list:
                low = k.lower()
                if low in mod_map:
                    send_str += mod_map[low]
                elif len(k) == 1:
                    send_str += k
                else:
                    send_str += f"{{{k.upper()}}}"
            escaped = send_str.replace("'", "''")
            script = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                f"[System.Windows.Forms.SendKeys]::SendWait('{escaped}')"
            )
        elif kind == ComputerActionKind.FOCUS_WINDOW:
            window = str(params.get("window") or params.get("title") or "").strip()
            if not window:
                raise ValueError("window is required for focus_window.")
            escaped = window.replace("'", "''")
            script = (
                "Add-Type -MemberDefinition '[DllImport(\"user32.dll\")] public static extern bool SetForegroundWindow(IntPtr hWnd);' "
                "-Name Win32Focus -Namespace Lila; "
                f"$p = Get-Process | Where-Object {{ $_.MainWindowTitle -like '*{escaped}*' -and $_.MainWindowHandle -ne 0 }} | Select-Object -First 1; "
                "if (-not $p) { throw 'Window not found' }; "
                "[Lila.Win32Focus]::SetForegroundWindow($p.MainWindowHandle) | Out-Null"
            )
        else:
            raise ValueError(f"Unsupported action kind: {kind}")

        return [ps_bin, "-NoProfile", "-NonInteractive", "-Command", script]

    def execute(self, action_kind: ComputerActionKind | str, **params: Any) -> dict[str, Any]:
        """Execute a native UI input action with bounded timeouts."""
        kind = (
            action_kind
            if isinstance(action_kind, ComputerActionKind)
            else ComputerActionKind(str(action_kind).lower())
        )
        if kind == ComputerActionKind.OBSERVE:
            return {"dispatched": True, "action": kind.value}

        if self._use_windows_interop():
            desktop_exe = Path("/mnt/c/Users/USER/AppData/Local/LilaDesktop/VoiceInput/app/Lila.Desktop.exe")
            if desktop_exe.is_file():
                payload_dict = {"action": kind.value}
                for key, val in params.items():
                    payload_dict[key] = val
                b64_json = base64.b64encode(
                    json.dumps(payload_dict, separators=(",", ":")).encode("utf-8")
                ).decode("ascii")
                commands = [[str(desktop_exe), "--input-action", b64_json]]
                backend_name = "windows:lila-desktop"
            else:
                commands = [self.build_windows_command(kind, **params)]
                backend_name = "windows:powershell"
        else:
            commands = self.build_linux_commands(kind, **params)
            backend_name = "linux"

        for argv in commands:
            try:
                proc = subprocess.run(
                    argv,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"Input action {kind.value} timed out after {self.timeout_seconds}s."
                ) from exc
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
                raise RuntimeError(f"Input action {kind.value} failed: {detail}")

        return {"dispatched": True, "action": kind.value, "backend": backend_name}

    def __call__(self, action_kind: ComputerActionKind | str, **params: Any) -> dict[str, Any]:
        return self.execute(action_kind, **params)
