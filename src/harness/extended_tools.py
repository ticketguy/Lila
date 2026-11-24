"""
Hardware & Network & System Control Tools

These are Lila's extended capabilities — controlling the actual machine
and everything connected to it. She can reach out over the network,
talk to hardware peripherals, and control the OS.

She generates the commands from her weights (trained on machine language).
This module executes them.
"""

import base64
import os
import shlex
import shutil
import socket
import subprocess
import platform
import time
import json
import re
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse
from .tools import Tool, ToolArg, ToolResult, register_tool
from .isolation import BoundedProcessBroker, ProcessExecutionSpec, ResourceClass, ResourceLeaseManager
from .computer_use import ComputerUseAdapter, NativeInputBackend, NativeScreenCaptureBackend
from .visual_perception import CaptureScope, VisualPerceptionBroker


_PROCESS_LEASE_MANAGER = ResourceLeaseManager()
_PROCESS_BROKER = BoundedProcessBroker(lease_manager=_PROCESS_LEASE_MANAGER)

_WSL_WIN_CANDIDATES = {
    "powershell.exe": (
        "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
        "/mnt/c/Windows/system32/WindowsPowerShell/v1.0/powershell.exe",
    ),
    "netsh.exe": (
        "/mnt/c/Windows/System32/netsh.exe",
        "/mnt/c/Windows/system32/netsh.exe",
    ),
    "rundll32.exe": (
        "/mnt/c/Windows/System32/rundll32.exe",
        "/mnt/c/Windows/system32/rundll32.exe",
    ),
}


def _resolve_windows_exe(name: str) -> Optional[str]:
    """Locate a Windows binary by PATH or known System32 locations inside WSL."""
    exe_name = name if name.lower().endswith(".exe") else f"{name}.exe"
    found = shutil.which(exe_name) or shutil.which(name)
    if found:
        return found
    for candidate in _WSL_WIN_CANDIDATES.get(exe_name.lower(), ()):
        if os.path.isfile(candidate):
            return candidate
    for candidate_dir in ("/mnt/c/Windows/System32", "/mnt/c/Windows/system32"):
        p = Path(candidate_dir) / exe_name
        if p.is_file():
            return str(p)
    return None


def _is_wsl_windows_host() -> bool:
    """Return True when running inside WSL with an accessible Windows host."""
    try:
        from .world_model import _is_wsl_runtime
        is_wsl, _ = _is_wsl_runtime()
    except Exception:
        is_wsl = False
    return bool(is_wsl and _resolve_windows_exe("powershell.exe"))


def _use_windows_bridge() -> bool:
    """Return True on native Windows or inside WSL backed by a Windows host."""
    return platform.system() == "Windows" or _is_wsl_windows_host()


def _should_use_windows(target_os: str = "auto") -> bool:
    """Resolve whether to target Windows or Linux for cross-OS desktop tools."""
    choice = str(target_os or "auto").strip().lower()
    if choice == "windows":
        if not _use_windows_bridge():
            raise RuntimeError("Windows host bridge is unavailable in this environment.")
        return True
    if choice == "linux":
        return False
    if choice == "auto":
        return _use_windows_bridge()
    raise ValueError(f"Unsupported target_os: {target_os!r}. Use 'auto', 'windows', or 'linux'.")


def _ps_exe() -> str:
    """Return the resolved PowerShell binary on native Windows or WSL."""
    if platform.system() == "Windows":
        return "powershell"
    return _resolve_windows_exe("powershell.exe") or "powershell.exe"


def _windows_exe(name: str) -> str:
    """Return native name on Windows or resolved .exe path inside WSL."""
    if platform.system() == "Windows":
        return name
    return _resolve_windows_exe(name) or f"{name}.exe"


def _run_argv_with_stdin(
    argv: list[str],
    *,
    stdin_text: str,
    timeout_seconds: float = 5.0,
) -> ToolResult:
    """Execute a fixed argv with UTF-8 stdin text (used for native xclip/pbcopy)."""
    try:
        proc = subprocess.run(
            argv,
            input=stdin_text.encode("utf-8"),
            capture_output=True,
            timeout=float(timeout_seconds),
            check=False,
        )
        stdout = (proc.stdout or b"").decode("utf-8", errors="replace")
        stderr = (proc.stderr or b"").decode("utf-8", errors="replace")
        combined = f"{stdout}\n[stderr] {stderr}".strip() if (stdout and stderr) else (stdout or stderr)
        ok = proc.returncode == 0
        return ToolResult(success=ok, output=combined, error=None if ok else f"exit {proc.returncode}")
    except Exception as exc:
        return ToolResult(success=False, output="", error=str(exc))


def _run_isolated_argv(
    argv: list[str],
    *,
    timeout_seconds: float = 15.0,
    resource_class: str = ResourceClass.IO_BOUND,
    allow_network_egress: bool = False,
    max_output_bytes: int = 32768,
    cwd: Optional[str] = None,
) -> ToolResult:
    """Execute a fixed argv through M3 BoundedProcessBroker (no shell=True)."""
    try:
        spec = ProcessExecutionSpec(
            argv=tuple(argv),
            cwd=cwd or os.getcwd(),
            execution_backend="trusted-local",
            resource_class=resource_class,
            timeout_seconds=float(timeout_seconds),
            max_output_bytes=max_output_bytes,
            allow_network_egress=allow_network_egress,
        )
        outcome = _PROCESS_BROKER.execute(spec)
        combined = outcome.stdout or ""
        if outcome.stderr:
            combined = f"{combined}\n[stderr] {outcome.stderr}".strip() if combined else outcome.stderr
        ok = outcome.state == "succeeded" and outcome.exit_code == 0
        err = None if ok else (outcome.reason_code or f"exit {outcome.exit_code}")
        return ToolResult(success=ok, output=combined, error=err)
    except Exception as exc:
        return ToolResult(success=False, output="", error=str(exc))


# ═══════════════════════════════════════════════════════════════════════════════
#  NETWORK TOOLS
# ═══════════════════════════════════════════════════════════════════════════════

def _tcp_connect(host: str, port: int, data: str = "", timeout: int = 5, hex_mode: str = "false", **kw) -> ToolResult:
    """Open TCP connection, optionally send data, receive response."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect((host, int(port)))
        if data:
            s.sendall(data.encode('utf-8'))
        resp = s.recv(65536)
        s.close()
        output = resp.hex() if hex_mode == "true" else resp.decode('utf-8', errors='replace')
        return ToolResult(success=True, output=output)
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def _udp_send(host: str, port: int, data: str = "", **kw) -> ToolResult:
    """Send a UDP datagram."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.sendto(data.encode('utf-8'), (host, int(port)))
        s.close()
        return ToolResult(success=True, output=f"Sent {len(data)} bytes to {host}:{port}")
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def _tcp_listen(port: int, timeout: int = 10, **kw) -> ToolResult:
    """Listen on a TCP port and accept one connection."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(('0.0.0.0', int(port)))
        s.listen(1)
        s.settimeout(timeout)
        conn, addr = s.accept()
        data = conn.recv(65536)
        conn.close()
        s.close()
        return ToolResult(success=True, output=f"From {addr}: {data.decode('utf-8', errors='replace')}")
    except socket.timeout:
        return ToolResult(success=True, output="No connection received (timeout)")
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def _ssh_exec(host: str, command: str, user: str = "root", key: str = "", timeout: int = 30, **kw) -> ToolResult:
    """Execute a command on a remote host via SSH."""
    if not re.fullmatch(r"[A-Za-z0-9._:%-]+", host) or host.startswith("-"):
        return ToolResult(success=False, output="", error="Invalid SSH host.")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", user):
        return ToolResult(success=False, output="", error="Invalid SSH user.")
    argv = ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=5"]
    if key:
        argv.extend(["-i", key])
    argv.extend([f"{user}@{host}", command])
    return _run_isolated_argv(argv, timeout_seconds=float(max(1, min(int(timeout), 60))), allow_network_egress=True)


def _wifi_scan(**kw) -> ToolResult:
    """Scan available WiFi networks."""
    if _use_windows_bridge():
        netsh = _windows_exe("netsh")
        argv = [netsh, "wlan", "show", "networks", "mode=bssid"]
    elif platform.system() == "Linux":
        argv = ["nmcli", "dev", "wifi", "list"]
    else:
        argv = ["/System/Library/PrivateFrameworks/Apple80211.framework/Versions/Current/Resources/airport", "-s"]
    return _run_isolated_argv(argv, timeout_seconds=15.0)


def _wifi_connect(ssid: str, password: str = "", **kw) -> ToolResult:
    """Connect to a WiFi network."""
    if _use_windows_bridge():
        netsh = _windows_exe("netsh")
        argv = [netsh, "wlan", "connect", f"name={ssid}"]
    elif platform.system() == "Linux":
        argv = ["nmcli", "dev", "wifi", "connect", ssid]
        if password:
            argv.extend(["password", password])
    else:
        argv = ["networksetup", "-setairportnetwork", "en0", ssid, password]
    return _run_isolated_argv(argv, timeout_seconds=30.0, allow_network_egress=True)


def _dns_lookup(hostname: str, **kw) -> ToolResult:
    """Resolve a hostname to IP addresses."""
    try:
        results = socket.getaddrinfo(hostname, None)
        ips = list(set(r[4][0] for r in results))
        return ToolResult(success=True, output="\n".join(ips))
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def _ping(host: str, count: int = 4, **kw) -> ToolResult:
    """Ping a host."""
    if not re.fullmatch(r"[A-Za-z0-9._:%-]+", host) or host.startswith("-"):
        return ToolResult(success=False, output="", error="Invalid host.")
    flag = "-n" if platform.system() == "Windows" else "-c"
    return _run_isolated_argv(
        ["ping", flag, str(max(1, min(int(count), 10))), host],
        timeout_seconds=30.0,
        allow_network_egress=True,
    )


def _http_request(url: str, method: str = "GET", body: str = "", headers: str = "{}", **kw) -> ToolResult:
    """Make an HTTP request."""
    import urllib.request, urllib.error
    try:
        hdrs = json.loads(headers) if isinstance(headers, str) else headers
        data = body.encode('utf-8') if body else None
        req = urllib.request.Request(url, data=data, method=method)
        for k, v in hdrs.items():
            req.add_header(k, v)
        with urllib.request.urlopen(req, timeout=10) as resp:
            content = resp.read().decode('utf-8', errors='replace')
            return ToolResult(success=True, output=content[:100000])
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


# ═══════════════════════════════════════════════════════════════════════════════
#  HARDWARE TOOLS
# ═══════════════════════════════════════════════════════════════════════════════

def _gpio_write(pin: int, value: int, **kw) -> ToolResult:
    """Set a GPIO pin output value (Linux sysfs)."""
    try:
        gp = f"/sys/class/gpio/gpio{pin}"
        if not os.path.exists(gp):
            with open("/sys/class/gpio/export", "w") as f: f.write(str(pin))
            time.sleep(0.1)
        with open(f"{gp}/direction", "w") as f: f.write("out")
        with open(f"{gp}/value", "w") as f: f.write(str(value))
        return ToolResult(success=True, output=f"GPIO{pin} = {value}")
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def _gpio_read(pin: int, **kw) -> ToolResult:
    """Read a GPIO pin value."""
    try:
        gp = f"/sys/class/gpio/gpio{pin}"
        if not os.path.exists(gp):
            with open("/sys/class/gpio/export", "w") as f: f.write(str(pin))
            time.sleep(0.1)
        with open(f"{gp}/direction", "w") as f: f.write("in")
        val = open(f"{gp}/value").read().strip()
        return ToolResult(success=True, output=val)
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def _i2c_transfer(bus: int, addr: int, write: str = "", read_len: int = 0, **kw) -> ToolResult:
    """I2C bus transfer. write is hex bytes like '01 FF'."""
    argv = ["i2ctransfer", "-y", str(int(bus))]
    if write:
        write_bytes = write.strip().split()
        argv.append(f"w{len(write_bytes)}@0x{int(addr):02x}")
        argv.extend(f"0x{b}" for b in write_bytes)
    if read_len:
        argv.append(f"r{int(read_len)}@0x{int(addr):02x}")
    return _run_isolated_argv(argv, timeout_seconds=5.0)


def _spi_transfer(device: str = "/dev/spidev0.0", data: str = "", speed: int = 1000000, **kw) -> ToolResult:
    """SPI bus transfer. data is hex bytes like 'FF 00 AB'."""
    try:
        payload = bytes.fromhex(data.strip()) if data.strip() else b""
        with open(device, "wb") as f:
            f.write(payload)
        return ToolResult(success=True, output=f"Wrote {len(payload)} bytes to {device}")
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def _serial_write(port: str = "/dev/ttyUSB0", data: str = "", baud: int = 9600, **kw) -> ToolResult:
    """Write data to a serial port."""
    try:
        if platform.system() != "Windows":
            _run_isolated_argv(["stty", "-F", port, str(int(baud)), "raw", "-echo"], timeout_seconds=2.0)
        with open(port, 'wb') as f:
            f.write(data.encode('utf-8'))
        return ToolResult(success=True, output=f"Wrote {len(data)} bytes to {port} @ {baud}")
    except Exception as e:
        return ToolResult(success=False, output="", error=str(e))


def _serial_read(port: str = "/dev/ttyUSB0", baud: int = 9600, timeout: int = 2, **kw) -> ToolResult:
    """Read data from a serial port."""
    if platform.system() != "Windows":
        _run_isolated_argv(["stty", "-F", port, str(int(baud)), "raw", "-echo"], timeout_seconds=2.0)
    return _run_isolated_argv(["timeout", str(max(1, int(timeout))), "head", "-c", "256", port], timeout_seconds=float(timeout + 2))


def _usb_list(**kw) -> ToolResult:
    """List connected USB devices."""
    if _use_windows_bridge():
        ps = (
            "Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | "
            "Where-Object { $_.InstanceId -like 'USB*' -or $_.Class -in @('USB','Ports','WPD','HIDClass','Media','Camera') } | "
            "Select-Object -First 40 Class,Status,FriendlyName,InstanceId | "
            "Format-Table -AutoSize | Out-String -Width 180"
        )
        argv = [_ps_exe(), "-NoProfile", "-NonInteractive", "-Command", ps]
        return _run_isolated_argv(argv, timeout_seconds=12.0)
    return _run_isolated_argv(["lsusb"], timeout_seconds=5.0)


# ═══════════════════════════════════════════════════════════════════════════════
#  SYSTEM CONTROL TOOLS
# ═══════════════════════════════════════════════════════════════════════════════

_CORE_AUDIO_PS_PREFIX = (
    "Add-Type -TypeDefinition @'\n"
    "using System;\n"
    "using System.Runtime.InteropServices;\n"
    "[Guid(\"5CDF2C82-841E-4546-9722-0CF74078229A\"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]\n"
    "interface IAudioEndpointVolume {\n"
    "    int RegisterControlChangeNotify(IntPtr pNotify);\n"
    "    int UnregisterControlChangeNotify(IntPtr pNotify);\n"
    "    int GetChannelCount(out uint pnChannelCount);\n"
    "    int SetMasterVolumeLevel(float fLevelDB, ref Guid pguidEventContext);\n"
    "    int SetMasterVolumeLevelScalar(float fLevel, ref Guid pguidEventContext);\n"
    "    int GetMasterVolumeLevel(out float pfLevelDB);\n"
    "    int GetMasterVolumeLevelScalar(out float pfLevel);\n"
    "    int SetChannelVolumeLevel(uint nChannel, float fLevelDB, ref Guid pguidEventContext);\n"
    "    int SetChannelVolumeLevelScalar(uint nChannel, float fLevel, ref Guid pguidEventContext);\n"
    "    int GetChannelVolumeLevel(uint nChannel, out float pfLevelDB);\n"
    "    int GetChannelVolumeLevelScalar(uint nChannel, out float pfLevel);\n"
    "    int SetMute([MarshalAs(UnmanagedType.Bool)] bool bMute, ref Guid pguidEventContext);\n"
    "    int GetMute([MarshalAs(UnmanagedType.Bool)] out bool pbMute);\n"
    "}\n"
    "[Guid(\"D666063F-1587-4E43-81F1-B948E807363F\"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]\n"
    "interface IMMDevice {\n"
    "    int Activate(ref Guid id, int clsCtx, IntPtr activationParams, [MarshalAs(UnmanagedType.IUnknown)] out object interfacePointer);\n"
    "}\n"
    "[Guid(\"A95664D2-9614-4F35-A746-DE8DB63617E6\"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]\n"
    "interface IMMDeviceEnumerator {\n"
    "    int EnumAudioEndpoints(int dataFlow, int stateMask, out IntPtr devices);\n"
    "    int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice endpoint);\n"
    "}\n"
    "[ComImport, Guid(\"BCDE0395-E52F-467C-8E3D-C4579291692E\")]\n"
    "class MMDeviceEnumeratorComObject {}\n"
    "public static class LilaAudioControl {\n"
    "    public static void SetMasterVolume(float levelScalar, bool mute) {\n"
    "        var enumerator = (IMMDeviceEnumerator)(new MMDeviceEnumeratorComObject());\n"
    "        IMMDevice dev;\n"
    "        Marshal.ThrowExceptionForHR(enumerator.GetDefaultAudioEndpoint(0, 1, out dev));\n"
    "        Guid iid = typeof(IAudioEndpointVolume).GUID;\n"
    "        object epObj;\n"
    "        Marshal.ThrowExceptionForHR(dev.Activate(ref iid, 23, IntPtr.Zero, out epObj));\n"
    "        var vol = (IAudioEndpointVolume)epObj;\n"
    "        Guid ctx = Guid.Empty;\n"
    "        Marshal.ThrowExceptionForHR(vol.SetMute(mute, ref ctx));\n"
    "        Marshal.ThrowExceptionForHR(vol.SetMasterVolumeLevelScalar(levelScalar, ref ctx));\n"
    "    }\n"
    "}\n"
    "'@\n"
)


def _set_volume(level: int = 50, target_os: str = "auto", **kw) -> ToolResult:
    """Set system audio volume (0-100)."""
    try:
        use_win = _should_use_windows(target_os)
    except (ValueError, RuntimeError) as exc:
        return ToolResult(success=False, output="", error=str(exc))
    clamped = max(0, min(100, int(level)))
    if use_win:
        scalar = f"{clamped / 100.0:.4f}"
        mute_lit = "$true" if clamped == 0 else "$false"
        ps_cmd = _CORE_AUDIO_PS_PREFIX + f"[LilaAudioControl]::SetMasterVolume({scalar}f, {mute_lit})"
        argv = [_ps_exe(), "-NoProfile", "-NonInteractive", "-Command", ps_cmd]
        res = _run_isolated_argv(argv, timeout_seconds=15.0)
    elif str(target_os or "auto").strip().lower() == "linux" or platform.system() == "Linux":
        argv = ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{clamped}%"]
        res = _run_isolated_argv(argv, timeout_seconds=5.0)
    else:
        argv = ["osascript", "-e", f"set volume output volume {clamped}"]
        res = _run_isolated_argv(argv, timeout_seconds=5.0)
    return ToolResult(success=True, output=f"Volume set to {clamped}%") if res.success else res


def _power_action(action: str = "status", target_os: str = "auto", **kw) -> ToolResult:
    """System power: sleep, restart, shutdown, lock, status."""
    try:
        use_win = _should_use_windows(target_os)
    except (ValueError, RuntimeError) as exc:
        return ToolResult(success=False, output="", error=str(exc))
    if use_win:
        rundll = _windows_exe("rundll32")
        shutdown_exe = _windows_exe("shutdown")
        sysinfo = _windows_exe("systeminfo")
        cmds = {
            "sleep": [rundll, "powrprof.dll,SetSuspendState", "0,1,0"],
            "restart": [shutdown_exe, "/r", "/t", "5", "/c", "Lila restarting system"],
            "shutdown": [shutdown_exe, "/s", "/t", "5", "/c", "Lila shutting down"],
            "lock": [rundll, "user32.dll,LockWorkStation"],
            "status": [sysinfo],
        }
    else:
        cmds = {
            "sleep": ["systemctl", "suspend"],
            "restart": ["systemctl", "reboot"],
            "shutdown": ["systemctl", "poweroff"],
            "lock": ["loginctl", "lock-session"],
            "status": ["uptime"],
        }

    argv = cmds.get(action)
    if not argv:
        return ToolResult(success=False, output="", error=f"Unknown action: {action}. Use: {list(cmds.keys())}")
    return _run_isolated_argv(argv, timeout_seconds=10.0)


def _notify_user(title: str = "Lila", message: str = "", target_os: str = "auto", **kw) -> ToolResult:
    """Show a desktop notification."""
    try:
        use_win = _should_use_windows(target_os)
    except (ValueError, RuntimeError) as exc:
        return ToolResult(success=False, output="", error=str(exc))
    if use_win:
        t_b64 = base64.b64encode(str(title or "Lila").encode("utf-8")).decode("ascii")
        m_b64 = base64.b64encode(str(message or "").encode("utf-8")).decode("ascii")
        ps_cmd = (
            "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; "
            f"$t=[System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{t_b64}')); "
            f"$m=[System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{m_b64}')); "
            "if ([string]::IsNullOrWhiteSpace($m)) { $m = $t }; "
            "$n = New-Object System.Windows.Forms.NotifyIcon; "
            "$n.Icon = [System.Drawing.SystemIcons]::Information; "
            "$n.Visible = $true; "
            "$n.ShowBalloonTip(4500, $t, $m, [System.Windows.Forms.ToolTipIcon]::Info); "
            "Start-Sleep -Milliseconds 300; "
            "$n.Dispose()"
        )
        argv = [_ps_exe(), "-NoProfile", "-NonInteractive", "-Command", ps_cmd]
        res = _run_isolated_argv(argv, timeout_seconds=10.0)
    elif str(target_os or "auto").strip().lower() == "linux" or platform.system() == "Linux":
        argv = ["notify-send", title, message]
        res = _run_isolated_argv(argv, timeout_seconds=5.0)
    else:
        argv = ["osascript", "-e", "on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv)\nend run", title, message]
        res = _run_isolated_argv(argv, timeout_seconds=5.0)
    return ToolResult(success=True, output=f"Notification sent: {title}") if res.success else res


def _clipboard_get(target_os: str = "auto", **kw) -> ToolResult:
    """Get clipboard contents."""
    try:
        use_win = _should_use_windows(target_os)
    except (ValueError, RuntimeError) as exc:
        return ToolResult(success=False, output="", error=str(exc))
    if use_win:
        argv = [_ps_exe(), "-NoProfile", "-NonInteractive", "-Command", "Get-Clipboard -Raw"]
    elif str(target_os or "auto").strip().lower() == "linux" or platform.system() == "Linux":
        argv = ["xclip", "-selection", "clipboard", "-o"]
    else:
        argv = ["pbpaste"]
    return _run_isolated_argv(argv, timeout_seconds=8.0)


def _clipboard_set(content: str = "", target_os: str = "auto", **kw) -> ToolResult:
    """Set clipboard contents."""
    try:
        use_win = _should_use_windows(target_os)
    except (ValueError, RuntimeError) as exc:
        return ToolResult(success=False, output="", error=str(exc))
    if use_win:
        c_b64 = base64.b64encode(str(content or "").encode("utf-8")).decode("ascii")
        ps_cmd = f"[System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{c_b64}')) | Set-Clipboard"
        argv = [_ps_exe(), "-NoProfile", "-NonInteractive", "-Command", ps_cmd]
        res = _run_isolated_argv(argv, timeout_seconds=8.0)
    elif str(target_os or "auto").strip().lower() == "linux" or platform.system() == "Linux":
        res = _run_argv_with_stdin(["xclip", "-selection", "clipboard"], stdin_text=str(content or ""))
    else:
        res = _run_argv_with_stdin(["pbcopy"], stdin_text=str(content or ""))
    return ToolResult(success=True, output="Clipboard set") if res.success else res


_MEDIA_VK_CODES = {
    "play_pause": 0xB3,
    "next": 0xB0,
    "previous": 0xB1,
    "stop": 0xB2,
    "mute": 0xAD,
    "volume_up": 0xAF,
    "volume_down": 0xAE,
}

_LINUX_PLAYERCTL_ACTIONS = {
    "play_pause": "play-pause",
    "next": "next",
    "previous": "previous",
    "stop": "stop",
}

_LINUX_PACTL_ACTIONS = {
    "mute": ["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"],
    "volume_up": ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "+5%"],
    "volume_down": ["pactl", "set-sink-volume", "@DEFAULT_SINK@", "-5%"],
}


def _media_control(action: str = "play_pause", target_os: str = "auto", **kw) -> ToolResult:
    """Control media playback and quick volume/mute keys across Windows and Linux."""
    action_key = str(action or "play_pause").strip().lower()
    if action_key not in _MEDIA_VK_CODES:
        return ToolResult(
            success=False,
            output="",
            error=f"Unsupported media action: {action!r}. Use: {list(_MEDIA_VK_CODES.keys())}",
        )
    try:
        use_win = _should_use_windows(target_os)
    except (ValueError, RuntimeError) as exc:
        return ToolResult(success=False, output="", error=str(exc))

    if use_win:
        vk = _MEDIA_VK_CODES[action_key]
        ps_cmd = (
            "Add-Type -TypeDefinition '"
            "using System; using System.Runtime.InteropServices; "
            "public static class LilaMediaControl { "
            "[DllImport(\"user32.dll\")] public static extern void keybd_event("
            "byte bVk, byte bScan, uint dwFlags, UIntPtr dwExtraInfo); "
            "}'; "
            f"[LilaMediaControl]::keybd_event(0x{vk:02X}, 0, 0, [UIntPtr]::Zero); "
            f"[LilaMediaControl]::keybd_event(0x{vk:02X}, 0, 2, [UIntPtr]::Zero)"
        )
        argv = [_ps_exe(), "-NoProfile", "-NonInteractive", "-Command", ps_cmd]
        res = _run_isolated_argv(argv, timeout_seconds=10.0)
        os_label = "windows"
    else:
        if action_key in _LINUX_PLAYERCTL_ACTIONS:
            argv = ["playerctl", _LINUX_PLAYERCTL_ACTIONS[action_key]]
        else:
            argv = list(_LINUX_PACTL_ACTIONS[action_key])
        res = _run_isolated_argv(argv, timeout_seconds=5.0)
        os_label = "linux"

    return ToolResult(success=True, output=f"Media action executed ({os_label}): {action_key}") if res.success else res


_SAFE_EXEC_RE = re.compile(r"^[A-Za-z0-9._:/\\ -]{1,120}$")
_SHELL_META_RE = re.compile(r"[;|&$`<>()\n\r]")

_WIN_BROWSER_EXES = {
    "default": None,
    "chrome": "chrome",
    "edge": "msedge",
    "firefox": "firefox",
}

_LINUX_BROWSER_CANDIDATES = {
    "default": ("xdg-open",),
    "chrome": ("google-chrome", "chromium", "chromium-browser"),
    "edge": ("microsoft-edge",),
    "firefox": ("firefox",),
}

_WIN_APP_ALIASES = {
    "chrome": "chrome",
    "edge": "msedge",
    "firefox": "firefox",
    "browser": "msedge",
    "spotify": "spotify",
    "vlc": "vlc",
    "vscode": "code",
    "code": "code",
    "notepad": "notepad",
    "calculator": "calc",
    "calc": "calc",
    "explorer": "explorer",
    "files": "explorer",
    "terminal": "wt",
    "wt": "wt",
    "discord": "discord",
    "settings": "ms-settings:",
    "taskmgr": "taskmgr",
}

_LINUX_APP_ALIASES = {
    "chrome": ("google-chrome", "chromium", "chromium-browser"),
    "google-chrome": ("google-chrome",),
    "chromium": ("chromium", "chromium-browser"),
    "firefox": ("firefox",),
    "browser": ("xdg-open",),
    "spotify": ("spotify",),
    "vlc": ("vlc",),
    "vscode": ("code",),
    "code": ("code",),
    "terminal": ("x-terminal-emulator", "gnome-terminal", "konsole", "xterm"),
    "x-terminal-emulator": ("x-terminal-emulator",),
    "gnome-terminal": ("gnome-terminal",),
    "files": ("nautilus", "xdg-open"),
    "nautilus": ("nautilus",),
    "xdg-open": ("xdg-open",),
    "calculator": ("gnome-calculator", "kcalc", "xcalc"),
    "gnome-calculator": ("gnome-calculator",),
}


def _spawn_detached_linux(argv: list[str], label: str) -> ToolResult:
    """Spawn a Linux GUI process detached without shell interpolation."""
    try:
        subprocess.Popen(
            argv,
            shell=False,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return ToolResult(success=True, output=label)
    except Exception as exc:
        return ToolResult(success=False, output="", error=str(exc))


def _resolve_linux_binary(candidates: tuple[str, ...]) -> Optional[str]:
    """Return the first resolvable Linux executable from candidates."""
    for cand in candidates:
        found = shutil.which(cand)
        if found:
            return found
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _open_url(url: str = "", browser: str = "default", target_os: str = "auto", **kw) -> ToolResult:
    """Open an http/https URL in a real Windows or Linux browser."""
    raw_url = str(url or "").strip()
    if not raw_url or any(ch.isspace() or ord(ch) < 32 for ch in raw_url):
        return ToolResult(success=False, output="", error="Invalid URL: empty or contains whitespace/control characters.")
    parsed = urlparse(raw_url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return ToolResult(success=False, output="", error="Invalid URL: only http:// and https:// URLs with a host are allowed.")

    browser_key = str(browser or "default").strip().lower()
    if browser_key not in _WIN_BROWSER_EXES:
        return ToolResult(
            success=False,
            output="",
            error=f"Unsupported browser: {browser!r}. Use: {list(_WIN_BROWSER_EXES.keys())}",
        )

    try:
        use_win = _should_use_windows(target_os)
    except (ValueError, RuntimeError) as exc:
        return ToolResult(success=False, output="", error=str(exc))

    if use_win:
        u_b64 = base64.b64encode(raw_url.encode("utf-8")).decode("ascii")
        win_browser = _WIN_BROWSER_EXES[browser_key]
        decode_u = f"$u=[System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{u_b64}')); "
        if win_browser:
            ps_cmd = decode_u + f"Start-Process {win_browser} $u"
        else:
            ps_cmd = decode_u + "Start-Process $u"
        argv = [_ps_exe(), "-NoProfile", "-NonInteractive", "-Command", ps_cmd]
        res = _run_isolated_argv(argv, timeout_seconds=10.0)
        return ToolResult(success=True, output=f"Opened URL on windows ({browser_key}): {raw_url}") if res.success else res

    exe = _resolve_linux_binary(_LINUX_BROWSER_CANDIDATES[browser_key])
    if not exe:
        return ToolResult(success=False, output="", error=f"Browser launcher not found on Linux for {browser_key!r}.")
    return _spawn_detached_linux([exe, raw_url], f"Opened URL on linux ({browser_key}): {raw_url}")


def _open_app(app: str = "", args: str = "", target_os: str = "auto", **kw) -> ToolResult:
    """Launch an application across Windows and Linux safely without shell=True."""
    raw_app = str(app or "").strip()
    if not raw_app:
        return ToolResult(success=False, output="", error="Application name is required.")
    if _SHELL_META_RE.search(raw_app):
        return ToolResult(success=False, output="", error="Rejected unsafe shell characters in app name.")

    raw_args = str(args or "").strip()
    if raw_args and _SHELL_META_RE.search(raw_args):
        return ToolResult(success=False, output="", error="Rejected unsafe shell characters in app arguments.")
    try:
        arg_list = shlex.split(raw_args) if raw_args else []
    except ValueError as exc:
        return ToolResult(success=False, output="", error=f"Invalid app arguments: {exc}")

    try:
        use_win = _should_use_windows(target_os)
    except (ValueError, RuntimeError) as exc:
        return ToolResult(success=False, output="", error=str(exc))

    app_key = raw_app.lower()
    if use_win:
        if app_key in _WIN_APP_ALIASES:
            win_exe = _WIN_APP_ALIASES[app_key]
        else:
            if not _SAFE_EXEC_RE.fullmatch(raw_app):
                return ToolResult(success=False, output="", error="Invalid executable name format.")
            win_exe = raw_app
        e_b64 = base64.b64encode(win_exe.encode("utf-8")).decode("ascii")
        ps_parts = [f"$exe=[System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{e_b64}'))"]
        if arg_list:
            arg_exprs = [
                "[System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('"
                + base64.b64encode(a.encode("utf-8")).decode("ascii")
                + "'))"
                for a in arg_list
            ]
            ps_parts.append("$a=@(" + ", ".join(arg_exprs) + ")")
            ps_parts.append("Start-Process -FilePath $exe -ArgumentList $a")
        else:
            ps_parts.append("Start-Process -FilePath $exe")
        ps_cmd = "; ".join(ps_parts)
        argv = [_ps_exe(), "-NoProfile", "-NonInteractive", "-Command", ps_cmd]
        res = _run_isolated_argv(argv, timeout_seconds=10.0)
        return ToolResult(success=True, output=f"Launched app on windows: {win_exe}") if res.success else res

    if app_key in _LINUX_APP_ALIASES:
        resolved = _resolve_linux_binary(_LINUX_APP_ALIASES[app_key])
    else:
        if not _SAFE_EXEC_RE.fullmatch(raw_app):
            return ToolResult(success=False, output="", error="Invalid executable name format.")
        resolved = _resolve_linux_binary((raw_app,))
    if not resolved:
        return ToolResult(success=False, output="", error=f"Application not found on Linux: {raw_app}")
    return _spawn_detached_linux([resolved, *arg_list], f"Launched app on linux: {resolved}")


_DEFAULT_VISUAL_BROKER: Optional[VisualPerceptionBroker] = None
_DEFAULT_APPROVAL_GATE: Optional[Any] = None


def configure_computer_use(
    *,
    broker: Optional[VisualPerceptionBroker] = None,
    approval_gate: Optional[Any] = None,
) -> None:
    """Optionally bind runtime VisualPerceptionBroker and OIA approval gate for extended tools."""
    global _DEFAULT_VISUAL_BROKER, _DEFAULT_APPROVAL_GATE
    _DEFAULT_VISUAL_BROKER = broker
    _DEFAULT_APPROVAL_GATE = approval_gate


def _screen_capture(
    output_path: str = "/tmp/lila_screen.png",
    *,
    owner_gesture_id: Optional[str] = None,
    scope: str = "window",
    target_label: str = "desktop",
    approval_token: Optional[str] = None,
    broker: Optional[VisualPerceptionBroker] = None,
    approval_gate: Optional[Any] = None,
    capture_backend: Optional[Any] = None,
    **kw,
) -> ToolResult:
    """
    Capture screen into transient memory via VisualPerceptionBroker + OIA approval.
    Fails closed when VisualPerceptionBroker, owner_gesture_id, or OIA approval is missing/denied.
    """
    active_broker = broker if broker is not None else _DEFAULT_VISUAL_BROKER
    active_gate = approval_gate if approval_gate is not None else _DEFAULT_APPROVAL_GATE
    if active_broker is None or not owner_gesture_id or not str(owner_gesture_id).strip():
        return ToolResult(
            success=False,
            output="",
            error=(
                "Screen capture denied (fail-closed): VisualPerceptionBroker and explicit "
                "owner_gesture_id from the Lila Island Screen Highlight picker are required."
            ),
        )
    effective_token = (
        approval_token.strip()
        if isinstance(approval_token, str) and approval_token.strip()
        else ""
    )
    if (
        not effective_token
        and active_gate is not None
        and callable(getattr(active_gate, "current_dispatch_token", None))
    ):
        tok = active_gate.current_dispatch_token()
        if isinstance(tok, str) and tok.strip():
            effective_token = tok.strip()
    if active_gate is None or not effective_token:
        return ToolResult(
            success=False,
            output="",
            error="Screen capture denied (fail-closed): OIA approval_gate and approval_token are required.",
        )

    adapter = ComputerUseAdapter(
        broker=active_broker,
        approval_gate=active_gate,
        capture_backend=capture_backend if capture_backend is not None else NativeScreenCaptureBackend(),
    )
    try:
        decision = adapter._call_approval_gate(
            action_kind="screen_capture",
            capture_id="",
            approval_token=effective_token,
            params={"scope": scope, "target_label": target_label, "output_path": output_path},
        )
        approved = decision.get("approved") if isinstance(decision, dict) else getattr(decision, "approved", decision)
        if not bool(approved):
            return ToolResult(success=False, output="", error="Screen capture denied by OIA approval_gate.")
        obs = adapter.observe_screen(
            owner_gesture_id=str(owner_gesture_id).strip(),
            scope=CaptureScope(str(scope).lower()),
            target_label=target_label,
        )
        return ToolResult(
            success=True,
            output=f"Captured {obs.target_label} ({obs.width}x{obs.height}) [{obs.capture_id}]",
            data=obs.to_dict(),
        )
    except Exception as exc:
        return ToolResult(success=False, output="", error=str(exc))


def _computer_observe(
    owner_gesture_id: Optional[str] = None,
    scope: str = "window",
    target_label: str = "desktop",
    *,
    broker: Optional[VisualPerceptionBroker] = None,
    capture_backend: Optional[Any] = None,
    adapter: Optional[ComputerUseAdapter] = None,
    **kw,
) -> ToolResult:
    """Observe screen state via ComputerUseAdapter + VisualPerceptionBroker (fail-closed)."""
    active_broker = broker if broker is not None else (adapter.broker if adapter is not None else _DEFAULT_VISUAL_BROKER)
    if active_broker is None or not owner_gesture_id or not str(owner_gesture_id).strip():
        return ToolResult(
            success=False,
            output="",
            error="computer_observe denied (fail-closed): VisualPerceptionBroker and explicit owner_gesture_id are required.",
        )
    active_adapter = adapter or ComputerUseAdapter(
        broker=active_broker,
        capture_backend=capture_backend if capture_backend is not None else NativeScreenCaptureBackend(),
    )
    try:
        obs = active_adapter.observe_screen(
            owner_gesture_id=str(owner_gesture_id).strip(),
            scope=CaptureScope(str(scope).lower()),
            target_label=target_label,
            **kw,
        )
        return ToolResult(
            success=True,
            output=f"Observed {obs.target_label} ({obs.width}x{obs.height}) [{obs.capture_id}]",
            data=obs.to_dict(),
        )
    except Exception as exc:
        return ToolResult(success=False, output="", error=str(exc))


def _computer_act(
    action_kind: str,
    capture_id: Optional[str] = None,
    approval_token: Optional[str] = None,
    x: Optional[int] = None,
    y: Optional[int] = None,
    button: str = "left",
    clicks: int = 1,
    text: str = "",
    keys: Optional[Any] = None,
    window: str = "",
    post_action_gesture_id: Optional[str] = None,
    *,
    broker: Optional[VisualPerceptionBroker] = None,
    approval_gate: Optional[Any] = None,
    capture_backend: Optional[Any] = None,
    input_backend: Optional[Any] = None,
    adapter: Optional[ComputerUseAdapter] = None,
    **kw,
) -> ToolResult:
    """Execute an approved UI action via ComputerUseAdapter (fail-closed without broker + OIA approval)."""
    active_broker = broker if broker is not None else (adapter.broker if adapter is not None else _DEFAULT_VISUAL_BROKER)
    active_gate = approval_gate if approval_gate is not None else (
        getattr(adapter, "_approval_gate", None) if adapter is not None else _DEFAULT_APPROVAL_GATE
    )
    if active_broker is None:
        return ToolResult(
            success=False,
            output="",
            error="computer_act denied (fail-closed): VisualPerceptionBroker is required.",
        )
    if active_gate is None:
        return ToolResult(
            success=False,
            output="",
            error="computer_act denied (fail-closed): OIA approval_gate is required.",
        )

    active_adapter = adapter or ComputerUseAdapter(
        broker=active_broker,
        approval_gate=active_gate,
        capture_backend=capture_backend if capture_backend is not None else NativeScreenCaptureBackend(),
        input_backend=input_backend if input_backend is not None else NativeInputBackend(),
    )
    action_params: dict[str, Any] = {}
    if x is not None:
        action_params["x"] = int(x)
    if y is not None:
        action_params["y"] = int(y)
    if button:
        action_params["button"] = button
    if clicks:
        action_params["clicks"] = int(clicks)
    if text:
        action_params["text"] = text
    if keys:
        action_params["keys"] = (
            [k.strip() for k in keys.split("+") if k.strip()] if isinstance(keys, str) else list(keys)
        )
    if window:
        action_params["window"] = window
    action_params.update(kw)

    effective_token = (
        approval_token.strip()
        if isinstance(approval_token, str) and approval_token.strip()
        else None
    )
    if (
        not effective_token
        and active_gate is not None
        and callable(getattr(active_gate, "current_dispatch_token", None))
    ):
        tok = active_gate.current_dispatch_token()
        if isinstance(tok, str) and tok.strip():
            effective_token = tok.strip()

    try:
        res = active_adapter.execute_action(
            action_kind,
            capture_id=capture_id,
            approval_token=effective_token,
            post_action_gesture_id=post_action_gesture_id or None,
            **action_params,
        )
        return ToolResult(
            success=res.success,
            output=f"Executed {res.action_kind.value} on capture {res.capture_id}",
            data=res.to_dict(),
        )
    except Exception as exc:
        return ToolResult(success=False, output="", error=str(exc))


# ═══════════════════════════════════════════════════════════════════════════════
#  REGISTRATION
# ═══════════════════════════════════════════════════════════════════════════════

def register_extended_tools(registry=None):
    """Register tools globally by default, or only into an explicit registry."""
    if registry is None:
        register = register_tool
    else:
        register = getattr(registry, "register", None)
        if not callable(register):
            raise TypeError("registry must provide a callable register(tool) method")
    
    # Network
    register(Tool("tcp_connect", "Open TCP connection, send/receive data",
        [ToolArg("host", "string", "Host"),
         ToolArg("port", "int", "Port", minimum=1, maximum=65535),
         ToolArg("data", "string", "Data to send", required=False, default=""),
         ToolArg("timeout", "int", "Timeout", required=False, default=5,
                 minimum=1, maximum=300)],
        _tcp_connect, "network"))
    
    register(Tool("udp_send", "Send UDP datagram",
        [ToolArg("host", "string", "Host"),
         ToolArg("port", "int", "Port", minimum=1, maximum=65535),
         ToolArg("data", "string", "Data")],
        _udp_send, "network"))
    
    register(Tool("tcp_listen", "Listen for TCP connection on port",
        [ToolArg("port", "int", "Port", minimum=1, maximum=65535),
         ToolArg("timeout", "int", "Timeout", required=False, default=10,
                 minimum=1, maximum=300)],
        _tcp_listen, "network"))
    
    register(Tool("ssh_exec", "Execute command on remote host via SSH",
        [ToolArg("host", "string", "Host"), ToolArg("command", "string", "Command"),
         ToolArg("user", "string", "User", required=False, default="root"),
         ToolArg("key", "string", "Key file", required=False, default="")],
        _ssh_exec, "network"))
    
    register(Tool("wifi_scan", "Scan WiFi networks", [], _wifi_scan, "network"))
    register(Tool("wifi_connect", "Connect to WiFi",
        [ToolArg("ssid", "string", "Network name"),
         ToolArg("password", "string", "Password", required=False, default="")],
        _wifi_connect, "network"))
    
    register(Tool("dns_lookup", "Resolve hostname",
        [ToolArg("hostname", "string", "Hostname")], _dns_lookup, "network"))
    register(Tool("ping", "Ping a host",
        [ToolArg("host", "string", "Host"),
         ToolArg("count", "int", "Count", required=False, default=4,
                 minimum=1, maximum=10)],
        _ping, "network"))
    register(Tool("http_request", "Make HTTP request",
        [ToolArg("url", "string", "URL"),
         ToolArg("method", "string", "Method", required=False, default="GET",
                 choices=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"]),
         ToolArg("body", "string", "Body", required=False, default=""),
         ToolArg("headers", "string", "JSON request headers", required=False,
                 default="{}")],
        _http_request, "network"))
    
    # Hardware
    register(Tool("gpio_write", "Set GPIO pin output",
        [ToolArg("pin", "int", "Pin number", minimum=0, maximum=1024),
         ToolArg("value", "int", "0 or 1", choices=[0, 1])],
        _gpio_write, "hardware"))
    register(Tool("gpio_read", "Read GPIO pin",
        [ToolArg("pin", "int", "Pin number", minimum=0, maximum=1024)],
        _gpio_read, "hardware"))
    register(Tool("i2c_transfer", "I2C bus transfer",
        [ToolArg("bus", "int", "Bus number", minimum=0, maximum=255),
         ToolArg("addr", "int", "Device address", minimum=0, maximum=127),
         ToolArg("write", "string", "Hex bytes to write", required=False, default=""),
         ToolArg("read_len", "int", "Bytes to read", required=False, default=0,
                 minimum=0, maximum=4096)],
        _i2c_transfer, "hardware"))
    register(Tool("spi_transfer", "SPI bus transfer",
        [ToolArg("device", "string", "SPI device", required=False, default="/dev/spidev0.0"),
         ToolArg("data", "string", "Hex bytes"), ToolArg("speed", "int", "Clock Hz", required=False, default=1000000)],
        _spi_transfer, "hardware"))
    register(Tool("serial_write", "Write to serial port",
        [ToolArg("port", "string", "Port"), ToolArg("data", "string", "Data"),
         ToolArg("baud", "int", "Baud rate", required=False, default=9600,
                 minimum=1, maximum=4000000)],
        _serial_write, "hardware"))
    register(Tool("serial_read", "Read from serial port",
        [ToolArg("port", "string", "Port"),
         ToolArg("baud", "int", "Baud rate", required=False, default=9600),
         ToolArg("timeout", "int", "Timeout", required=False, default=2,
                 minimum=1, maximum=30)],
        _serial_read, "hardware"))
    register(Tool("usb_list", "List USB devices", [], _usb_list, "hardware"))
    
    # System Control
    _target_os_arg = ToolArg(
        "target_os", "string", "Target OS (auto, windows, or linux)",
        required=False, default="auto", choices=["auto", "windows", "linux"],
    )
    register(Tool("set_volume", "Set audio volume",
        [ToolArg("level", "int", "Volume 0-100", minimum=0, maximum=100), _target_os_arg],
        _set_volume, "system"))
    register(Tool("power_action", "System power control",
        [ToolArg("action", "string", "sleep/restart/shutdown/lock/status",
                 choices=["sleep", "restart", "shutdown", "lock", "status"]), _target_os_arg],
        _power_action, "system"))
    register(Tool("notify_user", "Show desktop notification",
        [ToolArg("title", "string", "Title"), ToolArg("message", "string", "Message"), _target_os_arg],
        _notify_user, "system"))
    register(Tool("clipboard_get", "Get clipboard", [_target_os_arg], _clipboard_get, "system"))
    register(Tool("clipboard_set", "Set clipboard",
        [ToolArg("content", "string", "Content"), _target_os_arg], _clipboard_set, "system"))
    register(Tool("media_control", "Control music and media playback (play/pause, next, previous, stop, mute, volume up/down)",
        [ToolArg("action", "string", "Media action",
                 choices=["play_pause", "next", "previous", "stop", "mute", "volume_up", "volume_down"]),
         _target_os_arg],
        _media_control, "system"))
    register(Tool("open_url", "Open a web URL in the desktop browser on Windows or Linux",
        [ToolArg("url", "string", "http:// or https:// URL to open"),
         ToolArg("browser", "string", "Browser to use", required=False, default="default",
                 choices=["default", "chrome", "edge", "firefox"]),
         _target_os_arg],
        _open_url, "system"))
    register(Tool("open_app", "Launch a desktop application on Windows or Linux",
        [ToolArg("app", "string", "Application alias or executable name (e.g. spotify, chrome, vscode, notepad)"),
         ToolArg("args", "string", "Optional command arguments", required=False, default=""),
         _target_os_arg],
        _open_app, "system"))
    register(Tool("screen_capture", "Capture screen via explicit owner gesture, VisualPerceptionBroker, and OIA approval",
        [ToolArg("output_path", "string", "Optional label/save path", required=False, default="/tmp/lila_screen.png"),
         ToolArg("owner_gesture_id", "string", "Signed owner gesture token", required=False, default=""),
         ToolArg("scope", "string", "Capture scope", required=False, default="window", choices=["window", "region"]),
         ToolArg("target_label", "string", "Target window or region label", required=False, default="desktop"),
         ToolArg("approval_token", "string", "OIA approval token", required=False, default="")],
        _screen_capture, "system", risk="high", permission="approval"))
    register(Tool("computer_observe", "Observe screen state via ComputerUseAdapter and VisualPerceptionBroker",
        [ToolArg("owner_gesture_id", "string", "Signed owner gesture token", required=False, default=""),
         ToolArg("scope", "string", "Capture scope", required=False, default="window", choices=["window", "region"]),
         ToolArg("target_label", "string", "Target window or region label", required=False, default="desktop")],
        _computer_observe, "system", risk="high", permission="approval"))
    register(Tool("computer_act", "Execute approved UI action on a fresh screen capture",
        [ToolArg("action_kind", "string", "Action kind", choices=["observe", "click", "type_text", "key_combo", "focus_window"]),
         ToolArg("capture_id", "string", "Fresh capture_id from computer_observe", required=False, default=""),
         ToolArg("approval_token", "string", "OIA approval token for COMPUTER_INTERACTION", required=False, default=""),
         ToolArg("x", "int", "X coordinate for click", required=False, default=None),
         ToolArg("y", "int", "Y coordinate for click", required=False, default=None),
         ToolArg("button", "string", "Mouse button", required=False, default="left", choices=["left", "middle", "right"]),
         ToolArg("clicks", "int", "Click count", required=False, default=1, minimum=1, maximum=3),
         ToolArg("text", "string", "Text to type", required=False, default=""),
         ToolArg("keys", "string", "Key combo e.g. ctrl+s", required=False, default=""),
         ToolArg("window", "string", "Window title to focus", required=False, default=""),
         ToolArg("post_action_gesture_id", "string", "Optional post-action gesture token", required=False, default="")],
        _computer_act, "system", risk="high", permission="approval"))

    # Lila Island & Screen UI Control + Rich Information Tools
    register(Tool("island_control", "Control Lila Island & Screen UI (tuck, expand, mute, drawer, privacy, captions)",
        [ToolArg("action", "string", "UI action to perform",
                 choices=[
                     "tuck", "restore", "expand", "collapse",
                     "mute_mic", "unmute_mic",
                     "open_drawer", "close_drawer",
                     "screen_sharing_on", "screen_sharing_off",
                     "captions_on", "captions_off",
                     "clear_screen", "highlight_screen"
                 ])],
        _island_control, "system"))
    register(Tool("screen_present", "Present a typed result card on Lila Screen and Lila's work drawer",
        [ToolArg("kind", "string", "Card kind", choices=["research", "image", "video", "task"]),
         ToolArg("title", "string", "Card title"),
         ToolArg("summary", "string", "Plain-text summary", required=False, default=""),
         ToolArg("sources", "string", "Comma-separated source labels", required=False, default=""),
         ToolArg("media_path", "string", "Local path to image or video", required=False, default=""),
         ToolArg("duration", "string", "Video duration badge e.g. 0:42", required=False, default=""),
         ToolArg("is_private", "bool", "Mark item as private", required=False, default=False)],
        _screen_present, "system"))
    register(Tool("web_search", "Search the web for current information and return structured results",
        [ToolArg("query", "string", "Search query"),
         ToolArg("max_results", "int", "Max results", required=False, default=5, minimum=1, maximum=10)],
        _web_search, "network"))
    register(Tool("file_search", "Search files by name or text inside a directory",
        [ToolArg("query", "string", "Text or filename pattern to search for"),
         ToolArg("path", "string", "Root directory to search", required=False, default="."),
         ToolArg("max_results", "int", "Max matches", required=False, default=20, minimum=1, maximum=50)],
        _file_search, "filesystem"))


def _island_control(action: str) -> ToolResult:
    return ToolResult(
        True,
        f"Requested Lila Island UI action: {action}",
        data={"ui_action": action},
    )


def _screen_present(
    kind: str,
    title: str,
    summary: str = "",
    sources: str = "",
    media_path: str = "",
    duration: str = "",
    is_private: bool = False,
) -> ToolResult:
    source_list = [s.strip() for s in (sources or "").split(",") if s.strip()]
    item = {
        "kind": kind,
        "title": title,
        "summary": summary,
        "sources": source_list,
        "media_path": media_path or None,
        "duration": duration or None,
        "is_private": bool(is_private),
    }
    return ToolResult(
        True,
        f"Presented {kind} card '{title}' on Lila Screen.",
        data={"screen_item": item},
    )


def _web_search(query: str, max_results: int = 5) -> ToolResult:
    import json
    import urllib.parse
    import urllib.request

    q = (query or "").strip()
    if not q:
        return ToolResult(False, "", "Search query cannot be empty.")
    url = "https://api.duckduckgo.com/?q=" + urllib.parse.quote_plus(q) + "&format=json&no_html=1&skip_disambig=1"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Lila/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        return ToolResult(False, "", f"web_search failed: {exc}")

    results = []
    if payload.get("AbstractText"):
        results.append({
            "title": payload.get("Heading") or q,
            "url": payload.get("AbstractURL") or "",
            "snippet": payload.get("AbstractText") or "",
        })
    for topic in payload.get("RelatedTopics") or []:
        if len(results) >= max_results:
            break
        if isinstance(topic, dict) and topic.get("Text"):
            results.append({
                "title": (topic.get("Text") or "").split(" - ", 1)[0][:120],
                "url": topic.get("FirstURL") or "",
                "snippet": topic.get("Text") or "",
            })

    summary = "\n".join(f"- {r['title']}: {r['snippet']}" for r in results[:max_results]) or "No instant results found."
    return ToolResult(
        True,
        summary,
        data={
            "results": results[:max_results],
            "screen_item": {
                "kind": "research",
                "title": f"Web search: {q}",
                "summary": summary[:400],
                "sources": [r["url"] or r["title"] for r in results[:max_results] if r.get("url") or r.get("title")],
                "is_private": False,
            },
        },
    )


def _file_search(query: str, path: str = ".", max_results: int = 20) -> ToolResult:
    from pathlib import Path
    from .world_model import translate_user_path

    q = (query or "").strip()
    if not q:
        return ToolResult(False, "", "Search query cannot be empty.")
    normalized = translate_user_path(path) if isinstance(path, str) else path
    root = Path(normalized).expanduser().resolve()
    if not root.exists():
        return ToolResult(False, "", f"Search path does not exist: {root}")

    matches = []
    needle = q.lower()
    for dirpath, _, filenames in os.walk(root):
        if len(matches) >= max_results:
            break
        for fname in filenames:
            if len(matches) >= max_results:
                break
            fpath = Path(dirpath) / fname
            if fpath.is_symlink():
                continue
            if needle in fname.lower():
                matches.append({"file": str(fpath), "line": None, "match": fname})
                continue
            try:
                if fpath.stat().st_size > 512_000:
                    continue
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for idx, line in enumerate(text.splitlines(), 1):
                if needle in line.lower():
                    matches.append({"file": str(fpath), "line": idx, "match": line.strip()[:160]})
                    break

    output = "\n".join(
        f"{m['file']}:{m['line']} — {m['match']}" if m["line"] else m["file"]
        for m in matches
    ) or f"No matches for '{q}' under {root}."
    return ToolResult(True, output, data={"matches": matches})
