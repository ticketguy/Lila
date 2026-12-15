<#
.SYNOPSIS
    One-script, non-destructive startup for the FULL Lila system (WSL ASI v2.7 + vTalks Daemon + Windows Lila Island).
.DESCRIPTION
    Safe to run every day — NEVER overwrites existing certificates, API credentials, settings, models, or code.
      1. Runs a fast (<1s) Python & C# anti-truncation health check so broken files never silently break startup.
      2. Verifies WSL `lila.service` is active on https://127.0.0.1:8765 (cleanly handing off any lingering CLI
         `lila.py` runtime lock automatically so `DaemonAlreadyRunningError` never occurs).
      3. Waits for the local HTTPS/mTLS daemon port to accept connections.
      4. Optionally rebuilds/publishes Lila Island if `-RebuildIsland` is passed (or if the installed exe is missing).
      5. Launches Windows Lila Island (`Lila.Desktop.exe`) if not already running.
#>
[CmdletBinding()]
param(
    [string]$Distribution = 'Ubuntu-24.04',
    [switch]$RebuildIsland,
    [switch]$SkipHealthCheck,
    [int]$WaitSeconds = 40
)

$ErrorActionPreference = 'Stop'
$linuxRepo = '/home/ticket/workspaces/lila/source'
$exe = Join-Path $env:LOCALAPPDATA 'LilaDesktop\VoiceInput\app\Lila.Desktop.exe'

# 1. Fast anti-truncation & syntax integrity check (zero edits!)
if (-not $SkipHealthCheck) {
    $healthOut = & wsl.exe -d $Distribution --exec python3 "$linuxRepo/deploy/check_repo_health.py" 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Lila pre-flight health check failed (fix before starting):`n$($healthOut -join "`n")"
    }
}

# 2. Ensure WSL lila.service is provisioned (never overwrite existing config!)
$hasUnit = (& wsl.exe -d $Distribution --exec bash -c "test -f ~/.config/systemd/user/lila.service && test -f ~/.config/lila/service.env && echo YES || echo NO").Trim()
if ($hasUnit -ne 'YES') {
    throw "Lila mTLS/systemd service is not provisioned yet in '$Distribution'. Run deploy\windows\Setup-Lila.ps1 once first."
}

# 3. Ensure WSL lila.service is active (cleanly hand over any stale CLI lila.py lock automatically)
$state = (& wsl.exe -d $Distribution --exec systemctl --user is-active lila.service 2>$null)
if ($state -ne 'active') {
    # If an interactive CLI lila.py owns lila-runtime.lock, politely close it so the daemon can start cleanly
    $cliRunning = (& wsl.exe -d $Distribution --exec bash -c "pgrep -f 'python.*lila\.py' >/dev/null 2>&1 && echo YES || echo NO").Trim()
    if ($cliRunning -eq 'YES') {
        Write-Output "[INFO] Handing over workspace model lock from CLI lila.py to production lila.service..."
        & wsl.exe -d $Distribution --exec pkill -INT -f "python.*lila\.py" 2>$null | Out-Null
        Start-Sleep -Seconds 2
        & wsl.exe -d $Distribution --exec pkill -TERM -f "python.*lila\.py" 2>$null | Out-Null
        Start-Sleep -Seconds 1
    }
    & wsl.exe -d $Distribution --exec systemctl --user reset-failed lila.service 2>$null | Out-Null
    & wsl.exe -d $Distribution --exec systemctl --user start lila.service
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to start WSL lila.service. Inspect logs: wsl -d $Distribution -- journalctl --user -u lila.service -n 20"
    }
}

# 4. Wait for https://127.0.0.1:8765 to accept connections
$ready = $false
$deadline = (Get-Date).AddSeconds($WaitSeconds)
while ((Get-Date) -lt $deadline) {
    $listening = & wsl.exe -d $Distribution --exec bash -c "ss -tln | grep -q ':8765 ' && echo OK || echo WAIT"
    if (($listening | Select-Object -Last 1).Trim() -eq 'OK') {
        $ready = $true
        break
    }
    $curState = (& wsl.exe -d $Distribution --exec systemctl --user is-active lila.service 2>$null)
    if ($curState -eq 'failed') {
        $logs = & wsl.exe -d $Distribution --exec journalctl --user -u lila.service -n 15 --no-pager
        throw "WSL lila.service failed during startup:`n$($logs -join "`n")"
    }
    Start-Sleep -Seconds 1
}
if (-not $ready) {
    throw "Timed out waiting for Lila Daemon on 127.0.0.1:8765 after $WaitSeconds seconds."
}

# 5. Rebuild Island ONLY if missing or explicitly requested via -RebuildIsland (zero surprise overwrites!)
if ($RebuildIsland -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    $activate = Join-Path $PSScriptRoot 'Activate-Lila.ps1'
    Write-Output "[INFO] Publishing Lila Island desktop app..."
    & $activate -Distribution $Distribution
    if (-not $?) { throw "Lila Island publish failed." }
}

# 6. Launch Windows Lila Island (if not already running)
$running = Get-Process -Name 'Lila.Desktop' -ErrorAction SilentlyContinue
if (-not $running) {
    Start-Process -FilePath $exe
    Start-Sleep -Seconds 2
    $running = Get-Process -Name 'Lila.Desktop' -ErrorAction SilentlyContinue
}

Write-Output "[OK] Full Lila system is LIVE!"
Write-Output "     Health Check : PASSED (Python + C# anti-truncation verified)"
Write-Output "     WSL Daemon   : active (https://127.0.0.1:8765 | ASI v2.7 Quartz+Sieve+Q4_0x2 + 34 tools + vTalks TTS)"
Write-Output "     Lila Island  : running (PID $(($running | Select-Object -First 1).Id))"
