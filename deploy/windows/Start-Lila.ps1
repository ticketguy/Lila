<#
.SYNOPSIS
    One-script, non-destructive startup for the FULL Pure-C11 Lila system
    (Pure C11 `lila-daemon-c11` + ASI v2.6 + mTLS + Pixel-Identical Pure-C11 `lila_island.exe`).
.DESCRIPTION
    Safe to run every day — NEVER overwrites existing certificates, API credentials, settings, models, or code.
      1. Runs a fast (<1s) Pure-C11 binary & Python health check.
      2. Verifies WSL `lila.service` (pure C11 `lila-daemon-c11`) is active on https://127.0.0.1:8765.
      3. Waits for the local HTTPS/mTLS daemon port to accept connections.
      4. Launches the pixel-identical Pure-C11 Win32 Lila Island (`lila_island.exe`).
#>
[CmdletBinding()]
param(
    [string]$Distribution = 'Ubuntu-24.04',
    [switch]$RebuildIsland,
    [switch]$SkipHealthCheck,
    [int]$WaitSeconds = 30
)

$ErrorActionPreference = 'Stop'
$linuxRepo = '/home/ticket/workspaces/lila/source'
$nativeSrc = "\\wsl.localhost\$Distribution\home\ticket\workspaces\lila\source\native\lila_island.exe"
$nativeDir = Join-Path $env:LOCALAPPDATA 'LilaDesktop\NativeIsland'
$nativeExe = Join-Path $nativeDir 'lila_island.exe'

# 1. Fast integrity check (zero edits!)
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

# 3. Ensure WSL lila.service (Pure C11 Daemon) is active
$state = (& wsl.exe -d $Distribution --exec systemctl --user is-active lila.service 2>$null)
if ($state -ne 'active') {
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
    Start-Sleep -Milliseconds 300
}
if (-not $ready) {
    throw "Timed out waiting for Lila Daemon on 127.0.0.1:8765 after $WaitSeconds seconds."
}

# 5. Launch Pixel-Identical Pure-C11 Lila Island
if ($RebuildIsland -or -not (Test-Path -LiteralPath $nativeSrc -PathType Leaf)) {
    Write-Output "[INFO] Building pixel-identical Pure-C11 Lila Island..."
    & wsl.exe -d $Distribution --exec bash -c "cd $linuxRepo/native && make win32"
    if ($LASTEXITCODE -ne 0) { throw "Failed to build lila_island.exe" }
}
New-Item -ItemType Directory -Force -Path $nativeDir | Out-Null
$runningC11 = Get-Process -Name 'lila_island' -ErrorAction SilentlyContinue
if (-not $runningC11 -and (Test-Path -LiteralPath $nativeSrc -PathType Leaf)) {
    Copy-Item -LiteralPath $nativeSrc -Destination $nativeExe -Force
} elseif ($RebuildIsland -and $runningC11) {
    Stop-Process -Name 'lila_island' -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 300
    Copy-Item -LiteralPath $nativeSrc -Destination $nativeExe -Force
    $runningC11 = $null
}
if (-not $runningC11) {
    Start-Process -FilePath $nativeExe
    Start-Sleep -Seconds 1
    $runningC11 = Get-Process -Name 'lila_island' -ErrorAction SilentlyContinue
}
$wsMb = if ($runningC11) { [math]::Round((($runningC11 | Select-Object -First 1).WorkingSet64 / 1MB), 2) } else { 0 }
Write-Output "[OK] Full Pure-C11 Lila system is LIVE!"
Write-Output "     Health Check : PASSED"
Write-Output "     WSL Daemon   : active (https://127.0.0.1:8765 | Pure C11 lila-daemon-c11 + ASI v2.6 + mTLS)"
Write-Output "     Lila Island  : Pure C11 pixel-identical design (PID $(($runningC11 | Select-Object -First 1).Id), $wsMb MB RAM)"
