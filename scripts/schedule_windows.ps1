# Schedule the Tether Regimes evening job in Windows Task Scheduler.
#
# Run from the project folder in PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\scripts\schedule_windows.ps1
#
# It runs scripts\daily_alert.py at 6:30pm Monday-Friday. If the laptop is off
# or asleep at 6:30pm, it runs as soon as possible afterwards.
# To remove it later:  Unregister-ScheduledTask -TaskName "Tether Regimes daily alert"

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$script = Join-Path $root "scripts\daily_alert.py"

$python = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $python) { throw "Python was not found. Install Python, then run this again." }
# pythonw runs without opening a black console window every evening
$pythonw = Join-Path (Split-Path $python) "pythonw.exe"
$exe = if (Test-Path $pythonw) { $pythonw } else { $python }

$action = New-ScheduledTaskAction -Execute $exe -Argument "`"$script`"" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At "6:30PM"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 30)

Register-ScheduledTask -TaskName "Tether Regimes daily alert" -Action $action -Trigger $trigger `
    -Settings $settings -Description "Sends the STI's mood (Tether Regimes) to Telegram after SGX closes." `
    -Force | Out-Null

Write-Host "Scheduled: 'Tether Regimes daily alert' runs at 6:30pm Mon-Fri using $exe"
Write-Host "If the laptop is off at 6:30pm, it runs when it is next on."
