# Install the face-attendance service on this PC.
#
# Run from the project folder in PowerShell *as Administrator*:
#     powershell -ExecutionPolicy Bypass -File .\install.ps1
#
# What it does:
#   1. finds Python 3.12, creates .venv and installs requirements.txt
#   2. checks the needed files (.env, models, check-in zone)
#   3. runs the update pipeline once (hrms_sync -> enroll) to build the face database
#   4. registers the Windows scheduled task "CV Face Attendance":
#        starts at boot (no login needed), runs service.py 24/7, restarted if it stops
#   5. registers "CV Face Attendance Sound": at logon, plays a sound for each employee check-in
#      (notifier.py - background tasks can't use the speakers, so this runs on the desktop)
#   6. stops this PC from going to sleep, turns off Windows Fast Startup (so that
#      "Shut down" + power on is a real boot and the startup task always runs), starts both
param(
    [switch]$NoStart        # install everything but don't start the service yet
)
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$TaskName = "CV Face Attendance"
$SoundTask = "CV Face Attendance Sound"
Set-Location $Root

function Step($msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { throw "Run this script in PowerShell 'Run as Administrator'." }

Step "1/6 Python environment"
$venvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    $basePy = $null
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.12 -c "import sys" 2>$null
        if ($LASTEXITCODE -eq 0) { $basePy = @("py", "-3.12") }
    }
    # skip the Microsoft Store stub in WindowsApps (it opens the Store and can hang)
    $realPy = Get-Command python -All -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notlike "*\WindowsApps\*" } | Select-Object -First 1
    if (-not $basePy -and $realPy) {
        $v = & $realPy.Source -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"
        if ($v -eq "3.12") { $basePy = @($realPy.Source) }
    }
    if (-not $basePy) { throw "Python 3.12 not found. Install it from python.org (tick 'Add to PATH'), then re-run." }
    Write-Host "Found Python: $($basePy -join ' ')"
    Write-Host "Creating .venv ..."
    if ($basePy.Count -gt 1) { & $basePy[0] $basePy[1] -m venv .venv } else { & $basePy[0] -m venv .venv }
    if ($LASTEXITCODE -ne 0) { throw "Could not create .venv" }
}
Write-Host "Installing packages (downloads ~150 MB, can take several minutes)..."
& $venvPy -m pip install --upgrade pip --disable-pip-version-check
& $venvPy -m pip install -r requirements.txt --disable-pip-version-check --progress-bar on
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
& $venvPy -c "import cv2, onnxruntime, numpy, requests, dotenv; print('packages OK - opencv', cv2.__version__, '| onnxruntime', onnxruntime.__version__)"
if ($LASTEXITCODE -ne 0) { throw "Packages installed but cannot be loaded (blocked by Application Control?)" }

Step "2/6 Checking files"
$missing = @()
foreach ($f in ".env", "models\buffalo_l\det_10g.onnx", "models\buffalo_l\w600k_r50.onnx", "data\roi.json") {
    if (-not (Test-Path (Join-Path $Root $f))) { $missing += $f }
}
if ($missing) { throw "Missing: $($missing -join ', ')" }
$envText = Get-Content (Join-Path $Root ".env") -Raw
foreach ($k in "CAMERA_URL", "HRMS_API_URL", "HRMS_API_KEY", "HRMS_ATTENDANCE_URL") {
    if ($envText -notmatch "(?m)^$k=.+") { throw ".env has no $k" }
}
Write-Host "All files present."

Step "3/6 Building the face database (hrms_sync -> enroll)"
& $venvPy service.py --sync-now
if (-not (Test-Path (Join-Path $Root "db\face_db.npz"))) { throw "Face database was not built - see logs\service.log" }

Step "4/6 Registering scheduled task '$TaskName'"
$pythonw = Join-Path $Root ".venv\Scripts\pythonw.exe"
$action = New-ScheduledTaskAction -Execute $pythonw -Argument "service.py" -WorkingDirectory $Root
$trigger = New-ScheduledTaskTrigger -AtStartup
$trigger.Delay = "PT1M"                 # give the network a minute after boot
# backup: also when anyone logs in (service.py refuses a second copy, so never twice)
$logonTrigger = New-ScheduledTaskTrigger -AtLogOn
$user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
# S4U = runs whether or not anyone is logged in, without storing a password
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger @($trigger, $logonTrigger) -Principal $principal `
    -Settings $settings -Description "Face-recognition attendance from CCTV (service.py in $Root)" | Out-Null
Write-Host "Task registered for user $user (starts at boot)."

Step "5/6 Registering check-in sound task '$SoundTask'"
$nAction = New-ScheduledTaskAction -Execute $pythonw -Argument "notifier.py" -WorkingDirectory $Root
$nTrigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$nPrincipal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive
$nSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
Unregister-ScheduledTask -TaskName $SoundTask -Confirm:$false -ErrorAction SilentlyContinue
Register-ScheduledTask -TaskName $SoundTask -Action $nAction -Trigger $nTrigger -Principal $nPrincipal `
    -Settings $nSettings -Description "Plays a sound for each employee check-in (notifier.py in $Root)" | Out-Null
Write-Host "Sound task registered (starts when $user logs in; needs speakers on)."

Step "6/6 Power settings + start"
powercfg /change standby-timeout-ac 0      # never sleep on mains power
powercfg /change hibernate-timeout-ac 0
Write-Host "Sleep disabled on mains power."
# Fast Startup makes "Shut down" a partial hibernation: the next power-on is not a real
# boot and "at startup" tasks do not run. Turn it off so the service always starts.
Set-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Power" `
    -Name HiberbootEnabled -Value 0 -Type DWord
Write-Host "Fast Startup turned off (service starts after shut down + power on)."
if ($NoStart) {
    Write-Host "Not started (-NoStart). Start with:  Start-ScheduledTask -TaskName '$TaskName'"
} else {
    Start-ScheduledTask -TaskName $TaskName
    Start-ScheduledTask -TaskName $SoundTask
    Start-Sleep -Seconds 20
    Write-Host "Service started. Last log lines:"
    Get-Content (Join-Path $Root "logs\service.log") -Tail 8
}
Write-Host "`nDone. Live log:  Get-Content '$Root\logs\service.log' -Wait -Tail 30" -ForegroundColor Green
