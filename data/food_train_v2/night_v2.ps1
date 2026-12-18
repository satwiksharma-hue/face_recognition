# Night job 2026-12-18 01:00 (user's plan): stop the live service, train food_v2 on the whole CPU,
# let the CPU rest, check v2 with food_gate.py, go live with the new code (+ v2 if it passes),
# start the service again. The service is ALWAYS started again at the end (try/finally), and a
# separate one-time task starts it at 05:00 in case this script dies.
#   -DryRun -Root <copy>  : no service stop/start, no training (uses -FakeCand), deploys into <copy>
param([switch]$DryRun, [string]$Root = 'C:\Users\user\Desktop\FaceAttendance_20261127', [string]$FakeCand = '',
      [string]$ForceWinner = '')   # dry run only: skip the gate and treat this .onnx as the winner

$Real   = 'C:\Users\user\Desktop\FaceAttendance_20261127'
$V2     = "$Real\data\food_train_v2"
$Stage  = "$V2\deploy"
$Arc    = 'C:\Users\user\Desktop\FaceAttendance_archive'
$PyLive = "$Real\.venv\Scripts\python.exe"
$PyTrain = 'C:\Users\user\AppData\Local\Temp\claude\s\524263685572\scratchpad\yw_env\Scripts\python.exe'
$Task   = 'CV Face Attendance'
$stamp  = Get-Date -Format 'yyyyMMdd_HHmm'
$log    = if ($DryRun) { "$Root\night_dryrun_log.txt" } else { "$V2\night_log.txt" }
function Write-Log($m) { $l = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"; Add-Content -Path $log -Value $l -Encoding utf8; Write-Host $l }   # Write-Host: never part of a function's return value

function Stop-Live {
    Stop-ScheduledTask -TaskName $Task -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 5
    for ($i = 0; $i -lt 6; $i++) {
        $ps = Get-CimInstance Win32_Process -Filter "Name='python.exe' or Name='pythonw.exe'" |
              Where-Object { $_.CommandLine -match 'service\.py|app\.py --source cctv' }
        if (-not $ps) { return $true }
        foreach ($p in $ps) { Write-Log "  stopping pid $($p.ProcessId): $($p.CommandLine)"; Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
        Start-Sleep -Seconds 3
    }
    return $false
}

function Start-Live {
    # starts the task and waits (max 5 min) for the app's "Food watcher:" line; $true if healthy
    $t0 = Get-Date
    Start-ScheduledTask -TaskName $Task
    $since = $t0.AddSeconds(-2).ToString('yyyy-MM-dd HH:mm:ss')
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 10
        $new = Get-Content "$Real\logs\service.log" -Tail 600 | Where-Object { $_.Length -ge 19 -and $_.Substring(0, 19) -ge $since }
        $bad = $new | Where-Object { $_ -match 'Traceback|\[food\] error|\[app\] stopped|already running' }
        if ($bad) { Write-Log "  startup problem: $($bad | Select-Object -First 3)"; return $false }
        $watch = $new | Where-Object { $_ -match 'Food watcher:' }
        $app = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'app\.py --source cctv' }
        if ($watch -and $app) { Write-Log "  running: $($watch | Select-Object -Last 1)"; return $true }
    }
    Write-Log '  no "Food watcher:" line within 5 min'
    return $false
}

function Test-Preflight($dir) {
    # import the deployed code, load the configured model, find food in a known basket picture
    $code = "import sys; sys.path.insert(0, r'$dir'); import config, food_detector as fd; from imageio_utils import imread; " +
            "d = fd.FoodDetector(); img = imread(r'$Arc\snapshots\attendance\2026-12-16\084137_Unknown.jpg'); " +
            "it = fd.food_items(d.detect(img)); print('PREFLIGHT', config.FOOD_MODEL.name, len(it), getattr(config, 'FOOD_COLLECT', 'n/a')); sys.exit(0 if it else 3)"
    $out = & $PyLive -c $code 2>&1 | Out-String
    Write-Log "  preflight: $($out.Trim() -replace '\s+', ' ')"
    return ($LASTEXITCODE -eq 0)
}

Write-Log "=== night job start (dry run: $DryRun, root: $Root) ==="
$now = Get-Date
if (-not $DryRun -and ($now.ToString('yyyy-MM-dd') -ne '2026-12-18' -or $now.Hour -ge 3)) { Write-Log "not the planned night ($now) - nothing done"; exit 1 }

$stopped = $false; $deployed = $false; $backup = "$Root\backups\before_food_v2_$stamp"
try {
    # 1. stop the live service
    if (-not $DryRun) {
        Write-Log 'stopping the live service'
        if (-not (Stop-Live)) { Write-Log 'could not stop the service - nothing changed'; return }
        $stopped = $true
        Write-Log 'service stopped'
        $src = "$Real\snapshots\attendance\2026-12-17"
        if (Test-Path $src) {
            try { Move-Item -LiteralPath $src -Destination "$Arc\snapshots\attendance\2026-12-17" -ErrorAction Stop; Write-Log 'moved 17 Dec snapshots to the archive' }
            catch { Write-Log "snapshot move failed: $($_.Exception.Message)" }
        }
    }

    # 2. train food_v2 on the whole CPU (service is down); stop at 04:00 at the latest
    $cands = @()
    if ($DryRun) { $cands = @($FakeCand) } else {
        Write-Log 'training food_v2 (4 threads, normal priority)'
        $p = Start-Process -FilePath $PyTrain -ArgumentList "`"$V2\run_v2.py`" --name food_v2 --threads 4" -WorkingDirectory $V2 `
             -RedirectStandardOutput "$V2\train_log.txt" -RedirectStandardError "$V2\train_log.err.txt" -WindowStyle Hidden -PassThru
        $null = $p.Handle
        $deadline = (Get-Date).Date.AddHours(4)
        while (-not $p.HasExited) {
            if ((Get-Date) -ge $deadline) { Write-Log 'training still running at 04:00 - stopped, v1 stays'; & taskkill.exe /PID $p.Id /T /F | Out-Null; break }
            Start-Sleep -Seconds 30
        }
        $p.WaitForExit(30000) | Out-Null
        $w = "$V2\runs\food_v2\weights"
        Write-Log "training ended (exit $($p.ExitCode)); best.onnx: $(Test-Path "$w\best.onnx")"
        if (Test-Path "$w\last.pt") {
            & $PyTrain -c "from ultralytics import YOLO; YOLO(r'$w\last.pt').export(format='onnx', imgsz=640, opset=12, simplify=False)" *> "$V2\export_last_log.txt"
        }
        $cands = @("$w\best.onnx", "$w\last.onnx") | Where-Object { Test-Path $_ }
    }

    # 3. let the CPU rest
    Write-Log 'CPU rest'
    Start-Sleep -Seconds $(if ($DryRun) { 3 } else { 600 })

    # 4. quality gate
    $winner = $null
    if ($DryRun -and $ForceWinner) { $winner = $ForceWinner; Write-Log "dry run: gate skipped, forced winner $winner" }
    elseif ($cands.Count -gt 0) {
        Write-Log "quality gate on: $($cands -join ', ')"
        $report = if ($DryRun) { "$Root\gate_report.json" } else { "$V2\gate_report.json" }
        & $PyLive "$V2\food_gate.py" --v1 "$Real\models\food\food_v1.onnx" --cand @cands --out $report --threads 4 *>&1 |
            ForEach-Object { Write-Log "  gate | $_" }
        if (Test-Path $report) { $winner = (Get-Content $report -Raw | ConvertFrom-Json).winner_model }
    } else { Write-Log 'no trained model - v1 stays' }
    Write-Log "gate winner: $(if ($winner) { $winner } else { 'none - food_v1 stays' })"

    # 5. deploy: new code always (tested), the new model only if it passed the gate
    $base = Get-Content "$Stage\base_hashes.txt"
    $cur = @((Get-FileHash "$Root\config.py").Hash, (Get-FileHash "$Root\food_detector.py").Hash)
    if ($cur[0] -ne $base[0] -or $cur[1] -ne $base[1]) {
        Write-Log 'live config.py / food_detector.py changed since the code was prepared - NOT deploying code or model'
    } else {
        New-Item -ItemType Directory -Force $backup | Out-Null
        Copy-Item "$Root\config.py", "$Root\food_detector.py" $backup
        Copy-Item "$Stage\config.py", "$Stage\food_detector.py" $Root -Force
        if ($winner) {
            Copy-Item $winner "$Root\models\food\food_v2.onnx" -Force
            $c = Get-Content "$Root\config.py" -Raw
            $old = 'FOOD_MODEL = ROOT / "models" / "food" / "food_v1.onnx"'
            if ($c.Contains($old)) {
                $c = $c.Replace($old, "FOOD_MODEL = ROOT / `"models`" / `"food`" / `"food_v2.onnx`"   # food_v2 live $stamp (data/food_train_v2/gate_report.json); v1: food_v1.onnx")
                [IO.File]::WriteAllText("$Root\config.py", $c, (New-Object Text.UTF8Encoding($false)))
            } else { Write-Log 'FOOD_MODEL line not found - v1 stays' }
        }
        $deployed = $true
        Write-Log "deployed new code$(if ($winner) { ' + food_v2' }) (backup: $backup)"
        if (-not (Test-Preflight $Root)) {
            Write-Log 'preflight FAILED - restoring the previous code and model'
            Copy-Item "$backup\config.py", "$backup\food_detector.py" $Root -Force
            $deployed = $false
            Test-Preflight $Root | Out-Null
        }
    }
} catch {
    Write-Log "ERROR: $($_.Exception.Message)"
} finally {
    if ($stopped) {
        Write-Log 'starting the live service'
        if (-not (Start-Live)) {
            if ($deployed) {
                Write-Log 'start failed with the new code - restoring the previous code and model, starting again'
                Stop-Live | Out-Null
                Copy-Item "$backup\config.py", "$backup\food_detector.py" $Root -Force
                if (Start-Live) { Write-Log 'service running on the previous code' } else { Write-Log 'SERVICE NOT RUNNING - the 05:00 safety task will try again' }
            } else { Write-Log 'SERVICE NOT RUNNING - the 05:00 safety task will try again' }
        }
    }
    Write-Log '=== night job end ==='
}
