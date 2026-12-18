# One-time night job (scheduled task "Food model training v2", 2026-12-18 01:00):
#  1. move the 2026-12-17 attendance snapshots to the Desktop archive (nothing writes there after midnight)
#  2. train food_v2 at below-normal priority; stop it at 05:15 if still running (check-outs from ~05:38)
# The live app is not touched: it keeps using models/food/food_v1.onnx.
$P = 'C:\Users\user\Desktop\FaceAttendance_20261127'
$A = 'C:\Users\user\Desktop\FaceAttendance_archive'
$V2 = "$P\data\food_train_v2"
$log = "$V2\night_log.txt"
function Write-Log($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Add-Content -Path $log -Encoding utf8 }
Write-Log 'night job start'

$src = "$P\snapshots\attendance\2026-12-17"
if ((Get-Date -Format 'yyyy-MM-dd') -ne '2026-12-17' -and (Test-Path $src)) {
    try {
        Move-Item -LiteralPath $src -Destination "$A\snapshots\attendance\2026-12-17" -ErrorAction Stop
        Write-Log 'moved snapshots\attendance\2026-12-17 to the archive'
    } catch { Write-Log "snapshot move failed: $($_.Exception.Message)" }
}

$py = 'C:\Users\user\AppData\Local\Temp\claude\s\524263685572\scratchpad\yw_env\Scripts\python.exe'
if (-not (Test-Path $py)) { Write-Log "training python missing: $py"; exit 1 }
$p = Start-Process -FilePath $py -ArgumentList "`"$V2\run_v2.py`" --name food_v2 --threads 3" `
    -WorkingDirectory $V2 -RedirectStandardOutput "$V2\train_log.txt" -RedirectStandardError "$V2\train_log.err.txt" `
    -WindowStyle Hidden -PassThru
$null = $p.Handle
try { $p.PriorityClass = 'BelowNormal' } catch { Write-Log "priority not set: $($_.Exception.Message)" }
Write-Log "training started (pid $($p.Id))"

$deadline = (Get-Date).Date.AddHours(5).AddMinutes(15)
while (-not $p.HasExited) {
    if ((Get-Date) -ge $deadline) {
        Write-Log 'reached 05:15 - stopping training so the morning check-outs are not slowed'
        & taskkill.exe /PID $p.Id /T /F | Out-Null
        break
    }
    Start-Sleep -Seconds 60
}
$p.WaitForExit(30000) | Out-Null
$onnx = "$V2\runs\food_v2\weights\best.onnx"
Write-Log "training ended (exit $($p.ExitCode)); best.onnx present: $(Test-Path $onnx)"
