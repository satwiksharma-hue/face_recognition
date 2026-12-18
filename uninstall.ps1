# Stop and remove the face-attendance scheduled task (files, logs and database are kept).
#     powershell -ExecutionPolicy Bypass -File .\uninstall.ps1     (as Administrator)
$TaskName = "CV Face Attendance"
$SoundTask = "CV Face Attendance Sound"
if (Get-ScheduledTask -TaskName $SoundTask -ErrorAction SilentlyContinue) {
    Stop-ScheduledTask -TaskName $SoundTask -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $SoundTask -Confirm:$false
    Write-Host "Removed task '$SoundTask'."
}
if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 8          # app.py notices the service is gone and exits cleanly
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed task '$TaskName'."
} else {
    Write-Host "Task '$TaskName' is not installed."
}
