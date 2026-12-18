# Face Attendance: install and run on the admin PC

The app watches the lobby CCTV camera. When it recognises an employee in the
check-in zone, it does three things:
- writes a row to `logs\attendance1.csv`,
- saves a snapshot to `snapshots\attendance\`,
- sends the attendance to the HRMS.

It runs 24/7 in the background and starts by itself when Windows starts. Every
12 hours it fetches new or updated employee photos from the HRMS and updates
the face database.

## Requirements

- Windows 10 or 11, on the same network as the camera.
- Python 3.12 from python.org. During setup, tick "Add python.exe to PATH".
- Internet access to `hrms.cogence.ai`.
- **This PC is the only thing using the camera's main stream.** The camera
  allows only one main-stream connection.

## Install (one time)

1. Copy `FaceAttendance_<date>.zip` to the PC and unzip it to a fixed place,
   for example `C:\FaceAttendance`. Don't use the Desktop or Downloads.
2. Open **PowerShell as Administrator** and run:
   ```
   cd C:\FaceAttendance
   powershell -ExecutionPolicy Bypass -File .\install.ps1
   ```
3. The installer:
   - sets up Python and the packages,
   - checks the files,
   - builds the face database,
   - registers the Windows task **"CV Face Attendance"** and starts it.

   Leave the PC switched on. The installer turns off sleep on mains power.
   It also turns off Windows **Fast Startup**. With Fast Startup on, "Shut down"
   followed by power-on skips startup tasks. Now the app starts by itself after
   every restart **and** after every shut down and power-on, about a minute
   after Windows starts, without anyone logging in. If someone does log in, that
   also starts it as a backup.

## Daily use

There is nothing to do. These commands help with checking and control. Run
them in PowerShell from the install folder:

| What | Command |
|---|---|
| **See the camera with boxes and names** | `.venv\Scripts\python viewer.py` (press q to close; the service keeps running) |
| Watch the live log | `Get-Content logs\service.log -Wait -Tail 30` |
| Is it running? | `Get-ScheduledTask "CV Face Attendance" \| Select State` |
| Stop | `Stop-ScheduledTask "CV Face Attendance"` |
| Start | `Start-ScheduledTask "CV Face Attendance"` |
| Update employees now (no need to wait 12 h) | `.venv\Scripts\python service.py --sync-now` |
| Remove the service | `powershell -ExecutionPolicy Bypass -File .\uninstall.ps1` |

After `--sync-now`, the running app picks up the new face database within about
a minute, without a restart.

The commands above are for **PowerShell**. In **Command Prompt (cmd)**, use
these instead:

| What | cmd command |
|---|---|
| Is it running? | `schtasks /query /tn "CV Face Attendance"` |
| Watch the live log | `powershell -Command "Get-Content logs\service.log -Wait -Tail 30"` |
| Stop | `schtasks /end /tn "CV Face Attendance"` |
| Start | `schtasks /run /tn "CV Face Attendance"` |

## Check-in sound

When an employee is recognised, the PC's speakers say **"Successful checkout
done"**. Unknown people get no sound. The task **"CV Face Attendance Sound"**
plays it.

For the sound to work:
- the PC must be **logged in** (a locked screen is fine),
- the speakers must be on.

To play the sound once as a test:
```
.venv\Scripts\python notifier.py --test --name "Aman Kumar"
```

By default a female voice says **"Successful checkout done, <name>"** for each employee.
Change it in `.env`, then log off and on again (or restart the PC):

| Setting | Effect |
|---|---|
| `CHECKIN_SAY=Welcome {name}` | Different sentence (`{name}` = the person's name) |
| `CHECKIN_VOICE=male` | Male voice (default `female`) |
| `CHECKIN_SAY=` (empty) | No name - play the `CHECKIN_SOUND` file below instead |

Name clips are made once and kept in `sounds/names/`. With `CHECKIN_SAY=` empty:

| Setting | Sound |
|---|---|
| `CHECKIN_SOUND=sounds/voice.wav` | Voice only |
| `CHECKIN_SOUND=sounds/chime_voice.wav` | Chime, then the voice |
| `CHECKIN_SOUND=sounds/chime.wav` | Chime only |
| `CHECKIN_SOUND=` (empty) | Windows notification sound |

To make the voice say something else:
```
.venv\Scripts\python make_sounds.py --text "Thank you, attendance marked"
```
You can also use any `.wav` file of your own.

## Files

| File | Contents |
|---|---|
| `logs\attendance1.csv` | Every check-in: date, time, name, similarity, snapshot |
| `logs\hrms_posts.csv` | Every attendance sent to the HRMS and its result |
| `logs\hrms_pending.jsonl` | Attendance not yet delivered (no network). Sent again automatically |
| `logs\service.log` | What the service is doing, including errors |
| `logs\enroll_report.csv` | Photo quality per employee, after each update |
| `snapshots\attendance\` | One picture per check-in, kept for 30 days |

## Settings

Settings are in the `.env` file. Restart the service after you change them.

- `CAMERA_URL`: the camera's RTSP address. Write `@` in the password as `%40`.
- `HRMS_API_URL`, `HRMS_ATTENDANCE_URL`, `HRMS_API_KEY`: the HRMS API.
- `SYNC_HOURS=12`: how often employees are updated.
- `SNAPSHOT_KEEP_DAYS=30`: how long check-in pictures are kept.

## Common problems

- **`service.log` shows `[stream] lost ... reconnecting`.** The camera is
  unreachable or something else holds its stream. The app keeps retrying.
- **`[HRMS] ERROR ... ConnectionError`.** There is no internet. The attendance
  is saved and sent once the network is back.
- **`[HRMS] REJECTED ... 404`.** The HRMS doesn't know that employee code. Ask
  the HRMS admin.
- **A person is never recognised.** Check that they completed face capture in
  the HRMS, then run `--sync-now`. Next, look at their photos in
  `snapshots\enroll_check\` and their rows in `logs\enroll_report.csv`.
- **The camera view changed.** If the camera was moved, set the check-in zone
  again with `.venv\Scripts\python roi_picker.py`: drag a box, then press `s`.
  Then restart the service.
