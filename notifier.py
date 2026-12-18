"""Play a sound when an employee checks in.

The attendance service runs as a background task, and Windows does not play
background-task audio on the speakers. So this small helper runs on the logged-in
desktop (started at logon by the task "CV Face Attendance Sound", see install.ps1).
It watches logs/attendance1.csv and plays a sound for every new row whose name is
an employee (Unknown = silent).

Sound: CHECKIN_SAY in .env is spoken with the person's name, e.g.
"Successful checkout done, Aman Kumar" (CHECKIN_VOICE = female / male, Windows
built-in voices). Each name's clip is made once and kept in sounds/names/.
CHECKIN_SAY empty -> CHECKIN_SOUND = a fixed .wav file; empty = a Windows sound.
Test:  python notifier.py --test --name "Aman Kumar"

Usage:
    .venv\\Scripts\\pythonw notifier.py      # what the logon task runs (no window)
    .venv\\Scripts\\python notifier.py --test  # play the sound once and exit
"""
import argparse
import csv
import hashlib
import io
import logging
import sys
import time
import winsound
from logging.handlers import RotatingFileHandler
from pathlib import Path

import config
from make_sounds import speak_many

ATTENDANCE = config.LOGS_DIR / "attendance1.csv"
LOCK = config.LOGS_DIR / "notifier.lock"
POLL_SECONDS = 0.5
UNKNOWN = "Unknown"
NAME_CLIPS = config.ROOT / "sounds" / "names"
WINDOWS_SOUNDS = [Path(r"C:\Windows\Media\Windows Notify System Generic.wav"),
                  Path(r"C:\Windows\Media\chimes.wav")]

log = logging.getLogger("notifier")


def setup_logging():
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    h = RotatingFileHandler(config.LOGS_DIR / "notifier.log", maxBytes=1_000_000, backupCount=2,
                            encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    log.addHandler(h)
    if sys.stdout is not None:
        log.addHandler(logging.StreamHandler(sys.stdout))
    log.setLevel(logging.INFO)


def sound_file():
    custom = config.CHECKIN_SOUND
    if custom:
        p = Path(custom) if Path(custom).is_absolute() else config.ROOT / custom
        if p.exists():
            return p
        log.warning(f"CHECKIN_SOUND {p} not found - using the Windows sound")
    return next((p for p in WINDOWS_SOUNDS if p.exists()), None)


def name_clip(name):
    """Path of the spoken clip for this person (file name depends on text + voice)."""
    text = config.CHECKIN_SAY.replace("{name}", name)
    key = hashlib.md5(f"{config.CHECKIN_VOICE}|{text}".encode("utf-8")).hexdigest()[:12]
    return text, NAME_CLIPS / f"{key}.wav"


def make_clips(names):
    """Create missing name clips (one PowerShell call for all of them)."""
    todo = [name_clip(n) for n in names]
    todo = [(t, p) for t, p in todo if not p.exists()]
    if todo:
        NAME_CLIPS.mkdir(parents=True, exist_ok=True)
        used = speak_many(todo)
        log.info(f"made {len(todo)} voice clip(s) in {NAME_CLIPS} - voice: {used}")


def enrolled_names():
    try:
        import numpy as np
        with np.load(config.FACE_DB) as d:
            return sorted(set(d["names"].tolist()))
    except Exception:
        return []


def announce(name, fallback):
    """Speak the check-in for this person; fixed sound if speech fails."""
    if config.CHECKIN_SAY:
        try:
            make_clips([name])
            play(name_clip(name)[1])
            return
        except Exception as e:
            log.warning(f"voice for {name} failed ({e}) - playing the standard sound")
    play(fallback)


def play(path):
    try:
        if path:
            winsound.PlaySound(str(path), winsound.SND_FILENAME)     # waits until finished
        else:
            winsound.MessageBeep(winsound.MB_ICONASTERISK)
    except RuntimeError as e:
        log.warning(f"could not play sound: {e}")


def single_instance():
    import msvcrt
    f = open(LOCK, "w")
    try:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        sys.exit(0)                      # already running
    return f


def new_rows(pos):
    """Rows appended to the attendance CSV since byte offset pos -> (rows, new_pos)."""
    try:
        size = ATTENDANCE.stat().st_size
    except OSError:
        return [], 0                     # no file yet
    if size < pos:                       # file was replaced / cleared: start over
        pos = 0
    if size == pos:
        return [], pos
    with open(ATTENDANCE, "rb") as f:
        f.seek(pos)
        data = f.read()
    end = data.rfind(b"\n") + 1          # only complete lines
    if end == 0:
        return [], pos
    text = data[:end].decode("utf-8", errors="replace")
    rows = [r for r in csv.reader(io.StringIO(text)) if r and r[0] != "date"]
    return rows, pos + end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="play the sound once and exit")
    ap.add_argument("--name", default="Test Person", help="with --test: the name to say")
    args = ap.parse_args()
    setup_logging()
    path = sound_file()
    if args.test:
        log.info(f"check-in sound for {args.name}")
        announce(args.name, path)
        return

    lock = single_instance()  # noqa: F841
    if config.CHECKIN_SAY:
        log.info(f"notifier started - saying '{config.CHECKIN_SAY}' ({config.CHECKIN_VOICE} voice)")
        try:
            make_clips(enrolled_names())     # so the first check-in of each person is instant
        except Exception as e:
            log.warning(f"could not prepare voice clips ({e}) - will try per check-in")
    else:
        log.info(f"notifier started - sound: {path or 'Windows beep'}")
    try:
        pos = ATTENDANCE.stat().st_size  # don't replay old check-ins
    except OSError:
        pos = 0
    while True:
        try:
            rows, pos = new_rows(pos)
            for r in rows:               # date, time, name, similarity, ...
                name = r[2] if len(r) > 2 else ""
                if name and name != UNKNOWN:
                    log.info(f"check-in {r[0]} {r[1]} {name}")
                    announce(name, path)
        except Exception:
            log.exception("error - continuing")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
