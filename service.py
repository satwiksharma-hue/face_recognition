"""24/7 runner for the attendance app (started by Windows Task Scheduler, see install.ps1).

    at start, then every SYNC_HOURS (12):
        hrms_sync.py  ->  enroll.py         (new / changed employees only)
        delete attendance snapshots older than SNAPSHOT_KEEP_DAYS
    all the time:
        app.py --source cctv --no-display   (restarted automatically if it stops)

The app reloads the face database by itself when enroll.py updates it (within a
minute), so it is NOT restarted for an update - no camera reconnect, nothing lost.
If this service is stopped, app.py notices within 5 s and exits cleanly.

Logs: logs/service.log (this runner + everything the app prints), rotated at 5 MB.

Usage:
    python service.py              # what the scheduled task runs
    python service.py --sync-now   # run the update pipeline once and exit
"""
import argparse
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path

import config

# Always python.exe (not pythonw.exe) for the children, without a console window.
PY = str(Path(sys.executable).with_name("python.exe"))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
RESTART_DELAYS = [10, 30, 60, 120, 300]     # seconds; grows while the app keeps failing
HEALTHY_RUN = 600                           # app ran this long -> reset the delay
LOCK = config.LOGS_DIR / "service.lock"

log = logging.getLogger("service")


def setup_logging():
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = RotatingFileHandler(config.LOGS_DIR / "service.log", maxBytes=5_000_000,
                             backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    if sys.stdout is not None:                  # None under pythonw.exe
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        log.addHandler(sh)
    log.setLevel(logging.INFO)


def single_instance():
    """Only one service may run (the camera allows one connection)."""
    import msvcrt
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    f = open(LOCK, "w")
    try:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        log.error("another service.py is already running - exiting")
        sys.exit(1)
    return f                                    # keep open = keep the lock


def child_env():
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    return env


def run_step(name, args, timeout):
    """Run one pipeline script to completion; its output goes to the log."""
    log.info(f"[pipeline] {name} ...")
    try:
        r = subprocess.run([PY, *args], cwd=config.ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout,
                           env=child_env(), creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired:
        log.error(f"[pipeline] {name} timed out after {timeout}s")
        return False
    for line in (r.stdout + r.stderr).splitlines():
        if line.strip():
            log.info(f"  {name} | {line}")
    log.info(f"[pipeline] {name} {'ok' if r.returncode == 0 else f'FAILED (exit {r.returncode})'}")
    return r.returncode == 0


def clean_snapshots():
    base = config.SNAPSHOTS_DIR / "attendance"
    if not base.exists():
        return
    cutoff = (datetime.now() - timedelta(days=config.SNAPSHOT_KEEP_DAYS)).strftime("%Y-%m-%d")
    for d in base.iterdir():
        if d.is_dir() and d.name < cutoff:      # folders are named YYYY-MM-DD
            shutil.rmtree(d, ignore_errors=True)
            log.info(f"[pipeline] deleted old snapshots {d.name}")


def pipeline():
    synced = run_step("hrms_sync", ["hrms_sync.py"], timeout=1800)
    if synced or not config.FACE_DB.exists():
        run_step("enroll", ["enroll.py"], timeout=3600)
    else:
        log.info("[pipeline] sync failed - keeping the current face database")
    clean_snapshots()


class App:
    def __init__(self, app_args):
        self.app_args = app_args
        self.proc = None
        self.started = 0.0

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        cmd = [PY, *self.app_args, "--parent-pid", str(os.getpid())]
        log.info(f"[app] starting: {' '.join(self.app_args)}")
        self.proc = subprocess.Popen(cmd, cwd=config.ROOT, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                     errors="replace", env=child_env(), creationflags=NO_WINDOW)
        self.started = time.time()
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()

    @staticmethod
    def _pump(proc):
        for line in proc.stdout:
            if line.strip():
                log.info(f"  app | {line.rstrip()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync-now", action="store_true", help="run the update pipeline once and exit")
    ap.add_argument("--source", default="cctv", help="camera for app.py (a video file for testing)")
    args = ap.parse_args()
    setup_logging()
    if args.sync_now:
        pipeline()
        return

    lock = single_instance()  # noqa: F841
    log.info(f"=== service started (pid {os.getpid()}, update every {config.SYNC_HOURS} h) ===")
    pipeline()
    next_sync = time.time() + config.SYNC_HOURS * 3600
    app, fails = App(["app.py", "--source", args.source, "--no-display"]), 0
    restart_at = 0.0

    while True:
        try:
            if not app.running():
                if app.proc is not None and restart_at == 0.0:
                    ran = time.time() - app.started
                    fails = 0 if ran > HEALTHY_RUN else fails + 1
                    delay = RESTART_DELAYS[min(fails, len(RESTART_DELAYS) - 1)]
                    log.warning(f"[app] stopped (exit {app.proc.returncode}) after {ran:.0f}s - "
                                f"restarting in {delay}s")
                    restart_at = time.time() + delay
                if not config.FACE_DB.exists():
                    log.error("[app] no face database yet - retrying the update pipeline in 5 min")
                    time.sleep(300)
                    pipeline()
                elif time.time() >= restart_at:
                    app.start()
                    restart_at = 0.0
            if time.time() >= next_sync:
                pipeline()          # app keeps running; it picks up the new database itself
                next_sync = time.time() + config.SYNC_HOURS * 3600
                log.info(f"[pipeline] next update {datetime.fromtimestamp(next_sync):%Y-%m-%d %H:%M}")
            time.sleep(5)
        except KeyboardInterrupt:
            log.info("=== service stopped (Ctrl+C) ===")
            break
        except Exception:
            log.exception("[service] unexpected error - continuing")
            time.sleep(30)


if __name__ == "__main__":
    main()
