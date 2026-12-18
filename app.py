"""Face-recognition attendance from the office CCTV.

Per frame:  detect faces in the check-in zone -> track -> recognise (employee or Unknown)
A person is logged as soon as they are recognised: one row in logs/attendance1.csv
(date, time, name, similarity) + a snapshot. The same employee is not logged
again for COOLDOWN_SECONDS.

Live sources (cctv / webcam) also send each recognised employee to the HRMS
attendance API (hrms_api.py) using their employee code from the face database;
video files never do (replays would create fake attendance). --no-post disables it.

Usage:
    python app.py --source cctv          # office camera (from .env)
    python app.py --source cctv --no-display   # background / no window
    python app.py --source 0             # laptop webcam
    python app.py --source cctv --record # also save the video to recordings/

Keys: q = quit
"""
import argparse
import csv
import ctypes
import json
import os
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import config
from face_engine import FaceDetector, FaceRecognizer
from imageio_utils import imwrite
from video_source import VideoSource

UNKNOWN = "Unknown"
TRACK_TTL = 2.0          # seconds a track survives without being seen
IOU_MATCH = 0.3
IDENTITY_FRAMES = 10     # identity = average similarity over the last N frames
UNKNOWN_COOLDOWN = 10    # seconds; stops one unknown visitor being logged repeatedly
# A known person is logged once their identity is confirmed over
# RECOG_FRAMES face samples; Unknown only after UNKNOWN_FRAMES samples (so an employee
# whose first, side-on frames score low is not logged as Unknown first).
RECOG_FRAMES = 3
UNKNOWN_FRAMES = 8
ATTENDANCE1_CSV = config.LOGS_DIR / "attendance1.csv"

GREEN, ORANGE = (0, 200, 0), (0, 165, 255)


class FaceDB:
    def __init__(self, path=config.FACE_DB):
        if not path.exists():
            raise SystemExit(f"{path} not found - run: python enroll.py")
        self.path = path
        self.mtime = path.stat().st_mtime
        with np.load(path) as data:          # closed again, so enroll.py can replace the file
            self.names = data["names"]
            self.embeddings = data["embeddings"]
            # employee code per name (HRMS-enrolled people); "" for manual photos
            codes = data["codes"].tolist() if "codes" in data.files else [""] * len(self.names)
        self.people = sorted(set(self.names.tolist()))
        self.code = {n: c for n, c in zip(self.names.tolist(), codes) if c}

    def changed(self) -> bool:
        try:
            return self.path.stat().st_mtime != self.mtime
        except OSError:
            return False

    def scores(self, emb) -> dict:
        """Similarity to every person (max over that person's enrolled photos)."""
        sims = self.embeddings @ emb
        best = {}
        for name, s in zip(self.names.tolist(), sims):
            best[name] = max(best.get(name, -1.0), float(s))
        return best

    def match(self, emb):
        best = self.scores(emb)
        name = max(best, key=best.get)
        return name, best[name]


DB_CHECK_SECONDS = 60      # how often to look for an updated face database
PARENT_CHECK_SECONDS = 5
PREVIEW_FILE = config.SNAPSHOTS_DIR / "live.jpg"   # latest annotated frame, shown by viewer.py
PREVIEW_SECONDS = 1.0
STALL_EXIT_SECONDS = 60    # live camera sends nothing new this long -> exit (service restarts us)


def process_alive(pid: int) -> bool:
    """Windows: is process `pid` still running?"""
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ok = k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return bool(ok) and code.value == 259            # STILL_ACTIVE


def write_preview(frame):
    """Save a small annotated frame for viewer.py (temp file + swap, so it is never half-written)."""
    small = cv2.resize(frame, (1280, int(frame.shape[0] * 1280 / frame.shape[1])))
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        return
    tmp = PREVIEW_FILE.with_name("live_tmp.jpg")
    try:
        PREVIEW_FILE.parent.mkdir(parents=True, exist_ok=True)
        buf.tofile(str(tmp))
        os.replace(tmp, PREVIEW_FILE)
    except OSError:
        pass                     # viewer had the file open for a moment - next second works


class Track:
    _next_id = 1

    def __init__(self, bbox, now):
        self.id = Track._next_id
        Track._next_id += 1
        self.bbox = bbox
        self.last_seen = now
        self.score_history = deque(maxlen=IDENTITY_FRAMES)   # dicts name -> sim
        self.logged_name = None       # name this track was logged as

    def identity(self, threshold):
        """(name or Unknown, mean similarity of best person), from recent frames."""
        if not self.score_history:
            return UNKNOWN, 0.0
        names = self.score_history[0].keys()
        mean = {n: float(np.mean([h[n] for h in self.score_history])) for n in names}
        ranked = sorted(mean.items(), key=lambda kv: -kv[1])
        name, sim = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        if sim >= threshold and sim - second >= config.MATCH_MARGIN:
            return name, sim
        return UNKNOWN, sim


class CheckInZone:
    """The floor area where people stand to check in (data/roi.json, from roi_picker.py).

    A person standing in the zone has their body inside it but their face often
    above its top edge, so faces are searched from SEARCH_ABOVE px higher, and a
    face counts only if that person's chest (CHEST_BELOW face heights under the
    chin) is inside the zone. People further back (e.g. at reception) are ignored.
    Someone standing close to the camera has their chest below the picture: the
    chest point is then taken at the picture's bottom edge, so a face alone counts.
    """
    SEARCH_ABOVE = 300
    CHEST_BELOW = 2.0

    def __init__(self, roi):
        self.x1, self.y1, self.x2, self.y2 = roi

    @classmethod
    def load(cls):
        if not config.ROI_FILE.exists():
            return None
        return cls(json.loads(config.ROI_FILE.read_text())["roi"])

    def search_box(self):
        return self.x1, max(0, self.y1 - self.SEARCH_ABOVE), self.x2, self.y2

    def detect(self, detector, frame):
        sx1, sy1, sx2, sy2 = self.search_box()
        faces = detector.detect(frame[sy1:sy2, sx1:sx2])
        kept = []
        for f in faces:
            f.bbox = f.bbox + np.array([sx1, sy1, sx1, sy1], dtype=f.bbox.dtype)
            f.kps = f.kps + np.array([sx1, sy1], dtype=f.kps.dtype)
            x1, y1, x2, y2 = f.bbox
            # chest out of the picture (person close to the camera) -> use the bottom edge
            chest_y = min(y2 + self.CHEST_BELOW * (y2 - y1), frame.shape[0] - 1)
            if self.x1 <= (x1 + x2) / 2 <= self.x2 and self.y1 <= chest_y <= self.y2:
                kept.append(f)
        return kept

    def draw(self, frame):
        cv2.rectangle(frame, (self.x1, self.y1), (self.x2, self.y2), (0, 200, 0), 2)
        cv2.putText(frame, "check-in zone", (self.x1 + 6, self.y2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def assign_tracks(tracks, faces, now):
    """Greedy IoU matching of this frame's faces to existing tracks."""
    pairs = sorted(((iou(t.bbox, f.bbox), ti, fi) for ti, t in enumerate(tracks)
                    for fi, f in enumerate(faces)), reverse=True)
    used_t, used_f, result = set(), set(), {}
    for score, ti, fi in pairs:
        if score < IOU_MATCH or ti in used_t or fi in used_f:
            continue
        used_t.add(ti)
        used_f.add(fi)
        result[fi] = tracks[ti]
    for fi, f in enumerate(faces):
        if fi not in result:
            t = Track(f.bbox, now)
            tracks.append(t)
            result[fi] = t
    for fi, t in result.items():
        t.bbox, t.last_seen = faces[fi].bbox, now
    return result


class AttendanceLog:
    FIELDS = ["date", "time", "name", "similarity", "face_px", "source", "snapshot"]

    def __init__(self, path=ATTENDANCE1_CSV, source=""):
        self.path = path
        self.source = source
        self.last_logged = {}
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.FIELDS)

    def in_cooldown(self, name, ts):
        wait = UNKNOWN_COOLDOWN if name == UNKNOWN else config.COOLDOWN_SECONDS
        return ts - self.last_logged.get(name, -1e9) < wait

    def write(self, name, similarity, face, frame, ts):
        dt = datetime.fromtimestamp(ts)
        snap = (config.SNAPSHOTS_DIR / "attendance" / f"{dt:%Y-%m-%d}" /
                f"{dt:%H%M%S}_{name.replace(' ', '_')}.jpg")
        img = frame.copy()
        color = GREEN if name != UNKNOWN else ORANGE
        x1, y1, x2, y2 = face.bbox.astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{name} {similarity:.2f}", (x1, max(y1 - 8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        imwrite(snap, img)
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([f"{dt:%Y-%m-%d}", f"{dt:%H:%M:%S}", name,
                                    f"{similarity:.3f}", face.width, self.source,
                                    str(snap.relative_to(config.ROOT))])
        self.last_logged[name] = ts
        print(f"[LOG] {dt:%Y-%m-%d %H:%M:%S}  {name}  (sim {similarity:.2f}, face {face.width}px)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="cctv", help="'cctv', webcam index, or video file")
    ap.add_argument("--det-size", type=int, default=None,
                    help=f"detector input size (default {config.ZONE_DET_SIZE} with the check-in "
                         f"zone, {config.DET_SIZE} for the whole frame)")
    ap.add_argument("--threshold", type=float, default=config.MATCH_THRESHOLD)
    ap.add_argument("--min-face", type=int, default=config.MIN_FACE_PX,
                    help="ignore faces narrower than this (px)")
    ap.add_argument("--record", action="store_true", help="also save the stream to recordings/")
    ap.add_argument("--every-frame", action="store_true",
                    help="video files: analyse every frame instead of real-time playback")
    ap.add_argument("--step", type=int, default=1,
                    help="with --every-frame: analyse every Nth frame (5 = 5 fps from 25 fps video)")
    ap.add_argument("--minutes", type=float, default=0, help="stop after N minutes (0 = until q)")
    ap.add_argument("--log-file", help="CSV path relative to the project (default logs/attendance1.csv)")
    ap.add_argument("--verbose", action="store_true", help="print per-frame details")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--display-width", type=int, default=1280)
    ap.add_argument("--no-gesture", action="store_true", help=argparse.SUPPRESS)  # old flag, no effect
    ap.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)  # service.py: exit when it stops
    ap.add_argument("--no-zone", action="store_true",
                    help="analyse the whole frame instead of the check-in zone (data/roi.json)")
    ap.add_argument("--no-post", action="store_true",
                    help="don't send attendance to the HRMS API (live sources send by default)")
    ap.add_argument("--food-test", action="store_true",
                    help="run the lunch detector even if FOOD_ENABLED is off; logs to "
                         "logs/food_arrival_test.csv (for video files: use with --every-frame)")
    args = ap.parse_args()

    zone = None if args.no_zone else CheckInZone.load()
    if args.det_size is None:
        args.det_size = config.ZONE_DET_SIZE if zone else config.DET_SIZE
    print(f"Check-in zone: {[zone.x1, zone.y1, zone.x2, zone.y2] if zone else 'whole frame'}"
          f" | detector {args.det_size}")
    db = FaceDB()
    print(f"Employees: {', '.join(db.people)}")
    detector = FaceDetector(det_size=args.det_size)
    recognizer = FaceRecognizer()
    video = VideoSource(args.source, every_frame=args.every_frame, record=args.record)
    log_path = config.ROOT / args.log_file if args.log_file else ATTENDANCE1_CSV
    log = AttendanceLog(path=log_path, source=args.source)
    is_file = (config.ROOT / args.source).is_file() or Path(args.source).is_file()
    poster = None
    if args.no_post:
        print("HRMS attendance API: off (--no-post)")
    elif is_file:
        print("HRMS attendance API: off for video files")
    else:
        from hrms_api import AttendancePoster
        poster = AttendancePoster()
        print(f"HRMS attendance API: on ({len(db.code)} of {len(db.people)} people have an employee code)")

    food = None
    if args.food_test or (config.FOOD_ENABLED and not is_file):
        from food_detector import FoodWatcher
        food = FoodWatcher(source=args.source,
                           csv_path=config.LOGS_DIR / ("food_arrival_test.csv" if args.food_test
                                                       else "food_arrival.csv"),
                           threaded=not (is_file and args.every_frame),
                           post_hrms=poster is not None and not args.food_test)
    else:
        print("Food watcher: off")

    def mark(name, sim, face, frame, ts):
        log.write(name, sim, face, frame, ts)
        if poster and name != UNKNOWN:
            if db.code.get(name):
                poster.post(db.code[name], name, ts)
            else:
                print(f"[HRMS] {name}: no employee code (manual photo) - not sent")
    tracks: list[Track] = []
    next_db_check = next_parent_check = time.time()
    end_time = time.time() + args.minutes * 60 if args.minutes else float("inf")
    last_ts, stall_warned, processed = 0.0, False, 0
    last_new_frame, exit_code = time.time(), 0
    next_preview = 0.0
    prev_proc_ts, interval = None, 0.2      # average time between analysed frames
    last_debug_snap = 0.0
    banner, banner_until = "", 0.0

    print("Running... walk into the zone and face the camera. (q / Ctrl+C to stop)")
    try:
        while not video.finished and time.time() < end_time:
            if time.time() >= next_parent_check and args.parent_pid:
                next_parent_check = time.time() + PARENT_CHECK_SECONDS
                if not process_alive(args.parent_pid):
                    print("[service] supervisor stopped - exiting")
                    break
            if time.time() >= next_db_check:            # enroll.py updated the database?
                next_db_check = time.time() + DB_CHECK_SECONDS
                if db.changed():
                    try:
                        new_db = FaceDB()
                    except Exception as e:                # half-written / unreadable: keep old
                        print(f"[db] reload failed ({e}) - keeping current database")
                        db.mtime = db.path.stat().st_mtime
                    else:
                        added = sorted(set(new_db.people) - set(db.people))
                        removed = sorted(set(db.people) - set(new_db.people))
                        db = new_db
                        tracks.clear()      # their scores refer to the old list of people
                        print(f"[db] reloaded: {len(db.people)} people"
                              + (f" | added: {', '.join(added)}" if added else "")
                              + (f" | removed: {', '.join(removed)}" if removed else ""))
            frame, ts = video.read()
            now = time.time()
            if not video.is_file:
                # Live stream watchdog: the same (or no) frame for too long = frozen.
                # Warn after 5 s; after STALL_EXIT_SECONDS exit with an error so
                # service.py restarts the app with a fresh camera connection.
                if frame is not None and ts != last_ts:
                    last_new_frame = now
                frozen = now - last_new_frame
                if frozen > 5 and not stall_warned:
                    print(f"[warn] {datetime.now():%H:%M:%S} no new frames from camera")
                    stall_warned = True
                if frozen > STALL_EXIT_SECONDS:
                    print(f"[error] {datetime.now():%H:%M:%S} camera frozen for {frozen:.0f}s - "
                          f"exiting so the service restarts the app")
                    exit_code = 2
                    break
            if frame is None or ts == last_ts:
                time.sleep(0.01)
                continue
            if stall_warned:
                print(f"[info] {datetime.now():%H:%M:%S} camera frames are coming again")
            stall_warned = False
            last_ts = ts
            if args.every_frame and video.frames_read % args.step:
                continue
            processed += 1
            t0 = time.time()
            if prev_proc_ts is not None and ts - prev_proc_ts < 5:
                interval = 0.9 * interval + 0.1 * (ts - prev_proc_ts)
            prev_proc_ts = ts

            if food:                 # raw frame, before anything is drawn on it
                food.update(frame, ts)

            preview_due = args.no_display and not video.is_file and time.time() >= next_preview
            draw = not args.no_display or preview_due
            all_faces = zone.detect(detector, frame) if zone else detector.detect(frame)
            faces = [f for f in all_faces if f.width >= args.min_face]
            if args.verbose:
                small = [f.width for f in all_faces if f.width < args.min_face]
                if small:
                    print(f"  {datetime.fromtimestamp(ts):%H:%M:%S.%f}"[:-4] +
                          f" too-small faces: {small} px (need {args.min_face})")
                if ts - last_debug_snap >= 1.0:          # 1 low-res frame/s to see the scene
                    last_debug_snap = ts
                    imwrite(config.SNAPSHOTS_DIR / "debug" / f"{datetime.fromtimestamp(ts):%H%M%S}.jpg",
                            cv2.resize(frame, (960, 540)), 70)
            assigned = assign_tracks(tracks, faces, ts)
            for fi, face in enumerate(faces):
                track = assigned[fi]
                track.score_history.append(db.scores(recognizer.embed(frame, face)))
                name, sim = track.identity(args.threshold)
                n = len(track.score_history)
                ready = n >= RECOG_FRAMES if name != UNKNOWN else n >= UNKNOWN_FRAMES
                # log once per track; an Unknown track may still be logged again
                # under the real name if recognition becomes confident later
                if ready and track.logged_name in (None, UNKNOWN) and track.logged_name != name:
                    track.logged_name = name
                    if not log.in_cooldown(name, ts):
                        mark(name, sim, face, frame, ts)
                        banner = f"LOGGED: {name}"
                        banner_until = time.time() + 3
                if args.verbose:
                    print(f"  {datetime.fromtimestamp(ts):%H:%M:%S.%f}"[:-4] +
                          f" track {track.id}: {face.width}px {name} {sim:.2f}")

                if draw:
                    color = GREEN if name != UNKNOWN else ORANGE
                    x1, y1, x2, y2 = face.bbox.astype(int)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{name} {sim:.2f}", (x1, max(y1 - 8, 14)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            tracks[:] = [t for t in tracks if ts - t.last_seen < TRACK_TTL]

            if args.verbose and processed % 25 == 0:
                print(f"  [speed] {(time.time() - t0) * 1000:.0f} ms/frame, "
                      f"{1 / interval:.1f} fps analysed")
            if draw:
                if zone:
                    zone.draw(frame)
                ms = (time.time() - t0) * 1000
                cv2.putText(frame, f"{ms:.0f} ms/frame | faces {len(faces)}",
                            (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                if time.time() < banner_until:
                    cv2.putText(frame, banner, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, GREEN, 4)
                cv2.putText(frame, f"{datetime.fromtimestamp(ts):%Y-%m-%d %H:%M:%S}",
                            (frame.shape[1] - 330, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            if preview_due:                      # for viewer.py (service runs without a window)
                next_preview = time.time() + PREVIEW_SECONDS
                write_preview(frame)
            if not args.no_display:
                scale = args.display_width / frame.shape[1]
                view = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
                cv2.imshow("Face attendance (q to quit)", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        video.release()
        cv2.destroyAllWindows()
        print(f"Frames received {video.frames_read}, analysed {processed}, reconnects {video.reconnects}")
        print(f"Attendance log: {log.path}")
        if poster:
            poster.close()
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
