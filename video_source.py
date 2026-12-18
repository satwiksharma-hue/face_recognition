"""Threaded video reader that always returns the newest frame.

RTSP streams buffer frames; if processing is slower than the camera (25 fps),
reading sequentially makes the view drift seconds behind real time. A background
thread keeps draining the stream so read() is always "now".

Live sources reconnect automatically if the stream drops, and can record every
frame to 1-minute .mp4 segments (written on a separate thread so encoding never
slows down reading).
"""
import os
import queue
import threading
import time
from datetime import datetime

import cv2

import config

RECONNECT_DELAY = 5          # seconds between reconnect attempts (don't hammer the camera)
SEGMENT_SECONDS = 60
OPEN_TIMEOUT_MS = 15000      # give up connecting after 15 s (then retry)
READ_TIMEOUT_MS = 10000      # no data for 10 s -> read fails -> reconnect


def resolve_source(source: str):
    """'cctv' -> CAMERA_URL from .env, a digit -> webcam index, else a file/URL."""
    if source == "cctv":
        if not config.CAMERA_URL:
            raise SystemExit("CAMERA_URL is not set in .env")
        return config.CAMERA_URL
    if source.isdigit():
        return int(source)
    return source


def _open(src):
    if isinstance(src, int):
        return cv2.VideoCapture(src, cv2.CAP_DSHOW)
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    # Timeouts: without them a frozen RTSP stream makes read() wait forever and the
    # reconnect logic never runs.
    return cv2.VideoCapture(src, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                                                  cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS])


class SegmentRecorder:
    """Writes frames to <dir>/<prefix>_YYYYmmdd_HHMMSS.mp4, a new file every minute."""

    def __init__(self, directory, prefix, fps):
        self.dir, self.prefix, self.fps = directory, prefix, fps
        self.dir.mkdir(parents=True, exist_ok=True)
        self.q = queue.Queue(maxsize=int(fps * 4))
        self.dropped = 0
        self.files = []
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def put(self, frame, ts):
        try:
            self.q.put_nowait((frame, ts))
        except queue.Full:
            self.dropped += 1

    def _loop(self):
        writer, seg_start = None, 0.0
        while True:
            item = self.q.get()
            if item is None:
                break
            frame, ts = item
            if writer is None or ts - seg_start >= SEGMENT_SECONDS:
                if writer is not None:
                    writer.release()
                seg_start = ts
                path = self.dir / f"{self.prefix}_{datetime.fromtimestamp(ts):%Y%m%d_%H%M%S}.mp4"
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         self.fps, (w, h))
                self.files.append(path)
            writer.write(frame)
        if writer is not None:
            writer.release()

    def close(self):
        self.q.put(None)
        self._thread.join(timeout=30)


class VideoSource:
    def __init__(self, source: str, every_frame: bool = False, record: bool = False):
        """every_frame=True (files only): return each frame in order, no dropping.
        record=True (live only): save every received frame to recordings/."""
        self.src = resolve_source(source)
        self.is_file = isinstance(self.src, str) and os.path.isfile(self.src)
        self.sequential = every_frame and self.is_file
        self.cap = _open(self.src)
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open video source: {source}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25

        self.frames_read = 0
        self.reconnects = 0
        self._frame = None
        self._ts = 0.0
        self._lock = threading.Lock()
        self._stopped = False
        self._thread = None
        self.recorder = None
        if record and not self.is_file:
            prefix = "cctv" if source == "cctv" else f"cam{source}"
            self.recorder = SegmentRecorder(config.RECORDINGS_DIR, prefix, self.fps)

        if self.sequential:
            self._start_ts = _file_start_time(self.src)
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _reconnect(self):
        self.cap.release()
        while not self._stopped:
            print(f"[stream] lost at {datetime.now():%H:%M:%S}, reconnecting in {RECONNECT_DELAY}s...")
            time.sleep(RECONNECT_DELAY)
            self.cap = _open(self.src)
            if self.cap.isOpened():
                self.reconnects += 1
                print(f"[stream] reconnected at {datetime.now():%H:%M:%S}")
                return

    def _loop(self):
        fails = 0
        while not self._stopped:
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file:
                    self._stopped = True
                    break
                fails += 1
                if fails >= 3:
                    self._reconnect()
                    fails = 0
                else:
                    time.sleep(0.2)
                continue
            fails = 0
            ts = time.time()
            self.frames_read += 1
            if self.recorder is not None:
                self.recorder.put(frame, ts)
            with self._lock:
                self._frame, self._ts = frame, ts
            if self.is_file:           # play files at real speed
                time.sleep(1 / self.fps)

    def read(self):
        """Returns (frame, timestamp) of the newest frame, or (None, 0) if none yet.

        In sequential mode the timestamp is the frame's real recording time,
        derived from the file name (cctv_YYYYmmdd_HHMMSS.mp4) + frame position.
        """
        if self.sequential:
            ok, frame = self.cap.read()
            if not ok:
                self._stopped = True
                return None, 0.0
            self.frames_read += 1
            return frame, self._start_ts + self.frames_read / self.fps
        with self._lock:
            return (None, 0.0) if self._frame is None else (self._frame.copy(), self._ts)

    @property
    def finished(self):
        return self._stopped

    def release(self):
        self._stopped = True
        if self._thread:
            self._thread.join(timeout=5)
        if self.recorder is not None:
            self.recorder.close()
            print(f"[record] {len(self.recorder.files)} file(s), "
                  f"{self.recorder.dropped} frames dropped by writer")
        self.cap.release()


def _file_start_time(path: str) -> float:
    """Recording start time from a recorder file name, else the file's mtime."""
    stem = os.path.splitext(os.path.basename(path))[0]
    try:
        return datetime.strptime(stem[-15:], "%Y%m%d_%H%M%S").timestamp()
    except ValueError:
        return os.path.getmtime(path)
