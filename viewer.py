"""Live view of what the attendance service sees - without stopping it.

The service (app.py, started by service.py) saves its latest annotated frame to
snapshots/live.jpg about once a second: check-in zone, face boxes, names, scores
and a "LOGGED: <name>" banner. This window shows that picture and refreshes it.
It does not connect to the camera, so it never disturbs the service.

Usage (on the PC running the service):
    .venv\\Scripts\\python viewer.py
Keys: q / Esc = close
"""
import time

import cv2
import numpy as np

import config

PREVIEW_FILE = config.SNAPSHOTS_DIR / "live.jpg"
WINDOW = "Face attendance - live view (q to close)"
STALE_SECONDS = 5


def blank(msg):
    img = np.zeros((720, 1280, 3), np.uint8)
    cv2.putText(img, msg, (40, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2)
    return img


def main():
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)
    last_mtime, img = None, None
    while True:
        try:
            mtime = PREVIEW_FILE.stat().st_mtime
        except OSError:
            mtime = None
        if mtime and mtime != last_mtime:
            try:
                new = cv2.imdecode(np.fromfile(str(PREVIEW_FILE), np.uint8), cv2.IMREAD_COLOR)
                if new is not None:
                    img, last_mtime = new, mtime
            except OSError:
                pass                                  # being replaced right now - next loop
        if img is None:
            view = blank("Waiting for the attendance service... (is it running?)")
        else:
            view = img.copy()
            age = time.time() - last_mtime
            if age > STALE_SECONDS:                   # service stopped / camera frozen
                cv2.rectangle(view, (0, 0), (view.shape[1], 50), (0, 0, 160), -1)
                cv2.putText(view, f"NOT UPDATING - last picture {age:.0f}s ago "
                                  f"(service stopped or camera problem - see logs/service.log)",
                            (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(300) & 0xFF
        if key in (ord("q"), 27):
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # closed with X
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
