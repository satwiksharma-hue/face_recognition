"""Live camera view with a coordinate grid, to choose the check-in zone (ROI).

Drag a rectangle with the mouse over the area to analyse, then press 's' to
save it to data/roi.json (full-resolution pixel coordinates). 'c' clears, 'q' quits.

Usage:
    python roi_picker.py               # office camera
    python roi_picker.py --source 0    # webcam
"""
import argparse
import json
import time

import cv2

import config
from video_source import VideoSource

ROI_FILE = config.ROOT / "data" / "roi.json"
GRID = 160          # grid spacing in full-resolution pixels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="cctv")
    ap.add_argument("--display-width", type=int, default=1280)
    args = ap.parse_args()

    video = VideoSource(args.source)
    roi = json.loads(ROI_FILE.read_text())["roi"] if ROI_FILE.exists() else None
    drag = {"start": None, "end": None}
    scale = [1.0]

    def on_mouse(event, x, y, flags, _):
        fx, fy = int(x / scale[0]), int(y / scale[0])
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["start"], drag["end"] = (fx, fy), (fx, fy)
        elif event == cv2.EVENT_MOUSEMOVE and drag["start"] and flags & cv2.EVENT_FLAG_LBUTTON:
            drag["end"] = (fx, fy)
        elif event == cv2.EVENT_LBUTTONUP and drag["start"]:
            drag["end"] = (fx, fy)

    win = "Choose check-in zone: drag a box, s = save, c = clear, q = quit"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    print(win)
    try:
        while True:
            frame, _ = video.read()
            if frame is None:
                time.sleep(0.05)
                continue
            view = frame.copy()
            h, w = view.shape[:2]
            for x in range(0, w, GRID):
                cv2.line(view, (x, 0), (x, h), (200, 200, 200), 1)
                cv2.putText(view, str(x), (x + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            for y in range(0, h, GRID):
                cv2.line(view, (0, y), (w, y), (200, 200, 200), 1)
                cv2.putText(view, str(y), (4, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            if roi:
                cv2.rectangle(view, tuple(roi[:2]), tuple(roi[2:]), (0, 200, 0), 3)
                cv2.putText(view, f"saved zone {roi}", (roi[0] + 6, roi[1] + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
            if drag["start"] and drag["end"] and drag["start"] != drag["end"]:
                cv2.rectangle(view, drag["start"], drag["end"], (0, 0, 255), 3)

            scale[0] = min(1.0, args.display_width / w)
            cv2.imshow(win, cv2.resize(view, None, fx=scale[0], fy=scale[0]))
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                drag["start"] = drag["end"] = None
            if key == ord("s") and drag["start"] and drag["end"]:
                (ax, ay), (bx, by) = drag["start"], drag["end"]
                roi = [max(0, min(ax, bx)), max(0, min(ay, by)), min(w, max(ax, bx)), min(h, max(ay, by))]
                ROI_FILE.parent.mkdir(parents=True, exist_ok=True)
                ROI_FILE.write_text(json.dumps({"roi": roi, "frame_size": [w, h]}, indent=2))
                drag["start"] = drag["end"] = None
                print(f"Saved zone {roi} -> {ROI_FILE}")
    except KeyboardInterrupt:
        pass
    finally:
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
