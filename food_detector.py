"""Meal-delivery detector (breakfast / lunch / dinner): logs the time the food arrives at the door.

The food comes up in the lift in coloured plastic baskets full of steel tiffins, plus
steel hot-cases and a big flask, carried past the door camera. An object detector
(ONNX, run with onnxruntime - no PyTorch) looks for them. Live model: food_v1, a YOLOv8n
trained on door-camera deliveries (classes basket / food_container, see food_train.py);
the older zero-shot YOLO-World model also works (see config.FOOD_MODEL):

    every FOOD_CHECK_SECONDS inside a FOOD_MEALS window (breakfast 08:30-10:15,
    lunch 12:00-14:00, dinner 19:30-21:30):
        detect objects; food = a FOOD_CLASSES object above its confidence (0.75),
        or 2+ separate food objects each >= FOOD_MULTI_MIN (0.5)
    food seen in FOOD_CONFIRM_HITS of the last FOOD_CONFIRM_WINDOW checks
        -> "food arrived": one row in logs/food_arrival.csv + a snapshot
    once per meal per day; a restart the same day does not log it again.
    Training data (config.FOOD_COLLECT, 2026-12-18): every Slack question also saves the frame
    WITHOUT boxes to data/food_collect/asked/, moved to yes/ no/ timeout/ error/ by the answer;
    near misses (a food score >= FOOD_NEAR_MIN that asked nothing) go to near/, at most one a
    minute and FOOD_NEAR_MAX_DAY a day. No extra model runs: only frames the meal-window
    checks already looked at are saved (the face app is not slowed).
    Live with FOOD_SLACK_CONFIRM=1: the detection is first sent to Slack with Yes / No buttons
    (food_confirm.py); only a Yes logs it and, for meals marked so in FOOD_MEALS (lunch,
    dinner), calls the HRMS meal-arrivals API. Without the Slack bot the HRMS is never told.

YOLO-World only: distractor classes (person, jeans, t-shirt, bags) are in the model only so that
clothing is labelled as clothing instead of as a basket; they are never counted.
Single "tiffin box" hits are not counted either: employees carry their own lunch boxes.

app.py calls FoodWatcher.update(frame, ts) with the raw frame (before drawing on it);
live, the detection runs on a background thread so face recognition is not slowed.

Test on photos / a video (writes annotated pictures, changes no logs):
    python food_detector.py --images "data/food_dataset/Food Detection Dataset"
    python food_detector.py --video recordings/cctv_20261214_142413.mp4 --step 25
"""
import argparse
import ast
import csv
import glob
import json
import os
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import onnxruntime as ort

import config
from imageio_utils import imread, imwrite

FOOD_CSV = config.LOGS_DIR / "food_arrival.csv"
MIN_CONF = 0.2              # detections below this are dropped before NMS
NMS_IOU = 0.5
FOOD_COLOUR, OTHER_COLOUR = (0, 200, 255), (160, 160, 160)


def _parse_hhmm(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


class FoodDetector:
    """YOLO(-World) ONNX model -> [(class name, confidence, (x1, y1, x2, y2)), ...]."""

    def __init__(self, path=config.FOOD_MODEL, threads=config.FOOD_THREADS):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.size = inp.shape[2]
        meta = self.sess.get_modelmeta().custom_metadata_map       # written by the ultralytics export
        names = ast.literal_eval(meta["names"])
        self.names = [names[i] for i in range(len(names))]

    def detect(self, frame, roi=None):
        ox = oy = 0
        if roi:
            x1, y1, x2, y2 = roi
            frame, ox, oy = frame[y1:y2, x1:x2], x1, y1
        h, w = frame.shape[:2]
        s = self.size / max(h, w)                                  # letterbox
        nw, nh = int(round(w * s)), int(round(h * s))
        px, py = (self.size - nw) // 2, (self.size - nh) // 2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
        out = self.sess.run(None, {self.input_name: blob})[0][0].T  # (8400, 4 + classes)
        scores = out[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf >= MIN_CONF
        if not keep.any():
            return []
        out, cls, conf = out[keep], cls[keep], conf[keep]
        cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        boxes = np.stack([(cx - bw / 2 - px) / s, (cy - bh / 2 - py) / s, bw / s, bh / s], 1)
        idx = cv2.dnn.NMSBoxesBatched(boxes.tolist(), conf.tolist(), cls.tolist(), MIN_CONF, NMS_IOU)
        result = []
        for i in np.array(idx).flatten():
            x, y, bw_, bh_ = boxes[i]
            result.append((self.names[cls[i]], float(conf[i]),
                           (int(max(0, x)) + ox, int(max(0, y)) + oy,
                            int(min(w, x + bw_)) + ox, int(min(h, y + bh_)) + oy)))
        return result


def _overlap(a, b):
    """Intersection / area of the smaller box (1.0 = one box inside the other)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0


def food_items(detections):
    """Only the detections that count as delivered food: any food object at its FOOD_CLASSES
    confidence, or else 2+ separate food objects each >= FOOD_MULTI_MIN (two labels on the
    same object count once)."""
    strong = [d for d in detections if d[1] >= config.FOOD_CLASSES.get(d[0], 2.0)]
    if strong:
        return strong
    separate = []
    for d in sorted((d for d in detections if d[0] in config.FOOD_CLASSES
                     and d[1] >= config.FOOD_MULTI_MIN), key=lambda d: -d[1]):
        if all(_overlap(d[2], k[2]) < 0.3 for k in separate):
            separate.append(d)
    return separate if len(separate) >= 2 else []


def summary(items):
    counts = {}
    for name, _, _ in items:
        counts[name] = counts.get(name, 0) + 1
    return ", ".join(f"{n} x{c}" for n, c in counts.items())


def draw(img, detections, all_classes=False):
    food = set(map(id, food_items(detections)))
    for d in detections:
        name, conf, (x1, y1, x2, y2) = d
        is_food = id(d) in food
        if not (is_food or all_classes):
            continue
        c = FOOD_COLOUR if is_food else OTHER_COLOUR
        t = max(2, img.shape[1] // 600)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, t)
        cv2.putText(img, f"{name} {conf:.2f}", (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                    t * 0.45, c, t)
    return img


class FoodWatcher:
    def __init__(self, source="", csv_path=FOOD_CSV, threaded=True, post_hrms=False):
        self.source = source
        self.csv = csv_path
        self.threaded = threaded
        self.poster = self.confirm = None
        self.waiting = False             # a Slack question is open: do not look for food meanwhile
        self.resume_at = 0.0             # after a No / no answer: pause FOOD_ASK_COOLDOWN seconds
        self.asks = {}                   # (day, meal) -> questions asked
        self.meals = [(meal, _parse_hhmm(a), _parse_hhmm(b), post)
                      for meal, (a, b, post) in config.FOOD_MEALS.items()]
        # Live only. Since 2026-12-17 (a backpack was announced as lunch) the HRMS is told ONLY
        # after someone answers Yes in Slack; without the Slack bot nothing is ever posted.
        if post_hrms and config.FOOD_SLACK_CONFIRM:
            try:
                from food_confirm import SlackConfirm
                self.confirm = SlackConfirm()
            except Exception as e:       # no tokens / Slack down -> log to the CSV only
                print(f"[food] Slack confirmation off ({type(e).__name__}: {e}) - food will not be posted")
            if self.confirm:
                try:
                    from hrms_api import MealPoster
                    self.poster = MealPoster()
                except Exception as e:   # missing URL etc. -> Yes is still logged
                    print(f"[food] HRMS meal posting off: {e}")
        elif post_hrms:
            print("[food] HRMS meal posting off: needs FOOD_SLACK_CONFIRM=1 (Slack Yes/No)")
        self.detector = FoodDetector()
        self.history = deque(maxlen=config.FOOD_CONFIRM_WINDOW)
        self.next_check = 0.0
        self.busy = False
        self.near_day, self.near_count, self.near_last = "", 0, -1e9   # near-miss pictures saved
        self.logged = self._prepare_csv()  # {(day, meal)} already logged: not watched again that day
        today = datetime.now().strftime("%Y-%m-%d")
        hrms = [m for m, _, _, post in self.meals if post] if self.poster else []
        print("Food watcher: " + ", ".join(
                  f"{m} {a // 60:02d}:{a % 60:02d}-{b // 60:02d}:{b % 60:02d}"
                  + (" (logged)" if (today, m) in self.logged else "") for m, a, b, _ in self.meals)
              + f" -> {self.csv.name}{' + Slack Yes/No' if self.confirm else ''}"
              + (f" -> HRMS ({', '.join(hrms)})" if hrms else ""))

    def _prepare_csv(self):
        """Create the CSV, or add the 'meal' column to an old one (before 2026-12-17 only
        lunch was logged); returns the (day, meal) pairs already logged."""
        self.csv.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv.exists():
            with open(self.csv, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["date", "time", "items", "source", "snapshot", "meal"])
            return set()
        with open(self.csv, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.reader(f) if r]
        if rows and "meal" not in rows[0]:
            rows = [rows[0] + ["meal"]] + [r + ["lunch"] for r in rows[1:]]
            with open(self.csv, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(rows)
        return {(r[0], r[5]) for r in rows[1:] if len(r) > 5}

    def meal_at(self, dt):
        """(meal, tell the HRMS after a Yes) for this time, or (None, False) outside every window."""
        m = dt.hour * 60 + dt.minute
        for meal, a, b, post in self.meals:
            if a <= m < b:
                return meal, post
        return None, False

    def update(self, frame, ts):
        """Call with every raw frame; works only every FOOD_CHECK_SECONDS inside the window.
        Collection (FOOD_COLLECT) adds no model runs: it only saves frames these checks already saw."""
        if ts < self.next_check or self.busy:
            return
        self.next_check = ts + config.FOOD_CHECK_SECONDS
        dt = datetime.fromtimestamp(ts)
        meal, _ = self.meal_at(dt)
        key = (f"{dt:%Y-%m-%d}", meal)
        if (meal is None or key in self.logged or self.waiting or time.time() < self.resume_at
                or self.asks.get(key, 0) >= config.FOOD_MAX_ASKS):
            self.history.clear()
            return
        frame = frame.copy()          # the caller draws on its frame while we work on ours
        if self.threaded:
            self.busy = True
            threading.Thread(target=self._check, args=(frame, ts, meal), daemon=True).start()
        else:
            self._check(frame, ts, meal)

    def _check(self, frame, ts, meal):
        try:
            detections = self.detector.detect(frame, config.FOOD_ROI)
            items = food_items(detections)
            self.history.append((ts, bool(items)))
            recent = ts - config.FOOD_CONFIRM_WINDOW * config.FOOD_CHECK_SECONDS
            if items and sum(hit for t, hit in self.history if t > recent) >= config.FOOD_CONFIRM_HITS:
                self.history.clear()
                self._log(frame, datetime.fromtimestamp(ts), detections, items, meal)
            else:
                self._near(frame, ts, detections, meal)
        except Exception as e:                      # never let the food check stop attendance
            print(f"[food] error: {e}")
            self.next_check = ts + 60
        finally:
            self.busy = False

    def _announce(self, meal):
        """True if a Yes for this meal goes on to the HRMS (and so to io-feast)."""
        return bool(self.poster and self.confirm and config.FOOD_MEALS[meal][2])

    def _log(self, frame, dt, detections, items, meal):
        snap = config.SNAPSHOTS_DIR / "food" / f"{dt:%Y-%m-%d_%H%M%S}_{meal}.jpg"
        conf = max(c for _, c, _ in items)
        clean = self._collect(frame, "asked", f"{dt:%Y-%m-%d_%H%M%S}_{meal}", detections, dt,
                              meal=meal, items=summary(items))   # before draw() marks the frame
        imwrite(snap, draw(frame, detections))      # frame is our own copy (see update)
        if not self.confirm:                        # no Slack bot: log only, never post
            self._sort(clean, "unconfirmed")
            self._arrived(dt, items, snap, conf, meal)
            return
        key = (f"{dt:%Y-%m-%d}", meal)
        self.asks[key] = self.asks.get(key, 0) + 1
        self.waiting = True
        print(f"[FOOD] {dt:%Y-%m-%d %H:%M:%S}  {meal}: food seen ({summary(items)}) - asking Slack "
              f"({self.asks[key]}/{config.FOOD_MAX_ASKS} today)")
        self.confirm.ask(dt, summary(items), conf, snap,
                         lambda answer: self._answered(answer, dt, items, snap, conf, meal, clean),
                         meal=meal, announce=self._announce(meal))

    def _answered(self, answer, dt, items, snap, conf, meal, clean=None):
        """Slack callback (another thread): only a Yes logs the arrival and posts to the HRMS."""
        try:
            if answer == "yes":
                self._arrived(dt, items, snap, conf, meal)
            else:                                   # no / timeout / error: keep watching
                self.resume_at = time.time() + config.FOOD_ASK_COOLDOWN
        finally:
            self.waiting = False
            self._sort(clean, answer)               # the answer labels the training picture

    # ---- training-data collection (config.FOOD_COLLECT); never raises -------------------------
    def _near_wanted(self, ts):
        """True if a near miss could be saved now (collecting, gap since the last, daily limit)."""
        if not config.FOOD_COLLECT or ts - self.near_last < config.FOOD_NEAR_GAP:
            return False
        day = f"{datetime.fromtimestamp(ts):%Y-%m-%d}"
        if day != self.near_day:
            self.near_day, self.near_count = day, 0
        return self.near_count < config.FOOD_NEAR_MAX_DAY

    def _near(self, frame, ts, detections, meal):
        food = [c for n, c, _ in detections if n in config.FOOD_CLASSES]
        if not food or max(food) < config.FOOD_NEAR_MIN or not self._near_wanted(ts):
            return
        self.near_last = ts
        self.near_count += 1
        dt = datetime.fromtimestamp(ts)
        self._collect(frame, "near", f"{dt:%Y-%m-%d_%H%M%S}_{meal}", detections, dt,
                      meal=meal, max_conf=round(max(food), 3))

    def _collect(self, frame, sub, stem, detections, dt, **info):
        """Save the frame as it came from the camera (no boxes) + what the model saw, as .json."""
        if not config.FOOD_COLLECT:
            return None
        try:
            img = config.FOOD_COLLECT_DIR / sub / f"{stem}.jpg"
            imwrite(img, frame, 92)
            meta = {"time": dt.isoformat(timespec="seconds"), "source": self.source, **info,
                    "detections": [{"class": n, "conf": round(c, 3), "box": [int(v) for v in b]}
                                   for n, c, b in detections]}
            img.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            return img
        except Exception as e:
            print(f"[food] could not save training picture: {type(e).__name__}: {e}")
            return None

    def _sort(self, img, answer):
        """Move a collected picture (+ .json) from asked/ to the folder named by the answer."""
        if img is None:
            return
        try:
            dest = img.parent.parent / answer
            dest.mkdir(parents=True, exist_ok=True)
            js = img.with_suffix(".json")
            meta = json.loads(js.read_text(encoding="utf-8"))
            meta["answer"] = answer
            (dest / js.name).write_text(json.dumps(meta, indent=1), encoding="utf-8")
            js.unlink()
            os.replace(img, dest / img.name)
        except Exception as e:
            print(f"[food] could not file training picture: {type(e).__name__}: {e}")

    def _arrived(self, dt, items, snap, conf, meal):
        with open(self.csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([f"{dt:%Y-%m-%d}", f"{dt:%H:%M:%S}", summary(items),
                                    self.source, str(snap.relative_to(config.ROOT)), meal])
        self.logged.add((f"{dt:%Y-%m-%d}", meal))
        print(f"[FOOD] {dt:%Y-%m-%d %H:%M:%S}  {meal} arrived ({summary(items)})")
        if self._announce(meal):                    # only reached after a Slack Yes
            self.poster.post(dt.timestamp(), conf, meal)


def _save_small(path, img):
    s = 960 / max(img.shape[:2])
    imwrite(path, cv2.resize(img, None, fx=s, fy=s) if s < 1 else img, 80)


def _test_images(det, folder, out):
    paths = sorted(glob.glob(os.path.join(folder, "**", "*.jpg"), recursive=True))
    with_food = 0
    for p in paths:
        img = imread(p)
        d = det.detect(img, config.FOOD_ROI)
        items = food_items(d)
        if items:
            with_food += 1
        print(f"{os.path.relpath(p, folder)}: {summary(items) or '-'}"
              f"   | all: {' '.join(f'{n}:{c:.2f}' for n, c, _ in d if n in config.FOOD_CLASSES or n == 'tiffin box')}")
        _save_small(os.path.join(out, os.path.basename(p)), draw(img, d, all_classes=True))
    print(f"== {len(paths)} images, {with_food} with food")


def _test_video(det, path, out, step):
    cap = cv2.VideoCapture(path)
    i = hits = checked = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % step:
            continue
        checked += 1
        d = det.detect(frame, config.FOOD_ROI)
        items = food_items(d)
        if items:
            hits += 1
            print(f"frame {i} ({i / (cap.get(cv2.CAP_PROP_FPS) or 25):.1f}s): {summary(items)}")
            _save_small(os.path.join(out, f"{os.path.basename(path)}_{i:06d}.jpg"), draw(frame, d, True))
    print(f"== {checked} frames checked, {hits} with food")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", help="folder of photos to test (searched recursively)")
    ap.add_argument("--video", help="video file to test")
    ap.add_argument("--step", type=int, default=25, help="video: test every Nth frame")
    ap.add_argument("--out", default=str(config.SNAPSHOTS_DIR / "food_test"))
    a = ap.parse_args()
    detector = FoodDetector()
    print(f"model classes: {detector.names}")
    if a.images:
        _test_images(detector, a.images, a.out)
    if a.video:
        _test_video(detector, a.video, a.out, a.step)
    print(f"annotated pictures: {a.out}")
