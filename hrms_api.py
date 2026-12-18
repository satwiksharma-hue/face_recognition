"""Send attendance to the HRMS:  POST <HRMS_ATTENDANCE_URL>
    header  x-face-training-api-key: <HRMS_API_KEY>
    body    {"employeeId": "<employeeCode e.g. Info-062>", "timestamp": "2026-11-27T09:05:00+05:30"}

Runs in a background thread so a slow network never stalls the camera loop.
- network errors / 5xx / 429: retried a few times; if still failing, saved to
  logs/hrms_pending.jsonl and re-sent the next time the app starts
- other 4xx (e.g. 404 employee not found): not retried, recorded as rejected
Every attempt's outcome is written to logs/hrms_posts.csv.
"""
import csv
import json
import queue
import threading
import time
from datetime import datetime, timezone

import requests

import config

POSTS_CSV = config.LOGS_DIR / "hrms_posts.csv"
PENDING = config.LOGS_DIR / "hrms_pending.jsonl"
ATTEMPTS = 4
BACKOFF = (2, 5, 15)          # seconds between attempts
TIMEOUT = 15


def iso_timestamp(ts: float) -> str:
    """Local time with UTC offset, e.g. 2026-11-27T09:05:00+05:30."""
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


class AttendancePoster:
    def __init__(self, url=config.HRMS_ATTENDANCE_URL, key=config.HRMS_API_KEY):
        if not url or not key:
            raise SystemExit("Set HRMS_ATTENDANCE_URL and HRMS_API_KEY in .env (or run with --no-post)")
        self.url, self.key = url, key
        self.q = queue.Queue()
        self.sent = self.failed = 0
        POSTS_CSV.parent.mkdir(parents=True, exist_ok=True)
        if not POSTS_CSV.exists():
            with open(POSTS_CSV, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["sent_at", "employee_code", "name", "timestamp",
                                        "status", "http", "response"])
        # re-send what could not be delivered last time
        if PENDING.exists():
            items = [json.loads(l) for l in PENDING.read_text(encoding="utf-8").splitlines() if l.strip()]
            PENDING.unlink()
            for it in items:
                self.q.put(it)
            if items:
                print(f"[HRMS] re-sending {len(items)} attendance(s) not delivered last time")
        self._current = None
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def post(self, code: str, name: str, ts: float):
        self.q.put({"code": code, "name": name, "timestamp": iso_timestamp(ts)})

    def _send(self, item):
        """-> (status, http_code, response_text). status: ok / rejected / error"""
        try:
            r = requests.post(self.url, json={"employeeId": item["code"], "timestamp": item["timestamp"]},
                              headers={"x-face-training-api-key": self.key}, timeout=TIMEOUT)
        except requests.RequestException as e:
            return "error", "", type(e).__name__
        text = r.text[:300].replace("\n", " ")
        if 200 <= r.status_code < 300:
            return "ok", r.status_code, text
        if r.status_code == 429 or r.status_code >= 500:
            return "error", r.status_code, text
        return "rejected", r.status_code, text

    def _worker(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            self._current = item
            for attempt in range(ATTEMPTS):
                status, code, text = self._send(item)
                if status != "error":
                    break
                if attempt < ATTEMPTS - 1:
                    time.sleep(BACKOFF[min(attempt, len(BACKOFF) - 1)])
            if status == "ok":
                self.sent += 1
                print(f"[HRMS] attendance sent: {item['name']} ({item['code']}) {item['timestamp']}")
            else:
                self.failed += 1
                print(f"[HRMS] {status.upper()}: {item['name']} ({item['code']}) - {code} {text}")
                if status == "error":            # keep it for the next run
                    self._save_pending(item)
            self._record(item, status, code, text)
            self._current = None

    def _record(self, item, status, code, text):
        with open(POSTS_CSV, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"), item["code"],
                                    item["name"], item["timestamp"], status, code, text])

    @staticmethod
    def _save_pending(item):
        with open(PENDING, "a", encoding="utf-8") as f:
            f.write(json.dumps(item) + "\n")

    def close(self, wait=20):
        """Finish sending (up to `wait` s); anything left is kept for the next run."""
        self.q.put(None)
        self.thread.join(wait)
        if self.thread.is_alive():
            left = [self._current] if self._current else []     # still being retried
            while True:
                try:
                    it = self.q.get_nowait()
                except queue.Empty:
                    break
                if it is not None:
                    left.append(it)
            for it in left:
                self._save_pending(it)
            if left:
                print(f"[HRMS] {len(left)} attendance(s) not sent yet - saved, will retry next start")
        print(f"[HRMS] sent {self.sent}, failed {self.failed} (details: {POSTS_CSV})")


# ---- food arrival -> HRMS ----------------------------------------------------------------
MEAL_POSTS_CSV = config.LOGS_DIR / "hrms_meal_posts.csv"
MEAL_PENDING = config.LOGS_DIR / "hrms_meal_pending.jsonl"


def utc_timestamp(ts: float) -> str:
    """UTC, e.g. 2026-12-16T07:34:17Z."""
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MealPoster:
    """Tell the HRMS the food has arrived:  POST <HRMS_MEAL_URL>
        header  x-face-training-api-key: <HRMS_API_KEY>
        body    {"meal": "lunch", "timestamp": "2026-12-16T07:34:17Z", "location": "Cafeteria",
                 "confidence": 0.93}
    meal is "lunch" or "dinner" (config.FOOD_MEALS; breakfast is not sent for now).
    One event per meal a day, sent on its own background thread with the same retries as attendance;
    if still undelivered it is saved to logs/hrms_meal_pending.jsonl and re-sent at the next start.
    Every attempt is written to logs/hrms_meal_posts.csv.
    """

    def __init__(self, url=config.HRMS_MEAL_URL, key=config.HRMS_API_KEY):
        if not url or not key:
            raise ValueError("HRMS_MEAL_URL / HRMS_API_KEY not set in .env")
        self.url, self.key = url, key
        if not MEAL_POSTS_CSV.exists():
            MEAL_POSTS_CSV.parent.mkdir(parents=True, exist_ok=True)
            with open(MEAL_POSTS_CSV, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["sent_at", "meal", "timestamp", "location", "confidence",
                                        "status", "http", "response"])
        if MEAL_PENDING.exists():
            items = [json.loads(l) for l in MEAL_PENDING.read_text(encoding="utf-8").splitlines() if l.strip()]
            MEAL_PENDING.unlink()
            if items:
                print(f"[HRMS] re-sending {len(items)} meal arrival(s) not delivered last time")
            for it in items:
                self._start(it)

    def post(self, ts: float, confidence: float, meal: str = "lunch"):
        self._start({"meal": meal, "timestamp": utc_timestamp(ts),
                     "location": config.FOOD_LOCATION, "confidence": round(float(confidence), 2)})

    def _start(self, body):
        threading.Thread(target=self._run, args=(body,), daemon=True).start()

    def _send(self, body):
        try:
            r = requests.post(self.url, json=body, headers={"x-face-training-api-key": self.key},
                              timeout=TIMEOUT)
        except requests.RequestException as e:
            return "error", "", type(e).__name__
        text = r.text[:300].replace("\n", " ")
        if 200 <= r.status_code < 300:
            return "ok", r.status_code, text
        if r.status_code == 429 or r.status_code >= 500:
            return "error", r.status_code, text
        return "rejected", r.status_code, text

    def _run(self, body):
        for attempt in range(ATTEMPTS):
            status, code, text = self._send(body)
            if status != "error":
                break
            if attempt < ATTEMPTS - 1:
                time.sleep(BACKOFF[min(attempt, len(BACKOFF) - 1)])
        if status == "ok":
            print(f"[HRMS] meal arrival sent: {body['meal']} {body['timestamp']} ({body['confidence']})")
        else:
            print(f"[HRMS] meal arrival {status.upper()}: {code} {text}")
            if status == "error":
                with open(MEAL_PENDING, "a", encoding="utf-8") as f:
                    f.write(json.dumps(body) + "\n")
        with open(MEAL_POSTS_CSV, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"), body["meal"],
                                    body["timestamp"], body["location"], body["confidence"],
                                    status, code, text])
