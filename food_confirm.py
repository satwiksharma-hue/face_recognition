"""Ask a Slack channel to confirm a meal detection (breakfast / lunch / dinner) before it is announced.

    FoodWatcher detects food -> SlackConfirm.ask(): the snapshot and a message with
    [Yes, food arrived] [No, wrong] buttons are posted to SLACK_FOOD_CHANNEL.
    (Breakfast for now: a Yes is only logged, not sent to the HRMS - see config.FOOD_MEALS.)
    Anyone in the channel can answer; the first click decides:
        Yes      -> callback("yes")      FoodWatcher logs the arrival and calls the meal-arrivals API
        No       -> callback("no")       nothing is posted; the detector keeps watching
        no answer in FOOD_CONFIRM_MINUTES -> callback("timeout"), nothing is posted
        Slack error                       -> callback("error"),   nothing is posted
    A wrong announcement can therefore only happen if someone clicks Yes.

Clicks reach this PC over Slack "Socket Mode" (an outgoing connection; no public address or
firewall change). Every question and answer is written to logs/food_confirmations.csv.
Tokens come from .env (SLACK_BOT_TOKEN, SLACK_APP_TOKEN); they are never printed.
"""
import csv
import threading
import time
import uuid
from datetime import datetime

import config

CONFIRM_CSV = config.LOGS_DIR / "food_confirmations.csv"
TEXT = {"yes": ":white_check_mark: *Confirmed* by <@{user}> at {at} - {outcome}.",
        "no": ":x: *Rejected* by <@{user}> at {at} - not announced, still watching.",
        "timeout": ":hourglass: No answer in {minutes} min - not {what}, still watching.",
        "late": "This question has expired (the app restarted or it was already answered)."}


class SlackConfirm:
    def __init__(self, bot_token=config.SLACK_BOT_TOKEN, app_token=config.SLACK_APP_TOKEN,
                 channel=config.SLACK_FOOD_CHANNEL, minutes=config.FOOD_CONFIRM_MINUTES,
                 csv_path=CONFIRM_CSV, connect=True):
        if not (bot_token and app_token and channel):
            raise ValueError("SLACK_BOT_TOKEN / SLACK_APP_TOKEN / SLACK_FOOD_CHANNEL not set in .env")
        from slack_sdk import WebClient
        from slack_sdk.socket_mode import SocketModeClient
        self.web = WebClient(token=bot_token, timeout=30)
        self.channel, self.minutes, self.csv = channel, minutes, csv_path
        self.pending = {}                 # ask id -> {"callback", "deadline", "msg_ts", "row"}
        self.lock = threading.Lock()
        if not self.csv.exists():
            self.csv.parent.mkdir(parents=True, exist_ok=True)
            with open(self.csv, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["asked_at", "detected_at", "meal", "items", "confidence", "snapshot",
                                        "answer", "by", "answered_at", "note"])
        self.sock = None
        if connect:
            self.sock = SocketModeClient(app_token=app_token, web_client=self.web)
            self.sock.socket_mode_request_listeners.append(self._on_request)
            self.sock.connect()
        threading.Thread(target=self._expire_loop, daemon=True).start()

    # ---- asking ----------------------------------------------------------------------------
    def ask(self, detected_at, items, confidence, snapshot, callback, test=False, meal="lunch",
            announce=True):
        """Post the question; returns at once. callback(answer) is called exactly once.
        announce=False (breakfast for now): a Yes is only logged, not sent to the HRMS."""
        threading.Thread(target=self._ask, daemon=True,
                         args=(detected_at, items, confidence, snapshot, callback, test, meal,
                               announce)).start()

    def _ask(self, detected_at, items, confidence, snapshot, callback, test, meal, announce):
        aid = uuid.uuid4().hex[:12]
        row = [datetime.now().isoformat(timespec="seconds"), f"{detected_at:%Y-%m-%d %H:%M:%S}",
               meal, items, f"{confidence:.2f}", str(snapshot)]
        title = ("*TEST - please ignore.* " if test else "") + \
            f":bento: *Has {meal} arrived?* Food detected at the door at *{detected_at:%H:%M:%S}* " \
            f"({items}, confidence {confidence:.2f})."
        rule = (f"Only *Yes* announces {meal}." if announce else
                f"{meal.capitalize()} is only logged, not announced.") + \
            f" No answer in {self.minutes} min = not {'announced' if announce else 'logged'}."
        outcome = f"announcing {meal}" if announce else f"{meal} logged (not announced)"
        try:
            try:                          # the picture first, so people see what was detected
                self.web.files_upload_v2(channel=self.channel, file=str(snapshot),
                                         title=f"Food detection {detected_at:%Y-%m-%d %H:%M:%S}")
                note = ""
            except Exception as e:
                note = f"snapshot upload failed: {type(e).__name__}"
                print(f"[slack] {note}")
            blocks = [{"type": "section", "text": {"type": "mrkdwn", "text": title}},
                      {"type": "actions", "elements": [
                          {"type": "button", "style": "primary", "action_id": "food_yes", "value": aid,
                           "text": {"type": "plain_text", "text": "Yes, food arrived"}},
                          {"type": "button", "style": "danger", "action_id": "food_no", "value": aid,
                           "text": {"type": "plain_text", "text": "No, wrong"}}]},
                      {"type": "context", "elements": [{"type": "mrkdwn", "text": rule}]}]
            with self.lock:               # registered before posting so an instant click is not lost
                self.pending[aid] = {"callback": callback, "deadline": time.time() + self.minutes * 60,
                                     "msg_ts": None, "row": row, "title": title, "note": note,
                                     "outcome": outcome, "announce": announce}
            r = self.web.chat_postMessage(channel=self.channel, text=f"Has {meal} arrived? ({detected_at:%H:%M:%S})",
                                          blocks=blocks)
            with self.lock:
                if aid in self.pending:
                    self.pending[aid]["msg_ts"] = r["ts"]
                    self.pending[aid]["channel"] = r["channel"]
            print(f"[slack] asked #{self.channel}: food at {detected_at:%H:%M:%S}?")
        except Exception as e:
            with self.lock:
                self.pending.pop(aid, None)
            print(f"[slack] could not ask: {type(e).__name__}: {e}")
            self._finish(row, "error", "", f"{type(e).__name__}", callback)

    # ---- answers -----------------------------------------------------------------------------
    def _on_request(self, client, req):
        from slack_sdk.socket_mode.response import SocketModeResponse
        client.send_socket_mode_response(SocketModeResponse(envelope_id=req.envelope_id))   # ack first
        if req.type != "interactive" or req.payload.get("type") != "block_actions":
            return
        try:
            act = req.payload["actions"][0]
            if act.get("action_id") not in ("food_yes", "food_no"):
                return
            user = req.payload.get("user", {})
            answer = "yes" if act["action_id"] == "food_yes" else "no"
            with self.lock:
                p = self.pending.pop(act.get("value"), None)
            channel = req.payload.get("channel", {}).get("id") or self.channel
            msg_ts = req.payload.get("container", {}).get("message_ts")
            if p is None:                 # already answered / timed out / app restarted
                self._update(channel, msg_ts, None, TEXT["late"])
                return
            text = TEXT[answer].format(user=user.get("id", "?"), at=f"{datetime.now():%H:%M:%S}",
                                       outcome=p["outcome"])
            self._update(channel, msg_ts, p["title"], text)
            print(f"[slack] food {answer.upper()} by {user.get('username') or user.get('name') or user.get('id')}")
            self._finish(p["row"], answer, user.get("username") or user.get("name") or user.get("id", ""),
                         p["note"], p["callback"])
        except Exception as e:
            print(f"[slack] error handling a click: {type(e).__name__}: {e}")

    def _expire_loop(self):
        while True:
            time.sleep(5)
            now = time.time()
            with self.lock:
                gone = [(k, self.pending.pop(k)) for k, p in list(self.pending.items()) if p["deadline"] <= now]
            for _, p in gone:
                print("[slack] no answer - food not announced")
                if p.get("msg_ts"):
                    self._update(p.get("channel", self.channel), p["msg_ts"], p["title"],
                                 TEXT["timeout"].format(minutes=self.minutes,
                                                        what="announced" if p["announce"] else "logged"))
                self._finish(p["row"], "timeout", "", p["note"], p["callback"])

    def _update(self, channel, ts, title, text):
        """Replace the buttons with the outcome, so nobody can click twice."""
        if not ts:
            return
        blocks = ([{"type": "section", "text": {"type": "mrkdwn", "text": title}}] if title else []) + \
                 [{"type": "context", "elements": [{"type": "mrkdwn", "text": text}]}]
        try:
            self.web.chat_update(channel=channel, ts=ts, text=text, blocks=blocks)
        except Exception as e:
            print(f"[slack] could not update the message: {type(e).__name__}")

    def _finish(self, row, answer, by, note, callback):
        with open(self.csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row + [answer, by, datetime.now().isoformat(timespec="seconds"), note])
        try:
            callback(answer)
        except Exception as e:
            print(f"[slack] callback error: {type(e).__name__}: {e}")
