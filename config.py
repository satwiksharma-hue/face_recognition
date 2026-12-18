"""Central settings. Secrets come from .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

CAMERA_URL = os.getenv("CAMERA_URL", "")

MODELS_DIR = ROOT / "models" / "buffalo_l"
DET_MODEL = MODELS_DIR / "det_10g.onnx"      # SCRFD-10G face detector
REC_MODEL = MODELS_DIR / "w600k_r50.onnx"    # ArcFace R50 (WebFace600K) recognizer

EMPLOYEES_DIR = ROOT / "employees"
LOGS_DIR = ROOT / "logs"
SNAPSHOTS_DIR = ROOT / "snapshots"
RECORDINGS_DIR = ROOT / "recordings"
ROI_FILE = ROOT / "data" / "roi.json"     # check-in zone, set with roi_picker.py

# Detection
DET_SIZE = 640          # detector input size; larger finds smaller faces but is slower
ZONE_DET_SIZE = 480     # with the check-in zone: ~7 fps on this laptop, zone faces are 40-63px
DET_THRESHOLD = 0.5
ORT_THREADS = int(os.getenv("ORT_THREADS", 6))   # CPU threads for the face models

# Below this face width (px) recognition is unreliable
MIN_FACE_PX = 40

# Recognition
FACE_DB = ROOT / "db" / "face_db.npz"
# Cosine similarity >= this counts as a match. Measured 2026-11-25: different people
# score 0.07-0.20; the same person on CCTV ~0.40-0.50 (single phone enrollment photo).
MATCH_THRESHOLD = 0.40
CONFIRM_FRAMES = 3        # matches needed within one track before logging a person
COOLDOWN_SECONDS = 60     # don't log the same person again within this window
MATCH_MARGIN = 0.08      # best person must beat the 2nd best by this much

# HRMS integration (employee photos + attendance API); URL/key in .env
HRMS_API_URL = os.getenv("HRMS_API_URL", "")
HRMS_API_KEY = os.getenv("HRMS_API_KEY", "")
HRMS_ATTENDANCE_URL = os.getenv("HRMS_ATTENDANCE_URL", "")   # POST {employeeId: code, timestamp}
HRMS_MEAL_URL = os.getenv("HRMS_MEAL_URL", "")     # POST {meal, timestamp, location, confidence} when food arrives
HRMS_DIR = ROOT / "employees_hrms"     # synced photos: <employeeCode>/{front,left,right}.jpg + meta.json

# 24/7 service (service.py)
SYNC_HOURS = float(os.getenv("SYNC_HOURS", 12))          # hrms_sync + enroll every N hours
SNAPSHOT_KEEP_DAYS = int(os.getenv("SNAPSHOT_KEEP_DAYS", 30))   # delete older attendance snapshots
# Check-in sound (notifier.py). CHECKIN_SAY is spoken for every employee ({name} = their name);
# set it empty to play CHECKIN_SOUND instead (a .wav path; empty = Windows sound).
CHECKIN_SAY = os.getenv("CHECKIN_SAY", "Successful checkout done, {name}")
CHECKIN_VOICE = os.getenv("CHECKIN_VOICE", "female")     # female (Zira) / male (David)
CHECKIN_SOUND = os.getenv("CHECKIN_SOUND", "")

# Meal delivery detector (food_detector.py, run inside app.py) -> logs/food_arrival.csv
# Enabled 2026-12-15 for live testing (lunch); breakfast and dinner added 2026-12-17.
FOOD_ENABLED = os.getenv("FOOD_ENABLED", "1") == "1"
# meal: (watch from, watch until, tell the HRMS after a Slack Yes). Every meal is asked in Slack
# first; breakfast is only logged (not announced in io-feast) until the user is confident.
FOOD_MEALS = {
    "breakfast": ("08:30", "10:15", False),
    "lunch":     ("12:00", "14:00", True),
    "dinner":    ("19:30", "21:30", True),
}
# food_v1 (2026-12-15): YOLOv8n trained on door-camera deliveries (food_train.py), ~85 ms per check.
# On the held-out 2026-12-14 event it found food in 39/57 frames (YOLO-World: 6/57), with no false
# hits on 27 unseen attendance snapshots (helmets, jeans, bags).
FOOD_MODEL = ROOT / "models" / "food" / "food_v1.onnx"
FOOD_THREADS = 2               # CPU threads for the food model (face models keep the rest)
# Classes that count as delivered food, with the minimum confidence for each.
FOOD_CLASSES = {"basket": 0.75, "food_container": 0.75}
# 2026-12-17: raised from 0.5 after a teal backpack scored "basket" 0.65-0.69 and set off a
# false lunch alert. Carried-in baskets score 0.74-0.96, so one object must now reach 0.75 ...
FOOD_MULTI_MIN = 0.5           # ... or 2+ separate food objects in one frame, each >= 0.5
                               # (a delivery brings several; one person's bag is one object)
# To go back to the zero-shot YOLO-World model, use these two lines instead:
# FOOD_MODEL = ROOT / "models" / "food" / "yoloworld_food.onnx"
# FOOD_CLASSES = {"plastic basket": 0.45, "steel food container": 0.5, "thermos flask": 0.6}
FOOD_CHECK_SECONDS = 1.0       # look for food once a second (food_v1 ~85 ms/check, ~5% face fps)
FOOD_CONFIRM_WINDOW = 8        # of the last 8 checks ...
FOOD_CONFIRM_HITS = 3          # ... at least 3 must see food
FOOD_ROI = None                # (x1, y1, x2, y2) camera pixels to search; None = whole frame
FOOD_LOCATION = "Cafeteria"    # sent to the HRMS meal-arrivals API (hrms_api.MealPoster)
# Ask Slack before announcing (food_confirm.py, 2026-12-17): a detection is posted to the
# channel with Yes / No buttons; only a Yes calls the meal-arrivals API. Off unless
# FOOD_SLACK_CONFIRM=1 is in .env. Tokens: Slack app "Food Arrival Bot" (Socket Mode).
FOOD_SLACK_CONFIRM = os.getenv("FOOD_SLACK_CONFIRM", "0") == "1"
SLACK_BOT_TOKEN = os.getenv("SLACK_BOT_TOKEN", "")      # xoxb-...  (chat:write, files:write)
SLACK_APP_TOKEN = os.getenv("SLACK_APP_TOKEN", "")      # xapp-...  (connections:write)
SLACK_FOOD_CHANNEL = os.getenv("SLACK_FOOD_CHANNEL", "")
FOOD_CONFIRM_MINUTES = 10      # no answer in 10 min -> nothing is posted, keep watching
FOOD_MAX_ASKS = 3              # at most 3 questions per meal per day
FOOD_ASK_COOLDOWN = 600        # after a No / no answer, wait 10 min before looking again
                               # (empties left by the door must not use up the 3 questions)
# Training-data collection (food_detector.py) -> data/food_collect/, for the next retraining.
# Pictures are saved WITHOUT boxes drawn on them; a .json next to each says what the model saw.
#   asked/     a Slack question is open      -> moved to yes/ no/ timeout/ error/ by the answer
#   yes/ no/   the answer is the label (no/ = hard negatives such as bags taken for baskets)
#   near/      a food score >= FOOD_NEAR_MIN that did not lead to a question - unknown, check by eye
# No extra model runs: only frames the meal-window checks already saw are saved (~20 ms a save,
# on the food thread). Outside the windows nothing runs, as before.
FOOD_COLLECT = os.getenv("FOOD_COLLECT", "1") == "1"
FOOD_COLLECT_DIR = ROOT / "data" / "food_collect"
FOOD_NEAR_MIN = 0.4            # save a near miss when a food score reaches this
FOOD_NEAR_GAP = 60             # at most one near miss per minute ...
FOOD_NEAR_MAX_DAY = 50         # ... and 50 a day
