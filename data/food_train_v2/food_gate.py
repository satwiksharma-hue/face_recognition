"""Quality gate: may a new food model replace food_v1? Read-only; writes only the report.

Every model is scored with the LIVE rule (food_detector.food_items: one object >= 0.75, or 2+ >= 0.5):
  test     held-out 14 Dec delivery frames (same split for v1 and v2): frames where food is found
  false    new-camera attendance snapshots (13-17 Dec) without food: frames that would count as food
  hard     the known traps (backpack 0.85, jacket 0.69, helmet bag, helmet, bags): must all be clean
  replay   15 Dec lunch delivery video, 1 check/s, 3 hits in 8 s (as live): must still be detected
A candidate passes only if: replay detected, every trap clean, false <= v1's, test >= 90% of v1's.
Of the passing candidates the one with fewest false, then most test hits, wins.

    python food_gate.py --v1 models/food/food_v1.onnx --cand a.onnx b.onnx --out report.json
"""
import argparse, glob, json, os, sys, time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import config
import food_detector as fd
from imageio_utils import imread

ARC = Path(r"C:\Users\user\Desktop\FaceAttendance_archive")
KNOWN_FOOD = {"083847_Manish_Khandelwal.jpg", "084137_Unknown.jpg", "085410_Unknown.jpg", "085426_Unknown.jpg",
              "085836_Unknown.jpg", "150132_Unknown.jpg"}
HARD = [("2026-12-17", "191100_Unknown.jpg"), ("2026-12-16", "060643_Pankaj_Sharma.jpg"),
        ("2026-12-17", "192432_Jeki_Panchal.jpg"), ("2026-12-17", "062341_Unknown.jpg"),
        ("2026-12-17", "180949_Unknown.jpg"), ("2026-12-17", "181046_Naman_Gehlot.jpg"),
        ("2026-12-17", "163515_Unknown.jpg")]
JACKET = HERE / "images" / "train" / "neg_jacket_20261217_132021_0.jpg"     # boxes already removed
VIDEOS = ["cctv_20261215_130314.mp4", "cctv_20261215_130414.mp4", "cctv_20261215_130514.mp4"]


def att(day, name):
    for base in (ROOT / "snapshots" / "attendance", ARC / "snapshots" / "attendance"):
        if (base / day / name).exists():
            return base / day / name
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", required=True)
    ap.add_argument("--cand", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    models = {"v1": a.v1, **{Path(c).stem: c for c in a.cand}}
    det = {k: fd.FoodDetector(path=v, threads=a.threads) for k, v in models.items()}
    r = {k: {"model": str(v), "test": 0, "false": 0, "false_files": [], "hard": {}, "replay": None} for k, v in models.items()}

    test = sorted(glob.glob(str(HERE / "images" / "test" / "*.jpg")))
    pos = [p for p in test if (HERE / "labels" / "test" / (Path(p).stem + ".txt")).stat().st_size > 0]
    for p in pos:
        img = imread(p)
        for k in det:
            r[k]["test"] += bool(fd.food_items(det[k].detect(img)))
    for k in r:
        r[k]["test_of"] = len(pos)

    snaps = []
    for base in (ARC / "snapshots" / "attendance", ROOT / "snapshots" / "attendance"):
        for d in ("2026-12-13", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17"):
            snaps += glob.glob(str(base / d / "*.jpg"))
    snaps = sorted({p for p in snaps if os.path.basename(p) not in KNOWN_FOOD})
    n_snaps = 0
    for p in snaps:
        img = imread(p)
        if img is None or img.shape[1] != 2560:
            continue
        n_snaps += 1
        for k in det:
            if fd.food_items(det[k].detect(img)):
                r[k]["false"] += 1
                r[k]["false_files"].append(os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p))
    for k in r:
        r[k]["false_of"] = n_snaps

    hard = [(f"{d}/{n}", att(d, n)) for d, n in HARD] + [("jacket_13:20", JACKET)]
    for name, p in hard:
        img = imread(str(p)) if p else None
        for k in det:
            if img is None:
                r[k]["hard"][name] = "missing"
                continue
            d = det[k].detect(img)
            r[k]["hard"][name] = {"max": round(max([c for n, c, _ in d if n in config.FOOD_CLASSES] or [0]), 2),
                                  "food": bool(fd.food_items(d))}

    hist = {k: deque(maxlen=config.FOOD_CONFIRM_WINDOW) for k in det}
    for v in VIDEOS:
        path = ARC / "recordings" / v
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        i, nxt = 0, 0.0
        while True:
            ok = cap.grab()
            if not ok:
                break
            t = i / fps
            i += 1
            if t < nxt:
                continue
            nxt = t + config.FOOD_CHECK_SECONDS
            ok, frame = cap.retrieve()
            if not ok:
                continue
            for k in det:
                if r[k]["replay"]:
                    continue
                hit = bool(fd.food_items(det[k].detect(frame)))
                hist[k].append(hit)
                if hit and sum(hist[k]) >= config.FOOD_CONFIRM_HITS:
                    r[k]["replay"] = f"{v} +{t:.0f}s"
        cap.release()

    v1 = r["v1"]
    for k in r:
        x = r[k]
        x["traps_clean"] = all(isinstance(h, dict) and not h["food"] for h in x["hard"].values())
        x["pass"] = bool(x["replay"]) and x["traps_clean"] and x["false"] <= v1["false"] and x["test"] >= 0.9 * v1["test"]
    ok = [k for k in r if k != "v1" and r[k]["pass"]]
    winner = min(ok, key=lambda k: (r[k]["false"], -r[k]["test"])) if ok else None
    out = {"winner": winner, "winner_model": r[winner]["model"] if winner else None,
           "seconds": round(time.time() - t0), "results": r}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, x in r.items():
        print(f"{k:12s} test {x['test']}/{x['test_of']}  false {x['false']}/{x['false_of']}  traps clean {x['traps_clean']}"
              f"  replay {x['replay']}  -> {'PASS' if x['pass'] else 'fail'}")
    print("winner:", winner, f"({out['seconds']} s)")


if __name__ == "__main__":
    main()
