"""Build the face database (db/face_db.npz) from employee photos.

Sources:
    hrms   (default) employees_hrms/<employeeCode>/{front,left,right}.jpg + meta.json
                     (downloaded by: python hrms_sync.py)
    manual           employees/<Name>.jpg or employees/<Name>/*.jpg
    all              both (manual people whose name is already in HRMS are skipped)

For every photo: detect the largest face, align it, compute its ArcFace embedding.
Writes:
    db/face_db.npz                 names, codes, embeddings, sources, poses
    logs/enroll_report.csv         per-photo quality (face found? size, sharpness, ...)
    snapshots/enroll_check/        the aligned 112x112 crops the model actually saw
and prints a check of people whose faces look too alike (risk of wrong-name logs).

Incremental: each photo is identified by a hash of its file; photos already in
the database are reused, so only new or re-captured photos run through the face
models. People removed from the source are dropped.

Usage:
    python enroll.py               # update (new / changed photos only)
    python enroll.py --full        # recompute everything
    python enroll.py --source all
"""
import argparse
import csv
import hashlib
import json
import os
import time

import cv2
import numpy as np

import config
from face_engine import FaceDetector, FaceRecognizer, cosine
from imageio_utils import imread, imwrite

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_SIDE = 1600        # downscale big phone photos before detection
SMALL_FACE = 80        # px; enrollment faces smaller than this give weaker embeddings
BLURRY = 60            # variance of Laplacian on the aligned crop; below = blurry
SELF_SIM_LOW = 0.35    # poses of one person should agree at least this much
LOOKALIKE = 0.30       # two different people this similar -> wrong-name risk
REPORT = config.LOGS_DIR / "enroll_report.csv"
# Stored in the database; if the models or photo handling change, everything is recomputed.
CACHE_VERSION = f"{config.DET_MODEL.name}|{config.REC_MODEL.name}|{MAX_SIDE}"


def person_name(text: str) -> str:
    return text.replace("_", " ").strip()


def collect_hrms() -> list[dict]:
    people = []
    if not config.HRMS_DIR.exists():
        return people
    for d in sorted(config.HRMS_DIR.iterdir()):
        meta_path = d / "meta.json"
        if not d.is_dir() or not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        photos = sorted(f for f in d.iterdir() if f.suffix.lower() in IMAGE_EXT)
        if photos:
            people.append({"name": meta["employeeName"].strip(), "code": meta.get("employeeCode") or d.name,
                           "photos": photos})
    return people


def collect_manual() -> list[dict]:
    """employees/Satwik_Sharma.jpg or employees/Satwik_Sharma/1.jpg, 2.jpg"""
    by_name = {}
    for p in sorted(config.EMPLOYEES_DIR.iterdir()):
        if p.is_dir():
            by_name.setdefault(person_name(p.name), []).extend(
                sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT))
        elif p.suffix.lower() in IMAGE_EXT:
            by_name.setdefault(person_name(p.stem), []).append(p)
    return [{"name": n, "code": "", "photos": ph} for n, ph in by_name.items() if ph]


def collect(source: str) -> list[dict]:
    people = collect_hrms() if source in ("hrms", "all") else []
    if source in ("manual", "all"):
        known = {p["name"].lower() for p in people}
        for p in collect_manual():
            if p["name"].lower() in known:
                print(f"  [skip] manual photo of {p['name']}: already in HRMS")
            else:
                people.append(p)
    # Names must be unique (they are what gets logged); disambiguate duplicates by code.
    counts = {}
    for p in people:
        counts[p["name"].lower()] = counts.get(p["name"].lower(), 0) + 1
    for p in people:
        p["label"] = f"{p['name']} ({p['code']})" if counts[p["name"].lower()] > 1 and p["code"] else p["name"]
    return people


def file_hash(path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_cache() -> dict:
    """photo content hash -> (quality fields, embedding or None) from the existing database."""
    if not config.FACE_DB.exists():
        return {}
    with np.load(config.FACE_DB) as npz:
        d = {k: npz[k] for k in npz.files}
    if "hashes" not in d or str(d["model"]) != CACHE_VERSION:
        return {}                                  # old format / other model: rebuild
    cache = {h: (json.loads(q), e) for h, q, e in zip(d["hashes"], d["quality"], d["embeddings"])}
    for f in d["failed"].tolist():
        q = json.loads(f)
        cache[q.pop("hash")] = (q, None)
    return cache


def process_photo(img_path, models, crop_path):
    """Detect + embed one photo -> (quality fields, embedding or None)."""
    q = {"status": "ok", "faces": 0, "face_px": "", "det_score": "", "sharpness": "", "note": ""}
    img = imread(img_path)
    if img is None:
        q["status"] = "unreadable"
        return q, None
    scale = min(1.0, MAX_SIDE / max(img.shape[:2]))
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale)
    faces = models["det"].detect(img)
    q["faces"] = len(faces)
    if not faces:
        q["status"] = "no_face"
        return q, None
    face = max(faces, key=lambda f: f.width)
    crop = models["rec"].align(img, face.kps)
    sharp = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    q.update(face_px=face.width, det_score=f"{face.score:.2f}", sharpness=f"{sharp:.0f}")
    notes = []
    rivals = [f for f in faces if f is not face and f.width >= 0.5 * face.width]
    if rivals:          # small faces far in the background don't matter
        notes.append(f"{len(rivals) + 1} similar-size faces, used largest - check crop")
    if face.width < SMALL_FACE:
        notes.append("small face")
    if sharp < BLURRY:
        notes.append("blurry")
    q["note"] = "; ".join(notes)
    imwrite(crop_path, crop)
    return q, models["rec"].embed(img, face)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["hrms", "manual", "all"], default="hrms")
    ap.add_argument("--full", action="store_true",
                    help="recompute every photo (default: only new / changed photos)")
    args = ap.parse_args()

    people = collect(args.source)
    if not people:
        hint = "python hrms_sync.py" if args.source != "manual" else f"add photos to {config.EMPLOYEES_DIR}"
        raise SystemExit(f"No employee photos found (source={args.source}) - run: {hint}")

    cache = {} if args.full else load_cache()
    models = {}                                   # face models, loaded only if a photo is new
    check_dir = config.SNAPSHOTS_DIR / "enroll_check"
    keep_crops = set()

    names, codes, embeddings, sources, poses, hashes, row_json = [], [], [], [], [], [], []
    failed = []
    rows, problems = [], []
    person_embs = {}
    n_new = n_reused = 0
    print(f"Enrolling {len(people)} people from '{args.source}'"
          f"{' (full rebuild)' if args.full or not cache else ''}...")
    for person in people:
        label, code, embs = person["label"], person["code"], []
        for img_path in person["photos"]:
            pose = img_path.stem
            tag = f"{code}_" if code else ""
            crop_path = check_dir / f"{tag}{label.replace(' ', '_')}__{pose}.jpg"
            keep_crops.add(crop_path.name)
            digest = file_hash(img_path)
            if digest in cache:                    # same photo as last time: reuse
                q, emb = cache[digest]
                n_reused += 1
            else:
                if not models:
                    models.update(det=FaceDetector(), rec=FaceRecognizer())
                q, emb = process_photo(img_path, models, crop_path)
                n_new += 1
            row = {"code": code, "name": label, "pose": pose,
                   "file": str(img_path.relative_to(config.ROOT)), **q}
            rows.append(row)
            if emb is None:
                failed.append(json.dumps({"hash": digest, **q}))
                continue
            embs.append(emb)
            names.append(label)
            codes.append(code)
            embeddings.append(emb)
            sources.append(row["file"])
            poses.append(pose)
            hashes.append(digest)
            row_json.append(json.dumps(q))

        person_embs[label] = embs
        bad = [r for r in rows if r["name"] == label and (r["status"] != "ok" or r["note"])]
        line = f"  {code or '-':10} {label:28} {len(embs)}/{len(person['photos'])} photos"
        if len(embs) >= 2:
            sims = [cosine(a, b) for i, a in enumerate(embs) for b in embs[i + 1:]]
            line += f" | poses agree min {min(sims):.2f}"
            if min(sims) < SELF_SIM_LOW:
                line += "  <-- LOW: photos may not be the same person / poor quality"
                problems.append(f"{label}: poses disagree (min similarity {min(sims):.2f})")
        if not embs:
            line += "  <-- NOT ENROLLED"
            problems.append(f"{label}: no usable photo")
        for r in bad:
            line += f"\n{'':14}{r['pose']}: {r['status']}{' - ' + r['note'] if r['note'] else ''}"
        print(line)

    if not embeddings:
        raise SystemExit("No faces enrolled.")

    # Look-alike check: highest similarity between any photo of A and any photo of B.
    labels = [l for l, e in person_embs.items() if e]
    pairs = []
    for i, a in enumerate(labels):
        A = np.stack(person_embs[a])
        for b in labels[i + 1:]:
            pairs.append((float((A @ np.stack(person_embs[b]).T).max()), a, b))
    pairs.sort(reverse=True)
    print(f"\nMost similar different people (logging threshold is {config.MATCH_THRESHOLD}):")
    for s, a, b in pairs[:5]:
        flag = "  <-- look-alike risk" if s >= LOOKALIKE else ""
        print(f"  {s:.2f}  {a}  /  {b}{flag}")
        if s >= LOOKALIKE:
            problems.append(f"{a} / {b} look alike ({s:.2f})")

    config.FACE_DB.parent.mkdir(parents=True, exist_ok=True)
    # write to a temp file, then swap: the running app never reads a half-written file
    tmp = config.FACE_DB.with_name(config.FACE_DB.stem + "_new.npz")
    np.savez(tmp, names=np.array(names), codes=np.array(codes),
             embeddings=np.stack(embeddings), sources=np.array(sources), poses=np.array(poses),
             hashes=np.array(hashes), quality=np.array(row_json), failed=np.array(failed, dtype=str),
             model=np.array(CACHE_VERSION))
    for attempt in range(10):                      # the app may have it open for a moment
        try:
            os.replace(tmp, config.FACE_DB)
            break
        except PermissionError:
            time.sleep(1)
    else:
        raise SystemExit(f"Could not replace {config.FACE_DB} (in use?) - new database left at {tmp}")
    for f in check_dir.glob("*.jpg"):              # crops of people no longer enrolled
        if f.name not in keep_crops:
            f.unlink()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\nPhotos: {n_new} new/changed (processed), {n_reused} unchanged (reused)")
    print(f"Saved {len(embeddings)} embeddings for {len(labels)} people -> {config.FACE_DB}")
    print(f"Report: {REPORT}   Aligned crops: {check_dir}")
    if problems:
        print(f"{len(problems)} thing(s) to check:")
        for p in problems:
            print(f"  - {p}")
    else:
        print("No problems found.")


if __name__ == "__main__":
    main()
