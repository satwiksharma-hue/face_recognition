"""Download employee face photos from the HRMS into employees_hrms/.

API: GET <HRMS_API_URL>?includeUrls=true   header x-face-training-api-key: <HRMS_API_KEY>
Returns every employee with completed face capture (front/left/right) and S3
download links that expire after 15 minutes - so we download immediately.

Layout:  employees_hrms/<employeeCode>/front.jpg, left.jpg, right.jpg, meta.json
- an employee is only re-downloaded when their versionId changes (photos re-captured)
- employees no longer ACTIVE, or no longer returned by the API, are removed

Usage:
    python hrms_sync.py            # sync, then run: python enroll.py
    python hrms_sync.py --force    # re-download everyone
"""
import argparse
import json
import re
import shutil
from datetime import datetime

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import config

TIMEOUT = 60
HTTP = requests.Session()        # retries dropped connections / 5xx a few times
HTTP.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1,
                                                     status_forcelist=(429, 500, 502, 503, 504))))


def fetch_employees():
    if not config.HRMS_API_URL or not config.HRMS_API_KEY:
        raise SystemExit("Set HRMS_API_URL and HRMS_API_KEY in .env")
    r = HTTP.get(config.HRMS_API_URL, params={"includeUrls": "true"},
                     headers={"x-face-training-api-key": config.HRMS_API_KEY}, timeout=TIMEOUT)
    if r.status_code != 200:
        raise SystemExit(f"HRMS API error {r.status_code}: {r.text[:300]}")
    return r.json()["employees"]


def folder_name(emp) -> str:
    code = emp.get("employeeCode") or emp["employeeId"]
    return re.sub(r"[^A-Za-z0-9._-]", "_", code)


def read_meta(folder):
    try:
        return json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def download(emp, dest):
    """Download all poses into a temp folder, then swap it in (never half-updated).
    If any pose fails, the old photos are kept and it is retried on the next run."""
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    poses = []
    for img in emp["images"]:
        if not img.get("url"):
            continue
        try:
            r = HTTP.get(img["url"], timeout=TIMEOUT)
            ok = r.status_code == 200 and r.content
            why = r.status_code
        except requests.RequestException as e:
            ok, why = False, type(e).__name__
        if not ok:
            print(f"  [warn] {emp['employeeName']}: {img['pose']} download failed ({why})")
            shutil.rmtree(tmp, ignore_errors=True)
            return []
        name = re.sub(r"[^A-Za-z0-9._-]", "_", img.get("fileName") or f"{img['pose']}.jpg")
        (tmp / name).write_bytes(r.content)
        poses.append(img["pose"])
    if not poses:
        shutil.rmtree(tmp, ignore_errors=True)
        return []
    meta = {k: emp.get(k) for k in ("employeeId", "employeeCode", "employeeName", "employeeEmail",
                                    "status", "versionId", "capturedAt", "updatedAt")}
    meta.update(poses=poses, syncedAt=datetime.now().isoformat(timespec="seconds"))
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="re-download everyone, and allow removing many employees at once")
    args = ap.parse_args()

    employees = fetch_employees()
    config.HRMS_DIR.mkdir(parents=True, exist_ok=True)
    keep, new, updated, same, failed = set(), 0, 0, 0, 0
    for emp in employees:
        if emp.get("status") != "ACTIVE":
            continue
        name, folder = emp["employeeName"], config.HRMS_DIR / folder_name(emp)
        keep.add(folder.name)
        old = read_meta(folder)
        if old and old.get("versionId") == emp.get("versionId") and not args.force:
            same += 1
            continue
        poses = download(emp, folder)
        if not poses:
            failed += 1
            print(f"  [fail] {emp.get('employeeCode')} {name}: download failed"
                  + (" - keeping previous photos" if old else ""))
            continue
        new, updated = (new + 1, updated) if old is None else (new, updated + 1)
        print(f"  [{'new' if old is None else 'upd'}]  {emp.get('employeeCode'):10} {name}  ({', '.join(poses)})")

    removed = 0
    gone = [f for f in config.HRMS_DIR.iterdir()
            if f.is_dir() and not f.name.endswith(".tmp") and f.name not in keep]
    existing = sum(1 for f in config.HRMS_DIR.iterdir() if f.is_dir() and not f.name.endswith(".tmp"))
    # Safety: if the API suddenly drops most people it is more likely an API problem
    # than mass resignation - keep their photos unless --force.
    if gone and len(gone) > max(3, existing // 2) and not args.force:
        print(f"  [warn] API no longer lists {len(gone)} of {existing} employees - NOT removing "
              f"them (looks like an API problem). Run with --force if this is correct.")
        gone = []
    for folder in gone:
        shutil.rmtree(folder, ignore_errors=True)
        removed += 1
        print(f"  [del]  {folder.name}: no longer active in HRMS")

    total = sum(1 for f in config.HRMS_DIR.iterdir() if f.is_dir() and (f / "meta.json").exists())
    print(f"\nHRMS: {len(employees)} employees | new {new}, updated {updated}, unchanged {same}, "
          f"removed {removed}, failed {failed} | {total} in {config.HRMS_DIR.name}/")
    if new or updated or removed:
        print("Now rebuild the face database:  python enroll.py")


if __name__ == "__main__":
    main()
