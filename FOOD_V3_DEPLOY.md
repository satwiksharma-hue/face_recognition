# food_v3: lunch / dinner food model, test and deploy on the admin PC

Instructions for Claude (or a person) on the admin PC. Do the steps in order and stop where it says so.

## What this is

Two new versions of the door-camera food detector (YOLOv8n, classes `0 basket`, `1 food_container`, same as food_v1),
trained 2026-12-23 on the `food_train_v3` set made on this admin PC, plus these fixes:
the 7 trap / door pictures missing from the zip restored, one missing container box added (22 Dec 13:37:50),
mirrored copies of every false alarm, the full frames of the 16/17 Dec traps, and 11 phone photos of the real
baskets and containers (with low-quality "CCTV-like" copies). The training pictures are not in this repo.

| File | What it is |
|---|---|
| `models/food/food_v3_last.onnx` | weights after the last epoch (32). **The candidate to deploy.** |
| `models/food/food_v3_best.onnx` | the epoch training scored best (17). Too cautious for the live 0.75 rule: test only. |

Export settings are the same as `food_v1.onnx` (640 input, opset 12), so they drop into `config.FOOD_MODEL` with no code change.

## Results on the training PC (live rule: one object >= 0.75, 3 hits in 8 checks)

| Test | food_v1 (live) | v3 best | v3 last |
|---|---|---|---|
| 14 Dec delivery (never trained on): frames that alert | 11 / 57 | 0 / 57 | **32 / 57** |
| 15 Dec lunch video 13:03:14 | alert at +60 s | no alert | alert at +59 s |
| 15 Dec lunch video 13:04:14 | alert at +3 s | alert at +3 s | alert at +3 s |
| 18 Dec attendance snapshots (36, no food) | 0 false | 0 false | 0 false |
| 27 false alarms of 16-22 Dec (these WERE in training) | 3 still alert | 0 | 0 |

Not tested there: the ~300 attendance snapshots of 13-17 Dec in `C:\Users\user\Desktop\FaceAttendance_archive`
(only on the admin PC). That is step 2.

## Step 1: get the files

```
git fetch origin
git switch food-v3-model        # or: git pull, if this branch was merged into main
```

Check that `models\food\food_v3_last.onnx` and `models\food\food_v3_best.onnx` exist (about 12.7 MB each).

## Step 2: run the quality gate (read-only, nothing goes live)

From the project folder, with the live environment:

```
.venv\Scripts\python data\food_train_v2\food_gate.py --v1 models\food\food_v1.onnx --cand models\food\food_v3_last.onnx models\food\food_v3_best.onnx --out data\food_train_v2\gate_report_v3.json
```

It takes a few minutes and writes `data\food_train_v2\gate_report_v3.json`. A candidate passes only if:
the 15 Dec lunch replay is detected, every trap is clean, false alerts on the 13-17 Dec snapshots are no more
than food_v1's (v1 had 1 of 302), and test hits are at least 90% of food_v1's.

Report to the owner, per model: test hits (of 57), false alerts (of ~302) with the file names, traps clean yes/no,
replay result, pass yes/no. Look at every false-alert snapshot and say what the model mistook for food.

Keep in mind when judging: the 7 traps (full frames and crops) and some 13-17 Dec snapshots (`bg_*`, `snap_*`) were
in the training set, so "traps clean" is expected and is not independent proof. The snapshots that were never trained
on are the real check for false alarms.

**Stop here and ask the owner** whether to deploy. Do not change `config.py` without a clear yes.

## Step 3: deploy (only after the owner says yes)

1. Back up the config: `copy config.py config.py.bak_before_food_v3`
2. In `config.py`, change the model line:
   ```python
   FOOD_MODEL = ROOT / "models" / "food" / "food_v3_last.onnx"
   ```
   Leave `FOOD_CLASSES` at 0.75 and keep the Slack Yes / No question on: the first meals must still be confirmed by a person.
   Note: `FOOD_MODEL` is used for every meal, so breakfast (only logged, not announced) will use food_v3 too.
3. Restart the service so it loads the new model:
   ```
   schtasks /end /tn "CV Face Attendance"
   schtasks /run /tn "CV Face Attendance"
   ```
4. Check `logs\service.log` for errors in the first minute (`Get-Content logs\service.log -Wait -Tail 30`).

## Step 4: watch the next lunch and dinner

- Every Slack question and its Yes / No answer is a result: a Yes on real food = good, a question with no food = a false alarm.
- New false alarms are saved under `data\food_false_alarms`. Collect them for the next training round.
- If a delivery is missed or false alarms come back, roll back (step 5) and tell the owner.

## Step 5: roll back (if needed)

```
copy config.py.bak_before_food_v3 config.py
schtasks /end /tn "CV Face Attendance"
schtasks /run /tn "CV Face Attendance"
```

This puts food_v1 back. The food_v3 files can stay in `models\food\`: they are not used unless `config.py` points to them.
