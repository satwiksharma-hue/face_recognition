"""Train the door-camera food detector (basket / food_container) and export it to ONNX.

Needs PyTorch + ultralytics, which are NOT in the live .venv: run it with the separate
training environment. Heavy on CPU (hours on this PC) - run it after office hours.

    <training-python> food_train.py                 # train + export
    <training-python> food_train.py --epochs 5      # quick trial

Dataset: data/food_train (built from recordings; images/, labels/, data.yaml).
Result:  data/food_train/runs/<name>/weights/best.pt and best.onnx
         (copy best.onnx to models/food/ and point config.FOOD_MODEL at it to use it live)
"""
import argparse
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DS = ROOT / "data" / "food_train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--model", default="yolov8n.pt", help="COCO-pretrained start point")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (4 = whole PC)")
    ap.add_argument("--name", default=time.strftime("food_%Y%m%d_%H%M"))
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run --name from last.pt")
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    import torch
    torch.set_num_threads(a.threads)
    from ultralytics import YOLO

    os.chdir(DS)                              # pretrained weights are downloaded here
    last = DS / "runs" / a.name / "weights" / "last.pt"
    if a.resume and last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        model = YOLO(a.model)
        model.train(data=str(DS / "data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=8, device="cpu",
                    workers=2, patience=15, project=str(DS / "runs"), name=a.name, exist_ok=True,
                    plots=True, verbose=False, seed=0, deterministic=False)
    best = DS / "runs" / a.name / "weights" / "best.pt"
    print("best weights:", best)
    print("onnx:", YOLO(str(best)).export(format="onnx", imgsz=a.imgsz, opset=12, simplify=False))


if __name__ == "__main__":
    main()
