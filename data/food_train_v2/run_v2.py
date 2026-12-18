"""Train food_v2 on this folder (data/food_train_v2) with the unchanged food_train.py.
v2 = v1 data + eye-checked hard negatives (backpack 0.85, jacket 0.69, helmet bag 0.44, bags, helmet)
and new positives (16 Dec breakfast/lunch, 17 Dec dinner, hot-cases). Test split unchanged.

    <training-python> run_v2.py --name food_v2 --threads 3
Result: runs/food_v2/weights/best.onnx (NOT used live until copied to models/food/ and config points at it)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import food_train  # noqa: E402

food_train.DS = HERE
food_train.main()
