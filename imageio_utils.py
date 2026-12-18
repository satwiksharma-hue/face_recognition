"""Unicode-safe image read/write (cv2.imread/imwrite fail on non-ASCII Windows paths)."""
from pathlib import Path

import cv2
import numpy as np


def imread(path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    # IMREAD_COLOR applies EXIF orientation, so phone photos come out upright.
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path, img, quality: int = 90) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        buf.tofile(str(path))
