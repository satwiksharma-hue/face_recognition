"""Face detection (SCRFD) + recognition (ArcFace) on onnxruntime.

Re-implements the small parts of the `insightface` package we need, because that
package's dependencies are blocked on this machine.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
import onnxruntime as ort

import config

# ArcFace canonical 5-point landmark positions in a 112x112 crop
# (left eye, right eye, nose, left mouth corner, right mouth corner).
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


@dataclass
class Face:
    bbox: np.ndarray            # x1, y1, x2, y2
    kps: np.ndarray             # 5x2 landmarks
    score: float
    embedding: np.ndarray | None = field(default=None, repr=False)

    @property
    def width(self) -> int:
        return int(self.bbox[2] - self.bbox[0])


def _session(path):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    # Leave cores free for video decode/encode; using all 8 starved the stream reader.
    opts.intra_op_num_threads = config.ORT_THREADS
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class FaceDetector:
    """SCRFD-10G with 5 landmarks."""

    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2

    def __init__(self, model_path=config.DET_MODEL, det_size=config.DET_SIZE,
                 threshold=config.DET_THRESHOLD, nms_threshold=0.4):
        self.session = _session(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.det_size = det_size
        self.threshold = threshold
        self.nms_threshold = nms_threshold
        self._anchor_cache = {}

    def _anchors(self, h, w, stride):
        key = (h, w, stride)
        if key not in self._anchor_cache:
            centers = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
            centers = (centers * stride).reshape(-1, 2)
            centers = np.repeat(centers, self.NUM_ANCHORS, axis=0)
            self._anchor_cache[key] = centers
        return self._anchor_cache[key]

    def detect(self, img: np.ndarray, max_faces: int = 0) -> list[Face]:
        size = self.det_size
        h, w = img.shape[:2]
        scale = size / max(h, w)                   # fit the long side, pad the rest
        nh, nw = int(round(h * scale)), int(round(w * scale))
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh))

        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128, (size, size),
                                     (127.5, 127.5, 127.5), swapRB=True)
        outs = self.session.run(None, {self.input_name: blob})

        n = len(self.STRIDES)
        all_scores, all_boxes, all_kps = [], [], []
        for i, stride in enumerate(self.STRIDES):
            scores = outs[i].reshape(-1)
            boxes = outs[i + n].reshape(-1, 4) * stride
            kps = outs[i + 2 * n].reshape(-1, 10) * stride
            centers = self._anchors(size // stride, size // stride, stride)

            keep = scores >= self.threshold
            if not keep.any():
                continue
            c, b, k = centers[keep], boxes[keep], kps[keep]
            all_scores.append(scores[keep])
            all_boxes.append(np.hstack([c - b[:, :2], c + b[:, 2:]]))
            all_kps.append((k.reshape(-1, 5, 2) + c[:, None, :]))

        if not all_scores:
            return []
        scores = np.concatenate(all_scores)
        boxes = np.concatenate(all_boxes) / scale
        kps = np.concatenate(all_kps) / scale

        xywh = np.hstack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.threshold,
                               self.nms_threshold)
        idx = np.array(idx).reshape(-1)
        idx = idx[np.argsort(-scores[idx])]
        if max_faces:
            idx = idx[:max_faces]
        return [Face(boxes[i], kps[i], float(scores[i])) for i in idx]


class FaceRecognizer:
    """ArcFace R50 -> 512-d L2-normalised embedding."""

    def __init__(self, model_path=config.REC_MODEL):
        self.session = _session(model_path)
        self.input_name = self.session.get_inputs()[0].name

    @staticmethod
    def align(img: np.ndarray, kps: np.ndarray) -> np.ndarray:
        m, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_TEMPLATE,
                                           method=cv2.LMEDS)
        return cv2.warpAffine(img, m, (112, 112), borderValue=0)

    def embed(self, img: np.ndarray, face: Face) -> np.ndarray:
        crop = self.align(img, face.kps)
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (112, 112),
                                     (127.5, 127.5, 127.5), swapRB=True)
        emb = self.session.run(None, {self.input_name: blob})[0][0]
        emb = emb / np.linalg.norm(emb)
        face.embedding = emb
        return emb


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))   # embeddings are already L2-normalised
