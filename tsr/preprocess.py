"""All image preprocessing. It runs on the PC only; the board receives ready INT8 tensors.

detector:   any image -> letterbox to 640x384 RGB, then pixel/255 quantised to the DPU fix point
classifier: sign crop -> 48x48 RGB, then pixel-128 (= (pixel-128)/128 at fix point 7)
"""
import cv2
import numpy as np

DET_W, DET_H, PAD = 640, 384, 114
CLS_SIZE = 48


def letterbox(bgr):
    """-> (RGB uint8 HxWx3, (ratio, left, top))."""
    h, w = bgr.shape[:2]
    r = min(DET_W / w, DET_H / h)
    nw, nh = round(w * r), round(h * r)
    left, top = (DET_W - nw) // 2, (DET_H - nh) // 2
    interp = cv2.INTER_LINEAR if r >= 0.5 else cv2.INTER_AREA
    out = np.full((DET_H, DET_W, 3), PAD, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=interp),
                                                     cv2.COLOR_BGR2RGB)
    return out, (r, left, top)


def unletterbox(boxes, geom, shape):
    """Network xyxy boxes -> original image xyxy boxes, clipped."""
    r, left, top = geom
    b = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    b[:, [0, 2]] = np.clip((b[:, [0, 2]] - left) / r, 0, shape[1])
    b[:, [1, 3]] = np.clip((b[:, [1, 3]] - top) / r, 0, shape[0])
    return b


def det_lut(fix_point):
    v = np.arange(256, dtype=np.float32) / 255.0
    return np.clip(np.rint(v * 2 ** fix_point), -128, 127).astype(np.int8)


def det_tensor(bgr, fix_point):
    rgb, geom = letterbox(bgr)
    return cv2.LUT(rgb, det_lut(fix_point).reshape(1, 256)).reshape(1, DET_H, DET_W, 3), geom


def cls_crop(bgr, box):
    """Crop a sign (xyxy) and resize to 48x48 RGB uint8; None if the box is empty."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    c = bgr[y1:y2, x1:x2]
    interp = cv2.INTER_AREA if min(c.shape[:2]) > CLS_SIZE else cv2.INTER_LINEAR
    return cv2.cvtColor(cv2.resize(c, (CLS_SIZE, CLS_SIZE), interpolation=interp), cv2.COLOR_BGR2RGB)


def cls_tensor(rgb48):
    """uint8 RGB -> INT8 at fix point 7 (exactly pixel-128)."""
    return (rgb48.astype(np.int16) - 128).astype(np.int8)
