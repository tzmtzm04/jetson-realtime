"""YOLO26 输出反投影到转正后的单眼图。pad 用 float。"""

from __future__ import annotations

import numpy as np

from capture.letterbox422 import LetterboxGeometry

_NUM_KPTS = 17


def _unmap(x: float, y: float, geo: LetterboxGeometry) -> tuple[float, float]:
    pad_x = (geo.dst_w - geo.unpad_w) / 2.0
    pad_y = (geo.dst_h - geo.unpad_h) / 2.0
    inv = 1.0 / float(geo.scale)
    return (float(x) - pad_x) * inv, (float(y) - pad_y) * inv


def _person(row: np.ndarray, geo: LetterboxGeometry) -> dict:
    ow = int(geo.src_w)
    oh = int(geo.src_h)
    x1, y1 = _unmap(row[0], row[1], geo)
    x2, y2 = _unmap(row[2], row[3], geo)
    kpts = np.zeros((_NUM_KPTS, 3), dtype=np.float32)
    for k in range(_NUM_KPTS):
        base = 6 + k * 3
        kx, ky = _unmap(row[base], row[base + 1], geo)
        kpts[k, 0] = np.clip(kx, 0, ow - 1)
        kpts[k, 1] = np.clip(ky, 0, oh - 1)
        kpts[k, 2] = row[base + 2]
    return {
        "box_xyxy": (
            int(np.clip(min(x1, x2), 0, ow - 1)),
            int(np.clip(min(y1, y2), 0, oh - 1)),
            int(np.clip(max(x1, x2), 0, ow - 1)),
            int(np.clip(max(y1, y2), 0, oh - 1)),
        ),
        "conf": float(row[4]),
        "keypoints": kpts,
    }


def _rows(raw: np.ndarray) -> np.ndarray:
    out = np.asarray(raw, dtype=np.float32)
    if out.ndim == 3:
        if out.shape[0] != 1:
            raise ValueError(f"单眼输出不能带 batch {out.shape}")
        out = out[0]
    if out.ndim != 2:
        raise ValueError(f"期望 [N, F]，收到 {out.shape}")
    return out


def postprocess_detections(
    raw: np.ndarray,
    geo: LetterboxGeometry,
    conf_threshold: float = 0.25,
) -> list[dict]:
    """置信度过线的全部人。坐标在转正单眼上。"""
    people: list[dict] = []
    for row in _rows(raw):
        if float(row[4]) < conf_threshold:
            continue
        people.append(_person(row, geo))
    return people


def postprocess_eye(
    raw: np.ndarray,
    geo: LetterboxGeometry,
    conf_threshold: float = 0.25,
) -> dict | None:
    """返回置信度最高的一个人。坐标在转正单眼上，没有人时返回 None。"""
    people = postprocess_detections(raw, geo, conf_threshold)
    if not people:
        return None
    return max(people, key=lambda det: float(det["conf"]))
