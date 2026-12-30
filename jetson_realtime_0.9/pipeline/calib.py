"""读取 stereo_sbs.json，并变到转正单眼的像素系。"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class StereoCalibration:
    image_width: int
    image_height: int
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StereoCalibration:
        return cls(
            image_width=int(data["image_width"]),
            image_height=int(data["image_height"]),
            K1=np.asarray(data["K1"], dtype=np.float64),
            D1=np.asarray(data["D1"], dtype=np.float64).ravel(),
            K2=np.asarray(data["K2"], dtype=np.float64),
            D2=np.asarray(data["D2"], dtype=np.float64).ravel(),
            R=np.asarray(data["R"], dtype=np.float64),
            T=np.asarray(data["T"], dtype=np.float64).reshape(3, 1),
            R1=np.asarray(data["R1"], dtype=np.float64),
            R2=np.asarray(data["R2"], dtype=np.float64),
            P1=np.asarray(data["P1"], dtype=np.float64),
            P2=np.asarray(data["P2"], dtype=np.float64),
            Q=np.asarray(data["Q"], dtype=np.float64),
            notes=str(data.get("notes", "")),
        )


def load_stereo_calibration(path: Path) -> StereoCalibration:
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    return StereoCalibration.from_dict(data)


def _r90_cw() -> np.ndarray:
    return np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _r90_ccw() -> np.ndarray:
    return np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _transform_K(K: np.ndarray, *, mode: str, width: int, height: int) -> np.ndarray:
    k = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    out = np.eye(3, dtype=np.float64)
    if mode == "cw90":
        out[0, 0] = fy
        out[1, 1] = fx
        out[0, 2] = float(height - 1) - cy
        out[1, 2] = cx
    elif mode == "ccw90":
        out[0, 0] = fy
        out[1, 1] = fx
        out[0, 2] = cy
        out[1, 2] = float(width - 1) - cx
    else:
        return k.copy()
    return out


def transform_distortion_for_eye_rotate(D: np.ndarray, mode: str) -> np.ndarray:
    d_in = np.asarray(D, dtype=np.float64).ravel()
    n = int(d_in.size)
    if n == 0 or mode in ("", "none"):
        return d_in.copy()
    d = np.zeros(14, dtype=np.float64)
    d[: min(n, 14)] = d_in[: min(n, 14)]
    p1, p2 = float(d[2]), float(d[3])
    s1, s2, s3, s4 = float(d[8]), float(d[9]), float(d[10]), float(d[11])
    tx, ty = float(d[12]), float(d[13])
    if mode == "cw90":
        d[2], d[3] = p2, -p1
        d[8], d[9], d[10], d[11] = -s3, -s4, s1, s2
        d[12], d[13] = ty, -tx
    else:
        d[2], d[3] = -p2, p1
        d[8], d[9], d[10], d[11] = s3, s4, -s1, -s2
        d[12], d[13] = -ty, tx
    return d[:n].copy()


def adapt_stereo_calib_for_eye_rotate(calib: StereoCalibration, mode: str) -> StereoCalibration:
    rot = str(mode or "none")
    if rot in ("", "none"):
        return calib
    w0 = int(calib.image_width)
    h0 = int(calib.image_height)
    w1, h1 = h0, w0
    r90 = _r90_cw() if rot == "cw90" else _r90_ccw()
    k1 = _transform_K(calib.K1, mode=rot, width=w0, height=h0)
    k2 = _transform_K(calib.K2, mode=rot, width=w0, height=h0)
    r = r90 @ np.asarray(calib.R, dtype=np.float64) @ r90.T
    t = r90 @ np.asarray(calib.T, dtype=np.float64).reshape(3, 1)
    d1 = transform_distortion_for_eye_rotate(calib.D1, rot)
    d2 = transform_distortion_for_eye_rotate(calib.D2, rot)
    r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(
        k1,
        d1,
        k2,
        d2,
        (w1, h1),
        r,
        t,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    note = (calib.notes or "").strip()
    tag = f"eye_rotate={rot}"
    return replace(
        calib,
        image_width=w1,
        image_height=h1,
        K1=k1,
        K2=k2,
        D1=d1,
        D2=d2,
        R=r,
        T=t,
        R1=np.asarray(r1, dtype=np.float64),
        R2=np.asarray(r2, dtype=np.float64),
        P1=np.asarray(p1, dtype=np.float64),
        P2=np.asarray(p2, dtype=np.float64),
        Q=np.asarray(q, dtype=np.float64),
        notes=f"{note}; {tag}" if note else tag,
    )
