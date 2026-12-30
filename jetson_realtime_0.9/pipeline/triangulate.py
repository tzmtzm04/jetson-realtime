"""左右眼 2D 点三角化到左相机系，单位米。实时用 OpenCV。"""

from __future__ import annotations

import cv2
import numpy as np

from pipeline.calib import StereoCalibration


def triangulate_matched_keypoints(
    kpts_left: np.ndarray,
    kpts_right: np.ndarray,
    calib: StereoCalibration,
    *,
    min_conf: float = 0.0,
    conf_left: np.ndarray | None = None,
    conf_right: np.ndarray | None = None,
) -> np.ndarray:
    kl = np.asarray(kpts_left, dtype=np.float64)
    kr = np.asarray(kpts_right, dtype=np.float64)
    if kl.shape != kr.shape or kl.ndim != 2 or kl.shape[1] < 2:
        raise ValueError(f"左右关键点形状不一致: {kl.shape} vs {kr.shape}")
    j_count = int(kl.shape[0])
    out = np.zeros((j_count, 4), dtype=np.float32)
    if conf_left is None:
        conf_l = np.ones(j_count, dtype=np.float32)
    else:
        conf_l = np.asarray(conf_left, dtype=np.float32).reshape(j_count)
    if conf_right is None:
        conf_r = np.ones(j_count, dtype=np.float32)
    else:
        conf_r = np.asarray(conf_right, dtype=np.float32).reshape(j_count)
    conf = np.minimum(conf_l, conf_r)
    valid = (conf >= float(min_conf)) & (kl[:, 0] > 0.0) & (kr[:, 0] > 0.0)
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return out
    K1, D1 = calib.K1, calib.D1
    K2, D2 = calib.K2, calib.D2
    p1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    p2 = K2 @ np.hstack([np.asarray(calib.R, dtype=np.float64), np.asarray(calib.T, dtype=np.float64).reshape(3, 1)])
    pl = np.ascontiguousarray(kl[idx, :2])
    pr = np.ascontiguousarray(kr[idx, :2])
    src_l = cv2.undistortPoints(pl.reshape(-1, 1, 2), K1, D1, None, K1).reshape(-1, 2)
    src_r = cv2.undistortPoints(pr.reshape(-1, 1, 2), K2, D2, None, K2).reshape(-1, 2)
    hom = cv2.triangulatePoints(p1, p2, np.ascontiguousarray(src_l.T), np.ascontiguousarray(src_r.T))
    w = hom[3]
    good = np.abs(w) >= 1e-9
    if not np.any(good):
        return out
    xyz = (hom[:3, good] / w[good]).T
    use = idx[good]
    out[use, :3] = np.asarray(xyz, dtype=np.float32)
    out[use, 3] = conf[use]
    return out
