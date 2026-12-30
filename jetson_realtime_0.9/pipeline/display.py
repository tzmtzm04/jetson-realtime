"""把骨架叠到画面上。关键点不按置信度隐藏。只有同一帧才画。"""

from __future__ import annotations

import cv2
import numpy as np

from capture.letterbox422 import LetterboxGeometry

_SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)
# 点只要不是负数就画。
DISPLAY_KPT_CONF = 0.0


def _on_canvas(det: dict | None, geo: LetterboxGeometry) -> dict | None:
    if det is None:
        return None
    pad_x = (geo.dst_w - geo.unpad_w) / 2.0
    pad_y = (geo.dst_h - geo.unpad_h) / 2.0
    scale = float(geo.scale)
    out = dict(det)
    kpts = np.asarray(det["keypoints"], dtype=np.float32).copy()
    kpts[:, 0] = kpts[:, 0] * scale + pad_x
    kpts[:, 1] = kpts[:, 1] * scale + pad_y
    out["keypoints"] = kpts
    x1, y1, x2, y2 = det["box_xyxy"]
    out["box_xyxy"] = (
        int(x1 * scale + pad_x),
        int(y1 * scale + pad_y),
        int(x2 * scale + pad_x),
        int(y2 * scale + pad_y),
    )
    return out


def _visible(kpts: np.ndarray, idx: int, conf: float) -> bool:
    if idx < 0 or idx >= kpts.shape[0]:
        return False
    if float(kpts[idx, 2]) < conf:
        return False
    return bool(np.isfinite(kpts[idx, 0]) and np.isfinite(kpts[idx, 1]))


def draw_pose2d_overlay(bgr: np.ndarray, det: dict | None, *, conf: float = DISPLAY_KPT_CONF) -> None:
    """就地画。调用方先拷贝。"""
    if det is None:
        return
    box = det.get("box_xyxy")
    if box is not None and len(box) >= 4:
        x1, y1, x2, y2 = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        if x2 > x1 and y2 > y1:
            cv2.rectangle(bgr, (x1, y1), (x2, y2), (255, 128, 0), 2, cv2.LINE_AA)
            det_conf = det.get("conf")
            if det_conf is not None and float(det_conf) >= 0.25:
                label = f"person {float(det_conf):.2f}"
                (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                ty = max(th + 4, y1 - 4)
                cv2.rectangle(
                    bgr, (x1, ty - th - 4), (x1 + tw + 4, ty + baseline),
                    (255, 128, 0), -1, cv2.LINE_AA,
                )
                cv2.putText(bgr, label, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (16, 16, 16), 1, cv2.LINE_AA)
    kpts = det.get("keypoints")
    if kpts is None:
        return
    kpts = np.asarray(kpts, dtype=np.float32)
    for i, j in _SKELETON:
        if not _visible(kpts, i, conf) or not _visible(kpts, j, conf):
            continue
        cv2.line(
            bgr,
            (int(kpts[i, 0]), int(kpts[i, 1])),
            (int(kpts[j, 0]), int(kpts[j, 1])),
            (0, 255, 128), 2, cv2.LINE_AA,
        )
    for k in range(kpts.shape[0]):
        if not _visible(kpts, k, conf):
            continue
        cv2.circle(bgr, (int(kpts[k, 0]), int(kpts[k, 1])), 3, (0, 255, 0), -1, cv2.LINE_AA)


def _upright_to_eye(ux: float, uy: float, eye_w: int, eye_h: int, mode: str) -> tuple[float, float]:
    """转正坐标回到竖装前的单眼。cw90 的逆是 (uy, H-1-ux)。"""
    if mode == "cw90":
        return uy, (eye_h - 1) - ux
    if mode == "ccw90":
        return (eye_w - 1) - uy, ux
    return ux, uy


def _det_on_sbs(
    det: dict | None,
    mode: str,
    eye_w: int,
    eye_h: int,
    x_off: int,
    scale_x: float,
    scale_y: float,
) -> dict | None:
    if det is None:
        return None
    out = dict(det)
    kpts = det.get("keypoints")
    if kpts is not None:
        scaled = np.asarray(kpts, dtype=np.float32).copy()
        for k in range(scaled.shape[0]):
            ox, oy = _upright_to_eye(float(scaled[k, 0]), float(scaled[k, 1]), eye_w, eye_h, mode)
            scaled[k, 0] = (ox + x_off) * scale_x
            scaled[k, 1] = oy * scale_y
        out["keypoints"] = scaled
    box = det.get("box_xyxy")
    if box is not None and len(box) >= 4:
        ax, ay = _upright_to_eye(float(box[0]), float(box[1]), eye_w, eye_h, mode)
        bx, by = _upright_to_eye(float(box[2]), float(box[3]), eye_w, eye_h, mode)
        xs = sorted(((ax + x_off) * scale_x, (bx + x_off) * scale_x))
        ys = sorted((ay * scale_y, by * scale_y))
        out["box_xyxy"] = (int(xs[0]), int(ys[0]), int(xs[1]), int(ys[1]))
    return out


def overlay_on_left_eye(
    bgr: np.ndarray,
    left_det: dict | None,
    full_w: int,
    full_h: int,
    mode: str,
) -> np.ndarray:
    """VIC 已经裁出左眼并转正。关键点就在这张转正图上，按比例缩过来再画。"""
    vis = np.array(bgr, copy=True)
    height, width = vis.shape[:2]
    eye_w = int(full_w) // 2
    eye_h = int(full_h)
    if mode in ("cw90", "ccw90"):
        src_w, src_h = eye_h, eye_w
    else:
        src_w, src_h = eye_w, eye_h
    if src_w < 2 or src_h < 2 or width < 2 or height < 2:
        return vis
    draw_pose2d_overlay(vis, _scale_det(left_det, width / float(src_w), height / float(src_h)))
    return vis


def _scale_det(det: dict | None, scale_x: float, scale_y: float) -> dict | None:
    if det is None:
        return None
    out = dict(det)
    kpts = det.get("keypoints")
    if kpts is not None:
        scaled = np.asarray(kpts, dtype=np.float32).copy()
        scaled[:, 0] *= scale_x
        scaled[:, 1] *= scale_y
        out["keypoints"] = scaled
    box = det.get("box_xyxy")
    if box is not None and len(box) >= 4:
        out["box_xyxy"] = (
            int(float(box[0]) * scale_x),
            int(float(box[1]) * scale_y),
            int(float(box[2]) * scale_x),
            int(float(box[3]) * scale_y),
        )
    return out


def overlay_on_sbs(
    bgr: np.ndarray,
    left_det: dict | None,
    right_det: dict | None,
    full_w: int,
    full_h: int,
    mode: str,
) -> np.ndarray:
    """拷一份 VIC 的整幅图，左右眼都叠上同一帧的骨架。"""
    vis = np.array(bgr, copy=True)
    height, width = vis.shape[:2]
    if full_w < 2 or full_h < 2 or width < 2 or height < 2:
        return vis
    eye_w = int(full_w) // 2
    eye_h = int(full_h)
    scale_x = width / float(full_w)
    scale_y = height / float(full_h)
    draw_pose2d_overlay(vis, _det_on_sbs(left_det, mode, eye_w, eye_h, 0, scale_x, scale_y))
    draw_pose2d_overlay(vis, _det_on_sbs(right_det, mode, eye_w, eye_h, eye_w, scale_x, scale_y))
    return vis


def render_eyes(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    left_det: dict | None,
    right_det: dict | None,
    geo: LetterboxGeometry,
) -> np.ndarray:
    """返回 BGR。灰边已裁掉，左眼在左，右眼在右。"""
    panels = []
    x0 = int(geo.pad_left)
    y0 = int(geo.pad_top)
    x1 = x0 + int(geo.unpad_w)
    y1 = y0 + int(geo.unpad_h)
    for rgb, det, name in ((left_rgb, left_det, "L"), (right_rgb, right_det, "R")):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        draw_pose2d_overlay(bgr, _on_canvas(det, geo))
        vis = bgr[y0:y1, x0:x1]
        cv2.putText(vis, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(vis)
    return np.concatenate(panels, axis=1)
