"""裁好的 4:2:2 单眼：铺色度，再 warpAffine 转正 letterbox，最后转 RGB。

几何与 OpenCV / Ultralytics letterbox 对齐。图外像素写 114。
rotate 可选 none、cw90、ccw90。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_SCALEBITS = 16
_ONE_HALF = 1 << (_SCALEBITS - 1)


def _fix(x: float) -> int:
    return int(x * (1 << _SCALEBITS) + 0.5)


def _libjpeg_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.arange(256, dtype=np.int64) - 128
    crr = ((_fix(1.40200) * x + _ONE_HALF) >> _SCALEBITS).astype(np.int32)
    cbb = ((_fix(1.77200) * x + _ONE_HALF) >> _SCALEBITS).astype(np.int32)
    crg = ((-_fix(0.71414)) * x).astype(np.int32)
    cbg = ((-_fix(0.34414)) * x + _ONE_HALF).astype(np.int32)
    return crr, cbb, crg, cbg


_TABLES = _libjpeg_tables()


@dataclass(frozen=True)
class LetterboxGeometry:
    """反投影用转正之后的尺寸。pad 是 letterbox 画布上的整数边。"""

    src_w: int
    src_h: int
    dst_w: int
    dst_h: int
    scale: float
    unpad_w: int
    unpad_h: int
    pad_left: int
    pad_top: int


ROTATE_MODES = ("none", "cw90", "ccw90")
_ROTATE_CODE = {"cw90": 0, "ccw90": 1, "none": 2}


def parse_rotate_mode(mode: str) -> str:
    raw = str(mode or "").strip().lower()
    if raw not in ROTATE_MODES:
        raise ValueError(f"rotate 须 none|cw90|ccw90，收到 {mode!r}")
    return raw


def rotate_mode_code(mode: str) -> int:
    return _ROTATE_CODE[parse_rotate_mode(mode)]


def upright_hw(eye_h: int, eye_w: int, mode: str) -> tuple[int, int]:
    if parse_rotate_mode(mode) == "none":
        return int(eye_h), int(eye_w)
    return int(eye_w), int(eye_h)


def letterbox_geometry(src_w: int, src_h: int, dst_w: int, dst_h: int) -> LetterboxGeometry:
    r = min(dst_h / src_h, dst_w / src_w)
    unpad_w = int(round(src_w * r))
    unpad_h = int(round(src_h * r))
    pad_w = dst_w - unpad_w
    pad_h = dst_h - unpad_h
    return LetterboxGeometry(
        src_w=int(src_w),
        src_h=int(src_h),
        dst_w=int(dst_w),
        dst_h=int(dst_h),
        scale=float(r),
        unpad_w=unpad_w,
        unpad_h=unpad_h,
        pad_left=int(round(pad_w / 2 - 0.1)),
        pad_top=int(round(pad_h / 2 - 0.1)),
    )


def fancy_upsample_h2v1(plane: np.ndarray) -> np.ndarray:
    """libjpeg h2v1 fancy upsample。plane 是 (H, W/2) uint8，返回 (H, W)。"""
    src = np.ascontiguousarray(plane, dtype=np.uint8)
    h, cw = src.shape
    if cw < 2:
        raise ValueError(f"色度宽度过小: {cw}")
    out = np.empty((h, cw * 2), dtype=np.uint8)
    s = src.astype(np.int32)
    left = s[:, 0]
    out[:, 0] = src[:, 0]
    out[:, 1] = ((left * 3 + s[:, 1] + 2) >> 2).astype(np.uint8)
    if cw > 2:
        cur = s[:, 1:-1]
        prev = s[:, 0:-2]
        nxt = s[:, 2:]
        out[:, 2:-2:2] = ((cur * 3 + prev + 1) >> 2).astype(np.uint8)
        out[:, 3:-1:2] = ((cur * 3 + nxt + 2) >> 2).astype(np.uint8)
    last = s[:, -1]
    prev = s[:, -2]
    out[:, -2] = ((last * 3 + prev + 1) >> 2).astype(np.uint8)
    out[:, -1] = src[:, -1]
    return out


def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    crr, cbb, crg, cbg = _TABLES
    yy = y.astype(np.int32)
    cbi = cb.astype(np.int32)
    cri = cr.astype(np.int32)
    r = yy + crr[cri]
    g = yy + ((cbg[cbi] + crg[cri]) >> _SCALEBITS)
    b = yy + cbb[cbi]
    rgb = np.empty(yy.shape + (3,), dtype=np.int32)
    rgb[..., 0] = r
    rgb[..., 1] = g
    rgb[..., 2] = b
    np.clip(rgb, 0, 255, out=rgb)
    return rgb.astype(np.uint8)


def _warp(plane: np.ndarray, matrix: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    return cv2.warpAffine(
        plane,
        matrix,
        (int(dst_w), int(dst_h)),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def inverse_matrix(eye_w: int, eye_h: int, mode: str, dst_w: int, dst_h: int) -> tuple[np.ndarray, LetterboxGeometry]:
    """与 letterbox_bgr_cpu_rotated 相同的逆映射。平面已经是单眼，x0 为 0。"""
    mode = parse_rotate_mode(mode)
    up_h, up_w = upright_hw(eye_h, eye_w, mode)
    geo = letterbox_geometry(up_w, up_h, dst_w, dst_h)
    top = geo.pad_top
    left = geo.pad_left
    if mode == "none":
        inv_sx = eye_w / float(geo.unpad_w)
        inv_sy = eye_h / float(geo.unpad_h)
        matrix = np.array(
            [
                [inv_sx, 0.0, (-left + 0.5) * inv_sx - 0.5],
                [0.0, inv_sy, (-top + 0.5) * inv_sy - 0.5],
            ],
            np.float32,
        )
        return matrix, geo
    inv_sx = eye_h / float(geo.unpad_w)
    inv_sy = eye_w / float(geo.unpad_h)
    if mode == "cw90":
        matrix = np.array(
            [
                [0.0, inv_sy, (-top + 0.5) * inv_sy - 0.5],
                [-inv_sx, 0.0, (eye_h - 1) + 0.5 + (left - 0.5) * inv_sx],
            ],
            np.float32,
        )
    else:
        matrix = np.array(
            [
                [0.0, -inv_sy, (eye_w - 0.5) + (top - 0.5) * inv_sy],
                [inv_sx, 0.0, (-left + 0.5) * inv_sx - 0.5],
            ],
            np.float32,
        )
    return matrix, geo


def letterbox_eye(
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
    mode: str,
    dst_w: int = 640,
    dst_h: int = 640,
) -> tuple[np.ndarray, LetterboxGeometry]:
    """单眼平面已经裁好。C 里铺色度并转 RGB，再一次 warp。灰边直接写 114。"""
    from capture.yuv422_rgb import yuv422_to_rgb

    eye_h, eye_w = y.shape
    if cb.shape != (eye_h, eye_w // 2) or cr.shape != (eye_h, eye_w // 2):
        raise ValueError(f"色度尺寸不对 y={y.shape} cb={cb.shape} cr={cr.shape}")
    rgb = yuv422_to_rgb(y, cb, cr)
    matrix, geo = inverse_matrix(eye_w, eye_h, mode, dst_w, dst_h)
    out = cv2.warpAffine(
        rgb,
        matrix,
        (int(dst_w), int(dst_h)),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )
    return out, geo
