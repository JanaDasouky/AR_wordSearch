from __future__ import annotations
import cv2
import numpy as np

from ..rotation import unrotate_overlay


def project_overlay(frame: np.ndarray, overlay_bgra: np.ndarray,
                    H_inv: np.ndarray, rotation_k: int = 0,
                    occluded_mask: np.ndarray | None = None) -> np.ndarray:

    out = frame.copy()
    h, w = frame.shape[:2]

    ov = unrotate_overlay(overlay_bgra, rotation_k)
    oh, ow = ov.shape[:2]
    a = ov[..., 3].astype(np.float32) / 255.0

    if occluded_mask is not None:
        m = occluded_mask
        if m.shape[:2] != (oh, ow):
            m = cv2.resize(m, (ow, oh), interpolation=cv2.INTER_NEAREST)
        soft = cv2.GaussianBlur(m, (0, 0), 3).astype(np.float32) / 255.0
        a = a * (1.0 - soft)

    src = np.float32([[0, 0], [ow, 0], [ow, oh], [0, oh]]).reshape(-1, 1, 2)
    dst = cv2.perspectiveTransform(src, H_inv).reshape(-1, 2)
    x0 = max(int(np.floor(dst[:, 0].min())), 0)
    y0 = max(int(np.floor(dst[:, 1].min())), 0)
    x1 = min(int(np.ceil(dst[:, 0].max())) + 1, w)
    y1 = min(int(np.ceil(dst[:, 1].max())) + 1, h)
    if x1 <= x0 or y1 <= y0:
        return out

    pm = np.empty((oh, ow, 4), np.float32)
    pm[..., :3] = ov[..., :3].astype(np.float32) * a[..., None]
    pm[..., 3] = a

    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    warped = cv2.warpPerspective(pm, T @ H_inv, (x1 - x0, y1 - y0),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(0, 0, 0, 0))
    A = warped[..., 3:4]
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(roi * (1.0 - A) + warped[..., :3], 0, 255).astype(np.uint8)
    return out