from __future__ import annotations
import cv2
import numpy as np

from ..types import GridDetection

SAME_LETTER = 0.6       
_EL5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_EL7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def _gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def occlusion_mask(warped_now: np.ndarray, warped_ref: np.ndarray,
                   diff_thresh: int = 45) -> np.ndarray:
    a, b = _gray(warped_now), _gray(warped_ref)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    a = cv2.GaussianBlur(a, (5, 5), 0)
    b = cv2.GaussianBlur(b, (5, 5), 0)
    pa = float(np.percentile(a[::4, ::4], 90))
    pb = float(np.percentile(b[::4, ::4], 90))
    a = np.clip(a.astype(np.float32) * (pb / max(pa, 1.0)), 0, 255).astype(np.uint8)
    m = (cv2.absdiff(a, b) > diff_thresh).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _EL5)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _EL7)
    return m


def occluded_cells(warped_now: np.ndarray, warped_ref: np.ndarray,
                   grid: GridDetection, diff_thresh: int = 45,
                   cell_frac: float = 0.35) -> set[tuple[int, int]]:
    m = occlusion_mask(warped_now, warped_ref, diff_thresh)
    small = cv2.resize(m, (grid.cols, grid.rows), interpolation=cv2.INTER_AREA)
    rs, cs = np.nonzero(small > cell_frac * 255)
    now, ref = _gray(warped_now), _gray(warped_ref)
    return {(int(r), int(c)) for r, c in zip(rs, cs) if not same_letter(now, ref, grid, int(r), int(c))}


def same_letter(now: np.ndarray, ref: np.ndarray, grid: GridDetection, r: int, c: int) -> bool:
    h, w = now.shape[0] // grid.rows, now.shape[1] // grid.cols
    a = now[r * h:(r + 1) * h, c * w:(c + 1) * w]
    b = ref[r * h:(r + 1) * h, c * w:(c + 1) * w]
    return cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] > SAME_LETTER

def cells_to_mask(cells: set[tuple[int, int]], grid: GridDetection) -> np.ndarray:
    h, w = grid.warped.shape[:2]
    small = np.zeros((grid.rows, grid.cols), np.uint8)
    for r, c in cells:
        small[r, c] = 255
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)