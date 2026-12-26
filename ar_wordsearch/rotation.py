from __future__ import annotations
import numpy as np


def rotated_shape(rows: int, cols: int, k: int) -> tuple[int, int]:
    return (rows, cols) if k % 2 == 0 else (cols, rows)


def rotate_cell(r: int, c: int, rows: int, cols: int, k: int) -> tuple[int, int]:
    for _ in range(k % 4):
        r, c = cols - 1 - c, r
        rows, cols = cols, rows
    return r, c


def unrotate_cell(r: int, c: int, rows: int, cols: int, k: int) -> tuple[int, int]:
    rr, cc = rotated_shape(rows, cols, k)
    for _ in range((4 - k) % 4):
        r, c = cc - 1 - c, r
        rr, cc = cc, rr
    return r, c


def rotate_image(img: np.ndarray, k: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(img, k % 4))


def unrotate_overlay(overlay: np.ndarray, k: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(overlay, -(k % 4)))