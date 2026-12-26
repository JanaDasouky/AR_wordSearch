from __future__ import annotations
from collections import Counter, deque

import cv2
import numpy as np


def _as_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def blur_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(_as_gray(gray), cv2.CV_64F).var())


def is_sharp(gray: np.ndarray, threshold: float) -> bool:
    return blur_score(gray) >= threshold


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0,
                tile_grid: tuple[int, int] = (8, 8)) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid).apply(gray)

def remove_light(gray: np.ndarray, size: int = 31) -> np.ndarray:
    return cv2.divide(gray, cv2.blur(gray, (size, size)), scale=160)

class LetterVoter:
    def __init__(self, rows: int, cols: int, n_frames: int):
        self.rows, self.cols = rows, cols
        self._hist: deque[list[list[str]]] = deque(maxlen=n_frames)

    def add(self, letters: list[list[str]]) -> None:
        if len(letters) != self.rows or any(len(r) != self.cols for r in letters):
            raise ValueError("letters shape mismatch")
        self._hist.append(letters)

    @property
    def count(self) -> int:
        return len(self._hist)

    def clear(self) -> None:
        self._hist.clear()

    def _counter(self, r: int, c: int) -> Counter:
        return Counter(f[r][c] for f in self._hist)

    def result(self) -> list[list[str]]:
        if not self._hist:
            raise ValueError("no frames")
        return [[self._counter(r, c).most_common(1)[0][0] for c in range(self.cols)]
                for r in range(self.rows)]

    def agreement(self) -> list[list[float]]:
        n = len(self._hist)
        return [[self._counter(r, c).most_common(1)[0][1] / n for c in range(self.cols)]
                for r in range(self.rows)]


class CornerSmoother:

    def __init__(self, alpha: float, jump_px: float = 40.0):
        self.alpha, self.jump_px = alpha, jump_px
        self._s: np.ndarray | None = None

    def update(self, corners: np.ndarray) -> np.ndarray:
        c = np.asarray(corners, np.float32).reshape(4, 2)
        if self._s is None:
            self._s = c.copy()
        else:
            jump = float(np.max(np.linalg.norm(c - self._s, axis=1)))
            a = min(1.0, max(self.alpha, jump / self.jump_px))     
            self._s = a * c + (1.0 - a) * self._s
        return self._s.copy()

    def reset(self) -> None:
        self._s = None