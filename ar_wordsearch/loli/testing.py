from __future__ import annotations

import cv2
import numpy as np

from ..config import Config
from ..types import (CellPrediction, Frame, GridDetection, GridReading,
                     MatchStatus, WordMatch)
from .tracker import Tracker
from ..rotation import rotated_shape, unrotate_cell

DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
PALETTE = [(0, 0, 255), (0, 200, 0), (255, 100, 0), (0, 200, 255)]
CELL = 40
BASE = np.float32([[300, 100], [900, 130], [880, 600], [280, 560]]) 


def make_truth(rows: int = 8, cols: int = 10, seed: int = 0) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    letters = [[chr(65 + int(x)) for x in rng.integers(0, 26, cols)] for _ in range(rows)]
    for i, ch in enumerate("PIXEL"):
        letters[2][3 + i] = ch
    for i, ch in enumerate("CAT"):
        letters[4 + i][1] = ch
    return letters


def make_paper(letters: list[list[str]], cell: int = CELL) -> np.ndarray:
    rows, cols = len(letters), len(letters[0])
    img = np.full((rows * cell, cols * cell, 3), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            cv2.putText(img, letters[r][c], (c * cell + 8, r * cell + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.rectangle(img, (1, 1), (cols * cell - 2, rows * cell - 2), (0, 0, 0), 3)
    return img


class MockScene:
    def __init__(self, phys_rot: int = 0, absent: tuple[int, int] | None = None,
                 period: int = 240, size: tuple[int, int] = (1280, 720)):
        self.truth = make_truth()
        self.up = make_paper(self.truth)
        self.paper = np.ascontiguousarray(np.rot90(self.up, phys_rot))
        self.rows = self.paper.shape[0] // CELL
        self.cols = self.paper.shape[1] // CELL
        self.absent, self.period, self.size = absent, period, size
        rng = np.random.default_rng(1)
        w, h = size
        self._bg = np.clip(110 + rng.normal(0, 6, (h, w, 3)), 0, 255).astype(np.uint8)

    def corners(self, i: int):
        if self.absent and self.absent[0] <= i % self.period < self.absent[1]:
            return None
        off = np.float32([4 * np.sin(i / 6), 3 * np.cos(i / 9)])
        return (BASE + off).astype(np.float32)

    def frame(self, i: int, hand: bool = False) -> Frame:
        w, h = self.size
        img = self._bg.copy()
        c = self.corners(i)
        if c is not None:
            ph, pw = self.paper.shape[:2]
            src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
            M = cv2.getPerspectiveTransform(src, c)
            warped = cv2.warpPerspective(self.paper, M, (w, h))
            mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (w, h))
            img = np.where(mask[..., None] > 0, warped, img).astype(np.uint8)
            if hand:
                cv2.rectangle(img, (790, 250), (900, 560), (120, 150, 200), -1)
        return Frame(image=img, index=i, timestamp=i / 30.0)

    def detector(self) -> "FakeDetector":
        return FakeDetector(self.corners, self.paper, self.rows, self.cols)


class FakeDetector:
    def __init__(self, corners_fn, paper: np.ndarray, rows: int, cols: int):
        self.corners_fn, self.paper, self.rows, self.cols = corners_fn, paper, rows, cols

    def detect(self, frame: Frame):
        c = self.corners_fn(frame.index)
        if c is None:
            return None
        ph, pw = self.paper.shape[:2]
        dst = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
        H = cv2.getPerspectiveTransform(c, dst)
        warped = cv2.warpPerspective(frame.image, H, (pw, ph))
        return GridDetection(corners=c.copy(), rows=self.rows, cols=self.cols, H=H,
                             H_inv=np.linalg.inv(H), warped=warped,
                             cell_size=pw / self.cols)


class FakeReader:
    def __init__(self, upright: np.ndarray, truth: list[list[str]]):
        self.up = cv2.cvtColor(upright, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.truth = truth

    def read(self, grid: GridDetection) -> GridReading:
        w = grid.warped
        w = (cv2.cvtColor(w, cv2.COLOR_BGR2GRAY) if w.ndim == 3 else w).astype(np.float32)
        letters, conf, best_k = [["X"] * grid.cols for _ in range(grid.rows)], 0.2, 0
        for k in range(4):
            turned = np.rot90(w, k)
            if turned.shape == self.up.shape and np.corrcoef(turned.ravel(), self.up.ravel())[0, 1] > 0.7:
                letters, conf, best_k = self.truth, 0.9, k
        cells = [[CellPrediction(l, conf, [(l, conf)]) for l in row] for row in letters]
        return GridReading(cells=cells, rotation_k=best_k)


class FakeSearcher:
    def search(self, reading: GridReading, words: list[str]) -> list[WordMatch]:
        L, R, C = reading.letters(), reading.rows, reading.cols
        out = []
        for w in words:
            hit = None
            for r in range(R):
                for c in range(C):
                    for dr, dc in DIRS:
                        cells = [(r + i * dr, c + i * dc) for i in range(len(w))]
                        if all(0 <= a < R and 0 <= b < C and L[a][b] == ch
                               for (a, b), ch in zip(cells, w)):
                            hit = (r, c, dr, dc, cells)
                            break
                    if hit:
                        break
                if hit:
                    break

            if hit is None:
                out.append(WordMatch(w, MatchStatus.NOT_FOUND))
                continue
            rows, cols = rotated_shape(R, C, reading.rotation_k)
            cells = [unrotate_cell(r, c, rows, cols, reading.rotation_k) for r, c in hit[4]]
            direction = (cells[1][0] - cells[0][0], cells[1][1] - cells[0][1])
            out.append(WordMatch(w, MatchStatus.FOUND, cells[0], direction, cells))
        return out


class FakeRenderer:
    def render(self, grid: GridDetection, matches, occluded=None) -> np.ndarray:
        h, w = grid.warped.shape[:2]
        canvas = np.zeros((h, w, 4), np.uint8)
        for i, m in enumerate(matches):
            if m.status is MatchStatus.NOT_FOUND or not m.cells:
                continue
            col = PALETTE[i % len(PALETTE)]
            m.color = col
            p = [tuple(int(v) for v in grid.cell_center(r, c)) for r, c in m.cells]
            cv2.line(canvas, p[0], p[-1], (*col, 160), 14, cv2.LINE_AA)
        return canvas

    def draw_status_bar(self, frame, matches, state_name, fps):
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 32), (30, 30, 30), -1)
        found = ",".join(m.word for m in matches if m.status is not MatchStatus.NOT_FOUND)
        cv2.putText(frame, f"{state_name}  FPS {fps:.0f}  found: {found}", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return frame


def build_mock_tracker(scene: MockScene, cfg: Config,
                       words=("PIXEL", "CAT", "ZEBRAS")) -> Tracker:
    return Tracker(list(words), cfg, scene.detector(),
                   FakeReader(scene.up, scene.truth), FakeSearcher(), FakeRenderer())