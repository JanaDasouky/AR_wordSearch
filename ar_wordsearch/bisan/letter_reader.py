from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from ..config import ReadingConfig
from ..rotation import rotated_shape
from ..types import CellPrediction, GridDetection, GridReading
from .orientation import choose_orientation
from .templates import (CELL_PX, LETTERS, TEMPLATE_BLURS, aspect_ratio, build_template_bank,
                        clear_edge_artifacts, clear_grid_lines, count_holes, default_fonts,
                        flatten_illumination, normalize_letter)
from .word_search import WordSearcher

FONT_WEIGHT = 1.0
CELL_PAD = CELL_PX // 5
MIN_SCORE = 0.45
SAFE_MARGIN = 0.10

ASPECT_WEIGHT = 0.0
HOLE_WEIGHT = 0.02
GRADIENT_WEIGHT = 2.0
GRADIENT_SIZE = 24

PAIR_REGIONS = {
    frozenset("OQ"): ((0.55, 1.0), (0.45, 1.0)),
    frozenset("PR"): ((0.55, 1.0), (0.35, 1.0)),
    frozenset("EF"): ((0.65, 1.0), (0.0, 1.0)),
    frozenset("DO"): ((0.0, 1.0), (0.0, 0.35)),
}
REGION_MARGIN = 0.05
PAIR_GAP = 0.15

class LetterReader:

    def __init__(self, cfg: ReadingConfig = ReadingConfig()):
        self.cfg = cfg
        self._words: list[str] = []
        self._searcher = WordSearcher(cfg)

        bank = build_template_bank(default_fonts(), cfg.letter_size)
        self._bank = bank
        self._region_cache: dict = {}
        templates = [t for ch in LETTERS for t in bank[ch]]
        self._templates = self._to_vectors(templates)
        self._template_gradients = self._to_gradients(templates)
        self._template_aspect = np.log([aspect_ratio(t) for t in templates])
        self._template_holes = np.array([count_holes(t) for t in templates])

    def set_words(self, words: list[str]) -> None:
        self._words = list(words)

    def read(self, grid: GridDetection) -> GridReading:
        return choose_orientation(self.read_all_orientations(grid),
                                  self._words, self._searcher)

    def read_all_orientations(self, grid: GridDetection) -> list[GridReading]:
        glyphs = self._extract_glyphs(grid)
        holes = np.array([count_holes(g) for g in glyphs])
        aspect = np.log([aspect_ratio(g) for g in glyphs])
        filled = glyphs.any(axis=(1, 2))
        vectors = self._to_vectors(glyphs).reshape(glyphs.shape)
        positions = np.arange(len(glyphs)).reshape(grid.rows, grid.cols)

        readings = []
        for k in range(4):
            order = np.rot90(positions, k).ravel()
            rotated = np.rot90(glyphs[order], k, axes=(1, 2))
            scores = self._match(np.rot90(vectors[order], k, axes=(1, 2)), self._to_gradients(rotated),
                                 -aspect[order] if k % 2 else aspect[order], holes[order])
            preds = self._predict(scores, filled[order])
            for glyph, pred in zip(rotated, preds):
                self._resolve_pair(glyph, pred)
            rows, cols = rotated_shape(grid.rows, grid.cols, k)
            cells = [preds[r * cols:(r + 1) * cols] for r in range(rows)]
            readings.append(GridReading(cells, rotation_k=k))
        return readings

    def _extract_glyphs(self, grid: GridDetection) -> np.ndarray:
        img = grid.warped
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (grid.cols * CELL_PX, grid.rows * CELL_PX),
                          interpolation=cv2.INTER_CUBIC)
        flat = flatten_illumination(gray)
        clear_edge_artifacts(flat, gray)
        clear_grid_lines(flat, grid.rows, grid.cols)
        page = cv2.copyMakeBorder(flat, *(CELL_PAD,) * 4,
                                  cv2.BORDER_CONSTANT, value=255)
        side = CELL_PX + 2 * CELL_PAD
        return np.stack([
            normalize_letter(page[r * CELL_PX:r * CELL_PX + side,
                                  c * CELL_PX:c * CELL_PX + side],
                             self.cfg.letter_size, CELL_PAD)
            for r in range(grid.rows) for c in range(grid.cols)])

    @staticmethod
    def _to_vectors(glyphs) -> np.ndarray:
        v = np.stack([cv2.GaussianBlur(np.float32(g), (3, 3), 0).ravel() for g in glyphs])
        v -= v.mean(axis=1, keepdims=True)
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
        return v

    @staticmethod
    def _to_gradients(glyphs) -> np.ndarray:
        rows = []
        for glyph in glyphs:
            small = cv2.resize(np.float32(glyph), (GRADIENT_SIZE, GRADIENT_SIZE), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), 2.0)
            gx = cv2.Sobel(small, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(small, cv2.CV_32F, 0, 1)
            rows.append(np.concatenate([gx.ravel(), gy.ravel()]))
        v = np.stack(rows)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)

    def _match(self, vectors: np.ndarray, gradients: np.ndarray, aspect: np.ndarray, holes: np.ndarray) -> np.ndarray:
        flat = np.ascontiguousarray(vectors.reshape(len(vectors), -1))
        ncc = flat @ self._templates.T
        edges = gradients @ self._template_gradients.T
        ncc = (ncc + GRADIENT_WEIGHT * edges) / (1 + GRADIENT_WEIGHT)
        diff = np.abs(aspect[:, None] - self._template_aspect[None, :])
        ncc -= ASPECT_WEIGHT * np.minimum(diff, 1.0)
        ncc -= HOLE_WEIGHT * np.minimum(np.abs(holes[:, None] - self._template_holes), 2)
        by_font = ncc.reshape(len(ncc), len(LETTERS), -1, len(TEMPLATE_BLURS)).max(axis=3)
        font_score = by_font.max(axis=1).mean(axis=0)
        by_font -= FONT_WEIGHT * (font_score.max() - font_score)
        return by_font.max(axis=2)

    @staticmethod
    def _predict(scores: np.ndarray, filled: np.ndarray) -> list[CellPrediction]:
        best = np.argsort(-scores, axis=1)[:, :3]
        values = np.clip(np.take_along_axis(scores, best, axis=1), 0.0, 1.0)
        margin = np.minimum((values[:, 0] - values[:, 1]) / SAFE_MARGIN, 1.0)
        confidence = values[:, 0] * (0.4 + 0.6 * margin)

        preds = []
        for ids, vals, conf, has_ink in zip(best.tolist(), values.tolist(),
                                            confidence.tolist(), filled):
            if not has_ink or vals[0] < MIN_SCORE:
                preds.append(CellPrediction("?", 0.0))
                continue
            top3 = [(LETTERS[i], v) for i, v in zip(ids, vals)]
            preds.append(CellPrediction(top3[0][0], conf, top3))
        return preds

    def _resolve_pair(self, glyph: np.ndarray, pred: CellPrediction) -> None:
        if len(pred.top3) < 2:
            return
        first, s1 = pred.top3[0]
        for i, (second, s2) in enumerate(pred.top3[1:], start=1):
            region = PAIR_REGIONS.get(frozenset((first, second)))
            if region is not None and s1 - s2 <= PAIR_GAP:
                break
        else:
            return
        (y0, y1), (x0, x1) = region
        size = self.cfg.letter_size
        window = (slice(int(y0 * size), int(y1 * size)), slice(int(x0 * size), int(x1 * size)))
        cell = self._to_vectors([glyph[window]])[0]

        def region_score(letter: str) -> float:
            key = (letter, region)
            if key not in self._region_cache:
                self._region_cache[key] = self._to_vectors(
                    [t[window] for t in self._bank[letter]])
            return float((self._region_cache[key] @ cell).max())

        if region_score(second) > region_score(first) + REGION_MARGIN:
            pred.letter = second
            pred.top3[0], pred.top3[i] = (second, s1), (first, s2)
