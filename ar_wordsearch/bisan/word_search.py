from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..config import ReadingConfig
from ..rotation import rotated_shape, unrotate_cell
from ..types import GridReading, MatchStatus, WordMatch
from .overlay import PALETTE

DIRECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 0), (1, 1), (-1, 1),
    (0, -1), (-1, 0), (-1, -1), (1, -1),
]

MAX_SCORE_GAP = 0.15


@lru_cache(maxsize=256)
def _all_paths(rows: int, cols: int, length: int) -> np.ndarray:
    paths = []
    for r in range(rows):
        for c in range(cols):
            for dr, dc in DIRECTIONS:
                end_r, end_c = r + dr * (length - 1), c + dc * (length - 1)
                if 0 <= end_r < rows and 0 <= end_c < cols:
                    paths.append([(r + dr * i) * cols + c + dc * i for i in range(length)])
    return np.array(paths, dtype=np.intp).reshape(-1, length)


class WordSearcher:
    def __init__(self, cfg: ReadingConfig = ReadingConfig()):
        self.cfg = cfg

    def search(self, reading: GridReading, words: list[str]) -> list[WordMatch]:
        results = []
        for i, word in enumerate(words):
            target = "".join(ch for ch in word.upper() if "A" <= ch <= "Z")
            matches = []
            if len(target) >= 2:
                matches = self._search_exact(reading, target) \
                    or self._search_tolerant(reading, target)
            if not matches:
                matches = [WordMatch(target, MatchStatus.NOT_FOUND)]
            for m in matches:
                m.word = word
                m.color = PALETTE[i % len(PALETTE)]
            results.extend(matches)
        return results

    def _search_exact(self, reading: GridReading, word: str) -> list[WordMatch]:
        matches, seen = [], set()
        paths, wrong = self._compare(reading, word)
        for path in paths[~wrong.any(axis=1)]:
            cells = [divmod(int(i), reading.cols) for i in path]
            if frozenset(cells) not in seen:
                seen.add(frozenset(cells))
                sure = all(reading.cells[r][c].confidence >= self.cfg.min_confidence
                           for r, c in cells)
                status = MatchStatus.FOUND if sure else MatchStatus.FOUND_UNSURE
                matches.append(self._make_match(reading, word, status, cells))
        return matches

    def _search_tolerant(self, reading: GridReading, word: str) -> list[WordMatch]:
        max_subs = min(self.cfg.tolerant_max_subs, (len(word) - 2) // 2)
        if max_subs <= 0:
            return []
        paths, wrong = self._compare(reading, word)
        subs_count = wrong.sum(axis=1)
        best, best_key = None, None
        for path in paths[(subs_count > 0) & (subs_count <= max_subs)]:
            cells = [divmod(int(i), reading.cols) for i in path]
            subs, total = 0, 0.0
            for (r, c), ch in zip(cells, word):
                cell = reading.cells[r][c]
                if cell.letter == ch:
                    total += cell.confidence
                    continue
                score = dict(cell.top3).get(ch)
                if (cell.confidence >= self.cfg.min_confidence or score is None
                        or cell.top3[0][1] - score > MAX_SCORE_GAP):
                    break
                subs += 1
                total += score
            else:
                key = (-subs, total)
                if best_key is None or key > best_key:
                    best, best_key = cells, key
        if best is None:
            return []
        return [self._make_match(reading, word, MatchStatus.FOUND_UNSURE, best)]

    @staticmethod
    def _compare(reading: GridReading, word: str) -> tuple[np.ndarray, np.ndarray]:
        paths = _all_paths(reading.rows, reading.cols, len(word))
        letters = np.array([cell.letter for row in reading.cells for cell in row])
        return paths, letters[paths] != np.array(list(word))

    @staticmethod
    def _make_match(reading: GridReading, word: str, status: MatchStatus,
                    path: list[tuple[int, int]]) -> WordMatch:
        k = reading.rotation_k
        rows, cols = rotated_shape(reading.rows, reading.cols, k)
        cells = [unrotate_cell(r, c, rows, cols, k) for r, c in path]
        direction = (cells[1][0] - cells[0][0], cells[1][1] - cells[0][1])
        return WordMatch(word, status, start=cells[0], direction=direction, cells=cells)
