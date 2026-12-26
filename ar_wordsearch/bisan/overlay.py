from __future__ import annotations

import cv2
import numpy as np

from ..types import GridDetection, MatchStatus, WordMatch

def _bgr(r: int, g: int, b: int) -> tuple[int, int, int]:
    return (b, g, r)


PALETTE: list[tuple[int, int, int]] = [
    _bgr(231, 76, 60), _bgr(46, 134, 222), _bgr(39, 174, 96), _bgr(243, 156, 18),
    _bgr(142, 68, 173), _bgr(22, 160, 133), _bgr(232, 67, 147), _bgr(141, 110, 43),
    _bgr(0, 151, 230), _bgr(192, 57, 43),
]

LINE_ALPHA = 130
UNSURE_ALPHA = 80
THICKNESS_RATIO = 0.55

BAR_COLOR = _bgr(24, 54, 94)
NOT_FOUND_FILL = _bgr(110, 117, 128)
NOT_FOUND_BORDER = _bgr(240, 120, 110)
WHITE = (255, 255, 255)
BAR_FONT = cv2.FONT_HERSHEY_DUPLEX
BAR_WIDTH = 1280
ROW_H, CHIP_H, CHIP_PAD, CHIP_GAP = 68, 42, 10, 9
BAR_MARGIN, LABEL_W, TEXT_SCALE = 24, 196, 0.8

INFO_H, STATE_W = 56, 130
STATE_COLORS = {"SEARCH": _bgr(243, 156, 18), "LOCK": _bgr(142, 68, 173), "READ": _bgr(46, 134, 222),
                "TRACK": _bgr(39, 174, 96), "LOST": _bgr(231, 76, 60)}

def _rounded_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int,
                  radius: int, color: tuple[int, int, int]) -> None:
    cv2.rectangle(img, (x0 + radius, y0), (x1 - radius, y1), color, -1)
    cv2.rectangle(img, (x0, y0 + radius), (x1, y1 - radius), color, -1)
    for center in [(x0 + radius, y0 + radius), (x1 - radius, y0 + radius),
                   (x0 + radius, y1 - radius), (x1 - radius, y1 - radius)]:
        cv2.circle(img, center, radius, color, -1, cv2.LINE_AA)


class OverlayRenderer:
    def __init__(self):
        self._key = None
        self._canvas = None

    def render(self, grid: GridDetection, matches: list[WordMatch],
               occluded: set[tuple[int, int]] | None = None) -> np.ndarray:
        occluded = occluded or set()
        key = (grid.warped.shape[:2], grid.rows, grid.cols, frozenset(occluded),
               tuple((m.status, tuple(m.cells), m.color) for m in matches))
        if key == self._key:
            return self._canvas

        h, w = grid.warped.shape[:2]
        canvas = np.zeros((h, w, 4), np.uint8)
        cell_w, cell_h = w / grid.cols, h / grid.rows
        thickness = max(1, int(min(cell_w, cell_h) * THICKNESS_RATIO))

        for m in matches:
            if m.status == MatchStatus.NOT_FOUND or not m.cells:
                continue
            alpha = LINE_ALPHA if m.status == MatchStatus.FOUND else UNSURE_ALPHA
            start = tuple(int(round(v)) for v in grid.cell_center(*m.cells[0]))
            end = tuple(int(round(v)) for v in grid.cell_center(*m.cells[-1]))
            mask = np.zeros((h, w), np.uint8)
            cv2.line(mask, start, end, 255, thickness, cv2.LINE_AA)
            drawn = mask > 0
            canvas[drawn, :3] = m.color
            line_alpha = (mask[drawn].astype(np.uint16) * alpha // 255).astype(np.uint8)
            canvas[drawn, 3] = np.maximum(canvas[drawn, 3], line_alpha)

        for r, c in occluded:
            if 0 <= r < grid.rows and 0 <= c < grid.cols:
                canvas[round(r * cell_h):round((r + 1) * cell_h),
                       round(c * cell_w):round((c + 1) * cell_w), 3] = 0

        self._key, self._canvas = key, canvas
        return canvas

    def draw_status_bar(self, frame: np.ndarray, matches: list[WordMatch],
                        state_name: str, fps: float) -> np.ndarray:
        frame_w = frame.shape[1]
        k = frame_w / BAR_WIDTH

        words = {}
        for m in matches:
            words.setdefault(m.word, m)
        found, missing = [], []
        for word, m in words.items():
            if m.status == MatchStatus.NOT_FOUND:
                missing.append((word.upper(), NOT_FOUND_FILL))
            else:
                mark = "?" if m.status == MatchStatus.FOUND_UNSURE else ""
                found.append((word.upper() + mark, m.color))

        found_rows = self._wrap(found)
        missing_rows = self._wrap(missing)
        total = max(2, len(self._wrap(found + missing)) + 1)
        bar = np.full((round((total * ROW_H + INFO_H) * k), frame_w, 3), BAR_COLOR, np.uint8)

        label = f"FOUND {len(found)}/{len(words)}" if words else "FOUND -"
        sections = [(label, found_rows, False), ("NOT FOUND", missing_rows, True)]
        line = 0
        for title, rows, is_missing in sections:
            self._text(bar, title, BAR_MARGIN, self._row_center(line), k, TEXT_SCALE)
            for row in rows:
                for text, color, x, width in row:
                    self._chip(bar, text, color, x, self._row_center(line),
                               width, k, is_missing)
                line += 1
            line += not rows

        info_y = total * ROW_H + INFO_H // 2 - 4
        self._chip(bar, state_name, STATE_COLORS.get(state_name, NOT_FOUND_FILL),
                   BAR_MARGIN, info_y, STATE_W, k, False)
        self._text(bar, f"FPS {fps:.1f}", BAR_MARGIN + STATE_W + 20, info_y, k, TEXT_SCALE)
        return np.vstack([frame, bar])

    @staticmethod
    def _row_center(line: int) -> int:
        return 7 + line * ROW_H + ROW_H // 2

    @staticmethod
    def _wrap(items: list) -> list[list]:
        rows, x = [], 0
        for text, color in items:
            width = cv2.getTextSize(text, BAR_FONT, TEXT_SCALE, 2)[0][0] + 2 * CHIP_PAD
            if not rows or x + width > BAR_WIDTH - BAR_MARGIN:
                rows.append([])
                x = BAR_MARGIN + LABEL_W
            rows[-1].append((text, color, x, width))
            x += width + CHIP_GAP
        return rows

    @classmethod
    def _chip(cls, bar, text, color, x, cy, width, k, is_missing) -> None:
        x0, x1 = round(x * k), round((x + width) * k)
        y0, y1 = round((cy - CHIP_H / 2) * k), round((cy + CHIP_H / 2) * k)
        radius = max(2, round(9 * k))
        if is_missing:
            _rounded_rect(bar, x0, y0, x1, y1, radius, NOT_FOUND_BORDER)
            t = max(1, round(3 * k))
            x0, y0, x1, y1 = x0 + t, y0 + t, x1 - t, y1 - t
            radius = max(1, radius - t)
        _rounded_rect(bar, x0, y0, x1, y1, radius, color)
        cls._text(bar, text, x + CHIP_PAD, cy, k, TEXT_SCALE)

    @staticmethod
    def _text(bar, text, x, cy, k, scale, thickness=2) -> None:
        height = cv2.getTextSize("A", BAR_FONT, scale, thickness)[0][1]
        origin = (round(x * k), round((cy + height / 2) * k))
        cv2.putText(bar, text, origin, BAR_FONT, scale * k, WHITE,
                    max(1, round(thickness * k)), cv2.LINE_AA)