from __future__ import annotations

import cv2 as cv
import numpy as np

from .lab_utils import draw_points, fit_tile, mosaic, param_lines

TILE = (480, 270)                     
BAR = 30                               
GREEN, RED, WHITE, GRAY = (0, 255, 0), (80, 80, 255), (255, 255, 255), (150, 150, 150)
STEPS = [("binary", "2 binary"), ("candidates", "3 candidates"), ("chosen", "4 chosen grid"), ("cells", "5 cells")]


def draw_grid(view, corners):
    corners = np.float32(corners).reshape(-1, 2)
    cv.polylines(view, [np.int32(np.round(corners))], True, GREEN, 4, cv.LINE_AA)
    view = draw_points(view, corners, radius=10, color=(0, 0, 255), thickness=-1)
    for name, (x, y) in zip(("TL", "TR", "BR", "BL"), corners):
        cv.putText(view, name, (int(x) + 12, int(y) - 12), cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv.LINE_AA)
    return view


def panel(image, title, color=WHITE):
    width, height = TILE
    if image is None:                                   
        body = np.zeros((height, width, 3), np.uint8)
        cv.putText(body, "no image", (width // 2 - 45, height // 2), cv.FONT_HERSHEY_SIMPLEX, 0.6, GRAY, 1, cv.LINE_AA)
    else:
        body = fit_tile(image, TILE)
    bar = np.full((BAR, width, 3), 50, np.uint8)
    cv.putText(bar, title, (10, 21), cv.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv.LINE_AA)
    out = np.vstack([bar, body])                           
    cv.rectangle(out, (0, 0), (width - 1, height + BAR - 1), (90, 90, 90), 1)
    return out


def write_lines(image, lines, x, color):
    for i, text in enumerate(lines):
        cv.putText(image, text, (x, 28 + 21 * i), cv.FONT_HERSHEY_SIMPLEX, 0.47, color, 1, cv.LINE_AA)


def numbers_image(detector, timer):
    image = np.zeros((TILE[1], TILE[0], 3), np.uint8)
    if timer is not None:
        names = [name for name in timer.recent if name not in ("loop_ms", "frame_ms")]
        write_lines(image, names[:11], 15, WHITE)
        write_lines(image, [f"{timer.recent_median(name):.2f} ms" for name in names[:11]], 130, WHITE)
    write_lines(image, param_lines(detector.params), 265, (0, 255, 200))
    return image


def build_debug_view(frame, grid, detector, timer=None):
    if grid is not None:
        shown = draw_grid(frame.image.copy(), grid.corners)
        how = "side lines" if detector.repaired else "closed frame"
        first = panel(shown, f"1 FOUND {grid.rows}x{grid.cols}  conf {grid.confidence:.2f}  ({how})", GREEN)
    else:
        first = panel(frame.image, f"1 NOT FOUND: {detector.reason}", RED)

    panels = [first]
    for name, default_title in STEPS:
        title, image = detector.debug.get(name, (default_title, None))
        panels.append(panel(image, title))
    fps = f"6 times and values   FPS {timer.fps:.1f}" if timer is not None else "6 values"
    panels.append(panel(numbers_image(detector, timer), fps))
    return mosaic(panels, cols=3)