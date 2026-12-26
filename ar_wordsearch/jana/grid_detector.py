from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import DetectionConfig
from ..types import Frame, GridDetection
from .geometry import (COUNT_SIZE, build_detection, count_rows_cols, counts_agree, draw_cells, order_corners,
                       refine_corners, reject_reason, warp_grid,count_cells,inked_cells)
from .preprocess import preprocess, to_gray
from .select_grid import choose_grid, draw_choice
from .candidates import draw_candidates, find_candidates, to_full_res
from .side_lines import (MIN_LINES_STRENGTH, MIN_VISIBLE, best_quads, find_lines, outer_rows_ok, picture_box,
                         refine_sides, side_on_border, split_contours, visible_part)

RETRY_WIDTH = 960        

class GridDetector:

    def __init__(self, cfg: DetectionConfig = DetectionConfig()):
        self.cfg = cfg
        self.params = [
            dict(name="block_size", value=25, step=2, min=3, max=101, odd=True),   # keys + / -
            dict(name="C", value=10, step=1, min=0, max=40),                       # keys * / /
            dict(name="close_size", value=3, step=2, min=1, max=11, odd=True),     # keys 8 / 2
        ]
        self.debug = {}                    
        self.candidates = []                   
        self.scale = 1.0                 
        self.grid = None                     
        self.letters = 0                     
        self.corners = None                     
        self.rows = None                      
        self.reason = "no grid"               
        self.timer = None                   
        self.make_debug = True         
        self.cols = None
        self.repaired = False               

    def _start(self, name: str) -> None:
        if self.timer is not None:                
            self.timer.start(name)

    def _stop(self, name: str) -> None:
        if self.timer is not None:
            self.timer.stop(name)

    def value(self, name: str):
        return next(p["value"] for p in self.params if p["name"] == name)

    def detect_from_lines(self, gray, binary):
        box = picture_box(gray)
        letters, strokes = split_contours(binary)
        if box is None or len(strokes) == 0:
            return None
        normals, offsets = find_lines(binary.shape, strokes, [v * self.scale for v in box])
        points = np.concatenate(strokes).reshape(-1, 2).astype(np.float32)
        for letters_in, quad in best_quads(normals, offsets, letters):
            quad = refine_sides(quad, points)
            if quad is None:
                continue
            corners = to_full_res(order_corners(quad), self.scale)
            if side_on_border(corners, box):
                continue
            warped, _, _ = warp_grid(gray, corners, COUNT_SIZE, COUNT_SIZE)
            rows, cols, strength = count_rows_cols(warped, self.cfg.min_rows, self.cfg.max_rows)
            if (strength >= MIN_LINES_STRENGTH and counts_agree(rows, cols, strength, letters_in)
                                    and visible_part(corners, rows, cols, box) >= MIN_VISIBLE
                    and outer_rows_ok(gray, corners, rows, cols)):
                return corners, rows, cols, strength, letters_in
        return None

    def count_outer(self, gray):
        for cand in self.candidates:
            if cand.index != self.grid.parent:
                continue
            corners = refine_corners(gray, to_full_res(order_corners(cand.quad), self.scale))
            warped, _, _ = warp_grid(gray, corners, COUNT_SIZE, COUNT_SIZE)
            rows, cols, strength = count_rows_cols(warped, self.cfg.min_rows, self.cfg.max_rows)
            letters = inked_cells(warped, rows, cols)
            if counts_agree(rows, cols, strength, letters):
                return corners, rows, cols, strength, letters, warped
        return None
    
    def detect(self, frame: Frame) -> Optional[GridDetection]:
        if frame.gray is None:                  
            frame.gray = to_gray(frame.image)
        grid = self.detect_at(frame, self.cfg.detect_width)
        if grid is None:
            grid = self.detect_at(frame, RETRY_WIDTH)
        return grid

    def detect_at(self, frame: Frame, width: int) -> Optional[GridDetection]:
        self._start("d4_pre")
        pre = preprocess(frame.gray, width=width, block_size=int(self.value("block_size")),
                         c=self.value("C"), close_size=int(self.value("close_size")))
        self.scale = pre["scale"]
        self._stop("d4_pre")

        self._start("d5_cand")
        self.candidates, contours = find_candidates(pre["binary"], min_area_ratio=self.cfg.min_grid_area_ratio)
        self._stop("d5_cand")

        self._start("d6_choose")
        self.grid, self.letters, table = choose_grid(self.candidates, contours,
                                                     self.cfg.min_rows, self.cfg.max_rows)
        self._stop("d6_choose")

        corners_small = None
        self.corners = None
        if self.grid is not None:
            corners_small = order_corners(self.grid.quad)
            self.corners = to_full_res(corners_small, self.scale)

        self.debug = {}
        if self.make_debug:
            chosen = f"4 chosen grid: {self.letters} letters" if self.grid is not None else "4 chosen grid: none"
            self.debug["binary"] = ("2 binary", pre["binary"])
            self.debug["candidates"] = (f"3 candidates: {len(self.candidates)}",
                                        draw_candidates(pre["small"], contours, self.candidates))
            self.debug["chosen"] = (chosen, draw_choice(pre["small"], table, self.grid, corners_small))

        self.rows = self.cols = None
        strength = 0.0
        tile = None
        self._start("d8_count")
        if self.corners is not None:
            self.corners = refine_corners(frame.gray, self.corners)
            warped, _, _ = warp_grid(frame.gray, self.corners, COUNT_SIZE, COUNT_SIZE)
            rows, cols, strength, self.letters = count_cells(warped, self.letters, self.cfg.min_rows, self.cfg.max_rows)
            ok = counts_agree(rows, cols, strength, self.letters)
            outer = self.count_outer(frame.gray)
            if outer is not None and (not ok or outer[1] * outer[2] > rows * cols):
                self.corners, rows, cols, strength, self.letters, warped = outer
                ok = True
            if ok:
                self.rows, self.cols = rows, cols
            if self.make_debug:
                tile = draw_cells(warped, rows, cols, ok)
            title = f"5 cells: {rows}x{cols}  peak {strength:.1f}"
        self._stop("d8_count")

        self.repaired = False
        if self.rows is None:
            self._start("d9_lines")
            found = self.detect_from_lines(frame.gray, pre["binary"])
            self._stop("d9_lines")
            if found is not None:
                self.corners, self.rows, self.cols, strength, self.letters = found
                self.repaired = True
                if self.make_debug:
                    warped, _, _ = warp_grid(frame.gray, self.corners, COUNT_SIZE, COUNT_SIZE)
                    tile = draw_cells(warped, self.rows, self.cols, True)
                title = f"5 cells (side lines): {self.rows}x{self.cols}  peak {strength:.1f}"

        self.reason = reject_reason(self.corners, self.rows, self.cols, frame.gray.shape,
                                    check_edge=not self.repaired, box=picture_box(frame.gray))
        if tile is not None:
            self.debug["cells"] = (title + ("  OK" if self.reason is None else "  REJECTED"), tile)
        if self.reason is not None:
            return None

        self._start("d10_build")
        grid = build_detection(frame.gray, self.corners, self.rows, self.cols, self.cfg.warp_cell_px,
                               strength, self.letters)
        self._stop("d10_build")

        return grid