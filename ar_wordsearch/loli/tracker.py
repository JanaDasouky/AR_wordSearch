from __future__ import annotations
import dataclasses
import time

import cv2
import numpy as np

from ..config import Config
from ..interfaces import (GridDetectorProtocol, LetterReaderProtocol,
                          OverlayRendererProtocol, WordSearcherProtocol)
from ..types import (CellPrediction, Frame, GridDetection, GridReading,
                     MatchStatus, State, TrackerOutput)
from .occlusion import cells_to_mask, occluded_cells
from .pose_tracker import PoseTracker
from .projection import project_overlay
from .state_machine import StateMachine
from ..rotation import rotated_shape
from .quality import LetterVoter, blur_score, remove_light

class Tracker:
    def __init__(self, words: list[str], cfg: Config,
                 detector: GridDetectorProtocol, reader: LetterReaderProtocol,
                 searcher: WordSearcherProtocol, renderer: OverlayRendererProtocol):
        self.words = [w.strip().upper() for w in words if w.strip()]
        self.cfg = cfg
        self.t = cfg.tracking
        self.detector, self.reader = detector, reader
        self.searcher, self.renderer = searcher, renderer
        self.fsm = StateMachine()
        self.pose = PoseTracker(self.t)
        self.stats = dict(frames=0, detect_calls=0, blur_skipped=0,
                                    occ_skipped=0, replacements=0, rereads=0)
        self._fps = 0.0
        self._last_t: float | None = None
        self._reset_session()

    @property
    def detect_ratio(self) -> float:
        return self.stats["detect_calls"] / max(1, self.stats["frames"])

    def reset(self) -> None:
        self.fsm.reset()
        self._reset_session()

    def process(self, frame: Frame) -> tuple[np.ndarray, TrackerOutput]:
        now = time.perf_counter()
        if self._last_t is not None and now > self._last_t:
            inst = 1.0 / (now - self._last_t)
            self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
        self._last_t = now
        self.stats["frames"] += 1
        self.fsm.tick()

        gray = frame.gray if frame.gray is not None else cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        gray_t = remove_light(gray) if self.t.remove_light else gray

        {State.SEARCH: self._search, State.LOCK: self._lock, State.READ: self._read,
         State.TRACK: self._track, State.LOST: self._lost}[self.fsm.state](frame, gray_t)

        return self._compose(frame), self._output()

    def _search(self, frame: Frame, gray: np.ndarray) -> None:
        grid = self._detect(frame)
        if grid is None:
            return
        self.grid = grid
        self._lock_prev = grid.corners.copy()
        self._lock_count = 1
        self.fsm.go(State.LOCK)

    def _lock(self, frame: Frame, gray: np.ndarray) -> None:
        grid = self._detect(frame)
        if grid is None:
            self._to_search()
            return
        diag = float(np.linalg.norm(grid.corners[0] - grid.corners[2]))
        shift = float(np.mean(np.linalg.norm(grid.corners - self._lock_prev, axis=1)))
        self._lock_prev = grid.corners.copy()
        self.grid = grid
        self._lock_count = self._lock_count + 1 if shift <= self.t.lock_tol_frac * diag else 1
        if self._lock_count >= self.t.lock_frames:
            self.pose.start(frame.image, gray, grid)
            self.grid = self.pose.grid
            self._ref_gray = self._gray(self.grid.warped).copy()
            self.fsm.go(State.READ)

    def _read(self, frame: Frame, gray: np.ndarray) -> None:
        if self.fsm.frames_in_state > self.t.read_timeout:
            self._to_search()
            return
        if not self._track_step(frame, gray):
            if self._fail >= self.t.max_fail_frames:
                self._to_search()
            return

        self._blur = blur_score(self._gray(self.grid.warped))
        self._best_blur = max(self._best_blur, self._blur)
        if self._blur < max(self.t.blur_var_threshold, self.t.blur_best_frac * self._best_blur):
            self.stats["blur_skipped"] += 1
            return
        if self._occ_frac > self.t.read_max_occlusion:
            self.stats["occ_skipped"] += 1
            return

        reading = self.reader.read(self.grid)        
        if self.voter is None or reading.rotation_k != self.k:
            self.k = reading.rotation_k                
            self.voter = LetterVoter(reading.rows, reading.cols, self.t.vote_frames)
            self._readings = []
        self.voter.add(reading.letters())
        self._readings.append(reading)

        if self.voter.count >= self.t.vote_frames:
            self._finalize()

    def _track(self, frame: Frame, gray: np.ndarray) -> None:
        if not self._track_step(frame, gray):
            if self._fail >= self.t.max_fail_frames:
                self.fsm.go(State.LOST)
            return
        self._occ_bad = self._occ_bad + 1 if self._occ_frac > self.t.replace_frac else 0
        if self._occ_bad >= self.t.replace_frames:
            self.stats["replacements"] += 1
            self.fsm.go(State.LOST)
            return
        self._read_again()

    def _read_again(self) -> None:
        self._since_read += 1
        sure = [m.word for m in self.matches if m.status is MatchStatus.FOUND]
        if self._since_read < self._read_wait or all(w in sure for w in self.words):
            return
        self._blur = blur_score(self._gray(self.grid.warped))
        self._best_blur = max(self._best_blur, self._blur)
        if self._blur < max(self.t.blur_var_threshold, self.t.blur_best_frac * self._best_blur):
            return                                      

        self._since_read = 0
        self.stats["rereads"] += 1
        reading = self.reader.read(self.grid)
        if reading.letters() == self._last_letters:      
            again = self._last_again
        else:
            again = self.searcher.search(reading, self.words)
        self._last_letters = reading.letters()
        matches, changed, soon = [], False, False
        for word in dict.fromkeys(self.words):           
            old = [m for m in self.matches if m.word == word]
            new = [m for m in again if m.word == word]
            if old[0].status is MatchStatus.NOT_FOUND and new[0].status is not MatchStatus.NOT_FOUND:
                soon = True                              
            if self._is_better(old[0], new[0]):
                old, changed = new, True
                self._update_reference(new)
            matches.extend(old)
        self._last_again = again

        if changed:
            self.matches = matches
            self.overlay = self.renderer.render(self.grid, matches, None)
        if soon:
            self._read_wait = self.t.reread_frames
        else:                                            
            self._read_wait = min(2 * self._read_wait, self.t.reread_max_frames)

    def _update_reference(self, matches) -> None:
        now = self._gray(self.grid.warped)
        light = np.percentile(self._ref_gray, 90) / max(np.percentile(now, 90), 1.0)
        now = np.clip(now * light, 0, 255).astype(np.uint8)        
        h, w = now.shape[0] // self.grid.rows, now.shape[1] // self.grid.cols
        for m in matches:
            for r, c in m.cells:
                self._ref_gray[r * h:(r + 1) * h, c * w:(c + 1) * w] = now[r * h:(r + 1) * h, c * w:(c + 1) * w]

    def _is_better(self, old, new) -> bool:
        if old.status is MatchStatus.FOUND or new.status is MatchStatus.NOT_FOUND:
            return False
        if new.status is MatchStatus.FOUND:
            return True
        seen = any(m.word == new.word and m.cells == new.cells for m in self._last_again)
        return old.status is MatchStatus.NOT_FOUND and seen

    def _lost(self, frame: Frame, gray: np.ndarray) -> None:
        self._to_search()

    def _detect(self, frame: Frame) -> GridDetection | None:
        self.stats["detect_calls"] += 1
        return self.detector.detect(frame)

    def _to_search(self) -> None:
        self._reset_session()
        self.fsm.go(State.SEARCH)

    def _track_step(self, frame: Frame, gray: np.ndarray) -> bool:
        if not self.pose.update(frame.image, gray, self._occ_mask):
            self._fail += 1
            return False
        self._fail = 0
        self.grid = self.pose.grid
        self._update_occlusion()
        self._since_check += 1
        if self._since_check >= self.t.recheck_frames:
            self._since_check = 0
            if not self._recheck(frame):
                self._fail = self.t.max_fail_frames       
                return False
        return True

    def _recheck(self, frame: Frame) -> bool:
        found = self._detect(frame)
        if found is None:                              
            return True
        rows, cols = self.grid.rows, self.grid.cols
        best, best_dist, best_k = None, None, 0
        for k in range(4):                               
            corners = np.roll(found.corners, -k, axis=0)
            dist = float(np.linalg.norm(corners - self.grid.corners, axis=1).max())
            if best is None or dist < best_dist:
                best, best_dist, best_k = corners, dist, k
        same_size = (found.rows, found.cols) == rotated_shape(rows, cols, best_k)
        cell = float(np.linalg.norm(best[1] - best[0])) / cols
        if not same_size or best_dist > self.t.max_drift_cells * cell:
            return False
        self.pose.correct(best)
        return True

    def _update_occlusion(self) -> None:
        if self._ref_gray is None:
            return
        cells = occluded_cells(self._gray(self.grid.warped), self._ref_gray, self.grid,
                               self.t.occ_diff_thresh, self.t.occ_cell_frac)
        self._occ = cells
        self._occ_mask = cells_to_mask(cells, self.grid) if cells else None
        self._occ_frac = len(cells) / (self.grid.rows * self.grid.cols)

    def _finalize(self) -> None:
        letters, agree = self.voter.result(), self.voter.agreement()
        cells = []
        for r in range(self.voter.rows):
            row = []
            for c in range(self.voter.cols):
                same = [x.cells[r][c] for x in self._readings if x.cells[r][c].letter == letters[r][c]]
                best = max(same, key=lambda cell: cell.confidence)      
                row.append(CellPrediction(letters[r][c], float(agree[r][c] * best.confidence), best.top3))
            cells.append(row)
        reading = GridReading(cells=cells, rotation_k=self.k)
        matches = self.searcher.search(reading, self.words)            

        if all(m.status is MatchStatus.NOT_FOUND for m in matches) \
                and self._rot_retries < self.t.max_rotation_retries:
            self._rot_retries += 1
            self.k, self.voter = None, None
            return

        self.matches = matches
        self.overlay = self.renderer.render(self.grid, matches, None)
        self.fsm.go(State.TRACK)

    @staticmethod
    def _gray(img: np.ndarray) -> np.ndarray:
        return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def _reset_session(self) -> None:
        self.pose.reset()
        self.grid: GridDetection | None = None
        self.matches: list = []
        self.overlay: np.ndarray | None = None
        self.k: int | None = None
        self.voter: LetterVoter | None = None
        self._readings: list[GridReading] = []
        self._rot_retries = 0
        self._lock_prev = None
        self._lock_count = 0
        self._ref_gray: np.ndarray | None = None
        self._occ: set[tuple[int, int]] = set()
        self._occ_mask: np.ndarray | None = None
        self._occ_frac = 0.0
        self._occ_bad = 0
        self._fail = 0
        self._blur = 0.0
        self._best_blur = 0.0
        self._since_check = 0
        self._since_read = 0
        self._read_wait = self.t.reread_frames
        self._last_again: list = []
        self._last_letters: list = []

    def _compose(self, frame: Frame) -> np.ndarray:
        state = self.fsm.state
        if state is State.TRACK and self.overlay is not None and self.grid is not None:
            img = project_overlay(frame.image, self.overlay, self.grid.H_inv,
                                  0, self._occ_mask)
        else:
            img = frame.image.copy()
            if state in (State.LOCK, State.READ) and self.grid is not None:
                cv2.polylines(img, [self.grid.corners.astype(np.int32)], True, (0, 255, 255), 2)
        img = self.renderer.draw_status_bar(img, self.matches, state.name, self._fps)
        if self.cfg.debug:
            self._draw_debug(img)
        return img

    def _draw_debug(self, img: np.ndarray) -> None:
        if self.grid is not None:
            cv2.polylines(img, [self.grid.corners.astype(np.int32)], True, (0, 255, 255), 2)
            for r, c in self._occ:
                x, y = self.grid.cell_center_in_frame(r, c)
                cv2.circle(img, (int(x), int(y)), 6, (0, 0, 255), -1)
        pts = self.pose.points
        if pts is not None:
            for x, y in pts[:300]:
                cv2.circle(img, (int(x), int(y)), 2, (0, 255, 0), -1)
        lines = [f"state={self.fsm.state.name}  k={self.k}",
                 f"blur={self._blur:.0f} (thr {self.t.blur_var_threshold:.0f})",
                 f"pts={self.pose.n_points}  reproj={self.pose.reproj_error:.2f}px",
                 f"occ={self._occ_frac:.0%}  detect_ratio={self.detect_ratio:.1%}"]
        for i, s in enumerate(lines):
            cv2.putText(img, s, (10, 60 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 0), 1, cv2.LINE_AA)

    def _output(self) -> TrackerOutput:
        return TrackerOutput(state=self.fsm.state, grid=self.grid,
                             matches=list(self.matches),
                             occluded_cells=set(self._occ),
                             reprojection_error=self.pose.reproj_error,
                             fps=self._fps)