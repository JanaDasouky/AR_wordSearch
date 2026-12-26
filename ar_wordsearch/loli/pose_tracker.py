from __future__ import annotations
import dataclasses

import cv2
import numpy as np

from ..config import TrackingConfig
from ..types import GridDetection
from .quality import CornerSmoother


class PoseTracker:
    def __init__(self, cfg: TrackingConfig):
        self.cfg = cfg
        self._smoother = CornerSmoother(cfg.ema_alpha, cfg.ema_jump_px)
        self._lk = dict(winSize=(21, 21), maxLevel=3,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.reset()

    def reset(self) -> None:
        self.grid: GridDetection | None = None
        self.template: GridDetection | None = None
        self._raw: np.ndarray | None = None
        self._prev: np.ndarray | None = None
        self._pts: np.ndarray | None = None
        self._smoother.reset()
        self.reproj_error = 0.0
        self.n_points = 0
        self.fail_count = 0

    @property
    def points(self) -> np.ndarray | None:
        return None if self._pts is None else self._pts.reshape(-1, 2)

    def start(self, image: np.ndarray, gray: np.ndarray, grid: GridDetection) -> None:
        self.reset()
        self.template = grid
        self._raw = grid.corners.astype(np.float32).reshape(4, 2).copy()
        self.grid = self._build_grid(image, self._smoother.update(self._raw))
        self._prev = gray
        self._pts = self._seed(gray, None)
        self.n_points = 0 if self._pts is None else len(self._pts)

    def correct(self, corners: np.ndarray) -> None:
        self._raw = corners.astype(np.float32).reshape(4, 2).copy()
        
    def update(self, image: np.ndarray, gray: np.ndarray,
               occ_mask_warped: np.ndarray | None = None) -> bool:
        cfg = self.cfg
        if self.grid is None:
            return False

        if self._pts is None or len(self._pts) < cfg.min_inliers:
            self._pts = self._seed(self._prev, occ_mask_warped)
            if self._pts is None or len(self._pts) < cfg.min_inliers:
                return self._fail()

        p0 = self._pts
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self._prev, gray, p0, None, **self._lk)
        if p1 is None:
            return self._fail()
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev, p1, None, **self._lk)
        fb = np.linalg.norm((back - p0).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < cfg.fb_thresh)

        a = p0.reshape(-1, 2)[good]
        b = p1.reshape(-1, 2)[good]
        if len(a) < cfg.min_inliers:
            return self._fail()

        H_step, inl = cv2.findHomography(a, b, cv2.RANSAC, cfg.ransac_thresh)
        if H_step is None or inl is None:
            return self._fail()
        inl = inl.ravel().astype(bool)
        if int(inl.sum()) < cfg.min_inliers:
            return self._fail()

        proj = cv2.perspectiveTransform(a[inl].reshape(-1, 1, 2), H_step).reshape(-1, 2)
        err = float(np.linalg.norm(proj - b[inl], axis=1).mean())
        new_raw = cv2.perspectiveTransform(
            self._raw.reshape(-1, 1, 2), H_step).reshape(4, 2).astype(np.float32)

        if err > cfg.max_reproj_error or not self._valid_quad(new_raw):
            self.reproj_error = err
            return self._fail()

        self._raw = new_raw
        self._prev = gray
        self._pts = b[inl].reshape(-1, 1, 2).astype(np.float32)
        self.grid = self._build_grid(image, self._smoother.update(new_raw))
        if len(self._pts) < cfg.min_tracked_points:
            fresh = self._seed(gray, occ_mask_warped)
            if fresh is not None and len(fresh) > len(self._pts):
                self._pts = fresh
        self.n_points = len(self._pts)
        self.reproj_error = err
        self.fail_count = 0
        return True

    def _fail(self) -> bool:
        self.fail_count += 1
        return False

    def _valid_quad(self, q: np.ndarray) -> bool:
        q32 = q.reshape(-1, 1, 2).astype(np.float32)
        if not cv2.isContourConvex(q32):
            return False
        prev = cv2.contourArea(self._raw.reshape(-1, 1, 2).astype(np.float32))
        if prev <= 0:
            return False
        return 0.5 < cv2.contourArea(q32) / prev < 2.0

    def _seed(self, gray: np.ndarray, occ_mask_warped: np.ndarray | None):
        mask = np.zeros(gray.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, self._raw.astype(np.int32), 255)
        mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
        if occ_mask_warped is not None and occ_mask_warped.any():
            occ = cv2.warpPerspective(occ_mask_warped, self.grid.H_inv,
                                      (gray.shape[1], gray.shape[0]),
                                      flags=cv2.INTER_NEAREST)
            mask[occ > 0] = 0
        return cv2.goodFeaturesToTrack(gray, maxCorners=self.cfg.max_features,
                                       qualityLevel=0.01, minDistance=7,
                                       blockSize=7, mask=mask)

    def _build_grid(self, image: np.ndarray, corners: np.ndarray) -> GridDetection:
        t = self.template
        hh, ww = t.warped.shape[:2]
        dst = np.float32([[0, 0], [ww, 0], [ww, hh], [0, hh]])
        H = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
        src = image if t.warped.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        warped = cv2.warpPerspective(src, H, (ww, hh), flags=cv2.INTER_CUBIC)
        return dataclasses.replace(t, corners=corners.astype(np.float32).copy(),
                                   H=H, H_inv=np.linalg.inv(H), warped=warped)