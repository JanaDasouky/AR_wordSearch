import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from ar_wordsearch.config import Config, TrackingConfig
from ar_wordsearch.types import CellPrediction, Frame, GridDetection, GridReading, State
from ar_wordsearch.loli.testing import FakeRenderer, FakeSearcher
from ar_wordsearch.loli.tracker import Tracker

CELL = 40


def read_frames(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield Frame(image=img, index=i, timestamp=i / fps)
        i += 1
    cap.release()

def pick_corners(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, 1200 / w, 800 / h)
    disp = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img.copy()
    pts: list[tuple[float, float]] = []
    win = "Click TL, TR, BR, BL of the grid frame (q = quit)"

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / s, y / s))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while len(pts) < 4:
        view = disp.copy()
        for j, (x, y) in enumerate(pts):
            p = (int(x * s), int(y * s))
            cv2.circle(view, p, 5, (0, 0, 255), -1)
            cv2.putText(view, ["TL", "TR", "BR", "BL"][j], (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(win, view)
        if cv2.waitKey(20) & 0xFF == ord("q"):
            raise SystemExit("cancelled")
    cv2.destroyWindow(win)
    return np.float32(pts)


class ManualDetector:
    def __init__(self, corners: np.ndarray, rows: int, cols: int, active_frames: int = 8):
        self.corners, self.rows, self.cols = corners, rows, cols
        self.active_frames = active_frames

    def detect(self, frame: Frame):
        if frame.index >= self.active_frames:
            return None
        W, Hh = self.cols * CELL, self.rows * CELL
        dst = np.float32([[0, 0], [W, 0], [W, Hh], [0, Hh]])
        H = cv2.getPerspectiveTransform(self.corners, dst)
        warped = cv2.warpPerspective(frame.image, H, (W, Hh))
        return GridDetection(corners=self.corners.copy(), rows=self.rows, cols=self.cols,
                             H=H, H_inv=np.linalg.inv(H), warped=warped, cell_size=float(CELL))


class TruthReader:
    def __init__(self, truth: list[list[str]]):
        self.truth = truth

    def read(self, grid: GridDetection) -> GridReading:
        t = self.truth
        if (grid.rows, grid.cols) != (len(t), len(t[0])):
            t = np.rot90(np.array(t)).tolist()
        cells = [[CellPrediction(l, 0.9, [(l, 0.9)]) for l in row] for row in t]
        return GridReading(cells=cells)


def load_grid(path: str) -> list[list[str]]:
    rows = [list("".join(line.split()).upper())
            for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len({len(r) for r in rows}) != 1:
        raise SystemExit("grid.txt: all rows must have the same length")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--words", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--blur-thr", type=float, default=30.0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--save-video", default="")
    ap.add_argument("--out", default="data/results/looli/eval.json")
    a = ap.parse_args()

    words = [w.strip().upper() for w in Path(a.words).read_text(encoding="utf-8-sig").splitlines() if w.strip()]
    truth = load_grid(a.grid)
    rows, cols = len(truth), len(truth[0])

    first = next(read_frames(a.source), None)
    if first is None:
        raise SystemExit("empty video")
    corners = pick_corners(first.image)

    cfg = Config(debug=a.debug, tracking=TrackingConfig(blur_var_threshold=a.blur_thr))
    tracker = Tracker(words, cfg, ManualDetector(corners, rows, cols),
                      TruthReader(truth), FakeSearcher(), FakeRenderer())

    states, errs, times = Counter(), [], []
    writer = None
    for n, frame in enumerate(read_frames(a.source)):
        if a.max_frames and n >= a.max_frames:
            break
        t0 = time.perf_counter()
        img, out = tracker.process(frame)
        times.append(time.perf_counter() - t0)
        states[out.state.name] += 1
        if out.state is State.TRACK:
            errs.append(out.reprojection_error)
        if a.save_video:
            if writer is None:
                Path(a.save_video).parent.mkdir(parents=True, exist_ok=True)
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
            writer.write(img)

        if a.show:
            h, w = img.shape[:2]

            scale = min(1.0, 900 / w, 600 / h)

            display = cv2.resize(
                img,
                (int(w * scale), int(h * scale))
            )

            cv2.imshow("eval", display)

            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    if writer:
        writer.release()

    fps = sorted(1 / t for t in times if t > 0)
    res = dict(frames=len(times), detect_ratio=round(tracker.detect_ratio, 4),
               states=dict(states),
               median_fps=round(statistics.median(fps), 1),
               p5_fps=round(fps[int(0.05 * len(fps))], 1),
               mean_reproj_error=round(statistics.fmean(errs), 3) if errs else None,
               words_found=[m.word for m in tracker.matches if m.cells],
               **{k: v for k, v in tracker.stats.items() if k != "frames"})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()