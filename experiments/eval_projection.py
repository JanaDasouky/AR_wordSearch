import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from ar_wordsearch.app import build_pipeline, load_words
from ar_wordsearch.config import Config
from ar_wordsearch.jana import GridDetector, VideoSource
from ar_wordsearch.types import State


def projected_corners(grid):
    h, w = grid.warped.shape[:2]
    flat = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2) - 0.5
    return cv2.perspectiveTransform(flat, grid.H_inv).reshape(4, 2)


def corner_error(projected, reference):
    return min(float(np.linalg.norm(np.roll(reference, k, axis=0) - projected, axis=1).mean()) for k in range(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--words", required=True)
    ap.add_argument("--out", default="data/results/projection.csv")
    a = ap.parse_args()

    tracker = build_pipeline(load_words(a.words), Config())
    reference = GridDetector()               
    reference.make_debug = False
    rows = []
    for frame in VideoSource(a.source):
        _, out = tracker.process(frame)
        if out.state is not State.TRACK:
            continue
        found = reference.detect(frame)
        if found is None or {found.rows, found.cols} != {out.grid.rows, out.grid.cols}:
            continue                             
        error = corner_error(projected_corners(out.grid), found.corners)
        side = np.linalg.norm(found.corners[1] - found.corners[0]) / found.cols
        rows.append({"frame": frame.index, "error_px": round(error, 3), "error_in_cells": round(error / side, 4)})

    if not rows:
        raise SystemExit("No TRACK frame to measure")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    errors = np.array([r["error_px"] for r in rows])
    cells = np.array([r["error_in_cells"] for r in rows])
    print(f"frames {len(rows)} | median {np.median(errors):.2f} px | 95% {np.percentile(errors, 95):.2f} px | "
          f"max {errors.max():.2f} px | median {np.median(cells):.1%} of a cell")
    print("Saved in", a.out)


if __name__ == "__main__":
    main()