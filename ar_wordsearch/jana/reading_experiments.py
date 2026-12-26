from __future__ import annotations

import glob
import os

import cv2 as cv
import numpy as np

from ..bisan import LetterReader
from ..types import Frame
from .experiments import OUT, ROOT, bilateral, gaussian_noise, print_table, salt_pepper, save_rows, time_it
from .geometry import side_lengths
from .grid_detector import GridDetector
from .label_snapshot import load_truth
from .preprocess import denoise, to_gray

SNAPSHOTS = os.path.join(ROOT, "data", "snapshots")
SHEET = os.path.join(ROOT, "data", "examples", "example_1.png")
SHEET_LETTERS = os.path.join(ROOT, "data", "examples", "grid_10x10_grid.txt")


def motion_blur(gray, length=5):
    return cv.filter2D(gray, -1, np.full((1, length), 1.0 / length, np.float32))


NOISES = {"clean": lambda g: g, "gaussian s=20": gaussian_noise, "salt-pepper 5%": salt_pepper,
          "motion blur 5": motion_blur}
FILTERS = {"none": lambda g: g,
           "gaussian 3": lambda g: denoise(g, "gaussian", 3), "gaussian 5": lambda g: denoise(g, "gaussian", 5),
           "median 3": lambda g: denoise(g, "median", 3), "median 5": lambda g: denoise(g, "median", 5),
           "bilateral 9": bilateral}


def right_letters(reader, grid, truth) -> int:
    best = 0
    for reading in reader.read_all_orientations(grid):
        letters = np.array(reading.letters())
        for k in range(4):
            turned = np.rot90(truth, k)
            if letters.shape == turned.shape:
                best = max(best, int((letters == turned).sum()))
    return best


def exp_filters_reading(reader, folder=SNAPSHOTS):
    samples = []
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        label = load_truth(path)
        gray = to_gray(cv.imread(os.path.join(folder, label["image"])))
        grid = GridDetector().detect(Frame(image=gray, index=0, timestamp=0.0))
        truth = np.array([list(row) for row in label["grid"]])
        if grid is not None and truth.size == grid.rows * grid.cols:
            samples.append((gray, grid, truth))
    rows = []
    for noise_name, add_noise in NOISES.items():
        for filter_name, use_filter in FILTERS.items():
            right = total = 0
            for gray, grid, truth in samples:
                image = use_filter(add_noise(gray))
                size = (grid.warped.shape[1], grid.warped.shape[0])
                clean, grid.warped = grid.warped, cv.warpPerspective(image, grid.H, size, flags=cv.INTER_CUBIC)
                right += right_letters(reader, grid, truth)
                grid.warped = clean
                total += truth.size
            rows.append({"noise": noise_name, "filter": filter_name, "letters_right": right / total,
                         "time_ms": time_it(lambda: use_filter(samples[0][0]), repeat=5)})
    return rows


def photo_of_sheet(sheet, height=650.0, tilt=0.0):
    h, w = sheet.shape
    t, far = np.deg2rad(tilt), 2.5 * h                            
    points = []
    for x, y in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        z = far - y * np.sin(t)
        points.append((x * far / z, y * np.cos(t) * far / z))
    dst = np.float32(points) * height / h + np.float32([640, 360])
    H = cv.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst)
    smooth = cv.GaussianBlur(sheet, (0, 0), max(0.3, 0.4 * h / height))    
    return cv.warpPerspective(smooth, H, (1280, 720), borderValue=110)


def exp_limits_reading(reader):
    sheet = to_gray(cv.imread(SHEET))
    truth = np.array([list(row) for row in open(SHEET_LETTERS, encoding="utf-8").read().split()])
    rows = []
    for test, values in (("height", range(680, 120, -40)), ("tilt", range(0, 85, 5))):
        for value in values:
            photo = photo_of_sheet(sheet, **{test: value})
            photo = gaussian_noise(photo, 4)
            grid = GridDetector().detect(Frame(image=photo, index=0, timestamp=0.0))
            cell = float(side_lengths(grid.corners).min() / 10) if grid is not None else -1.0
            right = right_letters(reader, grid, truth) / truth.size if grid is not None else 0.0
            rows.append({"test": test, "value": value, "found": grid is not None, "cell_px": cell,
                         "letters_right": right})
    return rows


def main() -> int:
    reader = LetterReader()
    for name, rows in (("limits_reading", exp_limits_reading(reader)),
                       ("filters_reading", exp_filters_reading(reader))):
        print_table(name, rows)
        save_rows(os.path.join(OUT, f"{name}.csv"), rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())