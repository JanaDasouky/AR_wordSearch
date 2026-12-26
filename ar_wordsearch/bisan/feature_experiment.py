"""أثر الميزة الثانية على صور الكاميرا الحقيقية (data/snapshots).
"""
import csv
import glob
import os

import cv2
import numpy as np

from ..jana import GridDetector
from ..jana.label_snapshot import load_truth
from ..jana.reading_experiments import SNAPSHOTS, right_letters
from ..types import Frame
from . import letter_reader
from .experiments import RESULTS
from .letter_reader import LetterReader

# الاسم، وزن الحواف، وزن نسبة الأبعاد، وزن الثقوب
TESTS = [("NCC only", 0, 0, 0), ("NCC + aspect ratio", 0, 0.08, 0), ("NCC + holes", 0, 0, 0.04),
         ("NCC + gradient", 2, 0, 0), ("NCC + gradient + holes", 2, 0, 0.02)]


def load_samples() -> list:
    samples = []
    for path in sorted(glob.glob(os.path.join(SNAPSHOTS, "*.json"))):
        label = load_truth(path)
        image = cv2.imread(os.path.join(SNAPSHOTS, label["image"]))
        grid = GridDetector().detect(Frame(image=image, index=0, timestamp=0.0))
        truth = np.array([list(row) for row in label["grid"]])
        if grid is not None and truth.size == grid.rows * grid.cols:
            samples.append((grid, truth))
    return samples


def main() -> None:
    reader, samples = LetterReader(), load_samples()
    total = sum(truth.size for _, truth in samples)
    old = letter_reader.GRADIENT_WEIGHT, letter_reader.ASPECT_WEIGHT, letter_reader.HOLE_WEIGHT
    rows = []
    for name, gradient, aspect, holes in TESTS:
        letter_reader.GRADIENT_WEIGHT, letter_reader.ASPECT_WEIGHT, letter_reader.HOLE_WEIGHT = gradient, aspect, holes
        right = sum(right_letters(reader, grid, truth) for grid, truth in samples)
        rows.append({"features": name, "right": right, "of": total, "accuracy": round(right / total, 4)})
        print(f"{name:24} {right}/{total}  {right / total:.2%}")
    letter_reader.GRADIENT_WEIGHT, letter_reader.ASPECT_WEIGHT, letter_reader.HOLE_WEIGHT = old
    with open(RESULTS / "features_real.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()