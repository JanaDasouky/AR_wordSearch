from __future__ import annotations

import cv2 as cv
import numpy as np

from .lab_utils import normalize_odd_size


def to_gray(image):
    return image if image.ndim == 2 else cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def downscale(img, width=640):
    scale = width / img.shape[1]
    if scale >= 1.0:
        return img, 1.0
    small = cv.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)), interpolation=cv.INTER_AREA)
    return small, scale


def avg_blur(img: np.ndarray, size: int) -> np.ndarray:
    return cv.blur(img, (size, size))


def gaussian_blur(img: np.ndarray, size: int) -> np.ndarray:
    return cv.GaussianBlur(img, (size, size), sigmaX=0)


def median_blur(img: np.ndarray, size: int) -> np.ndarray:
    if size == 1:
        return img.copy()
    return cv.medianBlur(img, size)


BLUR_FILTERS = {"none": lambda img, size: img, "average": avg_blur, "gaussian": gaussian_blur, "median": median_blur}


def denoise(gray, method="gaussian", size=5):
    return BLUR_FILTERS[method](gray, normalize_odd_size(size, minimum=1))


def apply_clahe(gray, clip_limit=2.0, tile=8):
    return cv.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(gray)


def adaptive_threshold(gray, block_size=25, c=10, method="gaussian"):
    bs = normalize_odd_size(block_size, minimum=3)
    adaptive = cv.ADAPTIVE_THRESH_GAUSSIAN_C if method == "gaussian" else cv.ADAPTIVE_THRESH_MEAN_C
    return cv.adaptiveThreshold(gray, 255, adaptive, cv.THRESH_BINARY_INV, bs, c)


def otsu_threshold(gray):
    _, th_otsu = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    return th_otsu


def close_gaps(binary, k=3):
    if k <= 1:
        return binary
    kernel = np.ones((k, k), dtype=np.uint8)
    return cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel)


def binarize(gray, method="adaptive", block_size=25, c=10, close_size=3):
    binary = otsu_threshold(gray) if method == "otsu" else adaptive_threshold(gray, block_size, c)
    return close_gaps(binary, close_size)


DEFAULTS = dict(width=640, blur="gaussian", blur_size=5, clahe=False,
                threshold="adaptive", block_size=25, c=10, close_size=3)


def preprocess(image, **options):
    p = {**DEFAULTS, **options}
    out = {"gray": to_gray(image)}
    out["small"], out["scale"] = downscale(out["gray"], p["width"])
    out["smooth"] = denoise(out["small"], p["blur"], p["blur_size"])
    base = out["smooth"]
    if p["clahe"]:
        out["clahe"] = base = apply_clahe(base)
    out["binary"] = binarize(base, p["threshold"], p["block_size"], p["c"], p["close_size"])
    return out