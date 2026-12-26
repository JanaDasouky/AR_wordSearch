from __future__ import annotations

import argparse
import csv
import glob
import os

import cv2 as cv
import numpy as np

from ..types import Frame
from .candidates import find_candidates
from .geometry import order_corners
from .grid_detector import GridDetector
from .label_snapshot import load_truth
from .select_grid import choose_grid
from .synthetic import make_scene, no_grid_frames
from .timing import time_it
from .preprocess import DEFAULTS, adaptive_threshold, denoise, downscale, otsu_threshold, preprocess, to_gray
from .video_source import VideoSource

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLE = os.path.join(ROOT, "data", "examples", "example_1.png")
OUT = os.path.join(ROOT, "data", "results")


def save_rows(path: str, rows: list[dict]) -> None:
    f = open(path, "w", newline="", encoding="utf-8")
    try:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    finally:
        f.close()


def print_table(title: str, rows: list[dict]) -> None:
    keys = list(rows[0].keys())
    print(f"\n### {title}\n")
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for row in rows:
        print("| " + " | ".join(f"{row[k]:.2f}" if isinstance(row[k], float) else str(row[k]) for k in keys) + " |")


def detect(frame_bgr):
    detector = GridDetector()
    detector.make_debug = False
    return detector.detect(Frame(image=frame_bgr, index=0, timestamp=0.0)), detector


def size_ok(grid, rows, cols) -> bool:
    return grid is not None and (grid.rows, grid.cols) in ((rows, cols), (cols, rows))


def corner_error(found, truth) -> float:
    truth = order_corners(truth)
    return float(min(np.hypot(*(found - np.roll(truth, k, axis=0)).T).max() for k in range(4)))


def psnr(clean, test) -> float:
    mse = np.mean((clean.astype(np.float64) - test.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def gaussian_noise(gray, sigma=20, seed=0):
    rng = np.random.default_rng(seed)                   
    return np.clip(gray + rng.normal(0, sigma, gray.shape), 0, 255).astype(np.uint8)


def salt_pepper(gray, amount=0.05, seed=0):
    rng = np.random.default_rng(seed)
    out = gray.copy()
    hit = rng.random(gray.shape)
    out[hit < amount / 2] = 0
    out[hit > 1 - amount / 2] = 255
    return out


def bilateral(gray, size=9):
    return cv.bilateralFilter(gray, size, 75, 75)


def exp_filters(clean_gray):
    noisy_images = {"gaussian s=20": gaussian_noise(clean_gray, 20), "salt-pepper 5%": salt_pepper(clean_gray, 0.05)}
    filters = {"none": lambda g: g.copy(),
               "gaussian 5": lambda g: denoise(g, "gaussian", 5),      
               "median 3": lambda g: denoise(g, "median", 3),
               "median 5": lambda g: denoise(g, "median", 5),
               "bilateral 9": lambda g: bilateral(g, 9)}
    rows = []
    for noise_name, noisy in noisy_images.items():
        for filter_name, f in filters.items():
            rows.append({"noise": noise_name, "filter": filter_name, "psnr_db": psnr(clean_gray, f(noisy)),
                         "time_ms": time_it(lambda: f(noisy), repeat=5)})
    return rows


def uneven_light(gray, dark=0.3, shadow=0.55):
    h, w = gray.shape
    light = np.tile(np.linspace(1.0, dark, w, dtype=np.float32), (h, 1))
    light[h // 2:] *= shadow
    return np.clip(gray * light, 0, 255).astype(np.uint8)


def ink_iou(binary, truth) -> float:
    inter = np.count_nonzero((binary > 0) & (truth > 0))
    union = np.count_nonzero((binary > 0) | (truth > 0))
    return inter / union if union else 1.0


def grid_letters(binary) -> int:
    candidates, contours = find_candidates(binary)
    best, letters, _ = choose_grid(candidates, contours)
    return letters if best is not None else 0


def exp_threshold(clean_gray, out_dir=None):
    small, _ = downscale(clean_gray, 640)                
    truth = otsu_threshold(small)                     
    cases = {"uniform": small, "gradient": uneven_light(small, 0.3, 1.0), "gradient+shadow": uneven_light(small)}
    rows, pictures = [], []
    for name, image in cases.items():
        for method in ("otsu", "adaptive"):
            binary = otsu_threshold(image) if method == "otsu" else adaptive_threshold(image, 25, 10)
            rows.append({"light": name, "method": method, "ink_iou": ink_iou(binary, truth),
                         "letters_in_grid": grid_letters(preprocess(image, threshold=method)["binary"])})
            pictures.append(binary)
    if out_dir:
        top = np.hstack(list(cases.values()))
        cv.imwrite(os.path.join(out_dir, "threshold_light.png"), np.vstack([top, np.hstack(pictures[0::2]),
                                                                           np.hstack(pictures[1::2])]))
    return rows


def exp_blur(lengths=(1, 5, 9, 13, 17, 21, 25, 31, 41), seeds=5):
    rows = []
    for length in lengths:
        found = 0
        for seed in range(seeds):
            frame, _ = make_scene(rows=12, cols=12, angle=-20 + 10 * seed, blur=length, seed=seed)
            found += size_ok(detect(frame)[0], 12, 12)
        rows.append({"blur_px": length, "found": found, "of": seeds, "rate": found / seeds})
    return rows


def exp_limits():
    rows = []
    for angle in range(0, 360, 15):
        frame, truth = make_scene(rows=10, cols=12, angle=angle, scale=0.6)
        g, _ = detect(frame)
        rows.append({"test": "angle", "value": angle, "found": size_ok(g, 10, 12),
                     "corner_err_px": corner_error(g.corners, truth) if g is not None else -1.0})
    for tilt in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        frame, truth = make_scene(rows=12, cols=12, angle=10, tilt=tilt)
        g, _ = detect(frame)
        rows.append({"test": "tilt", "value": tilt, "found": size_ok(g, 12, 12),
                     "corner_err_px": corner_error(g.corners, truth) if g is not None else -1.0})
    for scale in (0.8, 0.6, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2):
        frame, truth = make_scene(rows=16, cols=16, scale=scale)
        g, _ = detect(frame)
        cell = float(np.hypot(*(truth[1] - truth[0])) / 16)     
        rows.append({"test": f"size (cell {cell:.1f} px)", "value": scale, "found": size_ok(g, 16, 16),
                     "corner_err_px": corner_error(g.corners, truth) if g is not None else -1.0})
    return rows

def exp_sizes(seeds=5):
    rows = []
    for n in range(8, 17):
        right = 0
        for seed in range(seeds):
            frame, _ = make_scene(rows=n, cols=n, angle=-20 + 10 * seed, tilt=0.1, seed=seed)
            right += size_ok(detect(frame)[0], n, n)
        rows.append({"size": f"{n}x{n}", "right": right, "of": seeds})
    return rows


def exp_reject():
    rows = []
    for name, frame in no_grid_frames().items():
        grid, detector = detect(frame)
        rows.append({"frame": name, "rejected": grid is None, "reason": detector.reason or ""})
    return rows


def exp_filters_grid(videos, every=20):
    images = []
    for path in videos:
        src = VideoSource(path)
        frame = src.read()
        while frame is not None:
            if frame.index % every == 0:
                images.append(frame.image)
            frame = src.read()
        src.release()
    old = (DEFAULTS["blur"], DEFAULTS["blur_size"])
    rows = []
    for blur, size in (("gaussian", 3), ("gaussian", 5), ("median", 3), ("median", 5)):
        DEFAULTS["blur"], DEFAULTS["blur_size"] = blur, size
        found = sum(detect(image)[0] is not None for image in images)
        rows.append({"filter": f"{blur} {size}", "found": found, "of": len(images)})
    DEFAULTS["blur"], DEFAULTS["blur_size"] = old
    return rows
def exp_speed(timings_csv: str):
    f = open(timings_csv, encoding="utf-8")
    try:
        frames = list(csv.DictReader(f))[10:]            
    finally:
        f.close()
    rows = []
    for name in frames[0].keys():
        values = [float(r[name]) for r in frames if name != "frame" and r[name] != ""]
        if values:
            rows.append({"stage": name, "median_ms": float(np.median(values)), "max_ms": float(np.max(values))})
    loop = [r["median_ms"] for r in rows if r["stage"] == "loop_ms"]
    if loop:
        rows.append({"stage": "FPS (1000 / loop)", "median_ms": 1000.0 / loop[0], "max_ms": 0.0})
    return rows


def exp_speed_worst():
    detector = GridDetector()
    detector.make_debug = False
    cases = {"12x12": make_scene()[0], "16x16": make_scene(rows=16, cols=16)[0],
             "no grid": np.full((720, 1280, 3), 120, np.uint8)}
    return [{"frame": name, "detect_ms": time_it(lambda: detector.detect(Frame(image=img, index=0, timestamp=0.0)), 10)}
            for name, img in cases.items()]


def exp_live(folder: str):
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        truth = load_truth(path)
        image = cv.imread(os.path.join(folder, truth["image"]))
        g, detector = detect(image)
        sides = np.hypot(*(np.roll(truth["corners"], -1, axis=0) - truth["corners"]).T)     # top, right, bottom, left
        cell = min(sides[0::2].min() / truth["cols"], sides[1::2].min() / truth["rows"])
        rows.append({"image": truth["image"], "size": f"{truth['rows']}x{truth['cols']}",
                     "condition": truth.get("condition", ""), "manual": truth.get("manual", False),
                     "cell_px": float(cell), "found": g is not None, "size_ok": size_ok(g, truth["rows"], truth["cols"]),
                     "corner_err_px": corner_error(g.corners, truth["corners"]) if g is not None else -1.0,
                     "reason": detector.reason or ""})
    return rows


def exp_live_summary(live, key):
    rows = []
    for name in sorted({r[key] for r in live}):
        group = [r for r in live if r[key] == name]
        errors = [r["corner_err_px"] for r in group if r["found"]]
        rows.append({key: name, "images": len(group), "found": len(errors), "size_ok": sum(r["size_ok"] for r in group),
                     "median_err_px": float(np.median(errors)) if errors else -1.0,
                     "max_err_px": max(errors) if errors else -1.0})
    return rows

def plot(rows, x, y, title, path):
    import matplotlib
    matplotlib.use("Agg")                               
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 3.5))
    plt.plot([r[x] for r in rows], [r[y] for r in rows], "o-")
    plt.xlabel(x)
    plt.ylabel(y)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def run(only, timings, snapshots, out_dir=OUT) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    clean = to_gray(cv.imread(EXAMPLE))
    results = {}
    if "filters" in only:
        results["filters"] = exp_filters(downscale(clean, 640)[0])
    if "threshold" in only:
        results["threshold"] = exp_threshold(clean, out_dir)
    if "blur" in only:
        results["blur"] = exp_blur()
        plot(results["blur"], "blur_px", "rate", "Detection rate vs motion blur", os.path.join(out_dir, "blur.png"))
    if "limits" in only:
        results["limits"] = exp_limits()
    if "sizes" in only:
        results["sizes"] = exp_sizes()
    if "reject" in only:
        results["reject"] = exp_reject()
    if "filters_grid" in only:
        videos = sorted(glob.glob(os.path.join(ROOT, "data", "examples", "example1[3-7].mp4")))
        if videos:
            results["filters_grid"] = exp_filters_grid(videos)
    if "speed" in only:
        results["speed_detect"] = exp_speed_worst()
        if timings:
            results["speed_app"] = exp_speed(timings)
    if "live" in only and glob.glob(os.path.join(snapshots, "*.json")):
        results["live"] = exp_live(snapshots)
        results["live_by_condition"] = exp_live_summary(results["live"], "condition")
        results["live_by_size"] = exp_live_summary(results["live"], "size")
    for name, rows in results.items():
        print_table(name, rows)
        save_rows(os.path.join(out_dir, f"{name}.csv"), rows)
    print(f"\nSaved in {out_dir}")
    return results


def main(argv=None) -> int:
    names = ["filters", "filters_grid", "threshold", "blur", "limits", "sizes", "reject", "speed", "live"]
    p = argparse.ArgumentParser(description="T1 experiments: tables + CSV + pictures in data/results.")
    p.add_argument("--only", nargs="*", default=names, choices=names)
    p.add_argument("--timings", default=None, help="CSV saved by the app with --timings")
    p.add_argument("--snapshots", default=os.path.join(ROOT, "data", "snapshots"))
    a = p.parse_args(argv)
    run(a.only, a.timings, a.snapshots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())