from __future__ import annotations

import argparse
import glob
import json
import os

import cv2 as cv
import numpy as np

from ..interfaces import GridDetectorProtocol
from ..types import Frame, GridDetection
from .grid_detector import GridDetector
from .video_source import VideoSource

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data", "handoff2")
IMAGE_TYPES = (".png", ".jpg", ".jpeg")


def check_detection(grid: GridDetection) -> None:
    assert isinstance(grid, GridDetection)
    assert isinstance(grid.rows, int) and isinstance(grid.cols, int) and 8 <= grid.rows <= 16 and 8 <= grid.cols <= 16
    assert grid.corners.shape == (4, 2)                                  
    assert grid.H.shape == (3, 3) and grid.H_inv.shape == (3, 3)
    assert np.allclose(grid.H @ grid.H_inv, np.eye(3), atol=1e-6)          
    assert grid.warped.dtype == np.uint8 and grid.warped.ndim == 2        
    assert grid.warped.shape == (round(grid.rows * grid.cell_size), round(grid.cols * grid.cell_size))
    assert 0.0 <= grid.confidence <= 1.0


def save_detection(grid: GridDetection, name: str, out_dir: str) -> str:
    check_detection(grid)
    cv.imwrite(os.path.join(out_dir, f"{name}_warped.png"), grid.warped)
    info = {"warped": f"{name}_warped.png", "rows": grid.rows, "cols": grid.cols,
            "corners": grid.corners.tolist(), "H": grid.H.tolist(), "H_inv": grid.H_inv.tolist(),
            "cell_size": grid.cell_size, "confidence": grid.confidence}
    path = os.path.join(out_dir, f"{name}.json")
    f = open(path, "w", encoding="utf-8")               
    try:
        json.dump(info, f, indent=2)
    finally:
        f.close()
    return path


def load_detection(json_path: str) -> GridDetection:
    f = open(json_path, encoding="utf-8")
    try:
        info = json.load(f)
    finally:
        f.close()
    warped = cv.imread(os.path.join(os.path.dirname(json_path), info["warped"]), cv.IMREAD_GRAYSCALE)
    grid = GridDetection(corners=np.float32(info["corners"]), rows=int(info["rows"]), cols=int(info["cols"]),
                         H=np.float64(info["H"]), H_inv=np.float64(info["H_inv"]), warped=warped,
                         cell_size=float(info["cell_size"]), confidence=float(info["confidence"]))
    check_detection(grid)
    return grid


def export_one(detector: GridDetectorProtocol, image, name: str, out_dir: str) -> bool:
    grid = detector.detect(Frame(image=image, index=0, timestamp=0.0))
    if grid is None:
        print(f"  {name}: no grid")
        return False
    save_detection(grid, name, out_dir)
    print(f"  {name}: {grid.rows}x{grid.cols}  warped {grid.warped.shape}  confidence {grid.confidence:.2f}")
    return True


def export_all(out_dir: str = OUT, video_every: int = 10) -> int:
    os.makedirs(out_dir, exist_ok=True)
    detector = GridDetector()
    detector.make_debug = False                       
    count = 0
    images = sorted(glob.glob(os.path.join(ROOT, "data", "examples", "grid_*.png")))
    for path in images:
        if "_solution" in path or not path.lower().endswith(IMAGE_TYPES):
            continue                                  
        name = os.path.splitext(os.path.basename(path))[0]
        image = cv.imread(path)
        count += export_one(detector, image, name, out_dir)
        if name.startswith("grid_"):                
            count += export_one(detector, cv.rotate(image, cv.ROTATE_90_CLOCKWISE), name + "_rot90", out_dir)

    video = os.path.join(ROOT, "data", "examples", "first_example.mp4")
    if video_every > 0 and os.path.exists(video):
        src = VideoSource(video)
        try:
            while True:
                frame = src.read()
                if frame is None:
                    break
                if frame.index % video_every == 0:
                    count += export_one(detector, frame.image, f"video_{frame.index:04d}", out_dir)
        finally:
            src.release()
    print(f"{count} GridDetection saved in {out_dir}")
    return count


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Save the detector output (GridDetection) for the reader (Bisan).")
    p.add_argument("--out", default=OUT)
    p.add_argument("--video-every", type=int, default=10, help="one video frame of every N (0 = no video)")
    a = p.parse_args(argv)
    export_all(a.out, a.video_every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())