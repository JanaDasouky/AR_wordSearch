from __future__ import annotations

import argparse
import csv
import json
import os

import cv2 as cv
import numpy as np

from .geometry import draw_cells, order_corners, warp_grid
from .lab_utils import draw_points
from .preprocess import to_gray
from .video_source import VideoSource

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLES = os.path.join(ROOT, "data", "examples")
LIST = os.path.join(ROOT, "data", "snapshots", "list.csv")
WINDOW = "Label snapshot"
SHOW_SIZE = (1200, 800)
CROP, ZOOM = 60, 12                    
BACKSPACE, ENTER, ESC, SPACE = 8, 13, 27, 32


def truth_path(image_path: str) -> str:
    return os.path.splitext(image_path)[0] + ".json"


def save_truth(path: str, truth: dict) -> None:
    f = open(path, "w", encoding="utf-8")
    try:
        json.dump(truth, f, indent=2, ensure_ascii=False)
    finally:
        f.close()


def load_truth(path: str) -> dict:
    f = open(path, encoding="utf-8")
    try:
        truth = json.load(f)
    finally:
        f.close()
    truth["corners"] = np.float32(truth["corners"]).reshape(4, 2)
    return truth


def read_list(path: str) -> list[dict]:
    f = open(path, encoding="utf-8-sig")
    try:
        return list(csv.DictReader(f))
    finally:
        f.close()


def read_sheet(name: str) -> np.ndarray:
    f = open(os.path.join(EXAMPLES, f"grid_{name}_grid.txt"), encoding="utf-8")
    try:
        lines = f.read().split()
    finally:
        f.close()
    letters = np.array([list(line) for line in lines])
    rows, cols = name.split("x")
    if letters.shape != (int(rows), int(cols)):
        raise ValueError(f"grid_{name}_grid.txt has the wrong size: {letters.shape}")
    return letters


def save_video_frame(image_path: str) -> None:
    video, index, _ = os.path.basename(image_path).rsplit("_", 2)
    src = VideoSource(os.path.join(EXAMPLES, video + ".mp4"))
    frame = src.read()
    while frame is not None and frame.index < int(index):
        frame = src.read()
    src.release()
    if frame is None:
        raise ValueError(f"{video}.mp4 has no frame {index}")
    cv.imwrite(image_path, frame.image)


def on_mouse(event, x, y, flags, state):
    if event == cv.EVENT_LBUTTONDOWN and len(state["clicks"]) < 4:
        state["clicks"].append((x / state["scale"], y / state["scale"]))


def write_help(view, text):
    cv.putText(view, text, (10, 25), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv.LINE_AA)
    return view


def get_clicks(view, count, scale, text):
    state = {"clicks": [], "scale": scale}
    cv.namedWindow(WINDOW)
    cv.setMouseCallback(WINDOW, on_mouse, state)
    while len(state["clicks"]) < count:
        shown = draw_points(view, np.float32(state["clicks"]).reshape(-1, 2) * scale, 5, (0, 0, 255), -1)
        cv.imshow(WINDOW, write_help(shown, text))
        key = cv.waitKey(20) & 0xFF
        if key == ESC:
            return None
        if key == BACKSPACE:
            state["clicks"] = []
    return np.float32(state["clicks"])


def zoom_corner(image, corner):
    half = CROP // 2
    left, top = np.int32(np.round(corner)) - half
    big = cv.copyMakeBorder(image, CROP, CROP, CROP, CROP, cv.BORDER_CONSTANT)
    part = big[top + CROP:top + 2 * CROP, left + CROP:left + 2 * CROP]
    return cv.resize(part, None, fx=ZOOM, fy=ZOOM, interpolation=cv.INTER_NEAREST), left, top


def pick_corners(image, name=""):
    scale = min(1.0, SHOW_SIZE[0] / image.shape[1], SHOW_SIZE[1] / image.shape[0])
    view = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    rough = get_clicks(view, 4, scale, f"{name}: click near the 4 corners | Backspace = clear | Esc = stop")
    if rough is None:
        return None
    h, w = image.shape[:2]
    corners = []
    for corner in order_corners(rough):
        part, left, top = zoom_corner(image, np.clip(corner, 0, (w - 1, h - 1)))
        click = get_clicks(part, 1, ZOOM, f"corner {len(corners) + 1}/4: click the INNER corner of the black frame")
        if click is None:
            return None
        corners.append(click[0] + (left, top) - 0.5)        
    return order_corners(np.float32(corners))


def draw_letters(letters, cell=40):
    rows, cols = letters.shape
    view = np.full((rows * cell, cols * cell, 3), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            cv.putText(view, letters[r, c], (c * cell + 10, r * cell + 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (160, 60, 0), 2,
                       cv.LINE_AA)
    return view


def pick_rotation(image, corners, letters):
    while True:
        rows, cols = letters.shape
        warped, _, _ = warp_grid(to_gray(image), corners, cols * 40, rows * 40)
        view = np.hstack([draw_cells(warped, rows, cols), draw_letters(letters)])
        view = cv.copyMakeBorder(view, 40, 0, 0, 0, cv.BORDER_CONSTANT, value=(255, 255, 255))
        cv.imshow(WINDOW, write_help(view, "Space=turn  Enter=save  Backspace=again  Esc=stop"))
        key = cv.waitKey(0) & 0xFF
        if key == SPACE:
            letters = np.rot90(letters)
        elif key in (ENTER, BACKSPACE, ESC):
            return letters, key


def label(image_path: str, sheet: str, condition: str) -> bool:
    image = cv.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    key = BACKSPACE
    while key == BACKSPACE:
        corners = pick_corners(image, os.path.basename(image_path))
        if corners is None:
            return False
        letters, key = pick_rotation(image, corners, read_sheet(sheet))
    if key == ESC:
        return False
    rows, cols = letters.shape
    save_truth(truth_path(image_path), {
        "image": os.path.basename(image_path), "sheet": sheet, "condition": condition, "manual": True,
        "corners": np.round(corners, 2).tolist(), "rows": rows, "cols": cols, "grid": ["".join(row) for row in letters]})
    return True


def is_done(image_path: str) -> bool:
    path = truth_path(image_path)
    return os.path.exists(path) and load_truth(path).get("manual", False)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Label by hand every image of list.csv. Labelled images are skipped.")
    p.add_argument("--list", default=LIST)
    p.add_argument("--redo", default=None, help="name of one image to label again")
    a = p.parse_args(argv)
    folder = os.path.dirname(a.list)
    items = read_list(a.list)
    for item in items:                               
        read_sheet(item["sheet"])
        path = os.path.join(folder, item["image"])
        if not os.path.exists(path):
            save_video_frame(path)
            print("Saved from the video:", item["image"])
    for number, item in enumerate(items, start=1):
        path = os.path.join(folder, item["image"])
        if (item["image"] != a.redo) if a.redo else is_done(path):
            continue
        print(f"\n{number}/{len(items)}  {item['image']}  {item['sheet']}  {item['condition']}")
        if not label(path, item["sheet"], item["condition"]):
            break
    cv.destroyAllWindows()
    done = sum(is_done(os.path.join(folder, item["image"])) for item in items)
    print(f"\nLabelled by hand: {done} of {len(items)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())