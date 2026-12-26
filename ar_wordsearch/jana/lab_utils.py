from __future__ import annotations

import traceback

import cv2 as cv
import numpy as np


def normalize_odd_size(size, minimum=3):
    size = max(minimum, int(size))
    return size + 1 if size % 2 == 0 else size


def show_text_window(titles, window_name="Values"):
    line_height = 45
    padding = 20
    height = max(120, len(titles) * line_height + padding * 2)
    canvas = np.zeros((height, 520, 3), dtype=np.uint8)
    for idx, text in enumerate(titles):
        y_pos = padding + (idx + 1) * line_height - 10
        cv.putText(canvas, str(text), (20, y_pos), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2, cv.LINE_AA)
    cv.imshow(window_name, canvas)


def get_updated_value(key, value1, **kwargs):
    key_code = key & 0xFF
    value2 = kwargs.get("value2", value1)
    value3 = kwargs.get("value3", value1)

    if key_code in (ord("+"), ord("=")):
        return value1, 0, 0
    elif key_code in (ord("-"), ord("_")):
        return -value1, 0, 0
    elif key_code == ord("*"):
        return 0, value2, 0
    elif key_code == ord("/"):
        return 0, -value2, 0
    elif key_code == ord("8"):
        return 0, 0, value3
    elif key_code == ord("2"):
        return 0, 0, -value3
    elif key_code == 27:
        raise KeyboardInterrupt("Terminated by user pressing Esc.")
    return 0, 0, 0


def error_handler(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except KeyboardInterrupt as ki:
            print(f"Info: {ki}")
        except Exception as ex:
            print(f"Error: {ex}")
            traceback.print_exc()                   
            return 1                                  
        finally:
            cv.destroyAllWindows()
    return wrapper


def update_params(params, changes):
    for i, p in enumerate(params[:3]):
        new_value = min(max(p["value"] + changes[i], p["min"]), p["max"])
        if p.get("odd") and int(new_value) % 2 == 0:
            new_value += 1
        p["value"] = round(new_value, 4)


def param_lines(params):
    key_labels = ["+/-", "*//", "8/2"]
    return [f"{p['name']} ({key_labels[i]}): {p['value']}" for i, p in enumerate(params[:3])]


def draw_points(image, points, radius=5, color=(0, 0, 255), thickness=2):
    out = image.copy() if image.ndim == 3 else cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    for x, y in points:
        cv.circle(out, (int(x), int(y)), radius, color, thickness, cv.LINE_AA)
    return out


def blend(image1, image2, alpha):
    return cv.addWeighted(image1, alpha, image2, 1.0 - alpha, 0)


def text_panel(titles, size=(640, 360), color=(0, 255, 200)):
    width, height = size
    padding = 20
    line_height = min(45, max(18, (height - 2 * padding) // max(1, len(titles))))
    scale = 0.7 * line_height / 45
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for idx, text in enumerate(titles):
        y_pos = padding + (idx + 1) * line_height - 10
        cv.putText(canvas, str(text), (20, y_pos), cv.FONT_HERSHEY_SIMPLEX, scale, color, 1 if scale < 0.5 else 2,
                   cv.LINE_AA)
    return canvas


def fit_tile(image, size=(640, 360), title=None):

    if image.dtype != np.uint8:                              
        image = cv.normalize(image.astype(np.float32), None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    out = image.copy() if image.ndim == 3 else cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    w, h = size
    scale = min(w / out.shape[1], h / out.shape[0])
    new_w, new_h = max(1, int(out.shape[1] * scale)), max(1, int(out.shape[0] * scale))
    out = cv.resize(out, (new_w, new_h), interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)
    top, left = (h - new_h) // 2, (w - new_w) // 2
    out = cv.copyMakeBorder(out, top, h - new_h - top, left, w - new_w - left, cv.BORDER_CONSTANT, value=0)
    if title:
        cv.putText(out, title, (10, h - 12), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv.LINE_AA)  
    return out


def mosaic(tiles, cols=2):
    blank = np.zeros_like(tiles[0])
    while len(tiles) % cols:
        tiles = tiles + [blank]
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)