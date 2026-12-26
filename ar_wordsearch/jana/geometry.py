from __future__ import annotations

import cv2 as cv
import numpy as np

from ..types import GridDetection
from .preprocess import adaptive_threshold


SUBPIX_WINDOW = 3        
SUBPIX_MAX_SHIFT = 1.5    
COUNT_SIZE = 480       
MIN_STRENGTH = 6.0       
LETTERS_RANGE = (0.6, 1.2)
GOOD_STRENGTH = 8.0      
MIN_CELL_PX = 12        
EDGE_MARGIN = 2           
LINE_DARKER = 12       
LINE_SHIFT = 4           
LINES_FOUND = 0.8    
FRAME_BORDER = 8         

def order_corners(pts: np.ndarray) -> np.ndarray:
    pts = np.float32(pts).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]                   
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))  
    return np.roll(pts, -start, axis=0)

def refine_corners(gray: np.ndarray, corners: np.ndarray,
                   window: int = SUBPIX_WINDOW, max_shift: float = SUBPIX_MAX_SHIFT) -> np.ndarray:
    corners = np.float32(corners).reshape(4, 2)
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.01) 
    h, w = gray.shape[:2]
    if corners.min() < 0 or corners[:, 0].max() > w - 1 or corners[:, 1].max() > h - 1:
        return corners                            
    points = corners.reshape(-1, 1, 2).copy()                              
    cv.cornerSubPix(gray, points, (window, window), (-1, -1), criteria)
    points = points.reshape(4, 2)
    refined = corners.copy()
    for i in range(4):
        if np.hypot(*(points[i] - corners[i])) <= max_shift:
            refined[i] = points[i]
    return refined


def warp_grid(gray: np.ndarray, corners: np.ndarray, width: int, height: int):
    pts1 = np.float32(corners).reshape(4, 2)
    pts2 = np.float32([[-0.5, -0.5], [width - 0.5, -0.5], [width - 0.5, height - 0.5], [-0.5, height - 0.5]])
    H = cv.getPerspectiveTransform(pts1, pts2)
    warped = cv.warpPerspective(gray, H, (width, height), flags=cv.INTER_CUBIC)      
    return warped, H, np.linalg.inv(H)


def ink_profile(binary: np.ndarray, axis: int) -> np.ndarray:
    profile = binary.sum(axis=axis).astype(np.float32)
    return profile - profile.mean()       


def count_waves(profile: np.ndarray, min_n: int, max_n: int):
    magnitude = np.abs(np.fft.fft(profile))         
    part = magnitude[min_n:max_n + 1]
    best = int(np.argmax(part))
    count = min_n + best
    ks = np.arange(min_n, max_n + 1)
    others = part[ks % count != 0]
    strength = float(part[best] / (others.mean() + 1e-9))
    return count, strength


def count_rows_cols(warped_gray: np.ndarray, min_rows: int = 8, max_rows: int = 16):
    binary = adaptive_threshold(warped_gray, 25, 10)
    binary = binary[1:-1, 1:-1]
    b = FRAME_BORDER
    binary[:b] = binary[-b:] = 0                    
    binary[:, :b] = binary[:, -b:] = 0
    cols, strength_c = count_waves(ink_profile(binary, axis=0), min_rows, max_rows)
    rows, strength_r = count_waves(ink_profile(binary, axis=1), min_rows, max_rows)
    return rows, cols, min(strength_r, strength_c)

def count_lines(warped_gray: np.ndarray, axis: int, min_n: int = 8, max_n: int = 16):
    dark = cv.erode(warped_gray, np.ones((3, 3), np.uint8))           
    profile = np.uint8(np.percentile(dark, 80, axis=axis))             
    paper = cv.medianBlur(profile.reshape(-1, 1), 31).ravel()     
    is_line = np.float32(paper) - profile > LINE_DARKER
    size = len(profile)
    for n in range(max_n, min_n - 1, -1):                            
        places = [round(k * size / n) for k in range(1, n)]
        found = [is_line[x - LINE_SHIFT:x + LINE_SHIFT + 1].any() for x in places]
        if np.mean(found) >= LINES_FOUND:
            return n
    return None


def inked_cells(warped_gray: np.ndarray, rows: int, cols: int) -> int:
    binary = adaptive_threshold(warped_gray, 25, 10)
    h, w = binary.shape
    count = 0
    for r in range(rows):
        for c in range(cols):
            y0, x0 = int((r + 0.25) * h / rows), int((c + 0.25) * w / cols)
            middle = binary[y0:y0 + h // (2 * rows), x0:x0 + w // (2 * cols)]
            count += middle.mean() > 0.1 * 255
    return int(count)


def count_cells(warped_gray: np.ndarray, letters: int, min_n: int = 8, max_n: int = 16):
    rows = count_lines(warped_gray, 1, min_n, max_n)
    cols = count_lines(warped_gray, 0, min_n, max_n)
    if rows is not None and cols is not None:
        return rows, cols, GOOD_STRENGTH, inked_cells(warped_gray, rows, cols)
    rows, cols, strength = count_rows_cols(warped_gray, min_n, max_n)
    return rows, cols, strength, letters

def counts_agree(rows: int, cols: int, strength: float, letters: int) -> bool:
    ratio = letters / (rows * cols)
    return strength >= MIN_STRENGTH and LETTERS_RANGE[0] <= ratio <= LETTERS_RANGE[1]


def draw_cells(warped_gray: np.ndarray, rows: int, cols: int, ok: bool = True) -> np.ndarray:
    view = cv.cvtColor(warped_gray, cv.COLOR_GRAY2BGR)
    h, w = warped_gray.shape
    color = (0, 255, 0) if ok else (0, 0, 255)
    for c in range(1, cols):
        x = round(c * w / cols)
        cv.line(view, (x, 0), (x, h - 1), color, 2)
    for r in range(1, rows):
        y = round(r * h / rows)
        cv.line(view, (0, y), (w - 1, y), color, 2)
    return view

def build_detection(gray: np.ndarray, corners: np.ndarray, rows: int, cols: int, cell_px: int,
                    strength: float, letters: int) -> GridDetection:
    warped, H, H_inv = warp_grid(gray, corners, cols * cell_px, rows * cell_px)
    confidence = min(1.0, strength / GOOD_STRENGTH) * min(1.0, letters / (rows * cols))
    return GridDetection(corners=np.float32(corners).reshape(4, 2), rows=rows, cols=cols, H=H, H_inv=H_inv,
                         warped=warped, cell_size=float(cell_px), confidence=float(confidence))


def side_lengths(corners: np.ndarray) -> np.ndarray:
    following = np.roll(corners, -1, axis=0)                 # TR, BR, BL, TL
    return np.hypot(following[:, 0] - corners[:, 0], following[:, 1] - corners[:, 1])


def reject_reason(corners, rows, cols, frame_shape, margin: int = EDGE_MARGIN, min_cell: float = MIN_CELL_PX,
                  check_edge: bool = True, box=None):
    if corners is None:
        return "no grid"
    if rows is None:
        return "rows/cols not trusted"
    h, w = frame_shape[:2]
    x0, y0, x1, y1 = box if box is not None else (0, 0, w - 1, h - 1)
    x, y = corners[:, 0], corners[:, 1]
    outside = x.min() <= x0 + margin or y.min() <= y0 + margin or x.max() >= x1 - margin or y.max() >= y1 - margin
    if check_edge and outside:
        return "touches the frame edge"
    top, right, bottom, left = side_lengths(corners)
    cell = min(min(top, bottom) / cols, min(left, right) / rows)  
    if cell < min_cell:
        return f"cells too small ({cell:.0f} px)"
    return None