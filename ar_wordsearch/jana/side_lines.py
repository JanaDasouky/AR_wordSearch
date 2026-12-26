from __future__ import annotations

import cv2 as cv
import numpy as np

from .preprocess import adaptive_threshold

STROKE_MIN = 60            
LETTER_MIN = 4     
LETTER_MAX = 40
HOUGH_VOTES = 50         
HOUGH_MIN_LEN = 30    
HOUGH_GAP = 20            
MAX_LINES = 12         
SAME_ANGLE = 3.0       
SAME_DIST = 5.0        
BORDER_DIST = 5.0     
MIN_LETTERS = 40
SIDE_BAND = 6.0       
MIN_SUPPORT = 0.25    
OUTER_MIN = 0.3           
OUTSIDE_MAX = 0.9        
MIN_LINES_STRENGTH = 7.0   
MIN_VISIBLE = 0.95       


def split_contours(binary):
    contours, hierarchy = cv.findContours(binary, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
    letters, strokes = [], []
    for i, c in enumerate(contours):
        x, y, w, h = cv.boundingRect(c)
        size = max(w, h)
        if size >= STROKE_MIN:
            strokes.append(c)
        elif LETTER_MIN <= size <= LETTER_MAX and hierarchy[0][i][3] == -1:
            letters.append((x + w / 2, y + h / 2))
    return np.float32(letters).reshape(-1, 2), strokes


def picture_box(gray):
    used = np.flatnonzero(gray[::8].max(axis=0) > 12)
    if len(used) == 0:
        return None                                         
    return float(used[0]), 0.0, float(used[-1]), float(gray.shape[0] - 1)


def is_border(n, c, box):
    x0, y0, x1, y1 = box
    ends = [((x0, y0), (x0, y1)), ((x1, y0), (x1, y1)), ((x0, y0), (x1, y0)), ((x0, y1), (x1, y1))]
    return any(abs(n @ a - c) < BORDER_DIST and abs(n @ b - c) < BORDER_DIST for a, b in ends)


def find_lines(shape, strokes, box):
    image = np.zeros(shape, np.uint8)
    cv.drawContours(image, strokes, -1, 255, 1)
    segments = cv.HoughLinesP(image, 1, np.pi / 180, HOUGH_VOTES, minLineLength=HOUGH_MIN_LEN, maxLineGap=HOUGH_GAP)
    normals, offsets = [], []
    if segments is not None:
        segments = segments.reshape(-1, 4).astype(np.float32)
        length = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
        for i in np.argsort(-length):
            a, b = segments[i, :2], segments[i, 2:]
            n = np.float32([a[1] - b[1], b[0] - a[0]]) / length[i]
            new = not is_border(n, n @ a, box)
            for m, cm in zip(normals, offsets):
                if abs(n @ m) > np.cos(np.deg2rad(SAME_ANGLE)) and max(abs(m @ a - cm), abs(m @ b - cm)) < SAME_DIST:
                    new = False
            if new and len(normals) < MAX_LINES:
                normals.append(n)
                offsets.append(n @ a)
    return np.float32(normals).reshape(-1, 2), np.float32(offsets)


def meet(n1, c1, n2, c2):
    det = n1[0] * n2[1] - n1[1] * n2[0]
    return (c1 * n2[1] - c2 * n1[1]) / det, (n1[0] * c2 - n2[0] * c1) / det


def best_quads(normals, offsets, letters, how_many=4):
    if len(normals) < 4 or len(letters) < MIN_LETTERS:
        return []
    cosine = normals @ normals.T
    pairs = [(i, j) for i in range(len(normals)) for j in range(i + 1, len(normals)) if abs(cosine[i, j]) > 0.9]
    if len(pairs) < 2:
        return []
    I, J = np.array(pairs).T
    side = letters @ normals.T > offsets                    
    between = side[:, I] ^ side[:, J] ^ (cosine[I, J] < 0)     
    between = between.astype(np.float32)
    count = between.T @ between                            
    found = []
    for a, b in np.argwhere(np.triu(count >= MIN_LETTERS, 1)):
        i, j, k, l = I[a], J[a], I[b], J[b]
        if max(abs(cosine[i, k]), abs(cosine[i, l]), abs(cosine[j, k]), abs(cosine[j, l])) > 0.6:
            continue                                          
        quad = np.float32([meet(normals[p], offsets[p], normals[q], offsets[q])
                           for p, q in ((i, k), (k, j), (j, l), (l, i))])
        if not cv.isContourConvex(quad):
            continue
        letters_in, area = float(count[a, b]), cv.contourArea(quad)
        found.append((letters_in * (letters_in / area) ** 3, int(letters_in), quad))
    found.sort(key=lambda f: -f[0])
    return [(n, quad) for _, n, quad in found[:how_many]]


def refine_sides(quad, points):
    center = quad.mean(axis=0)
    normals, offsets = [], []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        length = float(np.hypot(*(b - a)))
        n = np.float32([a[1] - b[1], b[0] - a[0]]) / length
        if (a - center) @ n < 0:
            n = -n                                           
        d = (points - a) @ n
        t = (points - a) @ (b - a) / length
        near = (np.abs(d) < SIDE_BAND) & (t > 0.03 * length) & (t < 0.97 * length)
        d, part, side = d[near], (t[near] / 4).astype(int), points[near]     
        if len(d) < 20:
            return None
        inner = np.full(part.max() + 1, SIDE_BAND)
        np.minimum.at(inner, part, d)                  
        keep = d <= inner[part] + 0.5
        keep = keep & (np.abs(d - np.median(d[keep])) < 2.5)  
        if keep.sum() < 10 or len(np.unique(part[keep])) * 4 / length < MIN_SUPPORT:
            return None
        vx, vy, x0, y0 = cv.fitLine(side[keep], cv.DIST_HUBER, 0, 0.01, 0.01).ravel()
        normals.append((-vy, vx))
        offsets.append(-vy * x0 + vx * y0)
    return np.float32([meet(normals[i - 1], offsets[i - 1], normals[i], offsets[i]) for i in range(4)])


def outer_rows_ok(gray, corners, rows, cols, cell=24):
    dst = np.float32([[1, 1], [cols + 1, 1], [cols + 1, rows + 1], [1, rows + 1]]) * cell - 0.5
    H = cv.getPerspectiveTransform(np.float32(corners), dst)
    warped = cv.warpPerspective(gray, H, ((cols + 2) * cell, (rows + 2) * cell))
    ink = adaptive_threshold(warped, 25, 10) > 0
    m = cell // 4
    full = ink.reshape(rows + 2, cell, cols + 2, cell)[:, m:-m, :, m:-m].mean(axis=(1, 3)) > 0.1
    x0, y0, x1, y1 = [int(v) for v in picture_box(gray)]
    picture = np.zeros_like(gray)
    picture[y0:y1 + 1, x0:x1 + 1] = 255
    picture = cv.warpPerspective(picture, H, ((cols + 2) * cell, (rows + 2) * cell))
    whole = picture.reshape(rows + 2, cell, cols + 2, cell).min(axis=(1, 3)) == 255
    ring = full & whole
    grid = full[1:-1, 1:-1]
    inside = min(grid[0].mean(), grid[-1].mean(), grid[:, 0].mean(), grid[:, -1].mean())
    outside = max(ring[0, 1:-1].mean(), ring[-1, 1:-1].mean(), ring[1:-1, 0].mean(), ring[1:-1, -1].mean())
    return inside >= OUTER_MIN and outside <= OUTSIDE_MAX

def side_on_border(corners, box, margin=3.0):
    x0, y0, x1, y1 = box
    x, y = corners[:, 0], corners[:, 1]
    on_border = [np.abs(x - x0) < margin, np.abs(x - x1) < margin, np.abs(y - y0) < margin, np.abs(y - y1) < margin]
    return any(corners_on.sum() >= 2 for corners_on in on_border)

def visible_part(corners, rows, cols, box):
    H = cv.getPerspectiveTransform(np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]]), np.float32(corners))
    centers = np.float32([[c + 0.5, r + 0.5] for r in range(rows) for c in range(cols)])
    p = cv.perspectiveTransform(centers.reshape(-1, 1, 2), H).reshape(-1, 2)
    x0, y0, x1, y1 = box
    return float(np.mean((p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)))