from __future__ import annotations

from dataclasses import dataclass, field

import cv2 as cv
import numpy as np


MIN_AREA_RATIO = 0.02   
APPROX_EPSILON = 0.02     
SIDE_MARGIN = 0.15         
MAX_REFINE_SHIFT = 8.0  
OUTER_BAND = 10.0         
                        
@dataclass
class Candidate:
    index: int                   
    quad: np.ndarray             
    area: float                 
    parent: int                  
    child: int                   
    contour: np.ndarray = field(repr=False)
    refined: bool = False   
    children: list = field(default_factory=list, repr=False) 
    inside: dict = field(default_factory=dict, repr=False)      


def find_contours(binary, min_area):
    contours, hierarchy = cv.findContours(binary, cv.RETR_TREE, cv.CHAIN_APPROX_NONE)
    hierarchy = hierarchy[0] if hierarchy is not None else np.empty((0, 4), int)  
    valid = [i for i, c in enumerate(contours) if cv.contourArea(c) >= min_area]
    return contours, hierarchy, valid


def children_of(hierarchy, i):
    children = []
    child = int(hierarchy[i][2])
    while child != -1:
        children.append(child)
        child = int(hierarchy[child][0])
    return children

def approx_quad(contour, epsilon=APPROX_EPSILON):
    peri = cv.arcLength(contour, True)
    approx = cv.approxPolyDP(contour, epsilon * peri, True)
    if len(approx) != 4 or not cv.isContourConvex(approx):
        return None
    return approx.reshape(4, 2).astype(np.float32)


def _intersect(line1, line2):
    vx1, vy1, x1, y1 = line1
    vx2, vy2, x2, y2 = line2
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-6:
        return None
    t = ((x2 - x1) * (-vy2) - (y2 - y1) * (-vx2)) / det
    return np.float32([x1 + t * vx1, y1 + t * vy1])


def refine_with_lines(contour, quad, margin=SIDE_MARGIN, max_shift=MAX_REFINE_SHIFT):
    pts = contour.reshape(-1, 2).astype(np.float32)
    center = quad.mean(axis=0)
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        ab = b - a
        length = float(np.hypot(*ab))
        if length < 1:
            return quad, False
        t = (pts - a) @ ab / (length * length)                
        normal = np.float32([-ab[1], ab[0]]) / length
        if (a - center) @ normal < 0:
            normal = -normal                                   
        d = (pts - a) @ normal                                 
        band = (t > margin) & (t < 1 - margin) & (d > -3) & (d < OUTER_BAND)
        side, d = pts[band], d[band]
        if len(side) < 5:
            return quad, False
        outer = np.sort(d)[int(0.9 * (len(d) - 1))]              
        side = side[d >= outer - 1.5]                           
        lines.append(cv.fitLine(side, cv.DIST_HUBER, 0, 0.01, 0.01).ravel())
    corners = [_intersect(lines[i - 1], lines[i]) for i in range(4)]  
    if any(c is None for c in corners):
        return quad, False
    new = np.float32(corners)
    if np.max(np.hypot(*(new - quad).T)) > max_shift:
        return quad, False
    return new, True


def find_candidates(binary, min_area_ratio=MIN_AREA_RATIO, epsilon=APPROX_EPSILON, refine=True):
    min_area = min_area_ratio * binary.shape[0] * binary.shape[1]
    contours, hierarchy, valid = find_contours(binary, min_area)
    candidates = []
    for i in valid:
        quad = approx_quad(contours[i], epsilon)
        if quad is None:
            continue
        refined = False
        if refine:
            quad, refined = refine_with_lines(contours[i], quad)
        children = children_of(hierarchy, i)
        candidates.append(Candidate(index=i, quad=quad, area=float(cv.contourArea(contours[i])),
                                    parent=int(hierarchy[i][3]), child=int(hierarchy[i][2]),
                                    contour=contours[i], refined=refined, children=children,
                                    inside={c: children_of(hierarchy, c) for c in children}))
    candidates.sort(key=lambda c: c.area, reverse=True)
    return candidates, contours


def to_full_res(points_small, scale):

    return (np.float32(points_small) + 0.5) / scale - 0.5


def draw_candidates(small_gray, contours, candidates):
    view = cv.cvtColor(small_gray, cv.COLOR_GRAY2BGR) if small_gray.ndim == 2 else small_gray.copy()
    cv.drawContours(view, contours, -1, (90, 90, 90), 1)
    colors = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)]
    for n, cand in enumerate(candidates):
        color = colors[n % len(colors)]
        cv.polylines(view, [np.int32(np.round(cand.quad))], True, color, 2, cv.LINE_AA)
        for x, y in cand.quad:
            cv.circle(view, (int(round(x)), int(round(y))), 3, color, -1, cv.LINE_AA)
        x, y = cand.quad.min(axis=0)
        cv.putText(view, f"#{n} c{cand.index} p{cand.parent} ch{cand.child}" + (" fit" if cand.refined else ""),
                   (int(x), max(12, int(y) - 4)), cv.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv.LINE_AA)
    return view