from __future__ import annotations

import cv2 as cv
import numpy as np


MIN_ANGLE, MAX_ANGLE = 45.0, 135.0 
MAX_SIDE_RATIO = 4.0               
MIN_LETTERS_PART = 0.5           
LETTER_MIN_PART = 0.02         
LETTER_MAX_PART = 0.9             
SAME_LETTERS = 0.9

def corner_angles(quad):
    angles = []
    for i in range(4):
        v1 = quad[i - 1] - quad[i]
        v2 = quad[(i + 1) % 4] - quad[i]
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        angles.append(float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))))
    return angles


def shape_ok(quad):
    angles = corner_angles(quad)
    if min(angles) < MIN_ANGLE or max(angles) > MAX_ANGLE:
        return False, f"angle {min(angles):.0f}-{max(angles):.0f}"
    sides = [float(np.linalg.norm(quad[(i + 1) % 4] - quad[i])) for i in range(4)]
    if max(sides) / max(min(sides), 1e-9) > MAX_SIDE_RATIO:
        return False, "sides"
    return True, ""


def count_letters(cand, contours, min_rows=8, max_rows=16):
    smallest_cell = cand.area / (max_rows * max_rows)
    biggest_cell = cand.area / (min_rows * min_rows)
    low, high = LETTER_MIN_PART * smallest_cell, LETTER_MAX_PART * biggest_cell
    count = 0
    inside = 0
    for child in cand.children:
        area = cv.contourArea(contours[child])
        if low <= area <= high:
            count += 1
        elif area > high:                               
            letters = sum(low <= cv.contourArea(contours[i]) <= high for i in cand.inside[child])
            if letters >= MIN_LETTERS_PART * min_rows * min_rows:
                inside = max(inside, letters)          
            else:
                count += letters
    return max(count, inside)                           

def choose_grid(candidates, contours, min_rows=8, max_rows=16):
    min_letters = int(MIN_LETTERS_PART * min_rows * min_rows)
    table = []
    best, best_letters = None, 0
    for cand in candidates:
        ok, reason = shape_ok(cand.quad)
        letters = count_letters(cand, contours, min_rows, max_rows) if ok else 0
        if ok and letters < min_letters:
            reason = f"letters {letters}<{min_letters}"
        table.append([cand, letters, reason])
        if reason == "" and letters >= SAME_LETTERS * best_letters:    
            best, best_letters = cand, letters
    for row in table:                                   
        if row[0] is not best and row[2] == "":
            row[2] = "fewer letters"
    return best, best_letters, table


def draw_choice(small_gray, table, best, corners_small=None):
    view = cv.cvtColor(small_gray, cv.COLOR_GRAY2BGR) if small_gray.ndim == 2 else small_gray.copy()
    for n, (cand, letters, reason) in enumerate(table):
        color = (0, 255, 0) if cand is best else (0, 0, 255)
        cv.polylines(view, [np.int32(np.round(cand.quad))], True, color, 2 if cand is best else 1, cv.LINE_AA)
        text = f"c{cand.index}: letters {letters}" + (" <- grid" if cand is best else f"  X {reason}")
        cv.putText(view, text, (5, 15 + 15 * n), cv.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv.LINE_AA)
    if corners_small is not None:
        for pt, label in zip(np.int32(np.round(corners_small)), ["TL", "TR", "BR", "BL"]):
            cv.circle(view, (int(pt[0]), int(pt[1])), 4, (0, 255, 255), -1)
            cv.putText(view, label, (int(pt[0]) + 5, int(pt[1]) - 5), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return view