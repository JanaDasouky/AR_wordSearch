from __future__ import annotations

import cv2 as cv
import numpy as np



def make_scene(rows=12, cols=12, angle=0.0, tilt=0.0, scale=0.8, noise=0.0, blur=0, seed=0):
    rng = np.random.default_rng(seed)
    cell, frame_px, margin = 60, 8, 80
    gw, gh = cols * cell, rows * cell
    sheet = np.full((gh + 2 * margin, gw + 2 * margin, 3), 250, np.uint8)
    cv.rectangle(sheet, (margin - frame_px, margin - frame_px), (margin + gw + frame_px - 1, margin + gh + frame_px - 1),
                 (20, 20, 20), -1)
    sheet[margin:margin + gh, margin:margin + gw] = 250
    for r in range(rows):
        for c in range(cols):
            ch = chr(65 + rng.integers(26))
            (tw, th), _ = cv.getTextSize(ch, cv.FONT_HERSHEY_DUPLEX, 1.5, 3)
            cv.putText(sheet, ch, (int(margin + (c + .5) * cell - tw / 2), int(margin + (r + .5) * cell + th / 2)),
                       cv.FONT_HERSHEY_DUPLEX, 1.5, (20, 20, 20), 3, cv.LINE_AA)
    inner = np.float32([[margin, margin], [margin + gw, margin], [margin + gw, margin + gh], [margin, margin + gh]])

    h, w = sheet.shape[:2]
    s = scale * 720 / h
    d = tilt * w / 2
    dst = np.float32([[d, d * .5], [w - d, d * .5], [w, h], [0, h]]) * s
    dst -= dst.mean(axis=0)
    t = np.deg2rad(angle)
    dst = dst @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]], np.float32).T + np.float32([640, 360])
    H = cv.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst)
    table = np.clip(np.full((720, 1280, 3), (70, 110, 150)) + rng.normal(0, 8, (720, 1280, 3)), 0, 255).astype(np.uint8)
    mask = cv.warpPerspective(np.full((h, w), 255, np.uint8), H, (1280, 720))
    frame = np.where(mask[..., None] > 0, cv.warpPerspective(sheet, H, (1280, 720)), table)
    if blur > 1:
        k = np.zeros((blur, blur), np.float32)
        k[blur // 2, :] = 1.0 / blur
        frame = cv.filter2D(frame, -1, k)
    if noise > 0:
        frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    return frame, cv.perspectiveTransform(inner.reshape(-1, 1, 2), H).reshape(4, 2)



def add_finger(frame, corners, side=3, t=0.5, width=35, length=250, color=(120, 150, 200)):
    corners = np.float32(corners)
    a, b = corners[side], corners[(side + 1) % 4]
    p = a + t * (b - a)                                   
    out = p - corners.mean(axis=0)
    out = out / np.hypot(*out)               
    tip, base = p - out * length * 0.35, p + out * length
    finger = frame.copy()
    cv.line(finger, (int(base[0]), int(base[1])), (int(tip[0]), int(tip[1])), color, width, cv.LINE_AA)
    cv.circle(finger, (int(tip[0]), int(tip[1])), width // 2, color, -1, cv.LINE_AA)
    return finger

def no_grid_frames():
    rng = np.random.default_rng(0)
    table = np.full((720, 1280, 3), (70, 110, 150), np.uint8)
    noise = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    text_page = np.full((720, 1280, 3), 245, np.uint8)                
    for i in range(14):
        cv.putText(text_page, "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG", (60, 60 + 45 * i),
                   cv.FONT_HERSHEY_DUPLEX, 1.2, (20, 20, 20), 2, cv.LINE_AA)
    chess = np.kron((np.indices((12, 20)).sum(axis=0) % 2) * 200 + 30, np.ones((60, 64))).astype(np.uint8)
    empty_box = table.copy()                                          
    cv.rectangle(empty_box, (300, 100), (980, 620), (250, 250, 250), -1)
    cv.rectangle(empty_box, (380, 160), (900, 560), (20, 20, 20), 8)
    return {"table": table, "noise": noise, "text page": text_page,
            "chessboard": cv.cvtColor(chess, cv.COLOR_GRAY2BGR), "empty box": empty_box}


