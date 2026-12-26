import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..types import GridDetection, MatchStatus
from . import letter_reader
from .letter_reader import LetterReader
from .templates import LETTERS, _render_ttf
from .word_search import WordSearcher

RESULTS = Path(__file__).resolve().parents[2] / "data" / "results"
CELL = 40
TEST_FONTS = [
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/truetype/google-fonts/ofl/roboto/Roboto[wdth,wght].ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf",
]
WINDOWS_FONTS = [f"C:/Windows/Fonts/{name}.ttf"
                 for name in ("verdana", "tahoma", "georgia", "trebuc", "consola")]
CONDITIONS = ["clean", "noise", "blur", "motion", "shadow", "tilt"]


def find_test_fonts() -> list[str]:
    fonts = [f for f in TEST_FONTS + WINDOWS_FONTS if Path(f).exists()]
    if not fonts:
        raise RuntimeError("لا يوجد أي خط اختبار")
    return fonts


def save_confusion(confusion: np.ndarray, name: str) -> None:
    """CSV وصورة حرارية: 26 صفاً و 27 عموداً (الأخير "?")."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    columns = list(LETTERS) + ["?"] * (confusion.shape[1] - 26)
    with open(RESULTS / f"{name}.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["true\\pred", *columns])
        out.writerows([ch, *row] for ch, row in zip(LETTERS, confusion.tolist()))
    heat = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    heat = np.uint8(255 - 255 * np.sqrt(heat))
    img = np.full((27 * 24, (len(columns) + 1) * 24), 255, np.uint8)
    img[24:, 24:] = cv2.resize(heat, (len(columns) * 24, 26 * 24),
                               interpolation=cv2.INTER_NEAREST)
    for i, ch in enumerate(LETTERS):
        cv2.putText(img, ch, (6, 24 * (i + 1) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA)
    for i, ch in enumerate(columns):
        cv2.putText(img, ch, (24 * (i + 1) + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA)
    cv2.imencode(".png", img)[1].tofile(RESULTS / f"{name}.png")


def render_sheet(letters: np.ndarray, font: str) -> np.ndarray:
    """شبكة مسطّحة: حبر أسود على أبيض."""
    glyphs = {ch: cv2.resize(_render_ttf(ch, font), (CELL, CELL), interpolation=cv2.INTER_AREA)
              for ch in LETTERS}
    return 255 - np.vstack([np.hstack([glyphs[ch] for ch in row]) for row in letters])


def distort(sheet: np.ndarray, condition: str, rng) -> np.ndarray:
    """يحاكي الكاميرا: إسقاط على فريم ثم تسطيح بزوايا فيها خطأ بسيط."""
    h, w = sheet.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    fit = 600 / max(h, w)
    dst = src * fit + [300, 60]
    if condition == "tilt":
        dst += np.float32([[60, 40], [-60, 40], [30, -10], [-30, -10]])
    H = cv2.getPerspectiveTransform(src, np.float32(dst))
    frame = cv2.warpPerspective(sheet, H, (1280, 720), borderValue=255).astype(np.float32)

    if condition == "noise":
        frame += rng.normal(0, 18, frame.shape)
    elif condition == "blur":
        frame = cv2.GaussianBlur(frame, (0, 0), 1.3)
    elif condition == "motion":
        frame = cv2.filter2D(frame, -1, np.full((1, 7), 1 / 7, np.float32))
    elif condition == "shadow":
        frame *= np.linspace(0.3, 1.0, frame.shape[1], dtype=np.float32)
    frame = np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)

    corners = np.float32(dst + rng.normal(0, 0.8, (4, 2)))
    return cv2.warpPerspective(frame, cv2.getPerspectiveTransform(corners, src), (w, h))


def as_grid(warped: np.ndarray, rows: int, cols: int) -> GridDetection:
    corners = np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]]) * CELL
    return GridDetection(corners, rows, cols, np.eye(3), np.eye(3), warped, CELL)


def evaluate(reader: LetterReader, samples) -> tuple[np.ndarray, list]:
    """confusion[الصحيح][المقروء] وقائمة الأخطاء (عند الاتجاه الصحيح)."""
    confusion = np.zeros((26, 27), int)    # العمود الأخير "?"
    errors = []
    for truth, grid, font, condition in samples:
        reading = reader.read_all_orientations(grid)[0]
        for (r, c), true_ch in np.ndenumerate(truth):
            cell = reading.cells[r][c]
            col = LETTERS.index(cell.letter) if cell.letter in LETTERS else 26
            confusion[LETTERS.index(true_ch), col] += 1
            if cell.letter != true_ch:
                errors.append((true_ch, cell.letter, round(cell.confidence, 3),
                               condition, Path(font).stem, [t[0] for t in cell.top3]))
    return confusion, errors


def make_samples(rng, per_case: int = 2):
    fonts = find_test_fonts()
    samples = []
    for font in fonts:
        for condition in CONDITIONS:
            for _ in range(per_case):
                letters = rng.permutation(np.array(list(LETTERS * 6))[:144]).reshape(12, 12)
                grid = as_grid(distort(render_sheet(letters, font), condition, rng), 12, 12)
                samples.append((letters, grid, font, condition))
    return samples


def place_words(rng, words: list[str], size: int = 14) -> np.ndarray:
    """شبكة عشوائية مزروعة فيها الكلمات باتجاهات عشوائية."""
    directions = [(0, 1), (1, 0), (1, 1), (-1, 1), (0, -1), (-1, 0), (-1, -1), (1, -1)]
    grid = np.full((size, size), "", dtype="<U1")
    for word in words:
        while True:
            dr, dc = directions[rng.integers(8)]
            r, c = rng.integers(size, size=2)
            path = [(r + dr * i, c + dc * i) for i in range(len(word))]
            if all(0 <= a < size and 0 <= b < size and grid[a, b] in ("", ch)
                   for (a, b), ch in zip(path, word)):
                for (a, b), ch in zip(path, word):
                    grid[a, b] = ch
                break
    empty = grid == ""
    grid[empty] = rng.choice(list(LETTERS), int(empty.sum()))
    return grid


def end_to_end(reader: LetterReader, rng, trials: int = 60) -> dict:
    present = ["PYTHON", "CAMERA", "VISION", "PIXEL", "CORNER", "MATRIX", "NOISE"]
    absent = ["ZEBRA", "QUARTZ", "GALAXY"]
    words = present + absent
    searcher = WordSearcher(reader.cfg)
    reader.set_words(words)
    fonts = find_test_fonts()
    stats = dict(found=0, unsure=0, missed=0, false_positive=0, wrong_orientation=0)
    for t in range(trials):
        letters = place_words(rng, present)
        k = t % 4   # الورقة مدوّرة
        warped = distort(render_sheet(letters, fonts[t % len(fonts)]),
                         CONDITIONS[t % len(CONDITIONS)], rng)
        reading = reader.read(as_grid(np.ascontiguousarray(np.rot90(warped, k)), 14, 14))
        stats["wrong_orientation"] += reading.rotation_k != (-k) % 4
        best = {}
        for m in searcher.search(reading, words):
            if m.status != MatchStatus.NOT_FOUND:
                best[m.word] = m.status
        for word in present:
            key = {MatchStatus.FOUND: "found", MatchStatus.FOUND_UNSURE: "unsure"}.get(
                best.get(word), "missed")
            stats[key] += 1
        stats["false_positive"] += sum(word in best for word in absent)
    stats.update(trials=trials, present_total=trials * len(present),
                 absent_total=trials * len(absent))
    return stats


def timing(reader: LetterReader, rng, repeats: int = 20) -> dict:
    letters = rng.choice(list(LETTERS), (16, 16))
    grid = as_grid(render_sheet(letters, find_test_fonts()[0]), 16, 16)
    searcher, words = WordSearcher(reader.cfg), ["PYTHON"] * 10
    reader.set_words(words)
    read_ms, search_ms = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        reading = reader.read(grid)
        t1 = time.perf_counter()
        searcher.search(reading, words)
        read_ms.append((t1 - t0) * 1000)
        search_ms.append((time.perf_counter() - t1) * 1000)
    return {"grid": "16x16", "words": 10,
            "read_4_orientations_ms_median": round(float(np.median(read_ms)), 1),
            "search_ms_median": round(float(np.median(search_ms)), 1)}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    reader = LetterReader()
    samples = make_samples(np.random.default_rng(0))
    total = sum(truth.size for truth, *_ in samples)
    summary = {"test_fonts": sorted({Path(s[2]).stem for s in samples}), "cells": total}

    # # أثر الميزة الثانية (نسبة الأبعاد وعدد الثقوب)
    # aspect_w, hole_w = letter_reader.ASPECT_WEIGHT, letter_reader.HOLE_WEIGHT
    # pair_regions = letter_reader.PAIR_REGIONS
    # for name, a, h in [("ncc_only", 0, 0), ("ncc_aspect", aspect_w, 0),
    #                    ("ncc_aspect_holes", aspect_w, hole_w),
    #                    ("ncc_aspect_holes_pairs", aspect_w, hole_w)]:
    #     letter_reader.ASPECT_WEIGHT, letter_reader.HOLE_WEIGHT = a, h
    # أثر الميزة الثانية (اتجاه الحواف، نسبة الأبعاد، عدد الثقوب)
    gradient_w, aspect_w, hole_w = (letter_reader.GRADIENT_WEIGHT, letter_reader.ASPECT_WEIGHT,
                                    letter_reader.HOLE_WEIGHT)
    pair_regions = letter_reader.PAIR_REGIONS
    for name, g, a, h in [("ncc_only", 0, 0, 0), ("ncc_aspect", 0, 0.08, 0), ("ncc_holes", 0, 0, 0.04),
                          ("ncc_gradient", gradient_w, 0, 0),
                          ("final_with_pairs", gradient_w, aspect_w, hole_w)]:     # الأخيرة هي إعدادات البرنامج
        letter_reader.GRADIENT_WEIGHT, letter_reader.ASPECT_WEIGHT, letter_reader.HOLE_WEIGHT = g, a, h
        
        letter_reader.PAIR_REGIONS = pair_regions if name.endswith("pairs") else {}
        confusion, errors = evaluate(reader, samples)
        summary[f"accuracy_{name}"] = round(1 - len(errors) / total, 4)

    summary["accuracy_by_condition"] = {
        c: round(1 - sum(e[3] == c for e in errors) / sum(s[0].size for s in samples if s[3] == c), 4)
        for c in CONDITIONS}
    off = confusion[:, :26].copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((int(off[i, j]), LETTERS[i] + "->" + LETTERS[j])
                    for i in range(26) for j in range(26) if off[i, j]), reverse=True)
    summary["top_confusions"] = {pair: n for n, pair in pairs[:10]}
    summary["errors_with_low_confidence"] = round(
        sum(e[2] < reader.cfg.min_confidence for e in errors) / max(1, len(errors)), 3)
    summary["end_to_end"] = end_to_end(reader, np.random.default_rng(1))
    summary["timing"] = timing(reader, np.random.default_rng(2))

    save_confusion(confusion, "confusion_matrix")
    with open(RESULTS / "reading_errors.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["true", "read", "confidence", "condition", "font", "top3"])
        out.writerows([*e[:5], " ".join(e[5])] for e in errors)

    (RESULTS / "reading_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
