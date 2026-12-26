"""تقييم القارئ:
Confusion Matrix
للقطات الحقيقية، صور الأخطاء، والإيجابيات الكاذبة"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from ..types import GridDetection, MatchStatus
from .experiments import (RESULTS, CONDITIONS, as_grid, distort, find_test_fonts,
                          render_sheet, save_confusion)
from .letter_reader import LetterReader
from .templates import LETTERS
from .word_search import DIRECTIONS, WordSearcher

HANDOFF = Path(__file__).resolve().parents[2] / "data" / "snapshots" / "handoff"

ABSENT_WORDS = ["CODE", "LENS", "PIXEL", "ROBOT", "CAMERA", "FILTER", "QUARTZ", "CONTOUR"]
NEAR_MISS = [("COLOR", "CQLOR"), ("CAMERA", "GAMERA"), ("VISION", "UISION"),
             ("PIXEL", "PLXEL"), ("FILTER", "EILTER"), ("CORNER", "CORNEP")]


def truly_present(letters: np.ndarray, word: str) -> bool:
    rows, cols = letters.shape
    for r in range(rows):
        for c in range(cols):
            for dr, dc in DIRECTIONS:
                end_r, end_c = r + dr * (len(word) - 1), c + dc * (len(word) - 1)
                if 0 <= end_r < rows and 0 <= end_c < cols and all(
                        letters[r + dr * i, c + dc * i] == ch for i, ch in enumerate(word)):
                    return True
    return False


def false_positives(reader: LetterReader, trials: int = 60, size: int = 12, seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    fonts = find_test_fonts()
    searcher = WordSearcher(reader.cfg)
    out = {name: {"checked": 0, "false_found": 0, "false_unsure": 0, "words": {}}
           for name in ("random_grid", "near_miss")}
    for t in range(trials):
        for name in out:
            letters = rng.choice(list(LETTERS), (size, size))
            words = ABSENT_WORDS
            if name == "near_miss":
                words = [w for w, _ in NEAR_MISS]
                for row, (_, planted) in zip(rng.permutation(size), NEAR_MISS):
                    start = rng.integers(size - len(planted) + 1)
                    letters[row, start:start + len(planted)] = list(planted)
            warped = distort(render_sheet(letters, fonts[t % len(fonts)]),
                             CONDITIONS[t % len(CONDITIONS)], rng)
            reading = reader.read_all_orientations(as_grid(warped, size, size))[0]
            best = {}
            for m in searcher.search(reading, words):
                if m.status != MatchStatus.NOT_FOUND:
                    if best.get(m.word) != MatchStatus.FOUND:
                        best[m.word] = m.status
            for word in words:
                if truly_present(letters, word):
                    continue
                out[name]["checked"] += 1
                if word in best:
                    key = "false_found" if best[word] == MatchStatus.FOUND else "false_unsure"
                    out[name][key] += 1
                    out[name]["words"][word] = out[name]["words"].get(word, 0) + 1
    for stats in out.values():
        stats["rate"] = round((stats["false_found"] + stats["false_unsure"])
                              / max(1, stats["checked"]), 4)
    return out


def load_sample(path: Path) -> GridDetection:
    d = json.loads(path.read_text(encoding="utf-8"))
    image = cv2.imdecode(np.fromfile(path.parent / d["warped"], np.uint8), cv2.IMREAD_COLOR)
    return GridDetection(np.array(d["corners"]), d["rows"], d["cols"], np.array(d["H"]),
                         np.array(d["H_inv"]), image, d["cell_size"], d["confidence"])


def real_snapshots(reader: LetterReader) -> dict:
    import sys
    sys.path.insert(0, str(HANDOFF.parents[2] / "tests" / "bisan"))
    from test_jana_handoff import OCCLUDED, SHEET_1, SHEET_2, WORDS

    reader.set_words(WORDS)
    confusion = np.zeros((26, 27), int)
    errors, crops = [], []
    samples = sorted(HANDOFF.glob("*.json"))
    for path in samples:
        grid = load_sample(path)
        truth = SHEET_2 if grid.rows == 12 else SHEET_1
        reading = reader.read(grid)
        k = reading.rotation_k
        upright = np.ascontiguousarray(np.rot90(grid.warped, k))
        size = int(grid.cell_size)
        for r in range(reading.rows):
            for c in range(reading.cols):
                if (r, c) in OCCLUDED.get(path.stem, set()):
                    continue
                cell, true_ch = reading.cells[r][c], truth[r][c]
                col = LETTERS.index(cell.letter) if cell.letter in LETTERS else 26
                confusion[LETTERS.index(true_ch), col] += 1
                if cell.letter != true_ch:
                    errors.append([path.stem, r, c, true_ch, cell.letter,
                                   round(cell.confidence, 3),
                                   " ".join(f"{l}:{v:.3f}" for l, v in cell.top3)])
                    crop = upright[r * size:(r + 1) * size, c * size:(c + 1) * size]
                    crop = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_NEAREST)
                    label = np.full((160, 200, 3), 255, np.uint8)
                    cv2.putText(label, f"#{len(errors)}  {true_ch} -> {cell.letter}", (12, 90),
                                cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 0, 0), 1, cv2.LINE_AA)
                    crops.append(np.vstack([np.hstack([crop, label]),
                                            np.full((4, 360, 3), (0, 0, 255), np.uint8)]))

    save_confusion(confusion, "confusion_real")
    with open(RESULTS / "errors_real.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["sample", "row", "col", "true", "read", "confidence", "top3"])
        out.writerows(errors)
    if crops:
        cv2.imencode(".png", np.vstack(crops))[1].tofile(RESULTS / "errors_real.png")

    cells = int(confusion.sum())
    present = [LETTERS[i] for i in range(26) if confusion[i].sum()]
    return {"samples": len(samples), "visible_cells": cells, "errors": len(errors),
            "accuracy": round(1 - len(errors) / max(1, cells), 4),
            "letters_covered": len(present),
            "letters_missing": sorted(set(LETTERS) - set(present))}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    reader = LetterReader()
    summary = {"real_snapshots": real_snapshots(reader),
               "test_fonts": [Path(f).stem for f in find_test_fonts()],
               "false_positives": false_positives(reader)}
    (RESULTS / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
