import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))     

from ar_wordsearch.bisan import LetterReader, OverlayRenderer, WordSearcher
from ar_wordsearch.types import (CellPrediction, GridDetection, GridReading,
                                 MatchStatus, WordMatch)

HANDOFF = ROOT / "data" / "snapshots" / "handoff"
RESULTS = ROOT / "data" / "results" / "handoff"

WORDS = "CAMERA PIXEL KERNEL FILTER CORNER VISION MATRIX EDGE ROBOT".split()
ABSENT = {"ROBOT"}    

SHEET_1 = """ELSBKQGBCN NGCHCERNBS DHDUUSRBSS MBHEBRMNEJ CAMERAROEN
             PERDTESIJL IRVRTFDSSS XUILGLDIRW EXICSBTVGP LFVRRENROC""".split()
SHEET_2 = """MQLEXVGIOCAH TOADICWPNOAQ UXNSCLYBGRZB SLIVFATGXNLS YOLSJVMKSECP NFWPSEZEORVU
             FFZFRKGVRXQL GLEXIPSDIADE CDNBSISREISN KDLJRJTYORGR IEDTZADWZPHE KREXMFILTERK""".split()

def _block(row: int, first: int, last: int) -> set:
    return {(row, c) for c in range(first, last + 1)}


_BIG_HAND = (_block(3, 5, 6) | _block(4, 3, 7) | _block(5, 2, 6) | _block(6, 1, 6)
             | _block(7, 0, 5) | _block(8, 0, 5) | _block(9, 0, 7))
OCCLUDED = {
    "20261222_031806_000152_raw": _BIG_HAND,
    "20261222_031815_000348_raw": {(9, 0)},
    "20261222_031819_000425_raw": {(5, 1), (6, 0), (7, 0)},
    "20261222_031844_000088_raw": {(6, 0), (6, 1), (7, 0)},
    "20261222_031847_000141_raw": {(6, 0), (7, 0)},
    "20261222_222730_000087_raw": {(9, 0)},
    "20261222_222732_000103_raw": {(9, 0)},
    "20261222_222740_000306_raw": {(8, 0), (9, 0), (9, 1)},
    "20261222_222743_000350_raw": {(8, 0), (9, 0)},
    "20261222_222751_000486_raw": {(9, 0)},
    "20261222_031810_000213_raw": {(6, 9), (7, 8), (7, 9), (8, 7), (8, 8), (8, 9), (9, 6), (9, 7), (9, 8), (9, 9)},
    "20261222_222748_000455_raw": {(0, 0), (1, 0), (2, 0), (9, 0)},
}

KNOWN_HARD = {
    "20261222_222740_000306_raw": {(8, 1)},         
    "20261222_222743_000350_raw": {(3, 0), (4, 2)},  
    "20261222_223053_000126_raw": {(0, 5)},          
    "20261222_223058_000200_raw": {(0, 5)},          
    "20261222_031819_000425_raw": {(8, 0)},        
}

SAMPLES = sorted(HANDOFF.glob("*.json"))


def load_grid(path: Path) -> GridDetection:
    d = json.loads(path.read_text())
    data = np.fromfile(path.parent / d["warped"], np.uint8)
    return GridDetection(np.array(d["corners"]), d["rows"], d["cols"], np.array(d["H"]),
                         np.array(d["H_inv"]), cv2.imdecode(data, cv2.IMREAD_COLOR),
                         d["cell_size"], d["confidence"])


def run_sample(reader: LetterReader, path: Path) -> dict:
    grid = load_grid(path)
    truth = SHEET_2 if grid.rows == 12 else SHEET_1
    start = time.perf_counter()
    reading = reader.read(grid)
    elapsed = (time.perf_counter() - start) * 1000
    matches = WordSearcher().search(reading, WORDS)
    hidden = OCCLUDED.get(path.stem, set())
    wrong = [(r, c, truth[r][c], reading.cells[r][c].letter)
             for r in range(reading.rows) for c in range(reading.cols)
             if reading.cells[r][c].letter != truth[r][c]]
    return {"grid": grid, "reading": reading, "matches": matches, "ms": elapsed,
            "truth": truth, "hidden": hidden,
            "errors": [e for e in wrong if e[:2] not in hidden],
            "hidden_errors": [e for e in wrong if e[:2] in hidden]}


def required_words(truth: list[str], hidden: set) -> set[str]:
    perfect = GridReading([[CellPrediction(ch, 1.0, [(ch, 1.0)]) for ch in row] for row in truth])
    return {m.word for m in WordSearcher().search(perfect, WORDS)
            if m.status == MatchStatus.FOUND and not set(m.cells) & hidden}


@pytest.fixture(scope="module")
def reader():
    r = LetterReader()
    r.set_words(WORDS)
    return r


if not SAMPLES:
    pytest.skip("لا توجد ملفات في data/snapshots/handoff", allow_module_level=True)


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.stem)
def test_detection_output_is_consistent(path):
    g = load_grid(path)
    h, w = g.warped.shape[:2]
    assert (h, w) == (g.rows * g.cell_size, g.cols * g.cell_size)
    assert np.allclose(g.H @ g.H_inv / (g.H @ g.H_inv)[2, 2], np.eye(3), atol=1e-3)

    mapped = cv2.perspectiveTransform(np.float64(g.corners)[None], g.H)[0]
    assert np.allclose(mapped, [[0, 0], [w, 0], [w, h], [0, h]], atol=2.0)


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.stem)
def test_reading_and_search(reader, path):
    res = run_sample(reader, path)
    known = KNOWN_HARD.get(path.stem, set())
    new_errors = [e for e in res["errors"] if e[:2] not in known]
    assert not new_errors, f"حروف خاطئة (صف، عمود، الصحيح، المقروء): {new_errors}"
    found = {m.word for m in res["matches"] if m.status != MatchStatus.NOT_FOUND}
    assert not found & ABSENT
    assert required_words(res["truth"], res["hidden"] | known) <= found
    if res["errors"]:
        pytest.xfail(f"أخطاء معروفة: {res['errors']}")


def member3_data(path: Path, res: dict, out_dir: Path) -> dict:
    grid = json.loads(path.read_text())       
    warped = path.parent / grid["warped"]
    grid["warped"] = Path(os.path.relpath(warped, out_dir)).as_posix()
    reading = res["reading"]
    return {
        "words": WORDS,
        "grid": grid,
        "reading": {                             
            "rotation_k": reading.rotation_k,
            "rows": reading.rows,
            "cols": reading.cols,
            "cells": [[{"letter": c.letter, "confidence": c.confidence, "top3": c.top3}
                       for c in row] for row in reading.cells],
        },
        "matches": [{                           
            "word": m.word, "status": m.status.name, "start": m.start,
            "direction": m.direction, "cells": m.cells, "color_bgr": m.color,
        } for m in res["matches"]],
        "overlay": f"{path.stem}_overlay.png",
    }


def load_member3_input(path: Path):
    d = json.loads(path.read_text(encoding="utf-8"))
    g = d["grid"]
    image = cv2.imdecode(np.fromfile(path.parent / g["warped"], np.uint8), cv2.IMREAD_COLOR)
    grid = GridDetection(np.array(g["corners"]), g["rows"], g["cols"], np.array(g["H"]),
                         np.array(g["H_inv"]), image, g["cell_size"], g["confidence"])
    cells = [[CellPrediction(c["letter"], c["confidence"], [tuple(t) for t in c["top3"]])
              for c in row] for row in d["reading"]["cells"]]
    reading = GridReading(cells, d["reading"]["rotation_k"])
    matches = [WordMatch(m["word"], MatchStatus[m["status"]],
                         tuple(m["start"]) if m["start"] else None,
                         tuple(m["direction"]) if m["direction"] else None,
                         [tuple(c) for c in m["cells"]], tuple(m["color_bgr"]))
               for m in d["matches"]]
    return grid, reading, matches


def write_member3_json(path: Path, res: dict, out_dir: Path) -> Path:
    target = out_dir / f"{path.stem}.json"
    target.write_text(json.dumps(member3_data(path, res, out_dir), indent=1),
                      encoding="utf-8")
    return target


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.stem)
def test_member3_json_is_lossless(reader, path, tmp_path):
    res = run_sample(reader, path)
    try:
        target = write_member3_json(path, res, tmp_path)
    except ValueError:     
        pytest.skip("tmp_path on another drive")
    grid, reading, matches = load_member3_input(target)
    assert (grid.rows, grid.cols) == (res["grid"].rows, res["grid"].cols)
    assert np.array_equal(grid.warped, res["grid"].warped)
    assert reading == res["reading"]
    assert matches == res["matches"]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    reader, renderer = LetterReader(), OverlayRenderer()
    reader.set_words(WORDS)
    print(f"{'sample':30} k  ms  errors  hidden  missing words")
    for path in SAMPLES:
        res = run_sample(reader, path)
        missing = [m.word for m in res["matches"] if m.status == MatchStatus.NOT_FOUND]
        print(f"{path.stem:30} {res['reading'].rotation_k} {res['ms']:3.0f} "
              f"{len(res['errors']):6} {len(res['hidden_errors']):7}  {', '.join(missing)}")

        image = cv2.resize(res["grid"].warped, None, fx=2, fy=2)
        canvas = cv2.resize(renderer.render(res["grid"], res["matches"]), None, fx=2, fy=2)
        alpha = canvas[..., 3:] / 255
        image = np.uint8(image * (1 - alpha) + canvas[..., :3] * alpha)
        image = renderer.draw_status_bar(image, res["matches"], "TEST", 1000 / res["ms"])
        cv2.imencode(".png", image)[1].tofile(RESULTS / f"{path.stem}.png")

        overlay = renderer.render(res["grid"], res["matches"])
        cv2.imencode(".png", overlay)[1].tofile(RESULTS / f"{path.stem}_overlay.png")
        write_member3_json(path, res, RESULTS)
    print("json + overlay + preview:", RESULTS)


if __name__ == "__main__":
    main()