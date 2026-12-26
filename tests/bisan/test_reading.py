import cv2
import numpy as np
import pytest

from ar_wordsearch.bisan import LetterReader, WordSearcher
from ar_wordsearch.bisan.templates import (LETTERS, TEMPLATE_BLURS, TEMPLATES_DIR,
                                           build_template_bank, count_holes,
                                           default_fonts, normalize_letter)
from ar_wordsearch.types import GridDetection, MatchStatus

FONT = "LiberationSans-Regular"
CELL = 40


def make_sheet(rows: list[str]) -> np.ndarray:
    def tile(ch):
        if ch == " ":
            return np.full((CELL, CELL), 255, np.uint8)
        path = TEMPLATES_DIR / FONT / f"{ch}.png"
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        return cv2.resize(img, (CELL, CELL), interpolation=cv2.INTER_AREA)
    return np.vstack([np.hstack([tile(ch) for ch in row]) for row in rows])


def make_grid(warped: np.ndarray) -> GridDetection:
    rows, cols = warped.shape[0] // CELL, warped.shape[1] // CELL
    return GridDetection(np.zeros((4, 2)), rows, cols, np.eye(3), np.eye(3), warped, CELL)


@pytest.fixture(scope="module")
def reader():
    return LetterReader()


def test_bank_has_at_least_four_fonts():
    assert len(default_fonts()) >= 4
    bank = build_template_bank(default_fonts())
    assert sorted(bank) == list(LETTERS)
    assert all(len(t) == len(default_fonts()) * len(TEMPLATE_BLURS) for t in bank.values())


@pytest.mark.parametrize("letter,holes", [("B", 2), ("O", 1), ("A", 1), ("C", 0), ("X", 0)])
def test_holes(letter, holes):
    assert count_holes(build_template_bank([FONT])[letter][0]) == holes


def test_reads_alphabet_with_grid_lines_and_shadow(reader):
    rows = [LETTERS[i:i + 13] for i in (0, 13)]
    sheet = make_sheet(rows)
    sheet[::CELL, :] = 0
    sheet[:, ::CELL] = 0
    shaded = (sheet * np.linspace(0.35, 1.0, sheet.shape[1])).astype(np.uint8)
    reading = reader.read_all_orientations(make_grid(cv2.cvtColor(shaded, cv2.COLOR_GRAY2BGR)))[0]
    assert ["".join(r) for r in reading.letters()] == rows
    assert all(len(c.top3) == 3 for row in reading.cells for c in row)


def test_empty_cell_is_unknown(reader):
    reading = reader.read_all_orientations(make_grid(make_sheet(["A B"])))[0]
    assert reading.letters() == [["A", "?", "B"]]
    assert not normalize_letter(np.full((34, 34), 200, np.uint8)).any()


def test_faint_edge_is_not_read_as_letter():
    cell = np.full((64, 64), 250, np.uint8)
    cv2.line(cell, (20, 12), (20, 52), 185, 6)
    cv2.line(cell, (20, 52), (44, 52), 185, 6)
    assert not normalize_letter(cell).any()


@pytest.mark.parametrize("k", range(4))
def test_orientation_is_chosen_by_words(k):
    reader = LetterReader()
    reader.set_words(["SWIMS", "NOON", "PIXEL"])
    rows = ["SWIMSQ", "NOONZH", "PIXELX", "HZSNOX"]
    warped = np.ascontiguousarray(np.rot90(make_sheet(rows), k))
    reading = reader.read(make_grid(warped))
    assert reading.rotation_k == (-k) % 4
    assert ["".join(r) for r in reading.letters()] == rows
    matches = WordSearcher().search(reading, ["PIXEL"])
    assert matches[0].status == MatchStatus.FOUND


def test_ncc_equals_opencv_match_template(reader):
    bank = build_template_bank([FONT])
    a = cv2.GaussianBlur(np.float32(bank["O"][0]), (3, 3), 0)
    b = cv2.GaussianBlur(np.float32(bank["Q"][0]), (3, 3), 0)
    expected = cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0]
    ours = reader._to_vectors(bank["O"]) @ reader._to_vectors(bank["Q"]).T
    assert ours[0, 0] == pytest.approx(expected, abs=1e-3)
