import numpy as np
import pytest

from ar_wordsearch.bisan import OverlayRenderer, WordSearcher
from ar_wordsearch.rotation import (rotate_cell, rotate_image, rotated_shape,
                                    unrotate_cell, unrotate_overlay)
from ar_wordsearch.types import (CellPrediction, GridDetection, GridReading,
                                 MatchStatus, WordMatch)


def make_reading(rows: list[str], k: int = 0) -> GridReading:
    cells = [[CellPrediction(ch, 0.95, [(ch, 0.95)]) for ch in row] for row in rows]
    return GridReading(cells, rotation_k=k)


def make_grid(rows=4, cols=5, cell=40) -> GridDetection:
    return GridDetection(np.zeros((4, 2)), rows, cols, np.eye(3), np.eye(3),
                         np.full((rows * cell, cols * cell), 255, np.uint8), cell)


@pytest.mark.parametrize("direction", [(0, 1), (1, 0), (1, 1), (-1, 1),
                                       (0, -1), (-1, 0), (-1, -1), (1, -1)])
def test_all_eight_directions(direction):
    dr, dc = direction
    grid = [["X"] * 7 for _ in range(7)]
    for i, ch in enumerate("CAT"):
        grid[3 + dr * i][3 + dc * i] = ch
    [match] = WordSearcher().search(make_reading(["".join(r) for r in grid]), ["cat"])
    assert match.status == MatchStatus.FOUND
    assert match.start == (3, 3) and match.direction == direction
    assert match.word == "cat"      


def test_absent_repeated_and_palindrome():
    reading = make_reading(["CATQ", "LEVE", "QQQL", "CATQ"])
    matches = WordSearcher().search(reading, ["CAT", "LEVEL", "DOG"])
    assert [m.status for m in matches if m.word == "DOG"] == [MatchStatus.NOT_FOUND]
    assert len([m for m in matches if m.word == "CAT"]) == 2
    palindrome = WordSearcher().search(make_reading(["LEVEL"]), ["LEVEL"])
    assert len(palindrome) == 1     


def test_crossing_words_share_cell():
    matches = WordSearcher().search(make_reading(["CAT", "XRX", "XTX"]), ["CAT", "ART"])
    assert all(m.status == MatchStatus.FOUND for m in matches)
    assert set(matches[0].cells) & set(matches[1].cells) == {(0, 1)}
    assert matches[0].color != matches[1].color


def test_tolerant_only_replaces_low_confidence_cells():
    reading = make_reading(["OREEN"])
    reading.cells[0][0] = CellPrediction("O", 0.40, [("O", 0.90), ("G", 0.88)])
    [match] = WordSearcher().search(reading, ["GREEN"])
    assert match.status == MatchStatus.FOUND_UNSURE

    reading.cells[0][0].confidence = 0.90      
    [match] = WordSearcher().search(reading, ["GREEN"])
    assert match.status == MatchStatus.NOT_FOUND


def test_exact_match_through_weak_cell_is_unsure():
    reading = make_reading(["CAT"])
    reading.cells[0][0].confidence = 0.40
    [match] = WordSearcher().search(reading, ["CAT"])
    assert match.status == MatchStatus.FOUND_UNSURE


def test_tolerant_never_guesses_short_words():
    reading = make_reading(["OAT"])
    reading.cells[0][0] = CellPrediction("O", 0.1, [("O", 0.6), ("C", 0.59)])
    [match] = WordSearcher().search(reading, ["CAT"])
    assert match.status == MatchStatus.NOT_FOUND


@pytest.mark.parametrize("k", range(4))
def test_rotation_roundtrip_and_matches_numpy(k):
    rows, cols = 3, 5
    values = np.arange(rows * cols).reshape(rows, cols)
    rotated = rotate_image(values, k)
    assert rotated.shape == rotated_shape(rows, cols, k)
    for r in range(rows):
        for c in range(cols):
            rr, rc = rotate_cell(r, c, rows, cols, k)
            assert rotated[rr, rc] == values[r, c]
            assert unrotate_cell(rr, rc, rows, cols, k) == (r, c)
    assert np.array_equal(unrotate_overlay(rotated, k), values)


@pytest.mark.parametrize("k", range(4))
def test_matches_are_in_original_coordinates(k):
    original = np.array([list("CATX"), list("XXXX"), list("XXXX")])
    reading = make_reading(["".join(row) for row in np.rot90(original, k)], k)
    [match] = WordSearcher().search(reading, ["CAT"])
    assert match.cells == [(0, 0), (0, 1), (0, 2)] and match.direction == (0, 1)


def test_overlay_is_cached_and_hides_occluded_cells():
    grid, renderer = make_grid(), OverlayRenderer()
    matches = [WordMatch("ABC", MatchStatus.FOUND, cells=[(1, 0), (1, 1), (1, 2)])]
    canvas = renderer.render(grid, matches)
    assert canvas.shape == (160, 200, 4)
    assert 0 < canvas[60, 60, 3] < 255       
    assert canvas[20, 20, 3] == 0
    assert renderer.render(grid, matches) is canvas

    hidden = renderer.render(grid, matches, occluded={(1, 1)})
    assert hidden is not canvas
    assert not hidden[40:80, 40:80, 3].any() and hidden[60, 20, 3] > 0


def test_status_bar_is_added_below_frame():
    frame = np.full((720, 1280, 3), 200, np.uint8)
    matches = [WordMatch("CAT", MatchStatus.FOUND), WordMatch("DOG", MatchStatus.NOT_FOUND)]
    out = OverlayRenderer().draw_status_bar(frame, matches, "TRACK", 30.0)
    assert (out[:720] == 200).all() and (frame == 200).all()   
    assert out.shape[1] == 1280 and out.shape[0] > 720
    assert OverlayRenderer().draw_status_bar(frame, [], "SEARCH", 30.0).shape == out.shape