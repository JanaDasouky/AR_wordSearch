import cv2
import numpy as np
import pytest

from ar_wordsearch.bisan import LetterReader, WordSearcher
from ar_wordsearch.bisan.evaluation import NEAR_MISS, truly_present
from ar_wordsearch.bisan.templates import LETTERS, TEMPLATES_DIR, default_fonts
from ar_wordsearch.types import GridDetection, MatchStatus

CELL = 40


@pytest.fixture(scope="module")
def reader():
    return LetterReader()


def make_grid(letters: np.ndarray, font: str, noise: float = 6, seed: int = 0) -> GridDetection:
    def tile(ch):
        data = np.fromfile(TEMPLATES_DIR / font / f"{ch}.png", np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        return cv2.resize(img, (CELL, CELL), interpolation=cv2.INTER_AREA)

    sheet = np.vstack([np.hstack([tile(ch) for ch in row]) for row in letters]).astype(np.float32)
    sheet += np.random.default_rng(seed).normal(0, noise, sheet.shape)
    rows, cols = letters.shape
    return GridDetection(np.zeros((4, 2)), rows, cols, np.eye(3), np.eye(3),
                         np.clip(sheet, 0, 255).astype(np.uint8), CELL)


@pytest.mark.parametrize("font", default_fonts())
def test_confusion_matrix_of_alphabet_is_diagonal(reader, font):
    letters = np.array(list(LETTERS)).reshape(2, 13)
    reading = reader.read_all_orientations(make_grid(letters, font))[0]
    confusion = np.zeros((26, 27), int)
    for (r, c), true_ch in np.ndenumerate(letters):
        got = reading.cells[r][c].letter
        confusion[LETTERS.index(true_ch), LETTERS.index(got) if got in LETTERS else 26] += 1
    assert confusion.sum() == 26
    wrong = [(LETTERS[i], (LETTERS + "?")[j]) for i, j in zip(*np.nonzero(confusion)) if i != j]
    assert not wrong


@pytest.mark.parametrize("seed", range(5))
def test_no_false_positives_on_random_grid(reader, seed):
    rng = np.random.default_rng(seed)
    letters = rng.choice(list(LETTERS), (12, 12))
    words = [w for w in ["PIXEL", "CAMERA", "FILTER", "QUARTZ", "CONTOUR", "ROBOT"]
             if not truly_present(letters, w)]
    font = default_fonts()[seed % len(default_fonts())]
    reading = reader.read_all_orientations(make_grid(letters, font, seed=seed))[0]
    found = [m.word for m in WordSearcher().search(reading, words)
             if m.status != MatchStatus.NOT_FOUND]
    assert not found


@pytest.mark.parametrize("word,planted", NEAR_MISS)
def test_near_miss_word_is_not_declared(reader, word, planted):
    letters = np.full((3, 8), "K")
    letters[1, :len(planted)] = list(planted)
    reading = reader.read_all_orientations(make_grid(letters, "LiberationSans-Regular"))[0]
    [match] = WordSearcher().search(reading, [word])
    assert match.status == MatchStatus.NOT_FOUND


def test_truly_present_checks_all_directions():
    letters = np.array([list("TXX"), list("XAX"), list("XXC")])
    assert truly_present(letters, "CAT")
    assert not truly_present(letters, "DOG")
