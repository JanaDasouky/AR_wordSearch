import numpy as np
import pytest

from ar_wordsearch.app import build_pipeline, load_words
from ar_wordsearch.config import Config
from ar_wordsearch.jana import VideoSource
from ar_wordsearch.loli.testing import MockScene
from ar_wordsearch.types import State


def test_load_words(tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("cat\n\n Dog \n", encoding="utf-8")
    assert load_words(str(path)) == ["CAT", "DOG"]


def test_empty_words_file(tmp_path):
    path = tmp_path / "words.txt"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_words(str(path))


def test_real_detector_with_real_tracker():
    tracker = build_pipeline(["CAT", "DOG"], Config())
    src = VideoSource("data/examples/example16.mp4")
    for _ in range(60):
        view, out = tracker.process(src.read())
    src.release()
    assert out.state is State.TRACK
    assert (out.grid.rows, out.grid.cols) == (8, 8)
    assert [m.word for m in out.matches if m.cells] == ["CAT", "DOG"]
    assert tracker.detect_ratio <= 0.2


def test_recheck_corrects_drift():
    scene = MockScene()
    tracker = build_pipeline(["CAT"], Config())
    tracker.detector = scene.detector()
    for i in range(25):
        tracker.process(scene.frame(i))
    assert tracker.fsm.state is State.TRACK
    tracker.pose.correct(scene.corners(24) + 15)       
    for i in range(25, 55):
        tracker.process(scene.frame(i))
    assert np.abs(tracker.grid.corners - scene.corners(54)).max() < 4


def test_reset():
    scene = MockScene()
    tracker = build_pipeline(["CAT"], Config())
    tracker.detector = scene.detector()
    for i in range(25):
        tracker.process(scene.frame(i))
    tracker.reset()
    assert tracker.fsm.state is State.SEARCH and tracker.grid is None