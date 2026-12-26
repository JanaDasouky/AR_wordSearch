import cv2
import numpy as np
import pytest

from ar_wordsearch.config import Config, TrackingConfig
from ar_wordsearch.types import MatchStatus, State
from ar_wordsearch.loli.state_machine import StateMachine
from ar_wordsearch.loli.quality import (CornerSmoother, LetterVoter, apply_clahe,
                                         blur_score, is_sharp)
from ar_wordsearch.loli.occlusion import occluded_cells, cells_to_mask
from ar_wordsearch.loli.projection import project_overlay
from ar_wordsearch.loli.pose_tracker import PoseTracker
from ar_wordsearch.loli.testing import MockScene, build_mock_tracker, make_paper, make_truth

CFG = Config(tracking=TrackingConfig(blur_var_threshold=20.0))


def test_legal_flow():
    m = StateMachine()
    for s in (State.LOCK, State.READ, State.TRACK, State.LOST, State.SEARCH):
        m.go(s)
    assert m.state is State.SEARCH


@pytest.mark.parametrize("bad", [State.TRACK, State.READ, State.LOST])
def test_illegal_from_search(bad):
    with pytest.raises(ValueError):
        StateMachine().go(bad)


def test_lost_only_to_search():
    m = StateMachine()
    for s in (State.LOCK, State.READ, State.TRACK, State.LOST):
        m.go(s)
    with pytest.raises(ValueError):
        m.go(State.TRACK)


def test_blur_gate():
    sharp = cv2.cvtColor(make_paper(make_truth()), cv2.COLOR_BGR2GRAY)
    blurry = cv2.GaussianBlur(sharp, (0, 0), 6)
    assert blur_score(sharp) > 5 * blur_score(blurry)
    assert is_sharp(sharp, 100) and not is_sharp(blurry, 100)


def test_clahe_shape():
    g = np.random.randint(0, 255, (100, 100), np.uint8)
    assert apply_clahe(g).shape == g.shape


def test_voter_majority():
    v = LetterVoter(1, 2, 3)
    v.add([["A", "B"]]); v.add([["A", "C"]]); v.add([["X", "B"]])
    assert v.result() == [["A", "B"]]
    assert v.agreement()[0][0] == pytest.approx(2 / 3)


def test_smoother():
    s = CornerSmoother(0.5, jump_px=40)
    c = np.zeros((4, 2), np.float32)
    s.update(c)
    assert np.allclose(s.update(c + 10), 5)       
    assert np.allclose(s.update(c + 100), 100)    


def test_projection_and_mask():
    frame = np.full((400, 600, 3), 255, np.uint8)
    ov = np.zeros((100, 200, 4), np.uint8)
    ov[40:60, :, :] = (0, 0, 255, 255)
    dst = np.float32([[100, 100], [500, 120], [480, 300], [120, 280]])
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [200, 0], [200, 100], [0, 100]]), dst)
    out = project_overlay(frame, ov, H)
    x, y = cv2.perspectiveTransform(np.float32([[[100, 50]]]), H)[0, 0]
    assert tuple(out[int(y), int(x)]) == (0, 0, 255)
    mask = np.full((100, 200), 255, np.uint8)
    out2 = project_overlay(frame, ov, H, occluded_mask=mask)
    assert np.array_equal(out2, frame)


def test_occlusion_cells():
    scene = MockScene()
    grid = scene.detector().detect(scene.frame(0))
    ref = grid.warped.copy()
    now = ref.copy()
    now[0:120, 280:400] = (120, 150, 200)           
    cells = occluded_cells(now, ref, grid)
    assert cells and all(r <= 3 and c >= 6 for r, c in cells)
    assert cells_to_mask(cells, grid).shape == grid.warped.shape[:2]


def test_pose_follows_motion():
    scene = MockScene()
    f0 = scene.frame(0)
    pose = PoseTracker(TrackingConfig())
    pose.start(f0.image, cv2.cvtColor(f0.image, cv2.COLOR_BGR2GRAY), scene.detector().detect(f0))
    for i in range(1, 40):
        f = scene.frame(i)
        assert pose.update(f.image, cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY))
    assert np.abs(pose.grid.corners - scene.corners(39)).max() < 4


@pytest.mark.parametrize("phys_rot", [0, 1, 2, 3])
def test_full_loop(phys_rot):
    scene = MockScene(phys_rot=phys_rot)
    tr = build_mock_tracker(scene, CFG)
    for i in range(60):
        img, out = tr.process(scene.frame(i))
    assert out.state is State.TRACK
    assert tr.k == (4 - phys_rot) % 4
    found = {m.word for m in out.matches if m.status is not MatchStatus.NOT_FOUND}
    assert found == {"PIXEL", "CAT"}
    assert tr.detect_ratio <= 0.2

    m = next(m for m in out.matches if m.word == "PIXEL")
    r, c = m.cells[2]
    x, y = map(int, out.grid.cell_center_in_frame(r, c))
    diff = np.abs(img[y, x].astype(int) - scene.frame(59).image[y, x].astype(int)).sum()
    assert diff > 40                               


def test_occlusion_keeps_tracking():
    scene = MockScene()
    tr = build_mock_tracker(scene, CFG)
    for i in range(30):
        tr.process(scene.frame(i))
    for i in range(30, 50):
        _, out = tr.process(scene.frame(i, hand=True))
    assert out.state is State.TRACK
    assert 0 < len(out.occluded_cells) < 0.3 * out.grid.rows * out.grid.cols


def test_paper_removed_goes_back_to_search():
    scene = MockScene(absent=(40, 120))
    tr = build_mock_tracker(scene, CFG)
    seen = set()
    for i in range(100):
        _, out = tr.process(scene.frame(i))
        seen.add(out.state)
    assert State.LOST in seen and out.state is State.SEARCH