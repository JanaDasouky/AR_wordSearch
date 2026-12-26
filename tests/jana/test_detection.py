import csv
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from ar_wordsearch.jana.grid_detector import GridDetector
from ar_wordsearch.jana.lab_utils import fit_tile, mosaic, update_params
from ar_wordsearch.jana.preprocess import adaptive_threshold, binarize, downscale, preprocess
from ar_wordsearch.jana.timing import StageTimer, time_it
from ar_wordsearch.jana.video_source import VideoSource, parse_source
from ar_wordsearch.jana.select_grid import shape_ok
from ar_wordsearch.jana.geometry import (COUNT_SIZE, count_rows_cols, counts_agree, order_corners, refine_corners,
                                         reject_reason, warp_grid)

from ar_wordsearch.jana.synthetic import add_finger, make_scene

from ar_wordsearch.jana.candidates import children_of, find_candidates, refine_with_lines, to_full_res
from ar_wordsearch.jana.debug_view import build_debug_view
from ar_wordsearch.jana.try_detector import main
from ar_wordsearch.types import CellPrediction, Frame, GridReading
from ar_wordsearch.jana.side_lines import outer_rows_ok, side_on_border, split_contours
from ar_wordsearch.jana.synthetic import add_finger, make_scene, no_grid_frames

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "data" / "examples"
WORDS = EXAMPLES / "words.txt"
needs_examples = pytest.mark.skipif(not WORDS.exists(), reason="data/examples not copied yet")


def best_candidate_error(frame, truth):
    out = preprocess(frame)
    candidates, _ = find_candidates(out["binary"])
    assert candidates, "no candidate at all"
    errors = [max(np.min(np.hypot(*(to_full_res(c.quad, out["scale"]) - t).T)) for t in truth) for c in candidates]
    return min(errors)


def make_video(path, n_frames=5, size=(640, 480)):
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 10, size)
    for i in range(n_frames):
        writer.write(np.full((size[1], size[0], 3), i * 40, np.uint8))
    writer.release()
    return path


def test_parse_source():
    assert parse_source("0") == 0 and parse_source(1) == 1 and parse_source("a.mp4") == "a.mp4"


def test_folder_sorted_and_resized(tmp_path):
    for i, name in enumerate(["b.png", "a.png", "c.jpg"]):
        cv.imwrite(str(tmp_path / name), np.full((300, 400, 3), [40, 0, 80][i], np.uint8))
    (tmp_path / "notes.txt").write_text("not an image")
    src = VideoSource(str(tmp_path))
    frames = []
    while True:
        frame = src.read()
        if frame is None:
            break
        frames.append(frame)
    src.release()
    assert [f.index for f in frames] == [0, 1, 2]
    assert all(f.image.shape == (720, 1280, 3) for f in frames)
    assert [int(f.image[360, 640, 0]) for f in frames] == [0, 40, 80]      


def test_video_end_and_loop(tmp_path):
    path = make_video(tmp_path / "v.avi", n_frames=3)
    src = VideoSource(str(path))
    count = 0
    while src.read() is not None:
        count += 1
    src.release()
    assert count == 3
    src = VideoSource(str(path), loop=True)
    assert all(src.read() is not None for _ in range(7))
    src.release()


def test_no_stretching_portrait_video(tmp_path):
    path = make_video(tmp_path / "portrait.avi", n_frames=2, size=(480, 640))
    src = VideoSource(str(path))
    src.read()                                                    
    image = src.read().image
    src.release()
    content = np.where(image.max(axis=(0, 2)) > 0)[0]
    assert abs((content.max() - content.min() + 1) - 540) <= 2     


def test_bad_source():
    with pytest.raises(FileNotFoundError):
        VideoSource("no/such/file.mp4")


def test_release_twice(tmp_path):
    src = VideoSource(str(make_video(tmp_path / "v.avi")))
    src.release()
    src.release()
    assert src.read() is None

def test_the_agreed_skeleton_with_and_for(tmp_path):
    path = str(make_video(tmp_path / "v.avi", n_frames=3))
    with VideoSource(path, mirror=True) as src:                    
        assert [frame.index for frame in src] == [0, 1, 2]
    assert src.read() is None                                    

def test_time_it_measures_milliseconds():
    assert 15 <= time_it(lambda: time.sleep(0.02), repeat=3) < 60


def test_stage_timer_report_and_warmup():
    timer = StageTimer(warmup=2)
    for _ in range(7):
        timer.tick()
        timer.start("a")
        time.sleep(0.01)
        timer.stop("a")
        timer.start("b")
        time.sleep(0.002)
        timer.stop("b")
    timer.tick()                                              
    rep = timer.report()
    assert 8 <= rep["a"] < 40 and rep["b"] < rep["a"]
    assert rep["frame_ms"] >= rep["a"] + rep["b"] - 1
    assert 20 < rep["fps"] < 110 and timer.fps > 0
    assert len(timer.values("a")) == 5                        


def test_pause_is_not_a_slow_frame():
    timer = StageTimer(warmup=0)
    timer.tick()
    timer.pause()
    time.sleep(0.05)
    timer.tick()
    timer.tick()
    assert "loop_ms" not in timer.rows[1]


def test_stage_timer_csv(tmp_path):
    timer = StageTimer(warmup=0)
    for _ in range(3):
        timer.tick()
        timer.start("detect")
        timer.stop("detect")
    timer.save_csv(str(tmp_path / "t.csv"))
    rows = list(csv.DictReader(open(tmp_path / "t.csv", encoding="utf-8")))
    assert len(rows) == 3 and {"detect", "frame_ms"} <= set(rows[0])


def test_update_params_like_live_tune():
    params = [dict(name="block", value=11, step=2, min=3, max=15, odd=True), dict(name="C", value=2.0, step=.5, min=0, max=10)]
    update_params(params, (2, -0.5, 0))
    assert params[0]["value"] == 13 and params[1]["value"] == 1.5
    update_params(params, (10, 0, 0))
    assert params[0]["value"] == 15


def test_debug_tiles():
    tiles = [fit_tile(np.zeros((480, 480), np.uint8)), fit_tile(np.zeros((720, 1280, 3), np.uint8)),
             fit_tile(np.zeros((50, 50), bool))]
    assert all(t.shape == (360, 640, 3) for t in tiles) and mosaic(tiles).shape == (720, 1280, 3)




@needs_examples
def test_debug_view_always_has_the_same_size():
    det = GridDetector()
    timer = StageTimer()
    sizes = []
    for image in (make_scene()[0], np.full((720, 1280, 3), 200, np.uint8), cv.imread(str(EXAMPLES / "example_1.png"))):
        frame = Frame(image=image, index=0, timestamp=0.0)
        sizes.append(build_debug_view(frame, det.detect(frame), det, timer).shape)
    assert sizes == [(600, 1440, 3)] * 3


@needs_examples
def test_try_detector_runs_on_examples(tmp_path, capsys):
    assert main(["--source", str(EXAMPLES), "--headless", "--timings", str(tmp_path / "t.csv")]) == 0
    assert "Grid found in" in capsys.readouterr().out
    rows = list(csv.DictReader(open(tmp_path / "t.csv", encoding="utf-8")))
    assert len(rows) > 0 and "detect" in rows[0]


def test_try_detector_bad_source_returns_1():
    assert main(["--source", "no/such.mp4", "--headless"]) == 1

def test_downscale_returns_scale():
    small, scale = downscale(np.zeros((720, 1280), np.uint8), 640)
    assert small.shape == (360, 640) and scale == 0.5


def test_preprocess_ink_is_white():
    frame, corners = make_scene()
    out = preprocess(frame)
    assert out["binary"].shape == (360, 640) and set(np.unique(out["binary"])) <= {0, 255}
    x, y = np.int32(corners[0] * out["scale"])
    assert out["binary"][y - 2:y, x - 2:x].max() == 255       


def test_adaptive_threshold_ignores_a_shadow():
    img = np.full((200, 200), 220, np.uint8)
    img[:, 100:] = 90                                            
    cv.line(img, (20, 50), (180, 50), 30, 3)
    binary = adaptive_threshold(img, 25, 10)
    assert binary[50, 40] == 255 and binary[50, 160] == 255
    assert binary[150, 40] == 0 and binary[150, 160] == 0


def test_closing_joins_a_broken_line():
    img = np.full((50, 100), 230, np.uint8)
    img[24:27, 10:90] = 20
    img[24:27, 49:51] = 230                                        
    assert binarize(img, close_size=3)[25, 49:51].min() == 255


@pytest.mark.parametrize("angle,tilt", [(0, 0), (15, 0), (-30, 0.1), (45, 0.2), (80, 0)])
def test_corners_found(angle, tilt):
    frame, corners = make_scene(angle=angle, tilt=tilt, seed=1)
    assert best_candidate_error(frame, corners) < 2.5


def test_corners_found_with_noise_and_blur():
    frame, corners = make_scene(rows=10, cols=14, angle=10, noise=8, blur=5, seed=2)
    assert best_candidate_error(frame, corners) < 3.5


@needs_examples
def test_real_example_1():
    image = cv.imread(str(EXAMPLES / "example_1.png"))
    truth = np.float32([[99, 250], [1139, 249], [1140, 1289], [100, 1290]])   
    h, w = image.shape[:2]
    s = min(1280 / w, 720 / h)
    nw, nh = round(w * s), round(h * s)
    frame = cv.copyMakeBorder(cv.resize(image, (nw, nh), interpolation=cv.INTER_AREA), (720 - nh) // 2,
                              720 - nh - (720 - nh) // 2, (1280 - nw) // 2, 1280 - nw - (1280 - nw) // 2,
                              cv.BORDER_CONSTANT, value=0)
    assert best_candidate_error(frame, truth * s + [(1280 - nw) // 2, (720 - nh) // 2]) < 2.5


def test_frame_line_gives_parent_and_child():
    frame, _ = make_scene()
    candidates, _ = find_candidates(preprocess(frame)["binary"])
    indexes = {c.index for c in candidates}
    assert any(c.parent in indexes for c in candidates)


def test_refine_keeps_quad_when_too_few_points():
    contour = np.int32([[0, 0], [100, 0], [100, 100], [0, 100]]).reshape(-1, 1, 2)
    quad = np.float32([[0, 0], [100, 0], [100, 100], [0, 100]])
    new, refined = refine_with_lines(contour, quad)
    assert not refined and np.allclose(new, quad)


def test_no_candidate_on_empty_frame():
    assert find_candidates(preprocess(np.full((720, 1280, 3), 200, np.uint8))["binary"])[0] == []


def test_detector_fills_gray_and_debug():
    frame, _ = make_scene()
    f = Frame(image=frame, index=0, timestamp=0.0)
    det = GridDetector()
    assert det.detect(f) is not None                              
    assert f.gray is not None and f.gray.shape == (720, 1280)
    assert len(det.debug) == 4 and det.candidates and det.scale == 0.5


@pytest.mark.parametrize("angle,tilt", [(0, 0), (20, 0), (-35, 0.15), (60, 0.1), (-80, 0)])
def test_grid_chosen_not_the_sheet(angle, tilt):
    frame, truth = make_scene(rows=10, cols=10, angle=angle, tilt=tilt, scale=0.6, seed=7)
    det = GridDetector()
    det.detect(Frame(image=frame, index=0, timestamp=0.0))
    assert det.grid is not None
    assert det.grid.area < det.candidates[0].area                  
    assert det.letters >= 80                                        
    error = np.abs(order_corners(det.corners) - order_corners(truth)).max()
    assert error < 3.0, error


def test_rows_cols_range_changes_the_letter_count():
    frame, _ = make_scene(rows=8, cols=14, scale=0.7)
    det = GridDetector()
    det.detect(Frame(image=frame, index=0, timestamp=0.0))
    assert det.grid is not None and det.letters >= 100              


def test_sheet_without_letters_is_not_a_grid():
    empty = np.full((720, 1280, 3), (70, 110, 150), np.uint8)
    cv.rectangle(empty, (300, 100), (900, 600), (250, 250, 250), -1)
    cv.rectangle(empty, (400, 200), (800, 500), (20, 20, 20), 8)
    det = GridDetector()
    det.detect(Frame(image=empty, index=0, timestamp=0.0))
    assert det.candidates and det.grid is None and det.corners is None


def test_shape_check_drops_a_thin_or_sharp_quad():
    assert shape_ok(np.float32([[0, 0], [100, 0], [100, 100], [0, 100]]))[0]
    assert not shape_ok(np.float32([[0, 0], [100, 0], [100, 10], [0, 10]]))[0]        
    assert not shape_ok(np.float32([[0, 0], [100, 0], [20, 30], [0, 100]]))[0]        


def test_children_of_follows_the_brothers():
    hierarchy = np.array([[-1, -1, 1, -1],    
                          [2, -1, 4, 0],      
                          [3, 1, -1, 0],      
                          [-1, 2, -1, 0],       
                          [-1, -1, -1, 1]])  
    assert children_of(hierarchy, 0) == [1, 2, 3]
    assert children_of(hierarchy, 3) == []


@needs_examples
def test_real_examples_grid_and_corners():
    det = GridDetector()
    det.detect(Frame(image=cv.imread(str(EXAMPLES / "example_1.png")), index=0, timestamp=0.0))
    assert det.letters == 100                                     
    truth = np.float32([[99, 250], [1139, 249], [1140, 1289], [100, 1290]])    
    assert np.abs(det.corners - truth).max() < 3.0
    det.detect(Frame(image=cv.imread(str(EXAMPLES / "example_2.jpg")), index=0, timestamp=0.0))
    assert det.letters == 144                                         


SQUARE = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])            


@pytest.mark.parametrize("perm", [[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]])
def test_order_corners_any_input_order(perm):
    assert np.array_equal(order_corners(SQUARE[perm] + 100), SQUARE + 100)


@pytest.mark.parametrize("angle", [-40, -20, 0, 10, 30, 40])
def test_order_corners_rotated_is_clockwise_from_top_left(angle):
    t = np.deg2rad(angle)
    rot = np.float32([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    quad = (SQUARE - 5) @ rot.T + 300                              
    out = order_corners(quad[::-1])                                
    assert np.allclose(out, quad, atol=1e-4)
    a, b = out[1] - out[0], out[2] - out[1]
    cross = a[0] * b[1] - a[1] * b[0]                               

    assert cross > 0

def test_refine_corners_moves_toward_the_true_corner():
    frame, truth = make_scene(rows=10, cols=10, angle=12, tilt=0.1, scale=0.7, seed=3)
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    truth = order_corners(truth) - 0.5        
    start = truth + np.float32([[0.7, -0.6], [-0.6, 0.5], [0.6, 0.6], [-0.7, -0.4]])  
    refined = refine_corners(gray, start)
    assert np.abs(refined - truth).max() < 0.6 < np.abs(start - truth).max()


def test_refine_corners_keeps_a_corner_that_moves_too_far():
    gray = np.full((200, 200), 255, np.uint8)
    cv.rectangle(gray, (50, 50), (150, 150), 0, -1)
    corners = np.float32([[50, 50], [150, 50], [150, 150], [50, 150]]) + 5  
    assert np.array_equal(refine_corners(gray, corners, max_shift=1.5), corners)


@pytest.mark.parametrize("rows,cols", [(8, 8), (8, 14), (10, 10), (12, 12), (9, 12), (16, 16), (14, 8), (16, 10)])
def test_count_rows_cols(rows, cols):
    frame, _ = make_scene(rows=rows, cols=cols, angle=15, tilt=0.1, scale=0.8, blur=5, noise=5, seed=rows * 7 + cols)
    det = GridDetector()
    det.detect(Frame(image=frame, index=0, timestamp=0.0))
    assert (det.rows, det.cols) == (rows, cols)


def test_rotated_more_than_45_degrees_swaps_rows_and_cols():
    frame, _ = make_scene(rows=9, cols=12, angle=-50, tilt=0.1, scale=0.8, seed=1)
    det = GridDetector()
    det.detect(Frame(image=frame, index=0, timestamp=0.0))
    assert (det.rows, det.cols) == (12, 9)


def test_count_rows_cols_on_a_perfect_warp():
    warped = np.full((COUNT_SIZE, COUNT_SIZE), 250, np.uint8)
    rows, cols = 11, 13
    for r in range(rows):
        for c in range(cols):
            x, y = int((c + 0.5) * COUNT_SIZE / cols), int((r + 0.5) * COUNT_SIZE / rows)
            cv.putText(warped, "W", (x - 8, y + 8), cv.FONT_HERSHEY_SIMPLEX, 0.7, 20, 2)
    r, c, strength = count_rows_cols(warped)
    assert (r, c) == (rows, cols) and strength > 3


def test_counts_agree_needs_peak_and_letters():
    assert counts_agree(10, 10, 9.0, 100)
    assert counts_agree(10, 10, 9.0, 85)           
    assert not counts_agree(10, 10, 2.0, 100)    
    assert not counts_agree(16, 16, 9.0, 100)       


@needs_examples
def test_real_examples_rows_cols():
    det = GridDetector()
    for name, size in [("example_1.png", (10, 10)), ("example_2.jpg", (12, 12))]:
        det.detect(Frame(image=cv.imread(str(EXAMPLES / name)), index=0, timestamp=0.0))
        assert (det.rows, det.cols) == size
    truth = np.float32([[99, 250], [1139, 249], [1140, 1289], [100, 1290]])
    det.detect(Frame(image=cv.imread(str(EXAMPLES / "example_1.png")), index=0, timestamp=0.0))
    assert np.abs(det.corners - truth).max() < 1.0                


def test_warp_grid_maps_corners_to_the_warp_corners():
    corners = np.float32([[100, 80], [500, 120], [480, 450], [90, 400]])
    _, H, H_inv = warp_grid(np.zeros((600, 600), np.uint8), corners, 300, 300)
    out = cv.perspectiveTransform(corners.reshape(-1, 1, 2), H).reshape(4, 2)
    assert np.allclose(out, [[-0.5, -0.5], [299.5, -0.5], [299.5, 299.5], [-0.5, 299.5]], atol=1e-3)
    assert np.allclose(H @ H_inv, np.eye(3), atol=1e-6)

@pytest.mark.parametrize("rows,cols,angle", [(12, 12, 0), (10, 14, 20), (9, 12, -30)])
def test_detect_returns_the_grid_detection(rows, cols, angle):
    frame, truth = make_scene(rows=rows, cols=cols, angle=angle, tilt=0.1)
    g = GridDetector().detect(Frame(image=frame, index=0, timestamp=0.0))
    assert g is not None and (g.rows, g.cols) == (rows, cols)
    assert g.warped.shape == (rows * 40, cols * 40) and g.cell_size == 40.0   
    assert 0.0 <= g.confidence <= 1.0
    assert np.allclose(g.H @ g.H_inv, np.eye(3), atol=1e-6)
    assert np.abs(order_corners(truth) - g.corners).max() < 1.5             


def test_cell_center_in_frame_is_on_the_letter():
    frame, truth = make_scene(rows=12, cols=12, angle=0, tilt=0)
    g = GridDetector().detect(Frame(image=frame, index=0, timestamp=0.0))
    (x0, y0), (x1, y1) = truth[0], truth[2]
    for r, c in [(0, 0), (0, 11), (5, 7), (11, 11)]:
        expected = (x0 + (c + 0.5) * (x1 - x0) / 12, y0 + (r + 0.5) * (y1 - y0) / 12)
        assert np.hypot(*(np.subtract(g.cell_center_in_frame(r, c), expected))) < 1.5


def test_real_examples_grid_detection():
    det = GridDetector()
    for name, size in [("example_1.png", (10, 10)), ("example_2.jpg", (12, 12))]:
        g = det.detect(Frame(image=cv.imread(str(EXAMPLES / name)), index=0, timestamp=0.0))
        assert g is not None and (g.rows, g.cols) == size and g.confidence > 0.9


def test_reject_reason():
    good = np.float32([[300, 100], [900, 100], [900, 650], [300, 650]])
    assert reject_reason(good, 10, 10, (720, 1280)) is None
    assert reject_reason(None, None, None, (720, 1280)) == "no grid"
    assert reject_reason(good, None, None, (720, 1280)) == "rows/cols not trusted"
    assert reject_reason(good - [298, 0], 10, 10, (720, 1280)) == "touches the frame edge"   
    assert reject_reason(good + [0, 68], 10, 10, (720, 1280)) == "touches the frame edge"
    small = np.float32([[300, 100], [400, 100], [400, 200], [300, 200]])                  
    assert reject_reason(small, 10, 10, (720, 1280)).startswith("cells too small")


def test_grid_cut_by_the_frame_border_is_rejected():
    frame, truth = make_scene(rows=12, cols=12)
    x_cut = int(truth[:, 0].min()) + 30                 
    det = GridDetector()
    g = det.detect(Frame(image=np.ascontiguousarray(frame[:, x_cut:]), index=0, timestamp=0.0))
    assert g is None and det.reason is not None


def test_empty_frame_gives_none_and_a_reason():
    det = GridDetector()
    assert det.detect(Frame(image=np.full((720, 1280, 3), 200, np.uint8), index=0, timestamp=0.0)) is None
    assert det.reason == "no grid"

def test_detector_times_its_steps_and_can_skip_debug():
    frame, _ = make_scene()
    det = GridDetector()
    det.timer = StageTimer()
    det.timer.tick()
    det.make_debug = False
    assert det.detect(Frame(image=frame, index=0, timestamp=0.0)) is not None
    assert det.debug == {}                                        
    assert {"d4_pre", "d5_cand", "d6_choose", "d8_count", "d10_build"} <= set(det.timer.stage_names())


@pytest.mark.parametrize("angle", range(0, 360, 15))
def test_corners_and_size_for_every_rotation(angle):
    frame, truth = make_scene(rows=10, cols=12, angle=angle, scale=0.6)
    g = GridDetector().detect(Frame(image=frame, index=0, timestamp=0.0))
    assert g is not None
    errors = [np.hypot(*(g.corners - np.roll(truth, -k, axis=0)).T).max() for k in range(4)]
    k = int(np.argmin(errors))
    assert errors[k] < 2.5
    assert (g.rows, g.cols) == ((10, 12) if k % 2 == 0 else (12, 10))


@pytest.mark.parametrize("rows,cols", [(n, n) for n in range(8, 17)] + [(8, 16), (16, 8), (9, 13), (13, 9)])
def test_every_size_from_8_to_16(rows, cols):
    frame, truth = make_scene(rows=rows, cols=cols, angle=12, tilt=0.1, noise=5, seed=rows + cols)
    g = GridDetector().detect(Frame(image=frame, index=0, timestamp=0.0))
    assert g is not None and (g.rows, g.cols) == (rows, cols)
    assert np.abs(g.corners - order_corners(truth)).max() < 2.0


def test_small_grid_corners_not_pulled_onto_the_letters():
    frame, truth = make_scene(rows=16, cols=16, scale=0.5)
    g = GridDetector().detect(Frame(image=frame, index=0, timestamp=0.0))
    assert g is not None and (g.rows, g.cols) == (16, 16)
    assert np.abs(g.corners - order_corners(truth)).max() < 2.0     



@pytest.mark.parametrize("name", ["table", "noise", "text page", "chessboard", "empty box"])
def test_frames_without_a_grid_give_none(name):
    det = GridDetector()
    assert det.detect(Frame(image=no_grid_frames()[name], index=0, timestamp=0.0)) is None
    assert det.reason is not None


def test_truth_json_round_trip(tmp_path):
    from ar_wordsearch.jana.label_snapshot import load_truth, save_truth, truth_path
    path = truth_path(str(tmp_path / "a_raw.png"))
    assert path.endswith("a_raw.json")
    save_truth(path, {"image": "a_raw.png", "condition": "shadow", "corners": [[1, 2], [3, 4], [5, 6], [7, 8]],
                      "rows": 8, "cols": 9, "grid": ["ABCDEFGHI"] * 8})
    truth = load_truth(path)
    assert truth["corners"].shape == (4, 2) and truth["rows"] == 8 and truth["grid"][0] == "ABCDEFGHI"


def test_mouse_clicks_go_back_to_full_pixels():
    from ar_wordsearch.jana.label_snapshot import on_mouse
    state = {"clicks": [], "scale": 0.5}
    for x, y in [(10, 20), (30, 40), (50, 60), (70, 80), (90, 99)]:
        on_mouse(cv.EVENT_LBUTTONDOWN, x, y, 0, state)
    on_mouse(cv.EVENT_MOUSEMOVE, 1, 1, 0, state)
    assert state["clicks"] == [(20, 40), (60, 80), (100, 120), (140, 160)]  


def test_psnr_same_as_opencv():
    from ar_wordsearch.jana.experiments import gaussian_noise, psnr
    clean = np.tile(np.arange(256, dtype=np.uint8), (100, 1))
    noisy = gaussian_noise(clean, 10)
    assert abs(psnr(clean, noisy) - cv.PSNR(clean, noisy)) < 1e-6
    assert psnr(clean, clean) == float("inf")


def test_salt_pepper_amount():
    from ar_wordsearch.jana.experiments import salt_pepper
    out = salt_pepper(np.full((200, 200), 128, np.uint8), 0.1)
    assert 0.08 < np.mean(out != 128) < 0.12


@needs_examples
def test_adaptive_beats_otsu_under_uneven_light():
    from ar_wordsearch.jana.experiments import exp_threshold
    rows = exp_threshold(cv.imread(str(EXAMPLES / "example_1.png"), cv.IMREAD_GRAYSCALE))
    iou = {(r["light"], r["method"]): r["ink_iou"] for r in rows}
    assert iou[("gradient+shadow", "adaptive")] > 0.8 > iou[("gradient+shadow", "otsu")]


def test_speed_table_from_the_app_csv(tmp_path):
    from ar_wordsearch.jana.experiments import exp_speed
    timer = StageTimer(warmup=0)
    for _ in range(15):
        timer.tick()
        timer.start("detect")
        timer.stop("detect")
    timer.save_csv(str(tmp_path / "t.csv"))
    stages = [r["stage"] for r in exp_speed(str(tmp_path / "t.csv"))]
    assert "detect" in stages and "FPS (1000 / loop)" in stages


@needs_examples
def test_live_evaluation_on_a_labelled_image(tmp_path):
    import shutil
    from ar_wordsearch.jana.experiments import exp_live
    from ar_wordsearch.jana.label_snapshot import save_truth
    shutil.copy(EXAMPLES / "example_1.png", tmp_path / "e1.png")
    corners = [[99, 250], [1139, 249], [1140, 1289], [100, 1290]]
    save_truth(str(tmp_path / "e1.json"), {"image": "e1.png", "condition": "clean", "corners": corners,
                                           "rows": 10, "cols": 10, "grid": ["A" * 10] * 10})
    row = exp_live(str(tmp_path))[0]
    assert row["found"] and row["size_ok"] and row["corner_err_px"] < 1.5

def test_saved_detection_is_exactly_the_detector_output(tmp_path):
    from ar_wordsearch.jana.export_for_bisan import load_detection, save_detection
    frame, _ = make_scene(rows=10, cols=12, angle=15)
    direct = GridDetector().detect(Frame(image=frame, index=0, timestamp=0.0))
    loaded = load_detection(save_detection(direct, "scene", str(tmp_path)))
    assert np.array_equal(loaded.warped, direct.warped) and (loaded.rows, loaded.cols) == (10, 12)
    assert np.array_equal(loaded.corners, direct.corners)                
    assert np.array_equal(loaded.H, direct.H) and np.array_equal(loaded.H_inv, direct.H_inv)
    assert loaded.cell_size == direct.cell_size and loaded.confidence == direct.confidence
    assert loaded.cell_center_in_frame(4, 7) == direct.cell_center_in_frame(4, 7)


def test_loaded_detection_works_with_a_reader_of_the_protocol(tmp_path):
    from ar_wordsearch.jana.export_for_bisan import load_detection, save_detection
    frame, _ = make_scene(rows=9, cols=13)
    grid = load_detection(save_detection(GridDetector().detect(Frame(image=frame, index=0, timestamp=0.0)),
                                         "scene", str(tmp_path)))
    class Reader:                                                    
        def read(self, grid):
            return GridReading(cells=[[CellPrediction("?", 0.0) for _ in range(grid.cols)] for _ in range(grid.rows)])

    reading = Reader().read(grid)
    assert (reading.rows, reading.cols) == (9, 13)



def detect_image(image):
    det = GridDetector()
    return det, det.detect(Frame(image=image, index=0, timestamp=0.0))


@pytest.mark.parametrize("side", range(4))
def test_finger_on_any_side(side):
    frame, truth = make_scene(rows=11, cols=13, angle=12, tilt=0.1)
    image = add_finger(frame, truth, side=side, t=0.4)
    assert find_candidates(preprocess(image)["binary"])[0] == []     
    det, g = detect_image(image)
    assert g is not None and det.repaired and (g.rows, g.cols) == (11, 13)
    cell = np.hypot(*(truth[1] - truth[0])) / 13
    assert np.max(np.hypot(*(g.corners - truth).T)) < 0.25 * cell


@pytest.mark.parametrize("corner", range(4))
def test_hidden_corner_is_where_the_sides_meet(corner):
    frame, truth = make_scene(rows=12, cols=12, angle=8)
    image = frame.copy()
    cv.circle(image, (int(truth[corner][0]), int(truth[corner][1])), 35, (120, 150, 200), -1)
    det, g = detect_image(image)
    assert g is not None and det.repaired and (g.rows, g.cols) == (12, 12)
    assert np.hypot(*(g.corners[corner] - truth[corner])) < 6


def test_corner_outside_the_picture():
    frame, truth = make_scene(rows=12, cols=12, angle=20)
    top = int(truth[:, 1].min()) + 12                              
    image = np.zeros_like(frame)
    image[:720 - top] = frame[top:]
    det, g = detect_image(image)
    assert g is not None and (g.rows, g.cols) == (12, 12)
    assert g.corners[:, 1].min() < 0                                  
    assert np.max(np.hypot(*(g.corners - (truth - (0, top))).T)) < 6


def test_a_missing_row_is_still_rejected():
    frame, truth = make_scene(rows=12, cols=12)
    top = int(truth[:, 1].min()) + 60                             
    image = np.zeros_like(frame)
    image[:720 - top] = frame[top:]
    assert detect_image(image)[1] is None


def test_outer_rows_ok_finds_a_side_on_the_wrong_row():
    frame, truth = make_scene(rows=12, cols=12)
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    one_row = (truth[3] - truth[0]) / 12
    short = np.float32([truth[0], truth[1], truth[2] - one_row, truth[3] - one_row])
    long = np.float32([truth[0], truth[1], truth[2] + one_row, truth[3] + one_row])
    assert outer_rows_ok(gray, truth, 12, 12)
    assert not outer_rows_ok(gray, short, 11, 12)                  
    assert not outer_rows_ok(gray, long, 13, 12)                   


def test_split_contours_letters_and_strokes():
    frame, _ = make_scene(rows=12, cols=12)
    letters, strokes = split_contours(preprocess(frame)["binary"])
    assert 130 <= len(letters) <= 150 and len(strokes) >= 2


def test_clean_frame_does_not_use_the_fallback():
    frame, _ = make_scene(rows=12, cols=12)
    det, g = detect_image(frame)
    assert g is not None and not det.repaired


def test_far_sheet_is_found():
    frame, truth = make_scene(rows=10, cols=10, scale=0.37)          
    det, g = detect_image(frame)
    assert cv.contourArea(truth.astype(np.float32)) < 0.05 * 1280 * 720
    assert g is not None and (g.rows, g.cols) == (10, 10)


def test_refine_corners_with_a_corner_outside_does_not_crash():
    gray = np.full((720, 1280), 200, np.uint8)
    corners = np.float32([[-5, 20], [300, 20], [300, 300], [5, 300]])
    assert np.array_equal(refine_corners(gray, corners), corners)

def test_outer_rows_ok_ignores_the_border_of_the_picture():
    frame, truth = make_scene(rows=12, cols=12)
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    cell = (truth[1][0] - truth[0][0]) / 12
    gray[:, :int(truth[0][0] - 0.5 * cell)] = 0                    
    assert outer_rows_ok(gray, truth, 12, 12)

def test_second_try_is_still_downscaled(monkeypatch):
    frame, _ = make_scene(rows=16, cols=16)
    det = GridDetector()
    widths = []
    real = det.detect_at

    def only_second(f, width):
        widths.append(width)
        return None if width == 640 else real(f, width)

    monkeypatch.setattr(det, "detect_at", only_second)
    grid = det.detect(Frame(image=frame, index=0, timestamp=0.0))
    assert widths == [640, 960] and (grid.rows, grid.cols) == (16, 16)


def test_edge_of_a_portrait_picture():
    corners = np.float32([[500, 100], [842, 100], [842, 500], [500, 500]])
    assert reject_reason(corners, 10, 10, (720, 1280)) is None
    assert reject_reason(corners, 10, 10, (720, 1280), box=(437, 0, 842, 719)) == "touches the frame edge"


def test_side_on_the_border_of_the_picture():
    box = (437, 0, 841, 719)
    cut = np.float32([[575, 212], [842, 182], [842, 458], [605, 484]])             
    corner_only = np.float32([[575, 212], [780, 182], [842, 458], [605, 484]])      
    assert side_on_border(cut, box) and not side_on_border(corner_only, box)

def test_neighbors_of_a_cell():
    frame, _ = make_scene(rows=12, cols=12)
    grid = GridDetector().detect(Frame(image=frame, index=0, timestamp=0.0))
    assert len(grid.neighbors(5, 6)) == 8                                     
    assert sorted(grid.neighbors(0, 0)) == [(0, 1), (1, 0), (1, 1)]      
    assert len(grid.neighbors(0, 5)) == 5                                   