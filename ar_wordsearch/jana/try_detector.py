from __future__ import annotations

import argparse
import os
import time

import cv2 as cv

from .debug_view import build_debug_view
from .grid_detector import GridDetector
from .lab_utils import error_handler, get_updated_value, update_params
from .timing import StageTimer
from .video_source import VideoSource

WINDOW = "grid detector"
NO_KEY = 255                      


def save_snapshot(save_dir, frame, view):
    os.makedirs(save_dir, exist_ok=True)
    base = os.path.join(save_dir, f"{time.strftime('%Y%m%d_%H%M%S')}_{frame.index:06d}")
    ok = cv.imwrite(base + "_raw.png", frame.image) and cv.imwrite(base + "_view.png", view)
    print(f"Snapshot saved: {base}_raw.png" if ok else f"Could not save snapshot: {base}")


@error_handler
def run_detector(source, loop=False, headless=False, timings=None, save_dir="data/snapshots"):
    detector = GridDetector()
    timer = StageTimer()
    detector.timer = timer
    detector.make_debug = not headless
    found = 0
    paused = False
    frame, grid = None, None
    src = VideoSource(source, loop=loop)
    try:
        print(src.describe(), "native size:", src.native_size)
        while True:                                             
            if not paused or frame is None:
                timer.tick()
                timer.start("read")
                new_frame = src.read()
                timer.stop("read")
                if new_frame is None:
                    timer.discard()
                    break
                frame = new_frame
                timer.start("detect")
                grid = detector.detect(frame)
                timer.stop("detect")
                found += grid is not None
            if headless:
                continue

            view = build_debug_view(frame, grid, detector, timer)
            cv.imshow(WINDOW, view)
            key = cv.waitKey(1) & 0xFF
            if key == NO_KEY:
                continue
            if key in (27, ord("q")):
                break
            elif key == ord("p"):
                paused = not paused
                timer.pause()
            elif key == ord("s"):
                save_snapshot(save_dir, frame, view)
            else:
                steps = [p["step"] for p in detector.params]
                update_params(detector.params, get_updated_value(key, steps[0], value2=steps[1], value3=steps[2]))
    finally:
        src.release()                                           
        print(timer.text_report())
        print(f"Grid found in {found} of {len(timer.rows)} frames")
        if timings:
            timer.save_csv(timings)
            print(f"Stage times saved: {timings}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Jana's test window for the grid detector (not the main program).")
    p.add_argument("--source", default="0", help="camera index, video file, image folder or http/rtsp URL")
    p.add_argument("--loop", action="store_true", help="restart a video at the end")
    p.add_argument("--headless", action="store_true", help="no window, only the times")
    p.add_argument("--timings", default=None, help="CSV file for the stage times (experiments --timings)")
    a = p.parse_args(argv)
    return run_detector(a.source, a.loop, a.headless, a.timings)


if __name__ == "__main__":
    raise SystemExit(main())