from __future__ import annotations

import dataclasses
import os
import time

import cv2 as cv
import glob

from .config import Config
from .jana import GridDetector, StageTimer, VideoSource, build_debug_view
from .jana.lab_utils import error_handler
from .loli import Tracker
from .bisan import LetterReader, OverlayRenderer, WordSearcher

WINDOW = "AR Word Search"
DEBUG_WINDOW = "Debug: grid detector"
ESC = 27
ARABIC_KEYS = {214: ord("q"), 205: ord("p"), 211: ord("s"), 222: ord("r"), 237: ord("d"),
               213: ord("w"), 200: ord("f")}
HELP = "W words   P pause   R reset   S snapshot   D debug   F full screen   Q quit"
MESSAGE_FRAMES = 60                       
WINDOW_HEIGHT = 700

def load_words(path: str) -> list[str]:
    f = open(path, encoding="utf-8-sig")
    try:
        words = ["".join(line.split()).upper() for line in f]
    finally:
        f.close()
    words = [w for w in words if w]
    if not words:
        raise ValueError(f"No words in {path}")
    return words


def build_pipeline(words: list[str], cfg: Config) -> Tracker:
    detector = GridDetector(cfg.detection)
    detector.make_debug = cfg.debug       
    reader = LetterReader(cfg.reading)
    reader.set_words(words)                
    return Tracker(words, cfg, detector, reader, WordSearcher(cfg.reading), OverlayRenderer())


def show(image) -> None:
    if cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:            
        cv.namedWindow(WINDOW, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
        height, width = image.shape[:2]
        cv.resizeWindow(WINDOW, round(width * WINDOW_HEIGHT / height), WINDOW_HEIGHT)
    cv.imshow(WINDOW, image)

def next_words_file(path: str) -> str:
    files = sorted(glob.glob(os.path.join(os.path.dirname(path) or ".", "*words*.txt")))
    names = [os.path.basename(f) for f in files]
    name = os.path.basename(path)
    place = names.index(name) if name in names else -1
    return files[(place + 1) % len(files)] if files else path


def change_words(tracker: Tracker, path: str) -> str:
    try:
        words = load_words(path)
    except (OSError, ValueError) as error:            
        return f"Words not changed: {error}"
    tracker.words = words
    tracker.reader.set_words(words)
    tracker.reset()
    return f"{len(words)} words from {os.path.basename(path)}"


def write_right(image, text: str, y: int, color=(255, 255, 255)) -> None:
    scale = image.shape[1] / 1280
    width = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.6 * scale, 1)[0][0]
    cv.putText(image, text, (image.shape[1] - width - 20, y), cv.FONT_HERSHEY_SIMPLEX, 0.6 * scale, color, 1, cv.LINE_AA)


def switch_full_screen() -> None:
    full = cv.getWindowProperty(WINDOW, cv.WND_PROP_FULLSCREEN) == cv.WINDOW_FULLSCREEN
    cv.setWindowProperty(WINDOW, cv.WND_PROP_FULLSCREEN, cv.WINDOW_NORMAL if full else cv.WINDOW_FULLSCREEN)

def measure(part, method: str, timer: StageTimer, stage: str) -> None:
    original = getattr(part, method)

    def timed(*args):
        timer.start(stage)
        result = original(*args)
        timer.stop(stage)
        return result
    setattr(part, method, timed)


def add_timer(tracker: Tracker, timer: StageTimer) -> None:
    tracker.detector.timer = timer
    measure(tracker.detector, "detect", timer, "detect")
    measure(tracker.reader, "read", timer, "letters")
    measure(tracker.searcher, "search", timer, "search")
    measure(tracker.renderer, "render", timer, "render")


def set_debug(tracker: Tracker, on: bool) -> None:
    tracker.cfg = dataclasses.replace(tracker.cfg, debug=on)      
    tracker.detector.make_debug = on
    if not on:
        try:
            cv.destroyWindow(DEBUG_WINDOW)
        except cv.error:
            pass                                             


def save_snapshot(save_dir: str, frame, view) -> None:
    os.makedirs(save_dir, exist_ok=True)
    base = os.path.join(save_dir, f"{time.strftime('%Y%m%d_%H%M%S')}_{frame.index:06d}")
    ok = cv.imwrite(base + "_raw.png", frame.image) and cv.imwrite(base + "_view.png", view)
    print(f"Snapshot saved: {base}_raw.png" if ok else f"Could not save snapshot: {base}")


@error_handler
def run(source, words_path: str, cfg: Config, loop: bool = False, save_dir: str = "data/snapshots",
        timings: str | None = None, max_frames: int = 0, headless: bool = False) -> int:
    words = load_words(words_path)
    tracker = build_pipeline(words, cfg)
    timer = StageTimer()
    add_timer(tracker, timer)
    paused = False
    frame = view = out = None

    message, message_left = "", 0
    saved_at = os.path.getmtime(words_path)

    print(f"Words ({len(words)}): {', '.join(words)}")
    print("Parts:", ", ".join(type(p).__name__ for p in (tracker.detector, tracker.reader, tracker.searcher,
                                                         tracker.renderer, tracker)))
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
                    print("End of source.")
                    break
                frame = new_frame
                if cfg.mirror:                             
                    frame.image = cv.flip(frame.image, 1)  


                timer.start("track")
                view, out = tracker.process(frame)
                timer.stop("track")
                if max_frames and frame.index + 1 >= max_frames:
                    break
            if headless:
                continue


            shown = view.copy()
            height = shown.shape[0]
            if message_left > 0:
                message_left -= 1
                write_right(shown, message, height - 22, (0, 255, 255))
            else:
                write_right(shown, f"{os.path.basename(words_path)}   |   {HELP}", height - 22)
            if paused:
                cv.putText(shown, "PAUSED", (20, 50), cv.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3, cv.LINE_AA)
            show(shown)
            if tracker.cfg.debug:
                cv.imshow(DEBUG_WINDOW, build_debug_view(frame, out.grid, tracker.detector, timer))


            key = cv.waitKey(1) & 0xFF
            key = ARABIC_KEYS.get(key, key)
            if key in (ESC, ord("q")):
                break
            elif key == ord("p"):
                paused = not paused
                timer.pause()
            elif key == ord("s"):
                save_snapshot(save_dir, frame, view)
                message, message_left = "Snapshot saved", MESSAGE_FRAMES
            elif key == ord("r"):
                tracker.reset()
                print("Reset.")
            elif key == ord("d"):
                set_debug(tracker, not tracker.cfg.debug)
            elif key == ord("f"):
                switch_full_screen()
            elif key == ord("w"):
                words_path = next_words_file(words_path)

            changed_at = os.path.getmtime(words_path) if os.path.exists(words_path) else saved_at
            if key == ord("w") or changed_at != saved_at:
                saved_at = changed_at
                message, message_left = change_words(tracker, words_path), MESSAGE_FRAMES
                print(message)

    finally:
        src.release()
        print(timer.text_report())
        print(f"Full detection in {tracker.detect_ratio:.1%} of the frames")
        if out is not None:
            print("Last state:", out.state.name, "| found:",
                  ", ".join(m.word for m in out.matches if m.cells) or "nothing")
        if timings:
            timer.save_csv(timings)
            print(f"Stage times saved: {timings}")
    return 0