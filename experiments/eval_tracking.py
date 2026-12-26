import argparse, json, statistics, sys, time
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ar_wordsearch.config import Config
from ar_wordsearch.types import State
from ar_wordsearch.app import build_pipeline, load_words
from ar_wordsearch.jana.video_source import VideoSource


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--words", required=True)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out", default="data/results/looli/eval.json")
    a = ap.parse_args()

    tracker = build_pipeline(load_words(a.words), Config())
    states, errs, times = Counter(), [], []
    with VideoSource(a.source) as src:
        for n, frame in enumerate(src):
            if a.max_frames and n >= a.max_frames:
                break
            t0 = time.perf_counter()
            _, out = tracker.process(frame)
            times.append(time.perf_counter() - t0)
            states[out.state.name] += 1
            if out.state is State.TRACK:
                errs.append(out.reprojection_error)

    fps = sorted(1 / t for t in times if t > 0)
    res = dict(frames=len(times), detect_ratio=tracker.detect_ratio,
               states=dict(states), median_fps=statistics.median(fps),
               p5_fps=fps[int(0.05 * len(fps))],
               mean_reproj_error=statistics.fmean(errs) if errs else None,
               **{k: v for k, v in tracker.stats.items() if k != "frames"})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()