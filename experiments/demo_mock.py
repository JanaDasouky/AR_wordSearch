import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
from ar_wordsearch.config import Config, TrackingConfig
from ar_wordsearch.loli.testing import MockScene, build_mock_tracker


def main():
    rot = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    scene = MockScene(phys_rot=rot, absent=(190, 215))
    cfg = Config(debug=True, tracking=TrackingConfig(blur_var_threshold=20.0))
    tracker = build_mock_tracker(scene, cfg)
    i = 0
    while True:
        hand = 100 <= i % scene.period < 150
        out, _ = tracker.process(scene.frame(i, hand=hand))
        cv2.imshow("looli mock demo", out)
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("r"):
            tracker.reset()
        i += 1
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()