import argparse


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m ar_wordsearch",
                                description="Real-Time AR Word Search Solver (classical computer vision)")
    p.add_argument("--source", default="0", help="camera index, video file, image folder or http/rtsp URL")
    p.add_argument("--words", required=True, help="words file, one word per line")
    p.add_argument("--mirror", action="store_true", help="for a camera that gives a mirrored image")
    p.add_argument("--debug", action="store_true", help="start in debug mode (key d)")
    p.add_argument("--loop", action="store_true", help="restart a video file / folder at the end")
    p.add_argument("--save-dir", default="data/snapshots", help="folder for snapshots (key s)")
    p.add_argument("--timings", default=None, help="CSV file for the time of every stage")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = no limit)")
    p.add_argument("--headless", action="store_true", help="no windows (measurements)")
    return p.parse_args(argv)