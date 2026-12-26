"""python -m ar_wordsearch --source 0 --words words.txt [--mirror] [--debug]"""
from .app import run
from .cli import parse_args
from .config import Config


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = Config(mirror=args.mirror, debug=args.debug)
    return run(args.source, args.words, cfg, loop=args.loop, save_dir=args.save_dir,
               timings=args.timings, max_frames=args.max_frames, headless=args.headless)


if __name__ == "__main__":
    raise SystemExit(main())