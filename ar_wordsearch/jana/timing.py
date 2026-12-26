from __future__ import annotations

import csv
import time
from collections import deque
from contextlib import contextmanager

import numpy as np


def time_it(function, repeat=5):
    function()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        function()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


class StageTimer:
    def __init__(self, window: int = 30, warmup: int = 10) -> None:
        self.window = window          
        self.warmup = warmup             
        self.rows: list[dict] = []
        self.recent: dict[str, deque] = {}
        self._row = None
        self._tick_time = None
        self._last_stage_end = None
        self._starts: dict[str, float] = {}   

    def tick(self) -> None:
        now = time.perf_counter()
        self._close_row()
        self._row = {"frame": len(self.rows)}
        if self._tick_time is not None:
            self._row["loop_ms"] = (now - self._tick_time) * 1000
            self._remember("loop_ms", self._row["loop_ms"])
        self._tick_time = now
        self._last_stage_end = None

    def start(self, name: str) -> None:
        self._starts[name] = time.perf_counter()

    def stop(self, name: str) -> None:
        end = time.perf_counter()
        ms = (end - self._starts.pop(name)) * 1000
        if self._row is not None:
            self._row[name] = self._row.get(name, 0.0) + ms
        self._remember(name, ms)
        self._last_stage_end = end

    @contextmanager
    def stage(self, name: str):
        self.start(name)
        try:
            yield
        finally:
            self.stop(name)
            
    def pause(self) -> None:
        self._close_row()
        self._tick_time = None

    def discard(self) -> None:
        self._row = None

    def _close_row(self) -> None:
        if self._row is None:
            return
        if self._last_stage_end is not None:
            self._row["frame_ms"] = (self._last_stage_end - self._tick_time) * 1000
            self._remember("frame_ms", self._row["frame_ms"])
        self.rows.append(self._row)
        self._row = None

    def _remember(self, name: str, ms: float) -> None:
        self.recent.setdefault(name, deque(maxlen=self.window)).append(ms)

    @property
    def fps(self) -> float:
        return 1000.0 / self.recent_median("loop_ms") if self.recent.get("loop_ms") else 0.0

    def recent_median(self, name: str) -> float:
        values = self.recent.get(name)
        return float(np.median(values)) if values else 0.0

    def stage_names(self) -> list[str]:
        names = []
        for row in self.rows + ([self._row] if self._row else []):
            for key in row:
                if key != "frame" and key not in names:
                    names.append(key)
        return names

    def values(self, name: str) -> list[float]:
        return [row[name] for row in self.rows[self.warmup:] if name in row]

    def median_fps(self) -> float:
        values = self.values("loop_ms")
        return 1000.0 / float(np.median(values)) if values else 0.0

    def report(self) -> dict[str, float]:
        out = {}
        for name in self.stage_names():
            v = self.values(name)
            if v:
                out[name] = float(np.median(v))
        out["fps"] = self.median_fps()
        return out

    def text_report(self) -> str:
        lines = [f"Frames: {len(self.rows)} (first {self.warmup} not counted)",
                 f"Median FPS: {self.median_fps():.1f}",
                 f"{'stage':<12}{'median ms':>11}{'mean ms':>10}{'max ms':>10}{'count':>8}"]
        for name in self.stage_names():
            v = self.values(name)
            if v:
                lines.append(f"{name:<12}{np.median(v):>11.2f}{np.mean(v):>10.2f}{np.max(v):>10.2f}{len(v):>8d}")
        return "\n".join(lines)

    def save_csv(self, path: str) -> None:
        self._close_row()
        columns = ["frame"] + self.stage_names()
        f = open(path, "w", newline="", encoding="utf-8")
        try:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for row in self.rows:
                writer.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in row.items()})
        finally:
            f.close()