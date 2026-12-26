
from __future__ import annotations
from typing import Protocol, Optional

import numpy as np

from .types import Frame, GridDetection, GridReading, WordMatch,TrackerOutput

class GridDetectorProtocol(Protocol):
    def detect(self, frame: Frame) -> Optional[GridDetection]: ...

class LetterReaderProtocol(Protocol):
    def read(self, grid: GridDetection) -> GridReading: ...

class WordSearcherProtocol(Protocol):
    def search(self, reading: GridReading, words: list[str]) -> list[WordMatch]: ...

class OverlayRendererProtocol(Protocol):
    def render(self, grid: GridDetection, matches: list[WordMatch],
               occluded: set[tuple[int, int]] | None = None) -> np.ndarray:
        ...

    def draw_status_bar(self, frame: np.ndarray, matches: list[WordMatch],
                state_name: str, fps: float) -> np.ndarray: ...
        
class TrackerProtocol(Protocol):
    def process(self, frame: Frame) -> tuple[np.ndarray, TrackerOutput]: ...
    def reset(self) -> None: ...