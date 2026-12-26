
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np

@dataclass
class Frame:
    image: np.ndarray          
    index: int                  
    timestamp: float           
    gray: Optional[np.ndarray] = None   
    

@dataclass
class GridDetection:
    corners: np.ndarray         
    rows: int                 
    cols: int
    H: np.ndarray              
    H_inv: np.ndarray          
    warped: np.ndarray     
    cell_size: float           
    confidence: float = 1.0    

    def cell_center(self, r: int, c: int) -> tuple[float, float]:
        h, w = self.warped.shape[:2]
        return ((c + 0.5) * w / self.cols, (r + 0.5) * h / self.rows)

    def cell_center_in_frame(self, r: int, c: int) -> tuple[float, float]:
        x, y = self.cell_center(r, c)
        p = self.H_inv @ np.array([x, y, 1.0])
        return (p[0] / p[2], p[1] / p[2])

    def neighbors(self, r: int, c: int) -> list[tuple[int, int]]:
        out = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr or dc) and 0 <= r + dr < self.rows and 0 <= c + dc < self.cols:
                    out.append((r + dr, c + dc))
        return out


@dataclass
class CellPrediction:
    letter: str    
    confidence: float      
    top3: list[tuple[str, float]] = field(default_factory=list)  

    
@dataclass
class GridReading:
    cells: list[list[CellPrediction]]   
    rotation_k: int = 0              

    @property
    def rows(self) -> int:
        return len(self.cells)

    @property
    def cols(self) -> int:
        return len(self.cells[0]) if self.cells else 0

    def letters(self) -> list[list[str]]:
        return [[c.letter for c in row] for row in self.cells]
    
    
class MatchStatus(Enum):
    FOUND = auto()     
    FOUND_UNSURE = auto()   
    NOT_FOUND = auto()     


@dataclass
class WordMatch:
    word: str   
    status: MatchStatus     
    start: Optional[tuple[int, int]] = None     
    direction: Optional[tuple[int, int]] = None  
    cells: list[tuple[int, int]] = field(default_factory=list)  
    color: tuple[int, int, int] = (0, 255, 0)    
    

class State(Enum):
    SEARCH = auto()
    LOCK = auto()
    READ = auto()
    TRACK = auto()
    LOST = auto()


@dataclass
class TrackerOutput:
    state: State    
    grid: Optional[GridDetection]  
    matches: list[WordMatch]   
    occluded_cells: set[tuple[int, int]] = field(default_factory=set) 
    reprojection_error: float = 0.0 
    fps: float = 0.0