from __future__ import annotations

from typing import Optional

from ..interfaces import WordSearcherProtocol
from ..types import GridReading, MatchStatus

_WEIGHT = {MatchStatus.FOUND: 1.0, MatchStatus.FOUND_UNSURE: 0.5}


def mean_confidence(reading: GridReading) -> float:
    values = [cell.confidence for row in reading.cells for cell in row]
    return sum(values) / len(values) if values else 0.0


def word_score(reading: GridReading, words: list[str],
               searcher: WordSearcherProtocol) -> float:
    best: dict[str, float] = {}
    for m in searcher.search(reading, words):
        best[m.word] = max(best.get(m.word, 0.0), _WEIGHT.get(m.status, 0.0))
    return sum(best.values())


def choose_orientation(readings: list[GridReading], words: Optional[list[str]] = None,
                       searcher: Optional[WordSearcherProtocol] = None) -> GridReading:
    def key(reading: GridReading) -> tuple[float, float]:
        found = word_score(reading, words, searcher) if words and searcher else 0.0
        return (found, mean_confidence(reading))

    return max(readings, key=key)
