from __future__ import annotations
from ..types import State

TRANSITIONS: dict[State, set[State]] = {
    State.SEARCH: {State.LOCK},
    State.LOCK:   {State.READ, State.SEARCH},
    State.READ:   {State.TRACK, State.SEARCH},
    State.TRACK:  {State.TRACK, State.LOST, State.READ},
    State.LOST:   {State.SEARCH},
}


class StateMachine:
    def __init__(self) -> None:
        self.state = State.SEARCH
        self.frames_in_state = 0

    def can_go(self, new: State) -> bool:
        return new == self.state or new in TRANSITIONS[self.state]

    def go(self, new: State) -> None:
        if new == self.state:
            return
        if new not in TRANSITIONS[self.state]:
            raise ValueError(f"Illegal {self.state.name} -> {new.name}")
        self.state = new
        self.frames_in_state = 0

    def tick(self) -> None:
        self.frames_in_state += 1

    def reset(self) -> None:
        self.state = State.SEARCH
        self.frames_in_state = 0