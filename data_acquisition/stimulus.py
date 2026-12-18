"""Instruction-point schedule from the GazeTrak user study (Sec 5).

A session is a 15 s calibration (four corners and the centre) followed by
100 targets, one random point inside each cell of a 10 x 10 grid, visited in
random order. The dot moves quickly to each target and stays there for
0.5-3.5 s (mean 2 s), so a session is about 215 s.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from config import (
    CALIBRATION_SECONDS,
    GRID_COLS,
    GRID_ROWS,
    MAX_DWELL_SEC,
    MIN_DWELL_SEC,
    MOVE_SEC,
)

PHASE_CALIBRATION = 0
PHASE_MAIN = 1


@dataclass
class Step:
    x: float
    y: float
    duration: float  # includes the time spent moving there
    phase: int


class StimulusSchedule:
    def __init__(self, steps: List[Step], start: Tuple[float, float], move_sec: float = MOVE_SEC):
        if not steps:
            raise ValueError("A schedule needs at least one step.")
        self.steps = steps
        self.start = start
        self.move_sec = move_sec
        self._ends = np.cumsum([s.duration for s in steps])

    @property
    def duration(self) -> float:
        return float(self._ends[-1])

    def at(self, t: float) -> Optional[Tuple[float, float, int]]:
        """(x, y, phase) of the dot t seconds after the start, or None when finished."""
        if t >= self.duration:
            return None
        t = max(t, 0.0)
        i = int(np.searchsorted(self._ends, t, side="right"))
        step = self.steps[i]
        step_start = self._ends[i] - step.duration
        prev = self.start if i == 0 else (self.steps[i - 1].x, self.steps[i - 1].y)
        alpha = min((t - step_start) / self.move_sec, 1.0) if self.move_sec > 0 else 1.0
        x = prev[0] + alpha * (step.x - prev[0])
        y = prev[1] + alpha * (step.y - prev[1])
        return x, y, step.phase

    @staticmethod
    def calibration_steps(width: int, height: int, margin: float) -> List[Step]:
        points = [
            (margin, margin),
            (width - margin, margin),
            (width - margin, height - margin),
            (margin, height - margin),
            (width / 2.0, height / 2.0),
        ]
        per_point = CALIBRATION_SECONDS / len(points)
        return [Step(x, y, per_point, PHASE_CALIBRATION) for x, y in points]

    @staticmethod
    def main_steps(width: int, height: int, margin: float, rng: np.random.Generator) -> List[Step]:
        cell_w = width / GRID_COLS
        cell_h = height / GRID_ROWS
        cells = [(c, r) for r in range(GRID_ROWS) for c in range(GRID_COLS)]
        order = rng.permutation(len(cells))
        steps = []
        for k in order:
            c, r = cells[k]
            left = max(c * cell_w, margin)
            right = min((c + 1) * cell_w, width - margin)
            top = max(r * cell_h, margin)
            bottom = min((r + 1) * cell_h, height - margin)
            x = rng.uniform(left, right)
            y = rng.uniform(top, bottom)
            steps.append(Step(x, y, rng.uniform(MIN_DWELL_SEC, MAX_DWELL_SEC), PHASE_MAIN))
        return steps

    @classmethod
    def session(cls, width: int, height: int, margin: float, rng: np.random.Generator) -> "StimulusSchedule":
        steps = cls.calibration_steps(width, height, margin) + cls.main_steps(width, height, margin, rng)
        return cls(steps, start=(width / 2.0, height / 2.0))

    @classmethod
    def calibration(cls, width: int, height: int, margin: float) -> "StimulusSchedule":
        return cls(cls.calibration_steps(width, height, margin), start=(width / 2.0, height / 2.0))
