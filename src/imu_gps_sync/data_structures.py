from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional


@dataclass
class Measurement:
    """Generic measurement with sensor time, host time, and payload."""

    sensor_time: float
    host_time: float
    values: List[float]
    sequence: int = 0

    def time_difference(self) -> float:
        """Return host - sensor to reason about bias."""
        return self.host_time - self.sensor_time


@dataclass
class TimedPair:
    """A synchronized IMU and GPS observation pair."""

    imu: Measurement
    gps: Measurement
    corrected_imu_time: float
    corrected_gps_time: float
    residual: float

    def is_within_tolerance(self, tolerance: float) -> bool:
        return abs(self.residual) <= tolerance


@dataclass
class StreamStats:
    """Rolling statistics tracked while streaming."""

    count: int = 0
    drift_estimate: float = 0.0
    max_residual: float = 0.0
    _history: List[float] = field(default_factory=list)
    max_history: int = 20

    def update(self, residual: float, new_drift: Optional[float] = None) -> None:
        self.count += 1
        self.max_residual = max(self.max_residual, abs(residual))
        self._history.append(residual)
        if len(self._history) > self.max_history:
            self._history.pop(0)
        if new_drift is not None:
            self.drift_estimate = new_drift

    def recent_variance(self) -> float:
        if not self._history:
            return 0.0
        mean = sum(self._history) / len(self._history)
        return sum((r - mean) ** 2 for r in self._history) / len(self._history)


def batch_measurements(stream: Iterable[Measurement], limit: int) -> List[Measurement]:
    """Collect a limited batch from a stream."""
    batch = []
    for idx, item in enumerate(stream):
        batch.append(item)
        if idx + 1 >= limit:
            break
    return batch
