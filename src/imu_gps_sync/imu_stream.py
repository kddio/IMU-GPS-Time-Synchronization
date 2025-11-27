from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Sequence

from .data_structures import Measurement


@dataclass
class IMUCalibrator:
    """Bias/scale compensation for IMU channels."""

    biases: List[float]
    scales: List[float]

    def apply(self, values: Sequence[float]) -> List[float]:
        corrected = []
        for v, b, s in zip(values, self.biases, self.scales):
            corrected.append((v - b) * s)
        return corrected


def low_pass_filter(values: Iterable[Measurement], alpha: float = 0.2) -> Iterator[Measurement]:
    state: List[float] | None = None
    for m in values:
        if state is None:
            state = list(m.values)
        else:
            state = [alpha * v + (1 - alpha) * prev for v, prev in zip(m.values, state)]
        yield Measurement(
            sensor_time=m.sensor_time,
            host_time=m.host_time,
            values=list(state),
            sequence=m.sequence,
        )


def derive_orientation(accel: Sequence[float]) -> float:
    ax, ay, az = accel
    return math.degrees(math.atan2(ay, math.sqrt(ax * ax + az * az)))


def load_imu_stream(data: List[Sequence[float]], start_time: float, rate_hz: float) -> Iterator[Measurement]:
    """Generate synthetic IMU measurements from raw arrays."""
    dt = 1.0 / rate_hz
    for idx, values in enumerate(data):
        sensor_time = start_time + idx * dt
        host_time = sensor_time + 0.002 * math.sin(idx / 7.0)  # jitter
        yield Measurement(sensor_time=sensor_time, host_time=host_time, values=list(values), sequence=idx)
