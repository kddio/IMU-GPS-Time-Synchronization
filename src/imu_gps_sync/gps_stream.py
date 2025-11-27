from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator, List, Sequence, Tuple

from .data_structures import Measurement


@dataclass
class GPSSmoother:
    """Simple outlier rejection and smoothing."""

    max_jump_m: float = 5.0
    alpha: float = 0.4
    _last_position: Tuple[float, float] | None = None

    def apply(self, values: Sequence[float]) -> List[float]:
        lat, lon = values
        if self._last_position:
            last_lat, last_lon = self._last_position
            distance = haversine_m(last_lat, last_lon, lat, lon)
            if distance > self.max_jump_m:
                lat, lon = last_lat, last_lon
        if self._last_position is None:
            self._last_position = (lat, lon)
        else:
            self._last_position = (
                self.alpha * lat + (1 - self.alpha) * self._last_position[0],
                self.alpha * lon + (1 - self.alpha) * self._last_position[1],
            )
        return [self._last_position[0], self._last_position[1]]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    )
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def load_gps_stream(track: List[Sequence[float]], start_time: float, interval_s: float) -> Iterator[Measurement]:
    for idx, values in enumerate(track):
        sensor_time = start_time + idx * interval_s
        host_time = sensor_time + 0.12 + 0.01 * math.cos(idx / 5.0)
        yield Measurement(sensor_time=sensor_time, host_time=host_time, values=list(values), sequence=idx)
