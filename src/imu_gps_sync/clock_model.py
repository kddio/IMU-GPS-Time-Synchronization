from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Tuple

from .data_structures import Measurement


@dataclass
class ClockModel:
    """Simple affine clock model to convert sensor times to global time."""

    offset: float = 0.0
    skew: float = 1.0
    process_noise: float = 1e-4
    measurement_noise: float = 1e-2
    _p_offset: float = field(default=1.0)
    _p_skew: float = field(default=1.0)

    def apply(self, sensor_time: float) -> float:
        return self.offset + self.skew * sensor_time

    def residual(self, measurement: Measurement) -> float:
        predicted = self.apply(measurement.sensor_time)
        return measurement.host_time - predicted

    def update(self, measurement: Measurement) -> float:
        """1D EKF-like update for offset and skew."""
        r = self.residual(measurement)

        # Prediction covariance inflate
        self._p_offset += self.process_noise
        self._p_skew += self.process_noise

        # Measurement model H = [1, sensor_time]
        h_offset = 1.0
        h_skew = measurement.sensor_time
        s = (
            h_offset * self._p_offset * h_offset
            + h_skew * self._p_skew * h_skew
            + self.measurement_noise
        )
        if s <= 0:
            return r

        k_offset = self._p_offset * h_offset / s
        k_skew = self._p_skew * h_skew / s

        self.offset += k_offset * r
        self.skew += k_skew * r

        self._p_offset = (1 - k_offset * h_offset) * self._p_offset
        self._p_skew = (1 - k_skew * h_skew) * self._p_skew
        return r

    def fit_batch(self, measurements: Iterable[Measurement]) -> Tuple[float, float]:
        """Least-squares fit to refine offset/skew."""
        xs, ys = [], []
        for m in measurements:
            xs.append(m.sensor_time)
            ys.append(m.host_time)
        if not xs:
            return self.offset, self.skew

        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        denominator = sum((x - mean_x) ** 2 for x in xs) or 1e-9
        self.skew = numerator / denominator
        self.offset = mean_y - self.skew * mean_x
        return self.offset, self.skew
