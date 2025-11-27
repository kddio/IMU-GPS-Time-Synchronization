from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterator, List, Tuple

from .gps_stream import GPSSmoother, load_gps_stream
from .imu_stream import IMUCalibrator, derive_orientation, load_imu_stream, low_pass_filter
from .data_structures import Measurement


@dataclass
class Trajectory:
    points: List[Tuple[float, float]]
    speed_mps: float

    def densify(self, rate_hz: float, noise: float = 0.0) -> List[Tuple[float, float]]:
        dense = []
        for idx, point in enumerate(self.points):
            lat, lon = point
            lat += random.gauss(0, noise)
            lon += random.gauss(0, noise)
            dense.append((lat, lon))
            if idx and rate_hz > 1:
                dense.append((lat + 1e-5, lon + 1e-5))
        return dense


def simulate_imu(rate_hz: float, duration_s: float) -> Iterator[Measurement]:
    calib = IMUCalibrator(biases=[0.05, -0.02, 0.01], scales=[1.01, 0.98, 1.0])
    steps = int(rate_hz * duration_s)
    raw = []
    for i in range(steps):
        t = i / rate_hz
        ax = math.sin(t) * 0.2 + 0.01 * random.gauss(0, 1)
        ay = math.cos(t * 0.5) * 0.3 + 0.01 * random.gauss(0, 1)
        az = 9.81 + 0.05 * math.sin(t * 0.2)
        raw.append([ax, ay, az])
    calibrated = [Measurement(m.sensor_time, m.host_time, calib.apply(m.values), m.sequence) for m in load_imu_stream(raw, start_time=0.0, rate_hz=rate_hz)]
    return low_pass_filter(calibrated, alpha=0.15)


def simulate_gps(interval_s: float, duration_s: float) -> Iterator[Measurement]:
    track = Trajectory(
        points=[
            (37.0, -122.0),
            (37.0005, -122.0003),
            (37.001, -122.0007),
            (37.0014, -122.0012),
        ],
        speed_mps=3.0,
    ).densify(rate_hz=1 / interval_s, noise=1e-5)
    smoother = GPSSmoother()
    raw_stream = load_gps_stream(track, start_time=0.0, interval_s=interval_s)
    for m in raw_stream:
        yield Measurement(
            sensor_time=m.sensor_time,
            host_time=m.host_time,
            values=smoother.apply(m.values),
            sequence=m.sequence,
        )


def annotate_pairs(pairs: Iterator[Measurement]) -> Iterator[Measurement]:
    for m in pairs:
        orientation = derive_orientation(m.values[:3])
        m.values.append(orientation)
        yield m
