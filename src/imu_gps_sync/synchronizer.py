from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Deque, Iterator, List, Optional, Tuple
from collections import deque

from .clock_model import ClockModel
from .data_structures import Measurement, StreamStats, TimedPair


@dataclass
class SyncConfig:
    tolerance: float = 0.02
    max_buffer: int = 200
    relock_threshold: float = 0.15
    batch_refit_interval: int = 50


@dataclass
class StreamBuffer:
    items: Deque[Measurement] = field(default_factory=deque)

    def push(self, measurement: Measurement) -> None:
        self.items.append(measurement)

    def pop_until(self, timestamp: float) -> Optional[Measurement]:
        while self.items and self.items[0].sensor_time < timestamp:
            self.items.popleft()
        return self.items[0] if self.items else None

    def trim(self, max_size: int) -> None:
        while len(self.items) > max_size:
            self.items.popleft()


class Synchronizer:
    def __init__(self, config: SyncConfig | None = None):
        self.config = config or SyncConfig()
        self.clock_model = ClockModel()
        self.imu_buffer = StreamBuffer()
        self.gps_buffer = StreamBuffer()
        self.stats = StreamStats()
        self._pending_pairs: List[Tuple[float, TimedPair]] = []
        self._updates_since_refit = 0

    def ingest_imu(self, measurement: Measurement) -> None:
        self.clock_model.update(measurement)
        self.imu_buffer.push(measurement)
        self.imu_buffer.trim(self.config.max_buffer)

    def ingest_gps(self, measurement: Measurement) -> None:
        self.clock_model.update(measurement)
        self.gps_buffer.push(measurement)
        self.gps_buffer.trim(self.config.max_buffer)

    def _interpolate(self, older: Measurement, newer: Measurement, target_time: float) -> Measurement:
        ratio = (target_time - older.sensor_time) / (newer.sensor_time - older.sensor_time + 1e-9)
        values = [o + ratio * (n - o) for o, n in zip(older.values, newer.values)]
        host_time = older.host_time + ratio * (newer.host_time - older.host_time)
        seq = int(older.sequence + ratio * (newer.sequence - older.sequence))
        return Measurement(sensor_time=target_time, host_time=host_time, values=values, sequence=seq)

    def _align_time(self, measurement: Measurement) -> float:
        return self.clock_model.apply(measurement.sensor_time)

    def _choose_closest(self, measurement: Measurement, buffer: StreamBuffer) -> Optional[Measurement]:
        if not buffer.items:
            return None
        aligned = self._align_time(measurement)
        best = None
        best_residual = float("inf")
        for item in buffer.items:
            res = abs(self._align_time(item) - aligned)
            if res < best_residual:
                best_residual = res
                best = item
        return best

    def _maybe_pair(self) -> Iterator[TimedPair]:
        if not self.imu_buffer.items or not self.gps_buffer.items:
            return iter([])

        imu = self.imu_buffer.items[-1]
        gps_candidate = self._choose_closest(imu, self.gps_buffer)
        if not gps_candidate:
            return iter([])

        res = self._align_time(imu) - self._align_time(gps_candidate)
        pair = TimedPair(
            imu=imu,
            gps=gps_candidate,
            corrected_imu_time=self._align_time(imu),
            corrected_gps_time=self._align_time(gps_candidate),
            residual=res,
        )

        tolerance = self.config.tolerance * max(1.0, self.stats.recent_variance() + 1)
        if abs(res) < tolerance:
            heapq.heappush(self._pending_pairs, (abs(res), pair))
            self.stats.update(residual=res, new_drift=self.clock_model.skew - 1.0)
            self._updates_since_refit += 1
        else:
            self.stats.update(residual=res)
        return self._emit_pairs()

    def _emit_pairs(self) -> Iterator[TimedPair]:
        emitted = []
        while self._pending_pairs:
            _, pair = heapq.heappop(self._pending_pairs)
            emitted.append(pair)
        return iter(emitted)

    def step(self) -> Iterator[TimedPair]:
        if self._updates_since_refit >= self.config.batch_refit_interval:
            batch = list(self.imu_buffer.items)[- self.config.batch_refit_interval :]
            self.clock_model.fit_batch(batch)
            self._updates_since_refit = 0
        return self._maybe_pair()

    def synchronize(self, imu_stream: Iterator[Measurement], gps_stream: Iterator[Measurement]) -> Iterator[TimedPair]:
        for imu, gps in zip(imu_stream, gps_stream):
            self.ingest_imu(imu)
            self.ingest_gps(gps)
            for pair in self.step():
                yield pair
