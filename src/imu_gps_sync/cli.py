from __future__ import annotations

import argparse
from pathlib import Path
from typing import List
import csv

from .synchronizer import Synchronizer
from .simulation import simulate_gps, simulate_imu
from .data_structures import TimedPair


def write_pairs(pairs: List[TimedPair], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["imu_time", "gps_time", "residual", "imu_seq", "gps_seq"])
        for p in pairs:
            writer.writerow(
                [
                    round(p.corrected_imu_time, 6),
                    round(p.corrected_gps_time, 6),
                    round(p.residual, 6),
                    p.imu.sequence,
                    p.gps.sequence,
                ]
            )


def run_demo(duration: float, imu_rate: float, gps_interval: float, output: Path) -> List[TimedPair]:
    sync = Synchronizer()
    pairs = []
    imu_stream = simulate_imu(rate_hz=imu_rate, duration_s=duration)
    gps_stream = simulate_gps(interval_s=gps_interval, duration_s=duration)
    for pair in sync.synchronize(imu_stream, gps_stream):
        pairs.append(pair)
    write_pairs(pairs, output)
    return pairs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="IMU & GPS time synchronization demo")
    parser.add_argument("--duration", type=float, default=30.0, help="Simulation duration seconds")
    parser.add_argument("--imu-rate", type=float, default=100.0, help="IMU sample rate Hz")
    parser.add_argument("--gps-interval", type=float, default=1.0, help="GPS sample interval seconds")
    parser.add_argument("--output", type=Path, default=Path("data/aligned.csv"), help="Output CSV path")
    return parser


def main(argv: List[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    pairs = run_demo(args.duration, args.imu_rate, args.gps_interval, args.output)
    if pairs:
        median_residual = sorted(abs(p.residual) for p in pairs)[len(pairs) // 2]
        print(f"Wrote {len(pairs)} pairs to {args.output} (median residual {median_residual:.6f}s)")
    else:
        print("No pairs produced; consider relaxing tolerances or extending duration.")


if __name__ == "__main__":
    main()
