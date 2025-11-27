# IMU & GPS Time Synchronization

Lightweight project showcasing time synchronization between IMU and GPS modules. Includes clock bias/scale estimation, streaming buffers, interpolation, and synthetic data generation. All paths are relative so it can be dropped into GitHub safely.

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m imu_gps_sync.cli --duration 30 --imu-rate 120 --gps-interval 1.0 --output data/aligned.csv
```

## Layout
- `src/imu_gps_sync/data_structures.py`: measurement data, synchronized pairs, streaming stats.
- `src/imu_gps_sync/clock_model.py`: affine clock model with streaming updates and batch refit.
- `src/imu_gps_sync/imu_stream.py`: IMU calibration, low-pass filter, synthetic generator.
- `src/imu_gps_sync/gps_stream.py`: GPS smoother, jump suppression, synthetic generator.
- `src/imu_gps_sync/synchronizer.py`: core synchronizer with buffers and pairing logic.
- `src/imu_gps_sync/simulation.py`: trajectory simulation, noise injection, combined IMU/GPS streams.
- `src/imu_gps_sync/cli.py`: CLI entrypoint to run demo and export aligned pairs.
- `tests/test_synchronizer.py`: basic consistency test.

## Algorithm Highlights
- **Clock model**: bias + slope (affine) clock, simplified EKF streaming update, periodic batch least squares to rein in drift.
- **Buffering and interpolation**: per-stream ring buffers, nearest-neighbor by corrected time with linear interpolation to reduce rate mismatch error.
- **Quality control**: residual-based adaptive tolerance and variance tracking; outliers skipped but stats keep adapting.
- **Synthetic data**: IMU bias/scale/jitter injection; GPS jumps and system delay to exercise robustness.

## Testing
```bash
pip install -e .
pytest
```

## Customization
- New sensors: implement your own stream generator that yields `Measurement`.
- Tuning: adjust `tolerance`, `max_buffer`, etc., in `SyncConfig`.
- Real data: convert CSV/serial feeds to `Measurement` and load via relative paths, e.g., `Path("data/imu.csv")`.
