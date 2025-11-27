import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imu_gps_sync.synchronizer import Synchronizer  # noqa: E402
from imu_gps_sync.simulation import simulate_gps, simulate_imu  # noqa: E402


def test_synchronizer_produces_pairs():
    sync = Synchronizer()
    imu_stream = simulate_imu(rate_hz=50.0, duration_s=5.0)
    gps_stream = simulate_gps(interval_s=1.0, duration_s=5.0)

    pairs = list(sync.synchronize(imu_stream, gps_stream))
    assert len(pairs) > 0
    residuals = [abs(p.residual) for p in pairs]
    assert max(residuals) < 0.5
