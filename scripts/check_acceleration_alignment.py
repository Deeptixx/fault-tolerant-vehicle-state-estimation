
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))

from nuscenes_loader import NuScenesSceneLoader

loader = NuScenesSceneLoader()
streams = loader.load_scene("scene-0004")

imu = streams["imu"]
pose = streams["pose"]

imu_t = np.array([r["time"] for r in imu])
pose_t = np.array([r["time"] for r in pose])

imu_accel = np.array([r["linear_accel"] for r in imu])
pose_accel = np.array([r["accel"] for r in pose])

# Compare only within the pose reference time interval.
mask = (imu_t >= pose_t[0]) & (imu_t <= pose_t[-1])

imu_t = imu_t[mask]
imu_accel = imu_accel[mask]

pose_interp = np.column_stack([
    np.interp(imu_t, pose_t, pose_accel[:, axis])
    for axis in range(3)
])

print("\nIMU-POSE ACCELERATION ALIGNMENT")


for axis, name in enumerate(["X", "Y", "Z"]):
    a = imu_accel[:, axis]
    b = pose_interp[:, axis]

    correlation = np.corrcoef(a, b)[0, 1]
    mae = np.mean(np.abs(a - b))

    print(f"\n{name} axis:")
    print(f"  Correlation: {correlation:.4f}")
    print(f"  MAE: {mae:.4f} m/s^2")
    print(f"  IMU mean: {a.mean():.4f}")
    print(f"  Pose mean: {b.mean():.4f}")

print("\nCHECK COMPLETE")
