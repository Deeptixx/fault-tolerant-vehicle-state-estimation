
import json
import numpy as np
from pathlib import Path

DATA = Path("data/can_bus/can_bus")
SCENE = "scene-0004"
WHEEL_RADIUS = 0.305


def load(name):
    path = DATA / f"{SCENE}_{name}.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


imu = load("ms_imu")
pose = load("pose")
wheel = load("zoe_veh_info")
steering = load("steeranglefeedback")

def times(records):
    t = np.array([r["utime"] for r in records], dtype=np.float64)
    return (t - t[0]) / 1e6

wheel_t = times(wheel)

wheel_rpm = np.array([
    np.mean([
        r["FL_wheel_speed"],
        r["FR_wheel_speed"],
        r["RL_wheel_speed"],
        r["RR_wheel_speed"]
    ])
    for r in wheel
])

wheel_mps = wheel_rpm * (2 * np.pi * WHEEL_RADIUS) / 60

pose_t = times(pose)
pose_speed = np.array([r["vel"][0] for r in pose])

# Interpolate pose speed at wheel timestamps.
pose_speed_at_wheel = np.interp(
    wheel_t, pose_t, pose_speed
)

speed_error = wheel_mps - pose_speed_at_wheel


print("WHEEL SPEED VALIDATION")


print(f"Converted wheel speed: {wheel_mps.min():.3f} to "
      f"{wheel_mps.max():.3f} m/s")
print(f"Mean wheel speed: {wheel_mps.mean():.3f} m/s")

print(f"Pose forward speed: {pose_speed.min():.3f} to "
      f"{pose_speed.max():.3f} m/s")
print(f"Mean pose forward speed: {pose_speed.mean():.3f} m/s")

print(f"Mean wheel - pose difference: {speed_error.mean():.3f} m/s")
print(f"MAE wheel - pose difference: {np.mean(np.abs(speed_error)):.3f} m/s")
print(f"95th percentile absolute difference: "
      f"{np.percentile(np.abs(speed_error), 95):.3f} m/s")

steering_rad = np.array([r["value"] for r in steering])

corrected_deg = np.array([
    r["steer_corrected"] for r in wheel
])

raw_deg = np.array([
    r["steer_raw"] for r in wheel
])

print("STEERING SIGNALS")


print("Steer angle feedback (radians):")
print(f"  min={steering_rad.min():.4f}, "
      f"max={steering_rad.max():.4f}, "
      f"mean={steering_rad.mean():.4f}")

print("Corrected steering (degrees):")
print(f"  min={corrected_deg.min():.3f}, "
      f"max={corrected_deg.max():.3f}, "
      f"mean={corrected_deg.mean():.3f}")

print("Raw steering (degrees):")
print(f"  min={raw_deg.min():.3f}, "
      f"max={raw_deg.max():.3f}, "
      f"mean={raw_deg.mean():.3f}")

imu_accel = np.array([r["linear_accel"] for r in imu])
imu_gyro = np.array([r["rotation_rate"] for r in imu])

pose_accel = np.array([r["accel"] for r in pose])

print("IMU AND POSE SIGNAL RANGES")


for i, axis in enumerate(["x", "y", "z"]):
    print(
        f"IMU accel {axis}: "
        f"mean={imu_accel[:, i].mean():.3f}, "
        f"std={imu_accel[:, i].std():.3f} m/s^2"
    )

for i, axis in enumerate(["x", "y", "z"]):
    print(
        f"IMU gyro {axis}: "
        f"mean={imu_gyro[:, i].mean():.5f}, "
        f"std={imu_gyro[:, i].std():.5f} rad/s"
    )

for i, axis in enumerate(["x", "y", "z"]):
    print(
        f"Pose accel {axis}: "
        f"mean={pose_accel[:, i].mean():.3f}, "
        f"std={pose_accel[:, i].std():.3f} m/s^2"
    )

print("\nCHECK COMPLETE")
