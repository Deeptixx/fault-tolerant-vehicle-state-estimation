
import json
import numpy as np
from pathlib import Path

DATA = Path("data/can_bus/can_bus")
SCENE = "scene-0004"


def load(name):
    with open(DATA / f"{SCENE}_{name}.json", encoding="utf-8") as f:
        return json.load(f)


imu = load("ms_imu")
pose = load("pose")
wheel = load("zoe_veh_info")
steering = load("steeranglefeedback")

# Use one shared timestamp origin for every stream.
origin = min(
    r["utime"]
    for records in [imu, pose, wheel, steering]
    for r in records[:1]
)

def get_time(records):
    return np.array([
        (r["utime"] - origin) / 1e6 for r in records
    ])

# Pose quaternion is interpreted as [w, x, y, z].
def quaternion_yaw(q):
    w, x, y, z = q
    return np.arctan2(
        2 * (w * z + x * y),
        1 - 2 * (y * y + z * z)
    )


pose_t = get_time(pose)
imu_t = get_time(imu)

pose_yaw = np.unwrap(np.array([
    quaternion_yaw(r["orientation"]) for r in pose
]))

# Numerical yaw rate from pose orientation.
pose_yaw_rate = np.gradient(pose_yaw, pose_t)


pose_gyro_z = np.array([
    r["rotation_rate"][2] for r in pose
])

imu_gyro_z = np.array([
    r["rotation_rate"][2] for r in imu
])


imu_z_at_pose = np.interp(pose_t, imu_t, imu_gyro_z)

def report(name, a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]

    print(f"\n{name}")
    print(f"  Correlation: {np.corrcoef(a, b)[0, 1]:.4f}")
    print(f"  Mean difference: {np.mean(a - b):.6f} rad/s")
    print(f"  MAE: {np.mean(np.abs(a - b)):.6f} rad/s")

print("YAW-RATE ALIGNMENT")


print(
    f"Pose-derived yaw rate: "
    f"mean={pose_yaw_rate.mean():.5f}, "
    f"std={pose_yaw_rate.std():.5f} rad/s"
)

print(
    f"Pose recorded gyro Z: "
    f"mean={pose_gyro_z.mean():.5f}, "
    f"std={pose_gyro_z.std():.5f} rad/s"
)

print(
    f"IMU recorded gyro Z: "
    f"mean={imu_gyro_z.mean():.5f}, "
    f"std={imu_gyro_z.std():.5f} rad/s"
)

report("Pose-derived yaw rate vs pose gyro Z",
       pose_yaw_rate, pose_gyro_z)

report("Pose-derived yaw rate vs IMU gyro Z",
       pose_yaw_rate, imu_z_at_pose)


print("STEERING RANGE")


feedback = np.array([r["value"] for r in steering])
corrected = np.array([r["steer_corrected"] for r in wheel])

print(
    f"Steering feedback: {feedback.min():.4f} to "
    f"{feedback.max():.4f} rad"
)

print(
    f"Corrected steering: {corrected.min():.2f} to "
    f"{corrected.max():.2f} degrees"
)

print("\nCHECK COMPLETE")
