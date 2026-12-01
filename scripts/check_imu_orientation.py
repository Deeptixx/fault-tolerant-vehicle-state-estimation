
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))

from nuscenes_loader import NuScenesSceneLoader

streams = NuScenesSceneLoader().load_scene("scene-0004")

imu = streams["imu"]
pose = streams["pose"]

def normalize(q):
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)

def quaternion_multiply(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b

    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def conjugate(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])

imu_t = np.array([r["time"] for r in imu])
pose_t = np.array([r["time"] for r in pose])

# nuScenes quaternion convention: [w, x, y, z].
imu_q = np.array([normalize(r["q"]) for r in imu])
pose_q = np.array([normalize(r["orientation"]) for r in pose])

# Interpolate quaternion components, then renormalize.
imu_q_at_pose = np.column_stack([
    np.interp(pose_t, imu_t, imu_q[:, i])
    for i in range(4)
])

imu_q_at_pose = np.array([
    normalize(q) for q in imu_q_at_pose
])

relative = np.array([
    quaternion_multiply(
        conjugate(pose_q[i]),
        imu_q_at_pose[i]
    )
    for i in range(len(pose_q))
])

# Quaternion angular difference, invariant to q versus -q.
angles = 2 * np.arccos(
    np.clip(np.abs(relative[:, 0]), 0, 1)
)

print("\nIMU-POSE ORIENTATION COMPARISON")


print("Relative orientation difference:")
print(f"Mean: {np.degrees(angles).mean():.3f} degrees")
print(f"Median: {np.degrees(np.median(angles)):.3f} degrees")
print(f"95th percentile: {np.degrees(np.percentile(angles, 95)):.3f} degrees")

print("\nMean relative quaternion [w, x, y, z]:")
print(relative.mean(axis=0))

print("\nFirst relative quaternion:")
print(relative[0])

print("\nCHECK COMPLETE")
