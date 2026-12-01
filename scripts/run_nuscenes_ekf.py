
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.nuscenes_loader import NuScenesSceneLoader
from estimation.ekf import ExtendedKalmanFilter


SCENE = "scene-0005"

WHEEL_RADIUS = 0.305  
ACCEL_AXIS = 0
GYRO_AXIS = 2

OUTPUT_DIR = ROOT / "results" / "nuscenes_ekf"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def quaternion_to_yaw(q):
    
    w, x, y, z = q

    return np.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z)
    )


def wheel_rpm_to_speed(record):
  
    rpm_values = np.array([
        record["FL_wheel_speed"],
        record["FR_wheel_speed"],
        record["RL_wheel_speed"],
        record["RR_wheel_speed"],
    ], dtype=float)

    average_rpm = np.mean(rpm_values)

    return average_rpm * (2.0 * np.pi * WHEEL_RADIUS) / 60.0


def interpolate_stream(records, key, target_times):

    times = np.asarray(
        [record["time"] for record in records],
        dtype=float
    )

    values = np.asarray(
        [record[key] for record in records],
        dtype=float
    )

    if values.ndim == 1:
        return np.interp(target_times, times, values)

    if values.ndim != 2:
        raise ValueError(
            f"Unsupported measurement dimensions for '{key}': "
            f"{values.shape}"
        )

    return np.column_stack([
        np.interp(target_times, times, values[:, component])
        for component in range(values.shape[1])
    ])


def require_finite(name, values):
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Non-finite values found in {name}.")



print("NUSCENES DATA EKF")


loader = NuScenesSceneLoader()
streams = loader.load_scene(SCENE)

imu = streams["imu"]
wheel = streams["wheel"]
pose = streams["pose"]

imu_times_all = np.asarray(
    [record["time"] for record in imu],
    dtype=float
)

wheel_times = np.asarray(
    [record["time"] for record in wheel],
    dtype=float
)

pose_times = np.asarray(
    [record["time"] for record in pose],
    dtype=float
)

# Use the interval covered by all four sensor streams.
start_time = max(
    imu_times_all[0],
    wheel_times[0],
    pose_times[0]
)

end_time = min(
    imu_times_all[-1],
    wheel_times[-1],
    pose_times[-1]
)

valid_indices = np.where(
    (imu_times_all >= start_time)
    & (imu_times_all <= end_time)
)[0]

imu = [imu[i] for i in valid_indices]
imu_times = imu_times_all[valid_indices]

if len(imu_times) < 2:
    raise RuntimeError("Insufficient overlapping sensor data.")

if not np.all(np.diff(imu_times) > 0):
    raise RuntimeError("IMU timestamps are not strictly increasing.")

print(f"\nScene: {SCENE}")
print(f"IMU samples: {len(imu)}")
print(f"Wheel samples: {len(wheel)}")
print(f"Pose samples: {len(pose)}")
print(f"Start time: {start_time:.4f} s")
print(f"End time: {end_time:.4f} s")
print(f"Duration: {imu_times[-1] - imu_times[0]:.3f} s")

acceleration = np.asarray([
    record["linear_accel"][ACCEL_AXIS]
    for record in imu
], dtype=float)

gyro = np.asarray([
    record["rotation_rate"][GYRO_AXIS]
    for record in imu
], dtype=float)

require_finite("IMU acceleration", acceleration)
require_finite("IMU angular velocity", gyro)

wheel_speed_values = np.asarray([
    wheel_rpm_to_speed(record)
    for record in wheel
], dtype=float)

require_finite("Wheel speed", wheel_speed_values)

# Interpolate wheel measurements onto IMU timestamps.
wheel_speed = np.interp(
    imu_times,
    wheel_times,
    wheel_speed_values
)

# Position is a 3D vector: [x, y, z].
pose_position = interpolate_stream(
    pose,
    "pos",
    imu_times
)

# Velocity is a 3D vector in the ego frame.
pose_velocity = interpolate_stream(
    pose,
    "vel",
    imu_times
)

# Extract horizontal position and forward velocity.
pose_x = pose_position[:, 0]
pose_y = pose_position[:, 1]
pose_speed = pose_velocity[:, 0]

# Convert pose orientation quaternions into yaw.
pose_yaw_raw = np.asarray([
    quaternion_to_yaw(record["orientation"])
    for record in pose
], dtype=float)

# Unwrap yaw before interpolation.
pose_yaw_unwrapped = np.unwrap(pose_yaw_raw)

pose_yaw = np.interp(
    imu_times,
    pose_times,
    pose_yaw_unwrapped
)

require_finite("Pose position", pose_position)
require_finite("Pose velocity", pose_velocity)
require_finite("Pose yaw", pose_yaw)


initial_reference_yaw = pose_yaw[0]

dx = pose_x - pose_x[0]
dy = pose_y - pose_y[0]

reference_x = (
    np.cos(initial_reference_yaw) * dx
    + np.sin(initial_reference_yaw) * dy
)

reference_y = (
    -np.sin(initial_reference_yaw) * dx
    + np.cos(initial_reference_yaw) * dy
)

reference_yaw = np.asarray([
    wrap_angle(yaw - initial_reference_yaw)
    for yaw in pose_yaw
])

initial_state = np.array([
    0.0,             # X position
    0.0,             # Y position
    wheel_speed[0],  # Initial velocity from wheel speed
    0.0,             # Relative heading
    0.0,             # Accelerometer bias
    0.0,             # Gyroscope bias
], dtype=float)

ekf = ExtendedKalmanFilter(
    initial_state=initial_state,
    accel_noise_std=0.2,
    gyro_noise_std=0.02,
    accel_bias_rw_std=0.01,
    gyro_bias_rw_std=0.001,
)

estimated_states = [ekf.x.copy()]
speed_innovations = []


print("\nRunning EKF")

for i in range(1, len(imu_times)):

    dt = imu_times[i] - imu_times[i - 1]

    if not np.isfinite(dt) or dt <= 0:
        raise RuntimeError(
            f"Invalid time interval at IMU index {i}: {dt}"
        )

    # Step 1: Predict using IMU measurements.
    ekf.predict(
        accel=float(acceleration[i]),
        gyro=float(gyro[i]),
        dt=float(dt)
    )

    # Step 2: Correct velocity using wheel speed.
    _, _, innovation = ekf.update_speed(
        measured_speed=float(wheel_speed[i]),
        speed_noise_std=0.3
    )

    estimated_states.append(ekf.x.copy())

    speed_innovations.append(
        float(np.asarray(innovation).squeeze())
    )

estimated_states = np.asarray(estimated_states)

estimated_x = estimated_states[:, 0]
estimated_y = estimated_states[:, 1]
estimated_speed = estimated_states[:, 2]
estimated_yaw = estimated_states[:, 3]

estimated_accel_bias = estimated_states[:, 4]
estimated_gyro_bias = estimated_states[:, 5]
position_error = np.sqrt(
    (estimated_x - reference_x) ** 2
    + (estimated_y - reference_y) ** 2
)

speed_error = estimated_speed - pose_speed

yaw_error = np.asarray([
    wrap_angle(estimated - reference)
    for estimated, reference in zip(
        estimated_yaw,
        reference_yaw
    )
])

position_rmse = np.sqrt(np.mean(position_error ** 2))
position_mae = np.mean(np.abs(position_error))

speed_rmse = np.sqrt(np.mean(speed_error ** 2))
speed_mae = np.mean(np.abs(speed_error))

yaw_rmse_deg = np.degrees(
    np.sqrt(np.mean(yaw_error ** 2))
)

yaw_mae_deg = np.degrees(
    np.mean(np.abs(yaw_error))
)


print("DATA EKF RESULTS")


print("\nPOSITION")
print(f"RMSE:              {position_rmse:.4f} m")
print(f"MAE:               {position_mae:.4f} m")
print(f"Final error:       {position_error[-1]:.4f} m")

print("\nSPEED")
print(f"RMSE:              {speed_rmse:.4f} m/s")
print(f"MAE:               {speed_mae:.4f} m/s")

print("\nHEADING")
print(f"RMSE:              {yaw_rmse_deg:.4f} degrees")
print(f"MAE:               {yaw_mae_deg:.4f} degrees")

print("\nFINAL ESTIMATED STATE")
print(f"X:                 {estimated_x[-1]:.4f} m")
print(f"Y:                 {estimated_y[-1]:.4f} m")
print(f"Velocity:          {estimated_speed[-1]:.4f} m/s")
print(f"Heading:           {np.degrees(estimated_yaw[-1]):.4f} degrees")
print(f"Accel bias:        {estimated_accel_bias[-1]:.6f} m/s^2")
print(f"Gyro bias:         {estimated_gyro_bias[-1]:.6f} rad/s")

print("\nSPEED INNOVATION")
print(
    f"Mean absolute innovation: "
    f"{np.mean(np.abs(speed_innovations)):.4f} m/s"
)



results = pd.DataFrame({
    "time": imu_times,

    "estimated_x": estimated_x,
    "estimated_y": estimated_y,

    "reference_x": reference_x,
    "reference_y": reference_y,

    "estimated_speed": estimated_speed,
    "wheel_speed": wheel_speed,
    "pose_speed_reference": pose_speed,

    "estimated_yaw": estimated_yaw,
    "reference_yaw": reference_yaw,

    "position_error": position_error,
    "speed_error": speed_error,
    "yaw_error_rad": yaw_error,

    "accel_bias": estimated_accel_bias,
    "gyro_bias": estimated_gyro_bias,
})

csv_path = OUTPUT_DIR / "nuscenes_ekf_results.csv"
results.to_csv(csv_path, index=False)



plt.figure(figsize=(10, 7))

plt.plot(
    reference_x,
    reference_y,
    label="Pose reference"
)

plt.plot(
    estimated_x,
    estimated_y,
    label="EKF estimate"
)

plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.title("nuScenes Scene 0004 - Trajectory Comparison")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "trajectory_comparison.png",
    dpi=160
)
plt.close()



relative_time = imu_times - imu_times[0]

plt.figure(figsize=(10, 5))

plt.plot(relative_time, position_error)

plt.xlabel("Time (s)")
plt.ylabel("Position error (m)")
plt.title("EKF Position Error")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "position_error.png",
    dpi=160
)
plt.close()


plt.figure(figsize=(10, 5))

plt.plot(
    relative_time,
    pose_speed,
    label="Pose reference"
)

plt.plot(
    relative_time,
    estimated_speed,
    label="EKF estimate"
)

plt.plot(
    relative_time,
    wheel_speed,
    label="Wheel measurement",
    alpha=0.6
)

plt.xlabel("Time (s)")
plt.ylabel("Speed (m/s)")
plt.title("Vehicle Speed Comparison")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "speed_comparison.png",
    dpi=160
)
plt.close()

plt.figure(figsize=(10, 5))

plt.plot(
    relative_time,
    np.degrees(reference_yaw),
    label="Pose reference"
)

plt.plot(
    relative_time,
    np.degrees(estimated_yaw),
    label="EKF estimate"
)

plt.xlabel("Time (s)")
plt.ylabel("Relative heading (degrees)")
plt.title("Heading Comparison")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "heading_comparison.png",
    dpi=160
)
plt.close()

fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

axes[0].plot(relative_time, estimated_accel_bias)
axes[0].set_ylabel("Accelerometer bias")
axes[0].grid(True)

axes[1].plot(relative_time, estimated_gyro_bias)
axes[1].set_ylabel("Gyroscope bias")
axes[1].set_xlabel("Time (s)")
axes[1].grid(True)

fig.suptitle("EKF Bias Estimates")
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "bias_estimates.png",
    dpi=160
)
plt.close(fig)

print("SAVED OUTPUTS")


for file in sorted(OUTPUT_DIR.iterdir()):
    if file.is_file():
        print(file)

print("\nEKF RUN COMPLETE")
