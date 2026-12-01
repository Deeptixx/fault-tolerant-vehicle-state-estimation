
import sys
import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.interpolate import interp1d
from sklearn.metrics import precision_score, recall_score, f1_score

sys.path.insert(0, str(Path("src").resolve()))

from estimation.ekf import ExtendedKalmanFilter

DATA_DIR = Path("data/can_bus/can_bus")
SCENE = "scene-0005"
WHEEL_RADIUS = 0.305
SPEED_NOISE = 0.3
FAULT_THRESHOLD = 1.0
MAX_NOISE_SCALE = 100.0

def load_records(name):
    path = DATA_DIR / f"{SCENE}_{name}.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

imu = load_records("ms_imu")
wheel = load_records("zoe_veh_info")
pose = load_records("pose")

def get_timestamps(records):
    return np.array([r["utime"] for r in records], dtype=float) / 1e6

t_imu_abs = get_timestamps(imu)
t_wheel_abs = get_timestamps(wheel)
t_pose_abs = get_timestamps(pose)

start_time = max(
    t_imu_abs[0],
    t_wheel_abs[0],
    t_pose_abs[0]
)

end_time = min(
    t_imu_abs[-1],
    t_wheel_abs[-1],
    t_pose_abs[-1]
)

imu_indices = np.where(
    (t_imu_abs >= start_time) &
    (t_imu_abs <= end_time)
)[0]

imu = [imu[i] for i in imu_indices]
t_imu = t_imu_abs[imu_indices] - start_time
t_wheel = t_wheel_abs - start_time
t_pose = t_pose_abs - start_time

def get_wheel_rpms(record):
    values = {}

    for key, value in record.items():
        name = key.lower().replace("_", "").replace(" ", "")

        if "wheel" not in name:
            continue

        for corner in ("fl", "fr", "rl", "rr"):
            if corner in name:
                values[corner] = float(value)

    if len(values) != 4:
        raise ValueError(
            "Could not identify all four wheel RPM fields. "
            f"Available fields: {list(record.keys())}"
        )

    return np.mean([
        values["fl"],
        values["fr"],
        values["rl"],
        values["rr"]
    ])

wheel_rpm = np.array([get_wheel_rpms(r) for r in wheel])

wheel_speed = (
    wheel_rpm * (2 * np.pi * WHEEL_RADIUS / 60)
)

wheel_interpolator = interp1d(
    t_wheel,
    wheel_speed,
    bounds_error=False,
    fill_value="extrapolate"
)

clean_speed = wheel_interpolator(t_imu)

accel = np.array([
    r["linear_accel"][0] for r in imu
])

gyro = np.array([
    r["rotation_rate"][2] for r in imu
])

pose_position = np.array([
    r["pos"][:2] for r in pose
])

pose_orientation = np.array([
    r["orientation"] for r in pose
])

pose_velocity = np.array([
    r["vel"][0] for r in pose
])

def quaternion_yaw(q):
    w, x, y, z = q

    return np.arctan2(
        2 * (w * z + x * y),
        1 - 2 * (y * y + z * z)
    )

pose_yaw = np.unwrap(
    np.array([
        quaternion_yaw(q) for q in pose_orientation
    ])
)

initial_yaw = pose_yaw[0]

c = np.cos(initial_yaw)
s = np.sin(initial_yaw)

rotation = np.array([
    [c, s],
    [-s, c]
])

reference_position = (
    pose_position - pose_position[0]
) @ rotation.T

reference_yaw = pose_yaw - initial_yaw

reference_x = interp1d(
    t_pose,
    reference_position[:, 0],
    bounds_error=False,
    fill_value="extrapolate"
)(t_imu)

reference_y = interp1d(
    t_pose,
    reference_position[:, 1],
    bounds_error=False,
    fill_value="extrapolate"
)(t_imu)

reference_speed = interp1d(
    t_pose,
    pose_velocity,
    bounds_error=False,
    fill_value="extrapolate"
)(t_imu)

reference_heading = interp1d(
    t_pose,
    reference_yaw,
    bounds_error=False,
    fill_value="extrapolate"
)(t_imu)

faulty_speed = clean_speed.copy()
fault_mask = np.zeros(len(t_imu), dtype=bool)

spike_mask = (
    (t_imu >= 6.0) &
    (t_imu <= 6.5)
)

slip_mask = (
    (t_imu >= 12.0) &
    (t_imu <= 16.0)
)

faulty_speed[spike_mask] += 4.0
faulty_speed[slip_mask] *= 0.70

fault_mask[spike_mask | slip_mask] = True

def run_filter(speed_measurements, adaptive=False):
    initial_state = np.array([
        0.0,
        0.0,
        clean_speed[0],
        0.0,
        0.0,
        0.0
    ])

    ekf = ExtendedKalmanFilter(initial_state)

    states = []
    detections = np.zeros(len(t_imu), dtype=bool)
    innovations = np.zeros(len(t_imu))

    for i in range(len(t_imu)):
        if i > 0:
            dt = t_imu[i] - t_imu[i - 1]

            ekf.predict(
                accel[i],
                gyro[i],
                dt
            )

        innovation = (
            speed_measurements[i] - ekf.x[2]
        )

        innovations[i] = innovation

        detections[i] = (
            abs(innovation) > FAULT_THRESHOLD
        )

        measurement_noise = SPEED_NOISE

        if adaptive and detections[i]:
            noise_scale = min(
                MAX_NOISE_SCALE,
                (abs(innovation) / FAULT_THRESHOLD) ** 2
            )

            measurement_noise = (
                SPEED_NOISE * np.sqrt(noise_scale)
            )

        ekf.update_speed(
            speed_measurements[i],
            speed_noise_std=measurement_noise
        )

        states.append(ekf.x.copy())

    return (
        np.array(states),
        detections,
        innovations
    )

print("Running clean-data EKF")
clean_states, _, clean_innovations = run_filter(
    clean_speed,
    adaptive=False
)

FAULT_THRESHOLD = max(
    0.5,
    np.percentile(np.abs(clean_innovations[10:]), 99.5)
)

print(f"\nCalibrated fault threshold: {FAULT_THRESHOLD:.4f} m/s")
print("Running standard EKF with injected faults...")
standard_states, _, standard_innovations = run_filter(
    faulty_speed,
    adaptive=False
)

print("Running adaptive fault-aware EKF")
adaptive_states, detections, adaptive_innovations = run_filter(
    faulty_speed,
    adaptive=True
)

def evaluate(states, label):
    position_error = np.sqrt(
        (states[:, 0] - reference_x) ** 2 +
        (states[:, 1] - reference_y) ** 2
    )

    speed_error = states[:, 2] - reference_speed

    heading_error = (
        states[:, 3] - reference_heading + np.pi
    ) % (2 * np.pi) - np.pi

    print(f"\n{label}")
    print(
        f"Position RMSE: "
        f"{np.sqrt(np.mean(position_error ** 2)):.4f} m"
    )
    print(
        f"Position MAE: "
        f"{np.mean(position_error):.4f} m"
    )
    print(
        f"Final position error: "
        f"{position_error[-1]:.4f} m"
    )
    print(
        f"Speed RMSE: "
        f"{np.sqrt(np.mean(speed_error ** 2)):.4f} m/s"
    )
    print(
        f"Heading RMSE: "
        f"{np.degrees(np.sqrt(np.mean(heading_error ** 2))):.4f} degrees"
    )

    return position_error

print("\nEKF PERFORMANCE")

clean_error = evaluate(
    clean_states,
    "CLEAN DATA - ORIGINAL EKF"
)

standard_error = evaluate(
    standard_states,
    "FAULTY DATA - STANDARD EKF"
)

adaptive_error = evaluate(
    adaptive_states,
    "FAULTY DATA - ADAPTIVE EKF"
)

print("\nFAULT DETECTION")
print(
    f"Precision: "
    f"{precision_score(fault_mask, detections, zero_division=0):.4f}"
)
print(
    f"Recall: "
    f"{recall_score(fault_mask, detections, zero_division=0):.4f}"
)
print(
    f"F1 score: "
    f"{f1_score(fault_mask, detections, zero_division=0):.4f}"
)

print(f"Injected faulty samples: {fault_mask.sum()}")
print(f"Detected faulty samples: {detections.sum()}")

output_dir = Path("results/fault_aware_ekf")
output_dir.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(10, 5))
plt.plot(reference_x, reference_y, label="Reference")
plt.plot(clean_states[:, 0], clean_states[:, 1], label="Clean EKF")
plt.plot(standard_states[:, 0], standard_states[:, 1], label="Standard EKF")
plt.plot(adaptive_states[:, 0], adaptive_states[:, 1], label="Adaptive EKF")
plt.xlabel("X position (m)")
plt.ylabel("Y position (m)")
plt.title("Trajectory Comparison")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(output_dir / "trajectory_comparison.png")
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(t_imu, clean_error, label="Clean EKF")
plt.plot(t_imu, standard_error, label="Standard EKF")
plt.plot(t_imu, adaptive_error, label="Adaptive EKF")
plt.xlabel("Time (s)")
plt.ylabel("Position error (m)")
plt.title("Position Error Comparison")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(output_dir / "position_error.png")
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(t_imu, clean_speed, label="Original wheel speed")
plt.plot(t_imu, faulty_speed, label="Fault-injected wheel speed")
plt.xlabel("Time (s)")
plt.ylabel("Speed (m/s)")
plt.title("Injected Wheel Speed Faults")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(output_dir / "wheel_faults.png")
plt.close()

plt.figure(figsize=(10, 4))
plt.plot(t_imu, fault_mask.astype(int), label="Actual fault")
plt.plot(t_imu, detections.astype(int), label="Detected fault")
plt.xlabel("Time (s)")
plt.ylabel("Fault state")
plt.title("Fault Detection")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(output_dir / "fault_detection.png")
plt.close()

np.savetxt(
    output_dir / "fault_aware_results.csv",
    np.column_stack([
        t_imu,
        reference_x,
        reference_y,
        clean_states[:, 0],
        clean_states[:, 1],
        standard_states[:, 0],
        standard_states[:, 1],
        adaptive_states[:, 0],
        adaptive_states[:, 1],
        reference_speed,
        clean_states[:, 2],
        standard_states[:, 2],
        adaptive_states[:, 2],
        fault_mask.astype(int),
        detections.astype(int),
        adaptive_innovations
    ]),
    delimiter=",",
    header=(
        "time,ref_x,ref_y,clean_x,clean_y,"
        "standard_x,standard_y,adaptive_x,adaptive_y,"
        "ref_speed,clean_speed,standard_speed,adaptive_speed,"
        "actual_fault,detected_fault,innovation"
    ),
    comments=""
)

print(f"\nResults saved to: {output_dir}")

