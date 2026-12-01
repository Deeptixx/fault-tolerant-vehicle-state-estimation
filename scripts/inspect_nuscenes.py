
import json
import numpy as np
from pathlib import Path

DATA_DIR = Path("data/can_bus/can_bus")
SCENE = "scene-0004"

streams = {
    "IMU": f"{SCENE}_ms_imu.json",
    "POSE": f"{SCENE}_pose.json",
    "WHEEL": f"{SCENE}_zoe_veh_info.json",
    "STEERING": f"{SCENE}_steeranglefeedback.json",
}

for name, filename in streams.items():
    path = DATA_DIR / filename

    print(f"\n{'=' * 55}")
    print(name)

    if not path.exists():
        print("File unavailable")
        continue

    with open(path, encoding="utf-8") as f:
        records = json.load(f)

    timestamps = np.array([r["utime"] for r in records])
    times = (timestamps - timestamps[0]) / 1e6
    intervals = np.diff(times)

    print("Records:", len(records))
    print("Duration:", round(times[-1], 3), "seconds")
    print("Median interval:", round(np.median(intervals), 5), "seconds")
    print("Approx frequency:", round(1 / np.median(intervals), 2), "Hz")
    print("Non-increasing timestamps:", np.sum(intervals <= 0))

    print("Available fields:", list(records[0].keys()))

    if name == "IMU":
        print("Acceleration:", records[0]["linear_accel"])
        print("Angular velocity:", records[0]["rotation_rate"])

    elif name == "POSE":
        print("Position:", records[0]["pos"])
        print("Velocity:", records[0]["vel"])
        print("Orientation:", records[0]["orientation"])

    elif name == "WHEEL":
        for key in [
            "FL_wheel_speed", "FR_wheel_speed",
            "RL_wheel_speed", "RR_wheel_speed",
            "longitudinal_accel"
        ]:
            values = np.array([r[key] for r in records])
            print(
                f"{key}: min={values.min():.3f}, "
                f"max={values.max():.3f}, "
                f"mean={values.mean():.3f}"
            )

    elif name == "STEERING":
        print("First record:", records[0])
