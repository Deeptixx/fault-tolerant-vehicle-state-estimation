
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "fault_aware_ekf" / "fault_aware_results.csv"
OUT_DIR = ROOT / "results" / "final_evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)

required = ["time", "actual_fault", "detected_fault"]
missing = [column for column in required if column not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

time = df["time"]
actual = df["actual_fault"].astype(bool)
detected = df["detected_fault"].astype(bool)

# 1. Actual versus detected faults
plt.figure(figsize=(14, 5))
plt.step(time, actual.astype(int), where="post",
         label="Actual injected fault", linewidth=2)
plt.step(time, detected.astype(int), where="post",
         label="Detected fault", linewidth=1.5, alpha=0.8)
plt.yticks([0, 1], ["Healthy", "Fault"])
plt.xlabel("Time (s)")
plt.ylabel("Fault status")
plt.title("Actual vs Detected Faults")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "fault_detection_timeline.png", dpi=200)
plt.close()

# 2. Innovation over time, if available
innovation_candidates = [
    "innovation", "speed_innovation", "abs_innovation",
    "speed_residual", "residual"
]
innovation_col = next(
    (c for c in innovation_candidates if c in df.columns), None
)

if innovation_col:
    plt.figure(figsize=(14, 5))
    plt.plot(time, df[innovation_col].abs(),
             label="Absolute speed innovation")
    plt.axhline(0.5, linestyle="--", label="0.5 m/s threshold")
    plt.xlabel("Time (s)")
    plt.ylabel("Absolute innovation (m/s)")
    plt.title("Wheel-Speed Measurement Innovation")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "speed_innovation.png", dpi=200)
    plt.close()

# 3. Position error, if available
'''position_error_candidates = [
    "position_error", "position_error_m",
    "position_err", "pos_error"
]
position_col = next(
    (c for c in position_error_candidates if c in df.columns), None
)

if position_col:
    plt.figure(figsize=(14, 5))
    plt.plot(time, df[position_col])
    plt.xlabel("Time (s)")
    plt.ylabel("Position error (m)")
    plt.title("Position Estimation Error")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "position_error.png", dpi=200)
    plt.close()'''

# 3. Position error comparison
import numpy as np

required_position = [
    "ref_x", "ref_y",
    "clean_x", "clean_y",
    "standard_x", "standard_y",
    "adaptive_x", "adaptive_y"
]

missing_position = [
    c for c in required_position if c not in df.columns
]

if missing_position:
    print("Cannot generate position plot:", missing_position)
else:
    ref_x = df["ref_x"].to_numpy()
    ref_y = df["ref_y"].to_numpy()

    plt.figure(figsize=(14, 6))

    for name, x_col, y_col in [
        ("Clean EKF", "clean_x", "clean_y"),
        ("Standard EKF", "standard_x", "standard_y"),
        ("Adaptive EKF", "adaptive_x", "adaptive_y")
    ]:
        error = np.sqrt(
            (df[x_col].to_numpy() - ref_x) ** 2 +
            (df[y_col].to_numpy() - ref_y) ** 2
        )

        plt.plot(time, error, label=name, linewidth=1.5)

    plt.xlabel("Time (s)")
    plt.ylabel("Position error (m)")
    plt.title("Position Estimation Error Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        OUT_DIR / "position_error_comparison.png",
        dpi=200
    )
    plt.close()

    print("Generated: position_error_comparison.png")


print("FINAL EVALUATION PLOTS")
print("Saved to:", OUT_DIR)
print("CSV columns:", list(df.columns))
print("Generated: fault_detection_timeline.png")

if innovation_col:
    print("Generated: speed_innovation.png")
else:
    print("Innovation column not found; skipped innovation plot.")

