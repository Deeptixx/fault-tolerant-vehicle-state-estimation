
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

path = Path("results/fault_aware_ekf/fault_aware_results.csv")
df = pd.read_csv(path)

time = df["time"].to_numpy()
actual = df["actual_fault"].to_numpy().astype(bool)
detected = df["detected_fault"].to_numpy().astype(bool)

spike = (time >= 6.0) & (time <= 6.5)
slip = (time >= 12.0) & (time <= 16.0)

def report(name, mask):
    y_true = actual[mask]
    y_pred = detected[mask]

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[False, True]
    ).ravel()

    print(f"\n{name}")
    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"TN: {tn}")
    print(f"FN: {fn}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1: {f1_score(y_true, y_pred, zero_division=0):.4f}")

report("ALL FAULTS", np.ones(len(time), dtype=bool))
report("SPIKE INTERVAL", spike)
report("SLIP INTERVAL", slip)
report("HEALTHY INTERVALS", ~actual)

print("\nEVALUATION COMPLETE")
