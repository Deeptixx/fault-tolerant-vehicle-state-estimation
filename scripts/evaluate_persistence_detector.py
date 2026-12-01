
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]

SCENES = {
    "scene-0004": ROOT / "results/fault_aware_ekf_scene0004/fault_aware_results.csv",
    "scene-0005": ROOT / "results/fault_aware_ekf/fault_aware_results.csv",
}

IMMEDIATE_THRESHOLD = 0.5
PERSISTENCE_THRESHOLD = 0.2
PERSISTENCE_COUNT = 3

OUT_DIR = ROOT / "results/persistence_detector"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def persistence_detection(innovation):
    values = np.abs(np.asarray(innovation, dtype=float))
    detected = np.zeros(len(values), dtype=bool)

    consecutive = 0
    active = False
    normal_count = 0

    for i, value in enumerate(values):
        # Large innovations are detected immediately.
        if value >= IMMEDIATE_THRESHOLD:
            active = True
            consecutive = PERSISTENCE_COUNT
            normal_count = 0

        elif value >= PERSISTENCE_THRESHOLD:
            consecutive += 1
            normal_count = 0

            if consecutive >= PERSISTENCE_COUNT:
                active = True

        else:
            consecutive = 0
            normal_count += 1

            # Clear the alarm after five consecutive normal samples.
            if normal_count >= 5:
                active = False

        detected[i] = active

    return detected


def report(name, actual, detected):
    tn, fp, fn, tp = confusion_matrix(
        actual, detected, labels=[False, True]
    ).ravel()

    precision = precision_score(actual, detected, zero_division=0)
    recall = recall_score(actual, detected, zero_division=0)
    f1 = f1_score(actual, detected, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) else 0

    print(f"\n{name}")
    print(f"TP: {tp} | FP: {fp} | TN: {tn} | FN: {fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"Specificity: {specificity:.4f}")


for scene, csv_path in SCENES.items():

    print(f"PERSISTENCE DETECTOR: {scene}")


    if not csv_path.exists():
        print(f"RESULT FILE NOT FOUND: {csv_path}")
        continue

    df = pd.read_csv(csv_path)

    required = ["time", "innovation", "actual_fault"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        print("Missing columns:", missing)
        continue

    actual = df["actual_fault"].astype(bool).to_numpy()
    innovation = df["innovation"].to_numpy()

    original = np.abs(innovation) >= IMMEDIATE_THRESHOLD
    improved = persistence_detection(innovation)

    print("\nORIGINAL DETECTOR")
    report("Original threshold detector", actual, original)

    print("\nPERSISTENCE DETECTOR")
    report("Persistence-based detector", actual, improved)

    # Separate fault-type evaluation
    time = df["time"].to_numpy()
    spike = (time >= 6.0) & (time <= 6.5)
    slip = (time >= 12.0) & (time <= 16.0)

    report("Spike interval - persistence", actual[spike], improved[spike])
    report("Slip interval - persistence", actual[slip], improved[slip])
    report("Healthy intervals - persistence", actual[~actual], improved[~actual])

    output = df.copy()
    output["persistence_detected"] = improved
    output["original_detected"] = original

    output_path = OUT_DIR / f"{scene}_persistence_results.csv"
    output.to_csv(output_path, index=False)

    print("\nSaved:", output_path)

print("\nPERSISTENCE EVALUATION COMPLETE")
