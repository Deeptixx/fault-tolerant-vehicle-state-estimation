import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

import matplotlib.pyplot as plt

from telemetry.simulator import VehicleSimulator


# Initialize simulator
simulator = VehicleSimulator(
    duration=20.0,
    seed=42
)

streams = simulator.generate()


# Print sensor information
print(" VEHICLE TELEMETRY ")

for sensor, data in streams.items():

    print(f"\nSensor: {sensor}")
    print("Unit:", data["unit"])
    print("Number of measurements:", len(data["values"]))
    print("First timestamp:", data["timestamps"][0])
    print("Last timestamp:", data["timestamps"][-1])

    print("First five measurements:")
    print(data["values"][:5])


# Plot measurements
fig, axes = plt.subplots(4, 1, figsize=(12, 10))

for ax, (sensor, data) in zip(axes, streams.items()):

    ax.plot(
        data["timestamps"],
        data["ground_truth"],
        label="Ground truth"
    )

    ax.plot(
        data["timestamps"],
        data["values"],
        label="Noisy measurement",
        alpha=0.7
    )

    ax.set_title(sensor.capitalize())
    ax.set_ylabel(data["unit"])
    ax.grid(True)
    ax.legend()

axes[-1].set_xlabel("Time (seconds)")

plt.tight_layout()
plt.show()