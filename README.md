# Fault-Tolerant Vehicle State Estimation Using IMU and Vehicle Telemetry

## Overview

A vehicle state-estimation system combining IMU and wheel-speed telemetry using a planar vehicle model and a six-state Extended Kalman Filter (EKF).

The project implements sensor-data processing, vehicle motion estimation, fault detection, and adaptive measurement-noise handling. Standard and fault-aware EKFs are evaluated using real nuScenes CAN bus expansion data.

## Features

- IMU and wheel-speed telemetry processing
- Timestamp validation and sensor synchronization
- Planar vehicle kinematic model
- Six-state EKF for position, velocity, heading and sensor biases
- Wheel-speed fault detection using EKF innovation
- Adaptive measurement-noise adjustment
- Handling of invalid and missing telemetry samples
- Evaluation on clean and fault-injected data

## Dataset

Uses the [nuScenes CAN bus expansion](https://www.nuscenes.org/download).

Input signals:
- IMU acceleration and angular velocity
- Four wheel-speed measurements
- Vehicle steering feedback

Vehicle pose and orientation are used as reference data for evaluation, not as primary EKF inputs.

Two scenes were evaluated: `scene-0004` and `scene-0005`.

## Results

### Clean-data EKF

| Metric | Scene-0004 | Scene-0005 |
|---|---:|---:|
| Position RMSE | 0.883 m | 0.421 m |
| Position MAE | 0.748 m | 0.386 m |
| Speed RMSE | 0.107 m/s | 0.058 m/s |
| Heading RMSE | 0.110° | 0.163° |

### Fault-injection experiment

Injected wheel-speed faults:
- Speed spike: +4 m/s for 0.5 seconds
- Simulated wheel slip: 30% speed reduction for 4 seconds

| Metric | Scene-0004 Standard | Scene-0004 Adaptive | Scene-0005 Standard | Scene-0005 Adaptive |
|---|---:|---:|---:|---:|
| Position RMSE | 4.801 m | 2.218 m | 1.299 m | 1.691 m |
| Speed RMSE | 1.118 m/s | 0.383 m/s | 0.547 m/s | 0.343 m/s |

The adaptive EKF reduced position and speed errors in scene-0004. In scene-0005, it improved speed estimation but increased position error.

### Fault detection

| Metric | Scene-0004 | Scene-0005 |
|---|---:|---:|
| Precision | 75.04% | 75.79% |
| Recall | 100% | 43.02% |
| F1-score | 85.74% | 54.89% |

A separate persistence-based detector experiment improved scene-0005 recall to 54.05%, but reduced precision to 58.82%. It was therefore retained as an experimental comparison rather than the primary detector.

## Project Structure

```text
src/
  data/
  telemetry/
  vehicle_model/
  estimation/
  fault_detection/
  evaluation/

scripts/
  inspect_nuscenes.py
  check_nuscenes_units.py
  check_motion_alignment.py
  check_acceleration_alignment.py
  check_imu_orientation.py
  run_nuscenes_ekf.py
  run_fault_aware_ekf.py
  evaluate_fault_detection.py
  evaluate_persistence_detector.py
  plot_final_evaluation.py

data/
results/
tests/
requirements.txt
README.md
```

## Setup

Python 3.12 recommended.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download and extract the nuScenes CAN bus expansion into:

```text
data/can_bus/can_bus/
```

Run the main evaluations:

```powershell
python scripts/inspect_nuscenes.py
python scripts/run_nuscenes_ekf.py
python scripts/run_fault_aware_ekf.py
python scripts/evaluate_fault_detection.py
python scripts/evaluate_persistence_detector.py
python scripts/plot_final_evaluation.py
```

## Limitations

- Faults are artificially injected into wheel-speed measurements.
- Fault detection performance varies between scenes.
- The fixed innovation threshold requires further calibration.
- Naturally occurring sensor faults and IMU fault injection have not been evaluated.
- The planar model does not represent full vehicle dynamics.
- The virtual CAN-style telemetry pipeline is software-simulated, not tested on physical CAN hardware.

## Conclusion

The project implements an end-to-end vehicle telemetry and state-estimation pipeline. Evaluation across two nuScenes scenes demonstrates the benefits and limitations of innovation-based adaptive EKF updates under injected wheel-speed faults.