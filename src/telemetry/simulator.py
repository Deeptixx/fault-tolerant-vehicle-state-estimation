
import numpy as np
class VehicleSimulator:
    def __init__(
        self,
        duration=20.0,
        wheelbase=2.7,
        seed=42
    ):
        self.duration = duration
        self.wheelbase = wheelbase
        self.rng = np.random.default_rng(seed)

        self.sensor_rates = {
            "speed": 20,
            "steering": 10,
            "accel": 100,
            "gyro": 100
        }

        self.noise_std = {
            "speed": 0.05,
            "steering": 0.1,
            "accel": 0.08,
            "gyro": 0.01
        }

    def vehicle_speed(self, t):
        """Generate a changing vehicle speed in m/s."""

        return (
            8.0
            + 2.0 * np.sin(0.5 * t)
            + 0.5 * np.sin(0.15 * t)
        )

    def steering_angle(self, t):
        """Generate steering angle in degrees."""

        return (
            8.0 * np.sin(0.3 * t)
            + 2.0 * np.sin(0.8 * t)
        )

    def generate(self):

        # Use a common high-resolution reference timeline.
        dt = 1.0 / 1000.0

        reference_t = np.arange(
            0.0,
            self.duration + dt / 2,
            dt
        )

        # Ground-truth vehicle signals
        true_speed = self.vehicle_speed(reference_t)

        true_steering = self.steering_angle(reference_t)

        # Longitudinal acceleration
        true_accel = np.gradient(
            true_speed,
            dt
        )

        # Bicycle-model yaw rate
        steering_rad = np.deg2rad(true_steering)

        true_yaw_rate = (
            true_speed
            / self.wheelbase
            * np.tan(steering_rad)
        )

        # Generate independent sensor streams
        streams = {}

        reference_signals = {
            "speed": true_speed,
            "steering": true_steering,
            "accel": true_accel,
            "gyro": true_yaw_rate
        }

        for sensor, frequency in self.sensor_rates.items():

            timestamps = np.arange(
                0.0,
                self.duration + 1e-9,
                1.0 / frequency
            )

            # Sample the reference signals at sensor times
            true_values = np.interp(
                timestamps,
                reference_t,
                reference_signals[sensor]
            )

            noise = self.rng.normal(
                loc=0.0,
                scale=self.noise_std[sensor],
                size=len(timestamps)
            )

            measurements = true_values + noise

            streams[sensor] = {
                "timestamps": timestamps,
                "values": measurements,
                "ground_truth": true_values,
                "unit": {
                    "speed": "m/s",
                    "steering": "degrees",
                    "accel": "m/s^2",
                    "gyro": "rad/s"
                }[sensor]
            }

        return streams
