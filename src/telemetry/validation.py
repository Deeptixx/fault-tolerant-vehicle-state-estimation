
import numpy as np


class TelemetryValidator:


    LIMITS = {
        "speed": (0.0, 60.0),
        "steering": (-35.0, 35.0),
        "accel": (-15.0, 15.0),
        "gyro": (-3.0, 3.0)
    }

    EXPECTED_RATES = {
        "speed": 20,
        "steering": 10,
        "accel": 100,
        "gyro": 100
    }

    def __init__(self, duration=None):

        self.duration = duration

        self.stats = {
            "accepted": 0,
            "non_finite": 0,
            "invalid_timestamp": 0,
            "invalid_value": 0,
            "duplicate_timestamp": 0,
            "out_of_order": 0,
            "unknown_sensor": 0
        }

    def validate_streams(self, decoded_streams):

        valid_streams = {}

        for sensor, data in decoded_streams.items():

            if sensor not in self.LIMITS:
                self.stats["unknown_sensor"] += 1
                continue

            timestamps = data["timestamps"]
            values = data["values"]

            if len(timestamps) != len(values):
                raise ValueError(
                    f"Timestamp/value length mismatch: {sensor}"
                )

            valid_timestamps = []
            valid_values = []

            last_timestamp = -np.inf

            low, high = self.LIMITS[sensor]

            for timestamp, value in zip(
                timestamps, values
            ):

                timestamp = float(timestamp)
                value = float(value)

                # 1. Check NaN and infinity
                if not (
                    np.isfinite(timestamp)
                    and np.isfinite(value)
                ):
                    self.stats["non_finite"] += 1
                    continue

                # 2. Check timestamp range
                if timestamp < 0:
                    self.stats["invalid_timestamp"] += 1
                    continue

                if (
                    self.duration is not None
                    and timestamp > self.duration
                ):
                    self.stats["invalid_timestamp"] += 1
                    continue

                # 3. Check measurement limits
                if not low <= value <= high:
                    self.stats["invalid_value"] += 1
                    continue

                if timestamp < last_timestamp:
                    self.stats["out_of_order"] += 1
                    self.stats["invalid_timestamp"] += 1
                    continue

                if timestamp == last_timestamp:
                    self.stats["duplicate_timestamp"] += 1
                    continue

                # Accept measurement
                valid_timestamps.append(timestamp)
                valid_values.append(value)

                last_timestamp = timestamp

                self.stats["accepted"] += 1

            valid_streams[sensor] = {
                "timestamps": np.asarray(
                    valid_timestamps
                ),
                "values": np.asarray(
                    valid_values
                ),
                "unit": data["unit"]
            }

        return valid_streams

    def detect_missing_packets(self, valid_streams):

        missing = {}

        for sensor, data in valid_streams.items():

            timestamps = data["timestamps"]

            expected_interval = (
                1.0 / self.EXPECTED_RATES[sensor]
            )

            gaps = np.diff(timestamps)

            # Estimate the number of missing samples
            missing_count = 0

            for gap in gaps:

                if gap > 1.5 * expected_interval:

                    estimated_samples = round(
                        gap / expected_interval
                    ) - 1

                    missing_count += max(
                        1, estimated_samples
                    )

            missing[sensor] = missing_count

        return missing

    def get_statistics(self):

        return self.stats.copy()
