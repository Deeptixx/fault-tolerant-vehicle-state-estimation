
import numpy as np
import pandas as pd


class TelemetrySynchronizer:

    def __init__(self, target_rate=20.0):

        if target_rate <= 0:
            raise ValueError("Target rate must be positive")

        self.target_rate = target_rate

    def synchronize(self, streams):

        if not streams:
            raise ValueError("No sensor streams provided")

        # Validate input streams
        for sensor, data in streams.items():

            t = np.asarray(
                data["timestamps"], dtype=float
            )

            values = np.asarray(
                data["values"], dtype=float
            )

            if len(t) != len(values):
                raise ValueError(
                    f"Length mismatch in {sensor}"
                )

            if len(t) < 2:
                raise ValueError(
                    f"Insufficient data for {sensor}"
                )

            if not np.all(np.isfinite(t)):
                raise ValueError(
                    f"Non-finite timestamp in {sensor}"
                )

            if not np.all(np.diff(t) > 0):
                raise ValueError(
                    f"Timestamps must be strictly increasing: {sensor}"
                )

        # Find common time interval
        start_time = max(
            data["timestamps"][0]
            for data in streams.values()
        )

        end_time = min(
            data["timestamps"][-1]
            for data in streams.values()
        )

        if end_time <= start_time:
            raise ValueError(
                "Sensor streams have no common time interval"
            )

        # Construct common time grid
        dt = 1.0 / self.target_rate

        common_t = np.arange(
            start_time,
            end_time + dt * 1e-6,
            dt
        )

        result = pd.DataFrame({
            "timestamp": common_t
        })

        for sensor, data in streams.items():

            t = np.asarray(data["timestamps"])
            values = np.asarray(data["values"])

            # Find surrounding measurements
            indices = np.searchsorted(
                t,
                common_t,
                side="left"
            )

            synchronized_values = np.full(
                len(common_t),
                np.nan
            )

            max_gap = 1.5 / (
                1.0 / np.median(np.diff(t))
            )

            for i, (query_t, idx) in enumerate(
                zip(common_t, indices)
            ):

                # Exact timestamp match
                if (
                    idx < len(t)
                    and np.isclose(
                        t[idx],
                        query_t,
                        atol=1e-7
                    )
                ):

                    synchronized_values[i] = values[idx]
                    continue

                # Need samples on both sides
                if idx == 0 or idx >= len(t):
                    continue

                left = idx - 1
                right = idx

                gap = t[right] - t[left]

                # Do not interpolate across large gaps
                if gap > max_gap:
                    continue

                fraction = (
                    (query_t - t[left]) / gap
                )

                synchronized_values[i] = (
                    values[left]
                    + fraction * (
                        values[right] - values[left]
                    )
                )

            result[sensor] = synchronized_values

        return result
