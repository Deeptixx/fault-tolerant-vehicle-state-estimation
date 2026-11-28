
import struct
import can


class CANEncoder:
    """
    Converts vehicle sensor measurements into
    classic CAN-compatible messages.
    """

    CAN_IDS = {
        "speed": 0x100,
        "steering": 0x101,
        "accel": 0x102,
        "gyro": 0x103
    }

    def __init__(self):
        self.encoded_count = 0

    def encode_message(self, sensor, timestamp, value):

        if sensor not in self.CAN_IDS:
            raise ValueError(f"Unknown sensor: {sensor}")

        if not 0 <= self.CAN_IDS[sensor] <= 0x7FF:
            raise ValueError("Invalid standard CAN ID")

        # Convert timestamp and value into float32
        payload = struct.pack(
            "<ff",
            float(timestamp),
            float(value)
        )

        message = can.Message(
            arbitration_id=self.CAN_IDS[sensor],
            data=payload,
            is_extended_id=False
        )

        self.encoded_count += 1

        return message

    def encode_streams(self, streams):

        messages = []

        for sensor, data in streams.items():

            timestamps = data["timestamps"]
            values = data["values"]

            if len(timestamps) != len(values):
                raise ValueError(
                    f"Timestamp/value mismatch: {sensor}"
                )

            for timestamp, value in zip(timestamps, values):

                message = self.encode_message(
                    sensor,
                    timestamp,
                    value
                )

                messages.append(message)

        return messages
