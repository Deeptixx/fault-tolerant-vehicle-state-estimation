
import struct
from collections import defaultdict


class CANDecoder:
 
    CAN_IDS = {
        0x100: "speed",
        0x101: "steering",
        0x102: "accel",
        0x103: "gyro"
    }

    UNITS = {
        "speed": "m/s",
        "steering": "degrees",
        "accel": "m/s^2",
        "gyro": "rad/s"
    }

    def __init__(self):
        self.decoded_count = 0

    def decode_message(self, message):

        sensor = self.CAN_IDS.get(
            message.arbitration_id
        )

        if sensor is None:
            raise ValueError(
                f"Unknown CAN ID: {hex(message.arbitration_id)}"
            )

        if message.is_extended_id:
            raise ValueError("Extended CAN IDs are not supported")

        if len(message.data) != 8:
            raise ValueError(
                f"Invalid payload length: {len(message.data)}"
            )

        try:
            timestamp, value = struct.unpack(
                "<ff",
                message.data
            )

        except struct.error as error:
            raise ValueError(
                "Unable to decode CAN payload"
            ) from error

        self.decoded_count += 1

        return {
            "sensor": sensor,
            "timestamp": float(timestamp),
            "value": float(value),
            "unit": self.UNITS[sensor]
        }

    def decode_stream(self, messages):

        decoded = defaultdict(
            lambda: {
                "timestamps": [],
                "values": [],
                "unit": None
            }
        )

        for message in messages:

            record = self.decode_message(message)

            sensor = record["sensor"]

            decoded[sensor]["timestamps"].append(
                record["timestamp"]
            )

            decoded[sensor]["values"].append(
                record["value"]
            )

            decoded[sensor]["unit"] = record["unit"]

        # Convert lists to NumPy-compatible arrays
        for sensor in decoded:

            decoded[sensor]["timestamps"] = (
                decoded[sensor]["timestamps"]
            )

            decoded[sensor]["values"] = (
                decoded[sensor]["values"]
            )

        return dict(decoded)
