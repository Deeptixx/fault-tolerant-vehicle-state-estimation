
import numpy as np


class MeasurementModels:

    @staticmethod
    def speed_measurement(state):

        H = np.array([
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        ])

        predicted_measurement = np.array([
            state[2]
        ])

        return predicted_measurement, H

