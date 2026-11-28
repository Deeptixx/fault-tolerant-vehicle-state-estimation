
import numpy as np


class PlanarVehicleModel:

    STATE_SIZE = 6

    def __init__(self):
        pass

    def predict(self, state, accel, gyro, dt):

        """
        Predict vehicle state over one time step.

        State:
        [X, Y, v, psi, b_a, b_g]

        Inputs:
        accel: measured longitudinal acceleration (m/s^2)
        gyro: measured yaw rate (rad/s)
        dt: time interval (seconds)
        """

        state = np.asarray(state, dtype=float).copy()

        if state.shape != (self.STATE_SIZE,):
            raise ValueError("State must have shape (6,)")

        if dt <= 0:
            raise ValueError("dt must be positive")

        X, Y, v, psi, b_a, b_g = state

        # Correct sensor measurements using estimated biases
        corrected_accel = accel - b_a
        corrected_gyro = gyro - b_g

        # Midpoint approximation
        v_next = v + corrected_accel * dt
        psi_next = psi + corrected_gyro * dt

        v_mid = 0.5 * (v + v_next)
        psi_mid = 0.5 * (psi + psi_next)

        X_next = X + v_mid * np.cos(psi_mid) * dt
        Y_next = Y + v_mid * np.sin(psi_mid) * dt

        # Keep heading within [-pi, pi]
        psi_next = (psi_next + np.pi) % (2 * np.pi) - np.pi

        next_state = np.array([
            X_next,
            Y_next,
            v_next,
            psi_next,
            b_a,
            b_g
        ])

        return next_state
