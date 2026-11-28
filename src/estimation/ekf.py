
import numpy as np
from vehicle_model.planar_model import PlanarVehicleModel


class ExtendedKalmanFilter:

    def __init__(
        self,
        initial_state,
        initial_covariance=None,
        accel_noise_std=0.2,
        gyro_noise_std=0.02,
        accel_bias_rw_std=0.01,
        gyro_bias_rw_std=0.001
    ):

        self.model = PlanarVehicleModel()

        self.x = np.asarray(initial_state, dtype=float).copy()

        if self.x.shape != (6,):
            raise ValueError("Initial state must have shape (6,)")

        if initial_covariance is None:
            self.P = np.diag([
                1.0, 1.0, 0.5, 0.1, 0.1, 0.01
            ])
        else:
            self.P = np.asarray(initial_covariance, dtype=float).copy()

        if self.P.shape != (6, 6):
            raise ValueError("Initial covariance must have shape (6, 6)")

        if not np.all(np.isfinite(self.x)) or not np.all(np.isfinite(self.P)):
            raise ValueError("Initial state and covariance must be finite")

        self.accel_noise_std = accel_noise_std
        self.gyro_noise_std = gyro_noise_std
        self.accel_bias_rw_std = accel_bias_rw_std
        self.gyro_bias_rw_std = gyro_bias_rw_std

    @staticmethod
    def wrap_angle(angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def compute_jacobian(self, state, accel, gyro, dt):

        X, Y, v, psi, b_a, b_g = state

        corrected_accel = accel - b_a
        corrected_gyro = gyro - b_g

        v_next = v + corrected_accel * dt
        psi_next = psi + corrected_gyro * dt

        v_mid = 0.5 * (v + v_next)
        psi_mid = psi + 0.5 * corrected_gyro * dt

        c = np.cos(psi_mid)
        s = np.sin(psi_mid)

        F = np.eye(6)

        # Position derivatives
        F[0, 2] = c * dt
        F[0, 3] = -v_mid * s * dt
        F[0, 4] = -0.5 * c * dt**2
        F[0, 5] = 0.5 * v_mid * s * dt**2

        F[1, 2] = s * dt
        F[1, 3] = v_mid * c * dt
        F[1, 4] = -0.5 * s * dt**2
        F[1, 5] = -0.5 * v_mid * c * dt**2

        # Velocity and heading derivatives
        F[2, 4] = -dt
        F[3, 5] = -dt

        return F

    def compute_process_noise(self, state, accel, gyro, dt):

        _, _, v, psi, b_a, b_g = state

        corrected_accel = accel - b_a
        corrected_gyro = gyro - b_g

        v_next = v + corrected_accel * dt
        v_mid = 0.5 * (v + v_next)
        psi_mid = psi + 0.5 * corrected_gyro * dt

        c = np.cos(psi_mid)
        s = np.sin(psi_mid)

        # Noise inputs:
        # acceleration noise, gyro noise,
        # accelerometer bias random walk,
        # gyroscope bias random walk

        G = np.zeros((6, 4))

        G[:, 0] = [
            0.5 * c * dt**2,
            0.5 * s * dt**2,
            dt, 0, 0, 0
        ]

        G[:, 1] = [
            -0.5 * v_mid * s * dt**2,
            0.5 * v_mid * c * dt**2,
            0, dt, 0, 0
        ]

        G[4, 2] = dt
        G[5, 3] = dt

        noise_variances = np.diag([
            self.accel_noise_std**2,
            self.gyro_noise_std**2,
            self.accel_bias_rw_std**2,
            self.gyro_bias_rw_std**2
        ])

        Q = G @ noise_variances @ G.T

        return Q

    def predict(self, accel, gyro, dt):

        if dt <= 0:
            raise ValueError("dt must be positive")

        # Calculate Jacobian at current state
        F = self.compute_jacobian(
            self.x, accel, gyro, dt
        )

        # Calculate process noise
        Q = self.compute_process_noise(
            self.x, accel, gyro, dt
        )

        # Predict state
        self.x = self.model.predict(
            self.x, accel, gyro, dt
        )

        # Predict covariance
        self.P = F @ self.P @ F.T + Q

        # Maintain numerical symmetry
        self.P = 0.5 * (self.P + self.P.T)

        return self.x.copy(), self.P.copy()
    
    def update_speed(self, measured_speed, speed_noise_std=0.3):

        if not np.isfinite(measured_speed):
            raise ValueError("Speed measurement must be finite")

        if speed_noise_std <= 0:
            raise ValueError("Speed noise must be positive")

        # Measurement model
        H = np.array([
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        ])

        predicted_speed = self.x[2]

        # Innovation
        innovation = np.array([
            measured_speed - predicted_speed
        ])

        # Measurement noise covariance
        R = np.array([
            [speed_noise_std**2]
        ])

        # Innovation covariance
        S = H @ self.P @ H.T + R

        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)

        # State correction
        self.x = self.x + (K @ innovation).flatten()

        # Normalize heading
        self.x[3] = self.wrap_angle(self.x[3])

        # Joseph covariance update
        I = np.eye(6)

        self.P = (
            (I - K @ H) @ self.P @ (I - K @ H).T
            + K @ R @ K.T
        )

        self.P = 0.5 * (self.P + self.P.T)

        return self.x.copy(), self.P.copy(), innovation


    




