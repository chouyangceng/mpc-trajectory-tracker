"""Kinematic and dynamic bicycle models for trajectory tracking simulation."""

import numpy as np


class BicycleModel:
    """Rear-axle referenced kinematic bicycle model.

    State:    [x, y, v, psi]      — position, speed, heading
    Control:  [a, delta]           — acceleration, steering angle
    """

    def __init__(self, wheelbase: float = 2.5, dt: float = 0.1):
        self.L = wheelbase
        self.dt = dt

    def step(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Euler-forward one step."""
        x, y, v, psi = state
        a, delta = control

        x_next = x + v * np.cos(psi) * self.dt
        y_next = y + v * np.sin(psi) * self.dt
        v_next = v + a * self.dt
        psi_next = psi + (v / self.L) * np.tan(delta) * self.dt

        return np.array([x_next, y_next, v_next, psi_next])

    def linearize(self, state: np.ndarray, control: np.ndarray):
        """Linearize around (state, control) for LTV-MPC.

        Returns A, B matrices of discrete-time linear system:
            z_{k+1} = A z_k + B u_k
        where z = state - state_ref, u = control - control_ref
        """
        _, _, v, psi = state
        _, delta = control
        dt = self.dt
        L = self.L

        A = np.eye(4)
        A[0, 2] = np.cos(psi) * dt
        A[0, 3] = -v * np.sin(psi) * dt
        A[1, 2] = np.sin(psi) * dt
        A[1, 3] = v * np.cos(psi) * dt
        A[3, 2] = np.tan(delta) / L * dt
        A[3, 3] = 1.0  # already identity

        B = np.zeros((4, 2))
        B[2, 0] = dt
        B[3, 1] = v / (L * np.cos(delta) ** 2) * dt

        return A, B

    def get_state_dim(self): return 4
    def get_control_dim(self): return 2


class DynamicBicycleModel(BicycleModel):
    """Dynamic bicycle model with linear tire forces (high-speed scenarios).

    Adds lateral tire dynamics via cornering stiffness.

    State:     [x, y, v, psi, vy, omega]  — 6-DOF: + lateral velocity + yaw rate
    Control:   [a_acc, delta]              — acceleration, steering angle

    Params:
        m: vehicle mass [kg]
        Iz: yaw inertia [kg·m²]
        Cf, Cr: front/rear cornering stiffness [N/rad]
        lf, lr: distance from CG to front/rear axle [m]
    """

    def __init__(self, wheelbase=2.5, dt=0.1,
                 mass=1500.0, Iz=2500.0, Cf=80000.0, Cr=80000.0,
                 lf=1.2, lr=1.3):
        super().__init__(wheelbase, dt)
        self.m = mass
        self.Iz = Iz
        self.Cf = Cf
        self.Cr = Cr
        self.lf = lf
        self.lr = lr

    def step(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Euler-forward with tire slip dynamics."""
        x, y, v, psi, vy, omega = state
        a_acc, delta = control
        dt = self.dt

        # Tire slip angles
        if abs(v) < 1e-3:
            alpha_f = 0.0
            alpha_r = 0.0
        else:
            alpha_f = delta - (vy + self.lf * omega) / max(abs(v), 0.1)
            alpha_r = -(vy - self.lr * omega) / max(abs(v), 0.1)

        # Linear tire forces
        Fyf = -self.Cf * alpha_f
        Fyr = -self.Cr * alpha_r

        # Equations of motion
        x_next = x + (v * np.cos(psi) - vy * np.sin(psi)) * dt
        y_next = y + (v * np.sin(psi) + vy * np.cos(psi)) * dt
        v_next = v + a_acc * dt
        vy_next = vy + ((Fyf * np.cos(delta) + Fyr) / self.m - v * omega) * dt
        psi_next = psi + omega * dt
        omega_next = omega + ((self.lf * Fyf * np.cos(delta) - self.lr * Fyr) / self.Iz) * dt

        return np.array([x_next, y_next, v_next, psi_next, vy_next, omega_next])

    def get_state_dim(self): return 6
    def get_control_dim(self): return 2

    def linearize(self, state, control):
        """Linearize 6-DOF dynamic model (for high-speed MPC)."""
        x, y, v, psi, vy, omega = state
        a_acc, delta = control
        dt, m, Iz = self.dt, self.m, self.Iz
        Cf, Cr, lf, lr = self.Cf, self.Cr, self.lf, self.lr

        A = np.eye(6)
        A[0, 2] = np.cos(psi) * dt
        A[0, 3] = -v * np.sin(psi) * dt
        A[0, 4] = -np.sin(psi) * dt
        A[1, 2] = np.sin(psi) * dt
        A[1, 3] = v * np.cos(psi) * dt
        A[1, 4] = np.cos(psi) * dt
        A[3, 5] = dt

        if abs(v) > 0.5:
            A[4, 2] = -(lf * Cf * delta / max(v, 0.1)) / m * dt
            A[4, 4] = -(Cf + Cr) / (m * max(abs(v), 0.1)) * dt
            A[4, 5] = (-v - (lf * Cf - lr * Cr) / (m * max(abs(v), 0.1))) * dt
            A[5, 2] = -(lf * Cf * delta / max(v, 0.1)) / Iz * dt
            A[5, 4] = -(lf * Cf - lr * Cr) / (Iz * max(abs(v), 0.1)) * dt
            A[5, 5] = -(lf**2 * Cf + lr**2 * Cr) / (Iz * max(abs(v), 0.1)) * dt

        B = np.zeros((6, 2))
        B[2, 0] = dt
        if abs(v) > 0.5:
            B[4, 1] = Cf / m * dt
            B[5, 1] = lf * Cf / Iz * dt

        return A, B

    @staticmethod
    def to_4dof(state_6dof):
        """Drop vy, omega to get 4-DOF state for comparison/plotting."""
        return state_6dof[:4]

