"""Linear Time-Varying Model Predictive Control (LTV-MPC) for trajectory tracking.

Solves a constrained QP at each timestep:
    min  Σ ||z_k - z_ref_k||²_Q  +  Σ ||u_k - u_ref_k||²_R  +  Σ ||u_k - u_{k-1}||²_Rd
    s.t. z_{k+1} = A z_k + B u_k   (linearized bicycle model)
         u_min ≤ u_k ≤ u_max
         -du_max ≤ u_k - u_{k-1} ≤ du_max
"""

from typing import Optional

import numpy as np

from controllers.base import Controller
from vehicle_model import BicycleModel


class MPCController(Controller):
    def __init__(
        self,
        model: BicycleModel,
        horizon: int = 20,
        Q: np.ndarray = None,
        R: np.ndarray = None,
        Rd: np.ndarray = None,
        u_min: np.ndarray = None,
        u_max: np.ndarray = None,
        du_max: np.ndarray = None,
    ):
        self.model = model
        self.N = horizon
        self.nx = model.get_state_dim()
        self.nu = model.get_control_dim()

        self.Q = Q if Q is not None else np.diag([10.0, 10.0, 1.0, 5.0])
        self.R = R if R is not None else np.diag([0.1, 0.5])
        self.Rd = Rd if Rd is not None else np.diag([0.05, 0.2])
        self.u_min = u_min if u_min is not None else np.array([-3.0, -0.6])
        self.u_max = u_max if u_max is not None else np.array([1.5, 0.6])
        self.du_max = np.asarray(
            du_max if du_max is not None else [0.5, 0.08],
            dtype=float,
        )
        if self.du_max.shape != (self.nu,) or np.any(~np.isfinite(self.du_max)) \
                or np.any(self.du_max <= 0):
            raise ValueError("du_max must contain one positive finite limit per control")

        self.prev_control = np.zeros(self.nu)

    @property
    def name(self) -> str:
        return f"MPC (N={self.N})"

    def _build_qp(self, state: np.ndarray, ref_traj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Construct dense QP matrices via state-space rollout.

        ref_traj shape: (N+1, nx) — reference states for k=0..N

        Rollout:  Z = Phi * z0 + Gamma * U
        where Z = [z1; z2; ...; zN], U = [u0; u1; ...; u_{N-1}]

        Cost = Σ||zk - ref_k||²_Q + Σ||uk||²_R + Σ||uk - u_{k-1}||²_Rd
        """
        N, nu = self.N, self.nu

        # Linearize once around current state (not re-linearizing along horizon)
        A, B, c = self._affine_model(state, self.prev_control)

        Phi, Gamma = self._prediction_matrices(A, B)
        affine_offset = self._prediction_offset(A, c)

        # ---- Build Gamma matrix: Z = Gamma * U + (Phi * z0) ----
        # ---- Cost matrices ----
        # Qbar: block diag(Q, Q, ..., Q_terminal)
        Qbar = np.kron(np.eye(N), self.Q)

        # Rbar: block diag(R, ..., R)
        Rbar = np.kron(np.eye(N), self.R)

        # Rate cost: penalize ||u_k - u_{k-1}||²_Rd
        # This becomes: U^T D^T Rdbar D U - 2 u_prev^T Rd_first u_0
        D_diff = np.eye(N * nu) - np.eye(N * nu, k=-nu)
        Rdbar = np.kron(np.eye(N), self.Rd)

        # ---- Reference error ----
        # ref_traj has N+1 entries (k=0..N), we need k=1..N for state error
        Z_ref = ref_traj[1:].ravel()               # (N*nx,)
        z0 = state.ravel()                         # (nx,)

        # Free response (without control)
        Z_free = (Phi @ z0).ravel() + affine_offset # (N*nx,)
        error_free = Z_free - Z_ref                # (N*nx,)

        # H = 2 * (Gamma^T Qbar Gamma + Rbar + D_diff^T Rdbar D_diff)
        H = 2 * (Gamma.T @ Qbar @ Gamma + Rbar + D_diff.T @ Rdbar @ D_diff)
        # g = 2 * Gamma^T Qbar @ error_free - 2 * D_diff^T Rdbar @ u_prev_first
        u_prev_first = np.zeros(N * nu)
        u_prev_first[:nu] = self.prev_control
        g = 2 * (Gamma.T @ Qbar @ error_free) - 2 * (D_diff.T @ Rdbar @ u_prev_first)

        # Ensure symmetry
        H = (H + H.T) / 2
        g = g.flatten()

        return H, g

    def _prediction_matrices(self, A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return lifted matrices whose prediction matches recursive rollout exactly."""
        N, nx, nu = self.N, self.nx, self.nu
        Phi = np.zeros((N * nx, nx))
        Gamma = np.zeros((N * nx, N * nu))
        for i in range(N):
            Phi[i * nx:(i + 1) * nx, :] = np.linalg.matrix_power(A, i + 1)
            for j in range(i + 1):
                Gamma[i * nx:(i + 1) * nx, j * nu:(j + 1) * nu] = (
                    np.linalg.matrix_power(A, i - j) @ B
                )
        return Phi, Gamma

    def _affine_model(
        self,
        state: np.ndarray,
        control: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``A, B, c`` so the local model is ``z+ = A z + B u + c``.

        A Jacobian of a nonlinear model is not a complete absolute-state
        prediction.  The affine term anchors it at the operating point and
        prevents a non-zero pose or heading from being interpreted as a
        homogeneous linear system through the origin.
        """
        A, B = self.model.linearize(state, control)
        c = self.model.step(state, control) - A @ state - B @ control
        return A, B, c

    def _prediction_offset(self, A: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Lift a constant affine term across the complete prediction horizon."""
        offset = np.zeros(self.N * self.nx)
        accumulated = np.zeros(self.nx)
        for index in range(self.N):
            accumulated = A @ accumulated + c
            offset[index * self.nx:(index + 1) * self.nx] = accumulated
        return offset

    def solve(self, state: np.ndarray, ref_traj: np.ndarray,
              prev_control: np.ndarray = None) -> Optional[np.ndarray]:
        """Solve the constrained QP. Returns optimal control sequence (N, nu), or None."""
        if prev_control is not None:
            self.prev_control = prev_control

        N, nu = self.N, self.nu
        H, g = self._build_qp(state, ref_traj)

        # Box constraints: u_min ≤ u_k ≤ u_max for each timestep
        bounds = [(self.u_min[j], self.u_max[j]) for _ in range(N) for j in range(nu)]

        # Warm start: repeat previous solution shifted by one
        x0 = np.tile(self.prev_control, N)
        objective_scale = max(float(np.max(np.abs(H))), float(np.max(np.abs(g))), 1.0)

        from scipy.optimize import minimize
        res = minimize(
            lambda u: (0.5 * u @ H @ u + g @ u) / objective_scale,
            x0,
            jac=lambda u: (H @ u + g) / objective_scale,
            method="SLSQP",
            bounds=bounds,
            constraints=[self._rate_constraint()],
            options={"maxiter": 500, "ftol": 1e-10},
        )

        if not res.success:
            return None

        return res.x.reshape(N, nu)

    def _rate_constraint(self):
        """Linear hard bounds on ``u[0]-u_prev`` and successive increments."""
        from scipy.optimize import LinearConstraint

        size = self.N * self.nu
        difference = np.eye(size) - np.eye(size, k=-self.nu)
        previous = np.zeros(size)
        previous[:self.nu] = self.prev_control
        limits = np.tile(self.du_max, self.N)
        return LinearConstraint(difference, previous - limits, previous + limits)
