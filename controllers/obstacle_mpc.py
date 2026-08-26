"""Obstacle-Aware MPC — adds collision avoidance as soft constraints.

Extends the standard LTV-MPC with circular obstacle repulsion terms
in the cost function. The repulsion term makes the optimization non-convex;
SLSQP retains the base controller's hard input and input-increment constraints.

Cost = tracking_error + control_effort + Σ obstacle_repulsion(z_k)

Usage:
    from controllers.obstacle_mpc import ObstacleAwareMPC
"""

import numpy as np
from typing import Tuple, List, Optional
from vehicle_model import BicycleModel

# Direct import (not through controllers.__init__ to avoid circular imports)
import mpc_controller as _mpc_module


class ObstacleAwareMPC(_mpc_module.MPCController):
    """MPC with soft obstacle avoidance constraints."""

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
        obstacles: List[Tuple[float, float, float]] = None,
        obstacle_weight: float = 500.0,
        safe_distance: float = 2.0,
    ):
        super().__init__(model, horizon, Q, R, Rd, u_min, u_max, du_max)
        self.obstacles = obstacles if obstacles is not None else []
        self.obs_weight = obstacle_weight
        self.safe_dist = safe_distance

    @property
    def name(self) -> str:
        return f"Obstacle-Aware MPC (N={self.N})"

    def set_obstacles(self, obstacles: List[Tuple[float, float, float]]):
        self.obstacles = obstacles

    def solve(self, state: np.ndarray, ref_traj: np.ndarray,
              prev_control: np.ndarray = None) -> Optional[np.ndarray]:
        """Solve with additional obstacle repulsion cost."""
        if prev_control is not None:
            self.prev_control = prev_control

        N, nu, nx = self.N, self.nu, self.nx
        H, g = self._build_qp(state, ref_traj)
        bounds = [(self.u_min[j], self.u_max[j]) for _ in range(N) for j in range(nu)]
        # The obstacle term is non-convex. Start from the feasible solution of
        # the convex tracking QP instead of a repeated constant command.
        tracking_solution = super().solve(state, ref_traj, self.prev_control)
        x0 = (
            tracking_solution.ravel()
            if tracking_solution is not None
            else np.tile(self.prev_control, N)
        )

        A, B, c = self._affine_model(state, self.prev_control)
        objective_scale = max(float(np.max(np.abs(H))), float(np.max(np.abs(g))), 1.0)

        def total_cost(u_flat):
            u = u_flat.reshape(N, nu)
            cost = 0.5 * u_flat @ H @ u_flat + g @ u_flat
            z = state.copy()
            for k in range(N):
                z = A @ z + B @ u[k] + c
                for cx, cy, r in self.obstacles:
                    dist = np.hypot(z[0] - cx, z[1] - cy)
                    if dist < self.safe_dist + r:
                        violation = self.safe_dist + r - dist
                        cost += self.obs_weight * violation ** 2
            return cost / objective_scale

        from scipy.optimize import minimize
        res = minimize(
            total_cost,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=[self._rate_constraint()],
            options={"maxiter": 500, "ftol": 1e-10},
        )

        if not res.success:
            return None
        return res.x.reshape(N, nu)
