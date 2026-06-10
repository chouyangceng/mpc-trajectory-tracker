"""Pure Pursuit controller — geometric path tracking with look-ahead.

The simplest and most widely-deployed path tracking algorithm in robotics.
Used in many ROS Navigation stacks and agricultural robots.

Core idea: find a point on the reference path at a look-ahead distance L_d,
then compute the steering angle that would drive the vehicle to that point
along a circular arc.

delta = arctan(2 * L * sin(alpha) / L_d)

where:
    L     = wheelbase
    L_d   = look-ahead distance (speed-dependent)
    alpha = angle between vehicle heading and look-ahead point
"""

import numpy as np
from typing import Optional
from .base import Controller


class PurePursuitController(Controller):
    """Geometric path tracker: look-ahead point → circular arc → steering."""

    def __init__(self, wheelbase: float = 2.5, min_ld: float = 3.0,
                 max_ld: float = 12.0, ld_gain: float = 0.8,
                 kp_speed: float = 1.0, dt: float = 0.1,
                 steer_max: float = 0.6):
        self.L = wheelbase
        self.min_ld = min_ld
        self.max_ld = max_ld
        self.ld_gain = ld_gain
        self.kp = kp_speed
        self.dt = dt
        self.steer_max = steer_max
        self.nx = 4
        self.nu = 2
        self.N = 1  # single-step (geometric, not horizon-based)

    @property
    def name(self) -> str:
        return "Pure Pursuit"

    def _find_lookahead_point(self, x, y, ref_traj, Ld):
        """Find first reference point at distance >= Ld from (x, y)."""
        best_idx = max(0, len(ref_traj) - 1)
        for i, pt in enumerate(ref_traj):
            d = np.hypot(pt[0] - x, pt[1] - y)
            if d >= Ld:
                best_idx = i
                break
        return ref_traj[best_idx]

    def solve(self, state: np.ndarray, ref_traj: np.ndarray,
              prev_control: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        N = len(ref_traj) - 1
        x, y, v, psi = state

        # Speed-dependent look-ahead distance
        Ld = np.clip(self.ld_gain * v, self.min_ld, self.max_ld)
        target = self._find_lookahead_point(x, y, ref_traj, Ld)

        # Transform target to vehicle frame
        dx = target[0] - x
        dy = target[1] - y
        tx = dx * np.cos(psi) + dy * np.sin(psi)    # longitudinal
        ty = -dx * np.sin(psi) + dy * np.cos(psi)    # lateral

        # Pure pursuit curvature → steering
        if abs(tx) < 1e-6:
            steer = 0.0
        else:
            curvature = 2 * ty / (tx**2 + ty**2)
            steer = np.arctan(self.L * curvature)
        steer = np.clip(steer, -self.steer_max, self.steer_max)

        # P speed control
        speed_err = ref_traj[0][2] - v
        accel = np.clip(self.kp * speed_err, -3.0, 1.5)

        control = np.array([accel, steer])
        return np.tile(control, (N, 1))
