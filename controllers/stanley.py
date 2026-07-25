"""Stanley controller — geometric lateral control + PI speed control.

Reference: Hoffmann et al., "Stanley: The Robot that Won the DARPA Grand Challenge" (2007)
The Stanford Racing Team's winning approach — elegant and still widely used.
"""

import numpy as np
from typing import Optional
from .base import Controller


class StanleyController(Controller):
    """Stanley lateral controller: cross-track error + heading alignment.

    delta = psi_err + arctan(k * cte / v)

    where:
        psi_err = reference heading - current heading
        cte     = cross-track error (signed distance to reference)
        k       = gain (controls aggressiveness of correction)
        v       = vehicle speed
    """

    def __init__(self, wheelbase: float = 2.5, k_cte: float = 0.5,
                 kp_speed: float = 1.0, ki_speed: float = 0.1,
                 dt: float = 0.1, steer_max: float = 0.6):
        self.L = wheelbase
        self.k = k_cte
        self.kp = kp_speed
        self.ki = ki_speed
        self.dt = dt
        self.steer_max = steer_max
        self._speed_integral = 0.0
        self.nx = 4
        self.nu = 2
        self.N = 1  # single-step (geometric, not horizon-based)

    @property
    def name(self) -> str:
        return "Stanley"

    def solve(self, state: np.ndarray, ref_traj: np.ndarray,
              prev_control: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Horizon-1 optimization: returns single control replicated N times."""
        N = len(ref_traj) - 1
        x, y, v, psi = state

        # Use the closest reference point as target; the first point may be
        # behind the vehicle after a few simulation steps.
        distances = (ref_traj[:, 0] - x) ** 2 + (ref_traj[:, 1] - y) ** 2
        target_idx = int(np.argmin(distances))
        rx, ry, rv, rpsi = ref_traj[target_idx]

        # Cross-track error (signed)
        dx = rx - x
        dy = ry - y
        cte = dy * np.cos(rpsi) - dx * np.sin(rpsi)

        # Heading error (normalized)
        heading_err = (rpsi - psi + np.pi) % (2 * np.pi) - np.pi

        # Stanley steering law
        steer = heading_err + np.arctan2(self.k * cte, max(v, 0.5))
        steer = np.clip(steer, -self.steer_max, self.steer_max)

        # PI speed control
        speed_err = rv - v
        self._speed_integral += speed_err * self.dt
        accel = self.kp * speed_err + self.ki * self._speed_integral
        accel = np.clip(accel, -3.0, 1.5)

        control = np.array([accel, steer])
        return np.tile(control, (N, 1))
