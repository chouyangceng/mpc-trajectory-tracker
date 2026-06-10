"""Abstract base class for trajectory tracking controllers."""

from abc import ABC, abstractmethod
import numpy as np
from typing import Optional


class Controller(ABC):
    """Every controller must implement solve() returning (N, nu) control sequence."""

    @abstractmethod
    def solve(self, state: np.ndarray, ref_traj: np.ndarray,
              prev_control: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Compute optimal control sequence.

        Args:
            state: current vehicle state [x, y, v, psi]
            ref_traj: reference trajectory over horizon (N+1, nx)
            prev_control: previous control input [a, delta]

        Returns:
            control sequence (N, nu) or None on failure
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable controller name."""
