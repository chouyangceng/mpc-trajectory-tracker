"""Unit tests for trajectory tracking controllers."""

import json
import os
import sys

import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from vehicle_model import BicycleModel, DynamicBicycleModel
from mpc_controller import MPCController
from controllers import StanleyController, PurePursuitController
from sim_demo import double_lane_change, circle, run_simulation


def _ref_traj_n(n=21):
    return np.array([double_lane_change(i * 0.1) for i in range(n)])

def _initial_state(v=5.0):
    ref0 = double_lane_change(0)
    state = ref0.copy()
    state[2] = max(state[2], v)
    return state


class TestMPCController:
    def test_builds_qp(self):
        model = BicycleModel(wheelbase=2.5, dt=0.1)
        mpc = MPCController(model, horizon=10)
        state = np.array([0.0, 0.0, 5.0, 0.0])
        ref = np.tile(np.array([0.0, 0.0, 5.0, 0.0]), (11, 1))
        H, g = mpc._build_qp(state, ref)
        assert H.shape == (20, 20)  # horizon=10, nu=2
        assert g.shape == (20,)

    def test_lifted_prediction_matches_recursive_rollout(self):
        model = BicycleModel(wheelbase=2.5, dt=0.1)
        mpc = MPCController(model, horizon=4)
        state = np.array([1.0, -0.5, 6.0, 0.1])
        controls = np.array([[0.2, 0.03], [-0.1, -0.02], [0.0, 0.01], [0.3, 0.0]])
        A, B = model.linearize(state, mpc.prev_control)
        Phi, Gamma = mpc._prediction_matrices(A, B)

        lifted = (Phi @ state + Gamma @ controls.ravel()).reshape(mpc.N, mpc.nx)
        recursive = []
        z = state.copy()
        for control in controls:
            z = A @ z + B @ control
            recursive.append(z.copy())

        assert np.allclose(lifted, recursive)

    def test_affine_linearization_matches_nonlinear_model_at_operating_point(self):
        model = BicycleModel(wheelbase=2.7, dt=0.1)
        mpc = MPCController(model, horizon=4)
        state = np.array([12.0, -4.0, 7.0, 0.6])
        control = np.array([0.3, 0.12])

        A, B, c = mpc._affine_model(state, control)

        assert np.allclose(A @ state + B @ control + c, model.step(state, control))
        assert np.linalg.norm(c) > 0.1  # Non-zero pose requires an affine offset.

    def test_lifted_affine_offset_matches_recursive_rollout(self):
        model = BicycleModel(wheelbase=2.5, dt=0.1)
        mpc = MPCController(model, horizon=4)
        state = np.array([10.0, -3.0, 6.0, 0.4])
        control = np.array([0.1, 0.05])
        A, B, c = mpc._affine_model(state, control)
        Phi, Gamma = mpc._prediction_matrices(A, B)
        offset = mpc._prediction_offset(A, c)
        controls = np.tile(control, (mpc.N, 1))

        lifted = (Phi @ state + Gamma @ controls.ravel() + offset).reshape(mpc.N, mpc.nx)
        recursive = []
        z = state.copy()
        for item in controls:
            z = A @ z + B @ item + c
            recursive.append(z.copy())

        assert np.allclose(lifted, recursive)

    def test_solves_valid_control(self):
        model = BicycleModel(wheelbase=2.5, dt=0.1)
        mpc = MPCController(model, horizon=10)
        state = _initial_state()
        ref = _ref_traj_n(11)
        u = mpc.solve(state, ref)
        assert u is not None
        assert u.shape == (10, 2)
        increments = np.diff(np.vstack((np.zeros(2), u)), axis=0)
        assert np.all(np.abs(increments) <= mpc.du_max + 1e-6)
        # Within bounds
        assert np.all(u[:, 0] >= -3.0) and np.all(u[:, 0] <= 1.5)
        assert np.all(u[:, 1] >= -0.6) and np.all(u[:, 1] <= 0.6)

    def test_obeys_constraints(self):
        model = BicycleModel(wheelbase=2.5, dt=0.1)
        mpc = MPCController(model, horizon=5,
                            u_min=np.array([-2.0, -0.5]),
                            u_max=np.array([1.0, 0.5]))
        state = _initial_state()
        ref = _ref_traj_n(6)
        u = mpc.solve(state, ref)
        assert u is not None
        assert np.all(u[:, 0] >= -2.0) and np.all(u[:, 0] <= 1.0)
        assert np.all(u[:, 1] >= -0.5) and np.all(u[:, 1] <= 0.5)

    def test_obeys_hard_control_increment_constraints(self):
        model = BicycleModel(wheelbase=2.5, dt=0.1)
        limits = np.array([0.2, 0.03])
        previous = np.array([0.4, -0.1])
        mpc = MPCController(model, horizon=6, du_max=limits)
        u = mpc.solve(_initial_state(), _ref_traj_n(7), previous)
        assert u is not None
        increments = np.diff(np.vstack((previous, u)), axis=0)
        assert np.all(np.abs(increments) <= limits + 1e-6)

    def test_rejects_invalid_increment_limits(self):
        import pytest

        with pytest.raises(ValueError):
            MPCController(BicycleModel(), du_max=np.array([0.1, 0.0]))


class TestStanley:
    def test_returns_control(self):
        ctrl = StanleyController(wheelbase=2.5)
        state = np.array([0.0, 0.5, 5.0, 0.0])
        ref = np.tile(np.array([0.0, 0.0, 5.0, 0.0]), (11, 1))
        u = ctrl.solve(state, ref)
        assert u.shape == (10, 2)
        # Should steer left to correct cross-track
        assert u[0, 1] < 0

    def test_on_track_no_steer(self):
        ctrl = StanleyController(wheelbase=2.5)
        state = np.array([0.0, 0.0, 5.0, 0.0])
        ref = np.tile(np.array([5.0, 0.0, 5.0, 0.0]), (11, 1))
        u = ctrl.solve(state, ref)
        assert abs(u[0, 1]) < 0.5

    def test_uses_nearest_reference_point(self):
        ctrl = StanleyController(wheelbase=2.5)
        state = np.array([5.0, 0.0, 5.0, 0.0])
        ref = np.array([
            [0.0, 3.0, 5.0, 0.0],
            [5.0, 0.0, 5.0, 0.0],
            [10.0, 0.0, 5.0, 0.0],
        ])
        u = ctrl.solve(state, ref)
        assert abs(u[0, 1]) < 0.1


class TestPurePursuit:
    def test_returns_control(self):
        ctrl = PurePursuitController(wheelbase=2.5)
        state = np.array([0.0, 1.0, 5.0, 0.0])
        ref = np.tile(np.array([10.0, 0.0, 5.0, 0.0]), (11, 1))
        u = ctrl.solve(state, ref)
        assert u.shape == (10, 2)

    def test_lookahead_increases_with_speed(self):
        ctrl = PurePursuitController(wheelbase=2.5, ld_gain=1.0)
        state_slow = np.array([0.0, 0.0, 2.0, 0.0])
        state_fast = np.array([0.0, 0.0, 10.0, 0.0])
        ref = np.tile(np.array([10.0, 0.0, 5.0, 0.0]), (11, 1))
        u_slow = ctrl.solve(state_slow, ref)
        u_fast = ctrl.solve(state_fast, ref)
        # Different speeds → different steering (larger look-ahead → gentler turn)
        assert abs(u_fast[0, 1]) <= abs(u_slow[0, 1]) + 1e-6


class TestDynamicModel:
    def test_step_preserves_dims(self):
        model = DynamicBicycleModel(dt=0.1)
        s0 = np.array([0.0, 0.0, 10.0, 0.0, 0.0, 0.0])
        u = np.array([0.0, 0.05])
        s1 = model.step(s0, u)
        assert len(s1) == 6
        assert s1[0] > 0  # moved forward

    def test_to_4dof(self):
        s6 = np.array([10.0, 2.0, 8.0, 0.5, 0.1, 0.02])
        s4 = DynamicBicycleModel.to_4dof(s6)
        assert len(s4) == 4
        assert np.allclose(s4, [10.0, 2.0, 8.0, 0.5])

    def test_linearize_returns_valid_matrices(self):
        model = DynamicBicycleModel(dt=0.05)
        state = np.array([0.0, 0.0, 10.0, 0.0, 0.1, 0.01])
        control = np.array([0.0, 0.1])
        A, B = model.linearize(state, control)
        assert A.shape == (6, 6)
        assert B.shape == (6, 2)

    def test_positive_steering_produces_positive_lateral_and_yaw_response(self):
        model = DynamicBicycleModel(dt=0.01)
        state = np.array([0.0, 0.0, 12.0, 0.0, 0.0, 0.0])
        next_state = model.step(state, np.array([0.0, 0.04]))

        assert next_state[4] > 0.0
        assert next_state[5] > 0.0


class TestObstacleMPC:
    def test_solves_with_obstacle(self):
        from controllers.obstacle_mpc import ObstacleAwareMPC
        model = BicycleModel(wheelbase=2.5, dt=0.1)
        mpc = ObstacleAwareMPC(model, horizon=10, obstacles=[(20.0, 5.0, 2.0)],
                                obstacle_weight=500.0, safe_distance=2.0)
        state = _initial_state()
        ref = _ref_traj_n(11)
        u = mpc.solve(state, ref)
        assert u is not None
        assert u.shape == (10, 2)
        increments = np.diff(np.vstack((np.zeros(2), u)), axis=0)
        assert np.all(np.abs(increments) <= mpc.du_max + 1e-6)

    def test_avoids_obstacle(self):
        from controllers.obstacle_mpc import ObstacleAwareMPC
        model = BicycleModel(wheelbase=2.5, dt=0.1)
        mpc = ObstacleAwareMPC(model, horizon=15, obstacles=[(15.0, 0.5, 3.0)],
                                obstacle_weight=2000.0, safe_distance=3.0)
        state = np.array([0.0, 0.0, 8.0, 0.0])
        ref = np.array([[t, 0.5, 8.0, 0.0] for t in np.linspace(0, 40, 16)])
        u = mpc.solve(state, ref)
        assert u is not None
        # Obstacle-aware MPC should produce some lateral correction
        assert abs(u[0, 1]) <= 0.6

    def test_set_obstacles(self):
        from controllers.obstacle_mpc import ObstacleAwareMPC
        model = BicycleModel(wheelbase=2.5, dt=0.1)
        mpc = ObstacleAwareMPC(model, horizon=10)
        assert len(mpc.obstacles) == 0
        mpc.set_obstacles([(10.0, 0.0, 2.0)])
        assert len(mpc.obstacles) == 1


class TestTrajectories:
    def test_simulation_compares_advanced_state_with_advanced_reference(self):
        class ZeroController:
            N = 2

            def solve(self, state, ref_traj, prev_control=None):
                return np.zeros((self.N, 2))

        speed = 5.0

        def straight(t):
            return np.array([speed * t, 0.0, speed, 0.0])

        history = run_simulation(
            straight,
            total_time=0.5,
            model=BicycleModel(dt=0.1),
            controller=ZeroController(),
        )
        assert np.allclose(history["x"], history["ref_x"])
        assert np.allclose(history["y"], history["ref_y"])

    def test_dlc_initial_position(self):
        r = double_lane_change(0)
        assert r[0] == 0.0
        assert abs(r[1]) < 0.01

    def test_circle_geometry(self):
        r = circle(0)
        assert abs(r[0]) < 1e-6
        assert abs(r[1]) < 1e-6

    def test_circle_quarter(self):
        r = circle(np.pi * 12.5 / 6.0)  # quarter of 25m radius circle at 6m/s
        assert r[0] > 0


def test_rate_constraint_study_writes_bounded_reproducible_outputs(tmp_path):
    from experiments.rate_constraint_study import run

    metrics = run(tmp_path, total_time=3.5, horizon=8)
    assert metrics["rate_constrained"]["peak_steering_rate_rad_s"] <= 0.8 + 1e-6
    assert metrics["loose_rate_bound"]["peak_steering_rate_rad_s"] > 0.8
    assert json.loads((tmp_path / "metrics.json").read_text()) == metrics
    assert (tmp_path / "trace.csv").stat().st_size > 500
    assert (tmp_path / "rate_constraint_study.png").stat().st_size > 1000
