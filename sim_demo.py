"""MPC trajectory tracking simulation with controller comparison & animation.

Usage:
    python sim_demo.py                        # default: double lane change (MPC)
    python sim_demo.py --circle               # circular trajectory
    python sim_demo.py --trajectory s_curve   # S-curve winding road
    python sim_demo.py --trajectory figure8   # figure-8 test
    python sim_demo.py --compare              # compare MPC vs Stanley vs Pure Pursuit
    python sim_demo.py --disturb              # add process noise for robustness test
    python sim_demo.py --save result.png      # save visualization
    python sim_demo.py --animate mpc          # generate tracking animation GIF
"""

import numpy as np
import matplotlib.pyplot as plt
import argparse
import sys
import os

if "--save" in sys.argv or "--animate" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(__file__))
from vehicle_model import BicycleModel, DynamicBicycleModel
from mpc_controller import MPCController
from controllers import StanleyController, PurePursuitController


# ----- reference trajectory generators -----

def _sigmoid(z): return 1.0 / (1.0 + np.exp(-z))

def double_lane_change(t, total_time=15.0, v_des=8.0, lane_width=3.5):
    """ISO 3888-2 double lane change."""
    k = 0.6; x1 = 30.0; x2 = 60.0; L = lane_width
    x = v_des * t
    s1 = _sigmoid(k * (x - x1))
    s2 = _sigmoid(k * (x - x2))
    y = L * s1 - L * s2
    dydx = L * k * s1 * (1 - s1) - L * k * s2 * (1 - s2)
    psi = np.arctan(dydx)
    return np.array([x, float(y), v_des, float(psi)])

def circle(t, radius=25.0, v_des=6.0):
    """Constant-speed circle tracking."""
    omega = v_des / radius
    x = radius * np.sin(omega * t)
    y = radius * (1 - np.cos(omega * t))
    psi = omega * t
    return np.array([x, y, v_des, psi])

def s_curve(t, total_time=20.0, v_des=8.0, amplitude=8.0):
    """S-shaped winding road."""
    x = v_des * t
    y = amplitude * np.sin(2 * np.pi * t / total_time * 2)
    # dy/dx ≈ dy/dt / dx/dt
    dydt = amplitude * np.cos(2 * np.pi * t / total_time * 2) * (4 * np.pi / total_time)
    psi = np.arctan(dydt / v_des)
    return np.array([x, y, v_des, psi])

def figure8(t, total_time=25.0, v_des=6.0, size=20.0):
    """Figure-8 lemniscate: x = a*sin(t), y = a*sin(t)*cos(t)."""
    omega_t = 2 * np.pi * t / total_time
    x = size * np.sin(omega_t)
    y = size * np.sin(omega_t) * np.cos(omega_t)
    dxdt = size * np.cos(omega_t) * (2 * np.pi / total_time)
    dydt = size * (np.cos(omega_t)**2 - np.sin(omega_t)**2) * (2 * np.pi / total_time)
    psi = np.arctan2(dydt, dxdt)
    return np.array([x, y, v_des, psi])

def emergency_avoid(t, total_time=10.0, v_des=10.0, obstacle_x=30.0):
    """Emergency obstacle avoidance: sharp swerve and return."""
    x = v_des * t
    sigma = 3.0
    y = 4.0 * np.exp(-((x - obstacle_x) / sigma) ** 2)
    dydx = -2 * (x - obstacle_x) / sigma**2 * y
    psi = np.arctan(dydx)
    return np.array([x, float(y), v_des, float(psi)])

TRAJECTORIES = {
    "lane_change": (double_lane_change, 15.0, "Double Lane Change"),
    "circle": (circle, 25.0, "Circular Path"),
    "s_curve": (s_curve, 20.0, "S-Curve Winding Road"),
    "figure8": (figure8, 25.0, "Figure-8 Lemniscate"),
    "emergency": (emergency_avoid, 10.0, "Emergency Obstacle Avoidance"),
}


# ----- simulation core -----

def run_simulation(traj_gen, total_time=20.0, model=None, controller=None,
                   add_disturbance=False):
    if model is None:
        model = BicycleModel(wheelbase=2.5, dt=0.1)
    if controller is None:
        controller = MPCController(model, horizon=20)

    dt = model.dt
    steps = int(total_time / dt)
    ref0 = traj_gen(0)
    state = ref0.copy()
    state[2] = max(state[2], 0.5)

    history = {"t": [], "x": [], "y": [], "psi": [], "v": [],
               "ref_x": [], "ref_y": [], "steer": [], "accel": []}
    prev_control = np.zeros(2)
    nx = model.get_state_dim()

    for k in range(steps):
        t = k * dt
        ref_traj = np.array([traj_gen(t + i * dt)[:nx] for i in range(controller.N + 1)])

        u_seq = controller.solve(state[:nx], ref_traj, prev_control)
        if u_seq is None:
            u_seq = np.tile(np.array([0.0, 0.0]), (controller.N, 1))

        control = u_seq[0]
        prev_control = control

        # Apply disturbance
        if add_disturbance:
            control_noisy = control + np.random.normal(0, [0.05, 0.02])
            control_noisy = np.clip(control_noisy, [-3.0, -0.6], [1.5, 0.6])
        else:
            control_noisy = control

        state = model.step(state, control_noisy)

        # ``state`` has already advanced one integration step, so compare it
        # with the reference at the same physical time rather than at ``t``.
        ref_state = traj_gen(t + dt)
        history["t"].append(t + dt)
        history["x"].append(state[0])
        history["y"].append(state[1])
        history["v"].append(state[2])
        history["psi"].append(state[3])
        history["ref_x"].append(ref_state[0])
        history["ref_y"].append(ref_state[1])
        history["steer"].append(control[1])
        history["accel"].append(control[0])

    return history


# ----- visualization -----

def visualize(history, title="MPC Trajectory Tracking", save_path=None,
              controller_name="MPC", color="r", axs=None):
    own_fig = axs is None
    if own_fig:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        fig.suptitle(title, fontsize=14)
    else:
        axes = axs

    # Trajectory
    ax = axes[0, 0]
    ax.plot(history["ref_x"], history["ref_y"], "b--", lw=1.5, alpha=0.7, label="Ref")
    ax.plot(history["x"], history["y"], color=color, lw=2.0, label=controller_name)
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
    ax.set_title("Vehicle Trajectory")
    ax.legend(fontsize=8); ax.set_aspect("equal"); ax.grid(True, alpha=0.3)

    # Tracking error
    ax = axes[0, 1]
    err = np.hypot(
        np.array(history["x"]) - np.array(history["ref_x"]),
        np.array(history["y"]) - np.array(history["ref_y"]),
    )
    ax.plot(history["t"], err, color=color, lw=1.5, label=controller_name)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Cross-track error [m]")
    ax.set_title("Lateral Tracking Error")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax.axhline(0, color="k", lw=0.5)

    # Control inputs
    ax = axes[1, 0]
    ax.plot(history["t"], history["steer"], color=color, lw=1.5, alpha=0.8)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Steering [rad]", color=color)
    ax.set_title("Control Inputs")
    ax.grid(True, alpha=0.3)

    # Speed
    ax = axes[1, 1]
    ax.plot(history["t"], history["v"], color=color, lw=2.0, label=controller_name)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Speed [m/s]")
    ax.set_title("Vehicle Speed")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    if own_fig:
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved to {save_path}")
        else:
            plt.show()


def compare_controllers(traj_gen, total_time, title, save_path=None):
    """Run all three controllers on the same trajectory and compare."""
    model = BicycleModel(wheelbase=2.5, dt=0.1)
    controllers = [
        MPCController(model, horizon=20),
        StanleyController(wheelbase=2.5, k_cte=0.5, kp_speed=1.0),
        PurePursuitController(wheelbase=2.5, min_ld=3.0, max_ld=12.0, ld_gain=0.8),
    ]
    colors = ["r", "g", "orange"]
    histories = []

    print(f"\n{'='*60}")
    print(f"  Controller Comparison — {title}")
    print(f"{'='*60}")
    print(f"  {'Controller':<18} {'Max Err':>10}  {'Avg Err':>10}  {'RMS Steer':>10}")
    print(f"  {'-'*56}")

    for ctrl, c in zip(controllers, colors):
        hist = run_simulation(traj_gen, total_time, model=model, controller=ctrl)
        histories.append((hist, ctrl.name, c))
        err = np.hypot(
            np.array(hist["x"]) - np.array(hist["ref_x"]),
            np.array(hist["y"]) - np.array(hist["ref_y"]),
        )
        rms_steer = np.sqrt(np.mean(np.array(hist["steer"])**2))
        print(f"  {ctrl.name:<18} {np.max(err):>9.3f}m  {np.mean(err):>9.3f}m  {rms_steer:>9.4f} rad")

    # Side-by-side comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Controller Comparison — {title}", fontsize=14)

    # Trajectory subplot
    ax = axes[0, 0]
    ax.plot(histories[0][0]["ref_x"], histories[0][0]["ref_y"], "b--", lw=1.5, label="Reference")
    for hist, name, c in histories:
        ax.plot(hist["x"], hist["y"], color=c, lw=2.0, label=name)
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
    ax.set_title("Trajectory Comparison"); ax.legend(fontsize=8)
    ax.set_aspect("equal"); ax.grid(True, alpha=0.3)

    # Error subplot
    ax = axes[0, 1]
    for hist, name, c in histories:
        err = np.hypot(
            np.array(hist["x"]) - np.array(hist["ref_x"]),
            np.array(hist["y"]) - np.array(hist["ref_y"]),
        )
        ax.plot(hist["t"], err, color=c, lw=1.5, label=name)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Cross-track error [m]")
    ax.set_title("Tracking Error Comparison"); ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Steering subplot
    ax = axes[1, 0]
    for hist, name, c in histories:
        ax.plot(hist["t"], hist["steer"], color=c, lw=1.2, label=name, alpha=0.8)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Steering [rad]")
    ax.set_title("Steering Input Comparison"); ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Speed subplot
    ax = axes[1, 1]
    for hist, name, c in histories:
        ax.plot(hist["t"], hist["v"], color=c, lw=2.0, label=name)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Speed [m/s]")
    ax.set_title("Speed Tracking"); ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"\nSaved to {save_path}")
    else:
        plt.show()


# ----- obstacle avoidance demo -----

def obstacle_avoidance_demo(save_path=None):
    """Compare standard MPC vs Obstacle-Aware MPC with an obstacle in the path."""
    from controllers.obstacle_mpc import ObstacleAwareMPC
    import matplotlib.patches as mpatches

    # Create a scenario with obstacle on the lane change path
    def traj_with_obstacle(t, v_des=8.0):
        return double_lane_change(t, v_des=v_des)

    total_time = 15.0
    obstacles = [(45.0, 2.0, 2.5)]  # obstacle at x≈45, y≈2

    model_std = BicycleModel(wheelbase=2.5, dt=0.1)
    model_obs = BicycleModel(wheelbase=2.5, dt=0.1)

    mpc_std = MPCController(model_std, horizon=20)
    mpc_obs = ObstacleAwareMPC(model_obs, horizon=20, obstacles=obstacles,
                                obstacle_weight=800.0, safe_distance=2.0)

    print(f"\n{'='*60}")
    print(f"  Obstacle Avoidance: Standard MPC vs Obstacle-Aware MPC")
    print(f"  Obstacle at {obstacles[0]}")
    print(f"{'='*60}")

    hist_std = run_simulation(traj_with_obstacle, total_time, model_std, mpc_std)
    hist_obs = run_simulation(traj_with_obstacle, total_time, model_obs, mpc_obs)

    err_std = np.hypot(np.array(hist_std["x"]) - np.array(hist_std["ref_x"]),
                        np.array(hist_std["y"]) - np.array(hist_std["ref_y"]))
    err_obs = np.hypot(np.array(hist_obs["x"]) - np.array(hist_obs["ref_x"]),
                        np.array(hist_obs["y"]) - np.array(hist_obs["ref_y"]))

    # Check collision
    def min_dist_to_obs(hist, obs):
        ox, oy, r = obs
        return min(np.hypot(np.array(hist["x"]) - ox, np.array(hist["y"]) - oy))

    d_std = min_dist_to_obs(hist_std, obstacles[0])
    d_obs = min_dist_to_obs(hist_obs, obstacles[0])

    print(f"  {'Controller':<25} {'Max Err':>8}  {'Min Obst Dist':>14}")
    print(f"  {'-'*52}")
    print(f"  {'Standard MPC':<25} {np.max(err_std):>7.3f}m  {d_std:>13.2f}m")
    print(f"  {'Obstacle-Aware MPC':<25} {np.max(err_obs):>7.3f}m  {d_obs:>13.2f}m")
    print(f"  Obstacle radius: {obstacles[0][2]:.1f}m, safe margin: 2.0m")

    # Plot comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for ax, hist, name, c in [(ax1, hist_std, "Standard MPC", "r"),
                                (ax2, hist_obs, "Obstacle-Aware MPC", "lime")]:
        ax.plot(hist["ref_x"], hist["ref_y"], "b--", lw=1.5, alpha=0.6, label="Reference")
        ax.plot(hist["x"], hist["y"], color=c, lw=2.0, label=name)
        ox, oy, r = obstacles[0]
        ax.add_patch(mpatches.Circle((ox, oy), r, fc="red", alpha=0.5, ec="darkred"))
        ax.add_patch(mpatches.Circle((ox, oy), r + 2.0, fc="red", alpha=0.1, ec="red", ls="--"))
        ax.set_aspect("equal"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
        ax.set_title(f"{name} — {'COLLISION RISK' if min_dist_to_obs(hist, obstacles[0]) < r else 'SAFE'}")

    plt.suptitle("Obstacle Avoidance: Standard MPC vs Obstacle-Aware MPC", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"\nSaved to {save_path}")
    else:
        plt.show()


def prediction_horizon_demo(save_path=None):
    """Visualize MPC prediction horizon at a specific timestep."""
    from matplotlib.patches import FancyArrowPatch

    model = BicycleModel(wheelbase=2.5, dt=0.1)
    mpc = MPCController(model, horizon=15)
    dt = model.dt

    # Run up to a specific timestep
    traj_gen = lambda t: double_lane_change(t)
    state = traj_gen(0)
    state[2] = max(state[2], 0.5)
    prev_control = np.zeros(2)

    target_t = 5.0  # Show prediction at t=5s
    steps = int(target_t / dt)

    for k in range(steps):
        t = k * dt
        ref_traj = np.array([traj_gen(t + i * dt) for i in range(mpc.N + 1)])
        u_seq = mpc.solve(state, ref_traj, prev_control)
        if u_seq is None:
            break
        prev_control = u_seq[0]
        state = model.step(state, u_seq[0])

    # Get final prediction
    t_final = steps * dt
    ref_traj = np.array([traj_gen(t_final + i * dt) for i in range(mpc.N + 1)])
    u_seq = mpc.solve(state, ref_traj, prev_control)

    # Rollout the prediction
    pred_states = [state.copy()]
    z = state.copy()
    A, B, c = mpc._affine_model(state, prev_control)
    for k in range(mpc.N):
        z = A @ z + B @ u_seq[k] + c
        pred_states.append(z.copy())

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_aspect("equal")

    # Reference
    ref_x = [r[0] for r in ref_traj]
    ref_y = [r[1] for r in ref_traj]
    ax.plot(ref_x, ref_y, "b--", lw=1.5, alpha=0.6, label="Reference (horizon)")

    # Prediction
    pred_x = [s[0] for s in pred_states]
    pred_y = [s[1] for s in pred_states]
    ax.plot(pred_x, pred_y, "o-", color="orange", lw=2.5, ms=6,
            label=f"Predicted trajectory (N={mpc.N})")

    # Current state
    ax.scatter(state[0], state[1], c="red", s=250, marker="s",
               zorder=5, edgecolors="black", label="Current position")
    # Heading
    ax.arrow(state[0], state[1], 2*np.cos(state[3]), 2*np.sin(state[3]),
            head_width=0.8, fc="red", ec="red", alpha=0.9)

    # Reference point N steps ahead
    ax.scatter(ref_traj[-1][0], ref_traj[-1][1], c="cyan", s=200, marker="*",
               zorder=5, edgecolors="black", label=f"Reference (t+{mpc.N*dt:.1f}s)")

    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
    ax.set_title(f"MPC Prediction Horizon (t={t_final:.1f}s, N={mpc.N}, dt={dt}s)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")
    else:
        plt.show()


# ----- animation -----

def animate_tracking(traj_gen, total_time, model, controller, save_path, title):
    """Generate animated GIF of tracking simulation."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    dt = model.dt
    steps = int(total_time / dt)
    ref0 = traj_gen(0)
    nx = model.get_state_dim()
    state = ref0.copy()
    state[2] = max(state[2], 0.5)
    prev_control = np.zeros(2)

    # Pre-run simulation
    all_states = []
    all_refs = []
    for k in range(steps):
        t = k * dt
        ref_traj = np.array([traj_gen(t + i * dt)[:nx] for i in range(controller.N + 1)])
        u_seq = controller.solve(state[:nx], ref_traj, prev_control)
        if u_seq is None:
            u_seq = np.tile(np.array([0.0, 0.0]), (controller.N, 1))
        control = u_seq[0]
        prev_control = control
        state = model.step(state, control)
        all_states.append(state.copy())
        all_refs.append(traj_gen(t))

    fig, ax = plt.subplots(figsize=(10, 8))
    all_ref_x = [r[0] for r in all_refs]
    all_ref_y = [r[1] for r in all_refs]

    def update(frame):
        ax.clear()
        ax.set_aspect("equal")
        ax.plot(all_ref_x, all_ref_y, "b--", lw=1.5, alpha=0.6, label="Reference")
        # Past trajectory
        past_x = [s[0] for s in all_states[:frame+1]]
        past_y = [s[1] for s in all_states[:frame+1]]
        ax.plot(past_x, past_y, "r-", lw=2.5, label=f"Tracked (t={frame*dt:.1f}s)")
        # Current vehicle position
        if frame < len(all_states):
            s = all_states[frame]
            ax.scatter(s[0], s[1], c="red", s=150, marker="s", zorder=5)
            # Heading arrow
            ax.arrow(s[0], s[1], 2*np.cos(s[3]), 2*np.sin(s[3]),
                    head_width=1.0, fc="red", ec="red", alpha=0.9)
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
        ax.set_title(f"{title} — t={frame*dt:.1f}s")
        ax.legend(fontsize=8)
        ax.set_xlim(min(all_ref_x) - 5, max(all_ref_x) + 5)
        ax.set_ylim(min(all_ref_y) - 5, max(all_ref_y) + 5)

    # Sample ~120 frames
    sample_step = max(1, steps // 120)
    frames = list(range(0, steps, sample_step))
    ani = FuncAnimation(fig, update, frames=frames, interval=80, repeat=False)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    ani.save(save_path, writer=PillowWriter(fps=12))
    print(f"Animation saved to {save_path}")


# ----- main -----

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MPC Trajectory Tracking Simulation")
    parser.add_argument("--circle", action="store_true", help="Use circular trajectory (legacy)")
    parser.add_argument("--trajectory", choices=list(TRAJECTORIES.keys()),
                        default="lane_change", help="Trajectory type")
    parser.add_argument("--compare", action="store_true",
                        help="Compare MPC vs Stanley vs Pure Pursuit")
    parser.add_argument("--disturb", action="store_true",
                        help="Add process noise for robustness test")
    parser.add_argument("--animate", choices=["mpc"], default=None,
                        help="Generate tracking animation GIF")
    parser.add_argument("--save", type=str, default=None, help="Save result image")
    parser.add_argument("--obstacle", action="store_true",
                        help="Obstacle avoidance: Standard MPC vs Obstacle-Aware MPC")
    parser.add_argument("--predict", action="store_true",
                        help="Visualize MPC prediction horizon at t=5s")
    args = parser.parse_args()

    if args.obstacle:
        obstacle_avoidance_demo(args.save)
        sys.exit(0)
    if args.predict:
        prediction_horizon_demo(args.save)
        sys.exit(0)

    # Legacy --circle support
    traj_key = "circle" if args.circle else args.trajectory
    traj_gen, total_time, title = TRAJECTORIES[traj_key]

    if args.animate:
        model = BicycleModel(wheelbase=2.5, dt=0.1)
        mpc = MPCController(model, horizon=20)
        animate_tracking(traj_gen, total_time, model, mpc,
                        f"output/mpc_{traj_key}_anim.gif",
                        f"MPC Tracking — {title}")
        sys.exit(0)

    if args.compare:
        compare_controllers(traj_gen, total_time, title, args.save)
        sys.exit(0)

    # Single controller mode
    model = BicycleModel(wheelbase=2.5, dt=0.1)
    mpc = MPCController(model, horizon=20)

    print("=" * 55)
    print(f"  MPC Trajectory Tracking Simulation")
    print(f"  Maneuver: {title}")
    print(f"  Horizon: 20 steps  |  dt: 0.1s  |  Model: Kinematic Bicycle")
    if args.disturb:
        print(f"  DISTURBANCE NOISE enabled")
    print("=" * 55)

    history = run_simulation(traj_gen, total_time=total_time, model=model,
                             controller=mpc, add_disturbance=args.disturb)

    max_err = max(np.hypot(
        np.array(history["x"]) - np.array(history["ref_x"]),
        np.array(history["y"]) - np.array(history["ref_y"]),
    ))
    avg_err = np.mean(np.hypot(
        np.array(history["x"]) - np.array(history["ref_x"]),
        np.array(history["y"]) - np.array(history["ref_y"]),
    ))
    print(f"  Max tracking error:  {max_err:.3f} m")
    print(f"  Avg tracking error:  {avg_err:.3f} m")

    title_str = f"MPC Tracking — {title}"
    if args.disturb:
        title_str += " (with disturbance)"
    visualize(history, title=title_str, save_path=args.save, controller_name=f"MPC (N=20)")
