"""Compare tracking performance with realistic and loose actuator slew bounds."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mpc_controller import MPCController
from sim_demo import emergency_avoid, run_simulation
from vehicle_model import BicycleModel


def _metrics(history, dt):
    x = np.asarray(history["x"])
    y = np.asarray(history["y"])
    ref_x = np.asarray(history["ref_x"])
    ref_y = np.asarray(history["ref_y"])
    steering = np.asarray(history["steer"])
    steering_rate = np.diff(np.r_[0.0, steering]) / dt
    error = np.hypot(x - ref_x, y - ref_y)
    return {
        "position_rmse_m": float(np.sqrt(np.mean(error**2))),
        "position_peak_error_m": float(np.max(error)),
        "peak_steering_rate_rad_s": float(np.max(np.abs(steering_rate))),
        "steering_rms_rad": float(np.sqrt(np.mean(steering**2))),
    }


def run(output_dir="artifacts/rate-constraint-study", total_time=6.0, horizon=12):
    if not np.isfinite(total_time) or total_time <= 0:
        raise ValueError("total_time must be finite and positive")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    histories = {}
    limits = {
        "rate_constrained": np.array([0.5, 0.08]),
        "loose_rate_bound": np.array([4.5, 1.2]),
    }
    for name, rate_limit in limits.items():
        model = BicycleModel(dt=0.1)
        controller = MPCController(model, horizon=horizon, du_max=rate_limit)
        histories[name] = run_simulation(
            emergency_avoid,
            total_time=total_time,
            model=model,
            controller=controller,
        )

    metrics = {name: _metrics(history, 0.1) for name, history in histories.items()}
    metrics["tracking_rmse_cost_ratio"] = (
        metrics["rate_constrained"]["position_rmse_m"]
        / metrics["loose_rate_bound"]["position_rmse_m"]
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    constrained = histories["rate_constrained"]
    loose = histories["loose_rate_bound"]
    with (output / "trace.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time_s", "reference_y_m", "constrained_y_m", "loose_y_m",
                         "constrained_steer_rad", "loose_steer_rad"))
        writer.writerows(zip(constrained["t"], constrained["ref_y"], constrained["y"],
                             loose["y"], constrained["steer"], loose["steer"]))
    _plot(histories, output / "rate_constraint_study.png")
    return metrics


def _plot(histories, path):
    constrained = histories["rate_constrained"]
    loose = histories["loose_rate_bound"]
    t = np.asarray(constrained["t"])
    constrained_steer = np.asarray(constrained["steer"])
    loose_steer = np.asarray(loose["steer"])
    figure, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    axes[0].plot(t, constrained["ref_y"], "k--", label="reference")
    axes[0].plot(t, constrained["y"], label="rate constrained")
    axes[0].plot(t, loose["y"], label="loose rate bound")
    axes[0].set_ylabel("lateral position [m]")
    axes[0].legend(frameon=False, ncol=3)
    axes[1].plot(t, constrained_steer, label="rate constrained")
    axes[1].plot(t, loose_steer, label="loose rate bound", alpha=0.8)
    axes[1].set_ylabel("steering [rad]")
    axes[1].legend(frameon=False)
    axes[2].plot(t, np.diff(np.r_[0.0, constrained_steer]) / 0.1,
                 label="rate constrained")
    axes[2].plot(t, np.diff(np.r_[0.0, loose_steer]) / 0.1,
                 label="loose rate bound", alpha=0.8)
    axes[2].axhline(0.8, color="k", linestyle="--", linewidth=0.9)
    axes[2].axhline(-0.8, color="k", linestyle="--", linewidth=0.9,
                    label="hard limit")
    axes[2].set_ylabel("steering rate [rad/s]")
    axes[2].set_xlabel("time [s]")
    axes[2].legend(frameon=False, ncol=3)
    for axis in axes:
        axis.grid(True, alpha=0.25)
    figure.suptitle("Emergency avoidance: tracking vs actuator feasibility")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/rate-constraint-study")
    parser.add_argument("--total-time", type=float, default=6.0)
    parser.add_argument("--horizon", type=int, default=12)
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.output, arguments.total_time, arguments.horizon), indent=2))
