"""Run python plot_live.py beside student.py (requires Matplotlib).

Leave the window open when switching student.py from simulation to hardware.
The plot shows the latest recorded run of each mode in the same arena axes.
Run calibrate_arena.py and restart this plot to show the measured workspace.
"""

import csv
import math
import time
from collections import defaultdict

from arena import load_calibration
from omnibot_lab import pose_log_path

# Arena dimensions in metres before calibration.
X_MAX = 2.4
Y_MAX = 2.4


def read_poses(path):
    """Read recorded (receipt time, x, y, yaw) samples grouped by port."""
    tracks = defaultdict(list)
    try:
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                try:
                    port = int(row["port"])
                    sample = tuple(float(row[key]) for key in ("received_at", "x", "y", "yaw"))
                except (KeyError, TypeError, ValueError):
                    continue
                if all(map(math.isfinite, sample)):
                    tracks[port].append(sample)
    except FileNotFoundError:
        pass
    return tracks


def draw(ax, simulation, hardware, now, calibration=None):
    ax.clear()
    ax.set(xlabel="Arena x [m]", ylabel="Arena y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    if calibration is None:
        ax.set(xlim=(0, X_MAX), ylim=(0, Y_MAX))
    else:
        xs, ys = zip(*calibration.outline, calibration.outline[0])
        padding = 0.05 * max(max(xs) - min(xs), max(ys) - min(ys))
        ax.set(xlim=(min(xs) - padding, max(xs) + padding),
               ylim=(min(ys) - padding, max(ys) + padding))
        ax.plot(xs, ys, color="0.35", linewidth=1, marker=".", zorder=1)
        ax.annotate("(0, 0)", xy=(0, 0), xytext=(5, 5), textcoords="offset points")

    ports = sorted(simulation.keys() | hardware.keys())
    colors = {port: f"C{i % 10}" for i, port in enumerate(ports)}
    for mode, tracks, line_style, marker in (
        ("Hardware", hardware, "-", "s"),
        ("Simulation", simulation, "--", "o"),
    ):
        for port, samples in sorted(tracks.items()):
            _, xs, ys, yaws = zip(*samples)
            x, y, yaw = xs[-1], ys[-1], yaws[-1]
            color = colors[port]
            ax.plot(xs, ys, line_style, color=color, marker=marker, markevery=[-1],
                    markerfacecolor="white" if mode == "Simulation" else color,
                    label=f"{port} · {mode.lower()}")
            head = (x + 0.12 * math.cos(yaw), y + 0.12 * math.sin(yaw))
            ax.annotate("", xy=head, xytext=(x, y),
                        arrowprops={"arrowstyle": "->", "color": color, "linestyle": line_style})

    def status(mode, tracks):
        if not tracks:
            return f"{mode} waiting"
        last_received = max(samples[-1][0] for samples in tracks.values())
        return f"{mode} {max(0.0, now - last_received):.1f} s since receipt"

    ax.set_title(f"{status('Simulation', simulation)}  |  {status('Hardware', hardware)}")
    if ports:
        ax.legend(loc="best")
    else:
        ax.text(0.5, 0.5, "Run student.py to see robot poses", transform=ax.transAxes,
                ha="center", va="center")


def main():
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.canvas.manager.set_window_title("Omnibot live poses")
    calibration = load_calibration()
    simulation_log = pose_log_path(simulate=True, calibration=calibration)
    hardware_log = pose_log_path(simulate=False, calibration=calibration)

    def refresh(_):
        draw(ax, read_poses(simulation_log), read_poses(hardware_log), time.time(), calibration)

    animation = FuncAnimation(fig, refresh, interval=200, cache_frame_data=False)
    plt.show()
    return animation


if __name__ == "__main__":
    main()
