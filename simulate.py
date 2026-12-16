import itertools
import math

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Circle
import imageio_ffmpeg

from problem2 import (
    grid,
    customer_positions,
    start_positions,
    main,
    run_path_planning,
)

from collision import SAFETY_MARGIN


# ==================================================
# 1. Simulation settings
# ==================================================

FPS = 20
PLAYBACK_SPEED = 3.0
OUTPUT_FILE = "multi_robot_simulation.mp4"

MIN_SEPARATION = (
    2 * grid.robot_radius + SAFETY_MARGIN
)

plt.rcParams["animation.ffmpeg_path"] = (
    imageio_ffmpeg.get_ffmpeg_exe()
)


# ==================================================
# 2. Run VRP and prioritized path planning
# ==================================================

robot_positions = main()

trajectories = run_path_planning(robot_positions)

trajectories = {
    robot_id: np.asarray(trajectory)
    for robot_id, trajectory in trajectories.items()
}

duration = max(
    trajectory[-1, 2]
    for trajectory in trajectories.values()
)

print(f"\nMission duration: {duration:.2f} seconds")


# ==================================================
# 3. Continuous trajectory interpolation
# ==================================================

def position_at_time(trajectory, time):

    x = np.interp(
        time,
        trajectory[:, 2],
        trajectory[:, 0],
    )

    y = np.interp(
        time,
        trajectory[:, 2],
        trajectory[:, 1],
    )

    return x, y


# ==================================================
# 4. Set up visualization
# ==================================================

fig, ax = plt.subplots(figsize=(12, 8))

ax.set_xlim(0, grid.width)
ax.set_ylim(0, grid.height)

ax.set_aspect("equal")

ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")

ax.set_xticks(
    np.arange(
        0,
        grid.width + 1e-9,
        grid.resolution,
    ),
    minor=True,
)

ax.set_yticks(
    np.arange(
        0,
        grid.height + 1e-9,
        grid.resolution,
    ),
    minor=True,
)

ax.grid(
    which="minor",
    alpha=0.15,
)

ax.grid(
    which="major",
    alpha=0.3,
)

colors = [
    "tab:blue",
    "tab:orange",
    "tab:green",
]

# --------------------------------------------------
# Draw customers, colored by assigned robot
# --------------------------------------------------

# Build a mapping:
# customer physical position -> (customer label, assigned robot)
customer_assignment = {}

# robot_positions comes from problem2.main()
# For each robot: first point = start depot, last point = return depot,
# everything in between = assigned customers in visit order.
for robot_id, positions in robot_positions.items():
    for pos in positions[1:-1]:
        key = tuple(np.round(pos, 6))
        customer_assignment[key] = robot_id

# Plot each customer individually
for index, (x, y) in enumerate(customer_positions):
    key = tuple(np.round([x, y], 6))

    if key in customer_assignment:
        robot_id = customer_assignment[key]
        color = colors[robot_id]
        label_text = f"C{index + 1} (R{robot_id})"
    else:
        color = "black"
        label_text = f"C{index + 1}"

    ax.scatter(
        x,
        y,
        marker="*",
        s=260,
        color=color,
        edgecolors="black",
        linewidths=1.0,
        zorder=6,
    )

    ax.text(
        x + 0.05,
        y + 0.05,
        label_text,
        fontsize=10,
        color=color,
        weight="bold",
    )


# ==================================================
# 5. Draw robot paths and parking positions
# ==================================================

robot_circles = {}
robot_labels = {}
robot_trails = {}

for index, (robot_id, trajectory) in enumerate(
    trajectories.items()
):

    color = colors[index]

    # Full planned trajectory
    ax.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        linestyle="--",
        color=color,
        alpha=0.4,
        linewidth=1.5,
    )

    # Depot / parking position
    start_x, start_y = trajectory[0, :2]

    ax.scatter(
        start_x,
        start_y,
        marker="s",
        s=100,
        facecolors="none",
        edgecolors=color,
        linewidths=2,
    )

    ax.text(
        start_x + 0.15,
        start_y,
        f"D{robot_id}",
        color=color,
    )

    # Physical robot footprint
    circle = Circle(
        (start_x, start_y),
        radius=grid.robot_radius,
        facecolor=color,
        edgecolor=color,
        alpha=0.65,
        zorder=10,
        label=f"Robot {robot_id}",
    )

    ax.add_patch(circle)

    robot_circles[robot_id] = circle

    robot_labels[robot_id] = ax.text(
        start_x,
        start_y,
        str(robot_id),
        ha="center",
        va="center",
        color="white",
        fontweight="bold",
        zorder=11,
    )

    # Trace of already executed movement
    trail, = ax.plot(
        [],
        [],
        color=color,
        linewidth=2,
    )

    robot_trails[robot_id] = trail


ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.10),
    ncol=4,
)

title = ax.set_title("")

status = ax.text(
    0.98,
    0.98,
    "",
    transform=ax.transAxes,
    ha="right",
    va="top",
    bbox=dict(
        facecolor="white",
        alpha=0.9,
    ),
    zorder=20,
)


# ==================================================
# 6. Update each animation frame
# ==================================================

def update(time):

    current_positions = {}

    for robot_id, trajectory in trajectories.items():

        x, y = position_at_time(
            trajectory,
            time,
        )

        current_positions[robot_id] = np.array([x, y])

        # Move robot footprint
        robot_circles[robot_id].center = (x, y)

        robot_labels[robot_id].set_position((x, y))

        # Update the executed path
        visited = trajectory[
            trajectory[:, 2] <= time
        ]

        trail_x = np.append(visited[:, 0], x)
        trail_y = np.append(visited[:, 1], y)

        robot_trails[robot_id].set_data(
            trail_x,
            trail_y,
        )

    # Calculate minimum instantaneous robot separation
    distances = []

    for a, b in itertools.combinations(
        current_positions.values(),
        2,
    ):
        distances.append(np.linalg.norm(a - b))

    min_distance = min(distances, default=np.inf)

    safe = min_distance >= MIN_SEPARATION - 1e-9

    status.set_text(
        f"Minimum separation: {min_distance:.3f} m\n"
        f"Required: {MIN_SEPARATION:.3f} m\n"
        f"Status: {'SAFE' if safe else 'UNSAFE'}"
    )

    status.set_color(
        "darkgreen" if safe else "red"
    )

    title.set_text(
        "Multi-Robot Prioritized Planning\n"
        f"Time: {time:.1f} / {duration:.1f} s"
    )


# ==================================================
# 7. Generate and save video
# ==================================================

n_frames = max(
    2,
    math.ceil(duration * FPS / PLAYBACK_SPEED) + 1,
)

frame_times = np.linspace(
    0,
    duration,
    n_frames,
)

# Hold the final frame for one second
frame_times = np.append(
    frame_times,
    np.full(FPS, duration),
)

animation = FuncAnimation(
    fig,
    update,
    frames=frame_times,
    interval=1000 / FPS,
    repeat=False,
)

fig.tight_layout()

writer = FFMpegWriter(
    fps=FPS,
    bitrate=2000,
)

print("\nGenerating simulation video...")

animation.save(
    OUTPUT_FILE,
    writer=writer,
    dpi=120,
)

plt.close(fig)

print(f"\nVideo saved to: {OUTPUT_FILE}")