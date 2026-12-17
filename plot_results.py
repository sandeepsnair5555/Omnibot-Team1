"""Everything to look at: the comparison, single runs, the live window and videos.

    python plot_results.py                          # newest simulation against the newest real run
    python plot_results.py runs/A-sim.csv runs/B-real.csv     # compare these two
    python plot_results.py runs/B-real.csv          # one run
    python plot_results.py --video                  # mp4 of the newest run (pip install imageio-ffmpeg)

run_tracking.py opens the live window and the plot of a finished run by itself.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from arena import load_calibration
from omnibot_lab import pose_log_path
from plot_live import read_poses
from run_tracking import DRIVE, FLOOR, MARGIN, PLAN, ROBOT_RADIUS, RUNS, SIMULATION_SPEED, STATUS, Settings, load_plan

COLORS = ("tab:red", "tab:green", "#e0ac00")  # robots 3, 4, 5: red, green, yellow
INK = "#191919"
NO_GO = Settings().min_distance
LATEST = 20.0  # s, the largest delay shown


# ----------------------------------------------------------------------------
# Drawing the arena
# ----------------------------------------------------------------------------

def draw_arena(ax, starts, customers, done=()):
    """Floor to scale with a 0.1 m grid, depots and customers, in the style of simulate.py."""
    ax.set(xlim=(-MARGIN, FLOOR[0] - MARGIN), ylim=(-MARGIN, FLOOR[1] - MARGIN), aspect="equal", xlabel="x [m]", ylabel="y [m]")
    ax.set_xticks([x / 10 for x in range(-3, 28)], minor=True)
    ax.set_yticks([y / 10 for y in range(-3, 18)], minor=True)
    ax.grid(which="minor", alpha=0.15)
    ax.grid(which="major", alpha=0.3)
    ax.set_axisbelow(True)
    ax.add_patch(Rectangle((0, 0), *DRIVE, fill=False, edgecolor="0.6", ls=":", lw=1.2))
    low, (right, top) = -MARGIN + 0.05, (FLOOR[0] - MARGIN, FLOOR[1] - MARGIN)
    for a, b, size in (((-MARGIN, low), (right, low), FLOOR[0]), ((low, -MARGIN), (low, top), FLOOR[1])):
        ax.annotate("", a, b, arrowprops={"arrowstyle": "<->", "color": "0.35", "shrinkA": 0, "shrinkB": 0})
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, f"{size:.2f} m", ha="center", va="center", color="0.2",
                rotation=0 if a[1] == b[1] else 90, bbox={"facecolor": "white", "lw": 0, "pad": 2})
    number = 1
    for color, (port, start) in zip(COLORS, sorted(starts.items())):
        ax.plot(*start, "s", color=color, ms=10, fillstyle="none", mew=2)
        ax.annotate(f"D{port % 100}", (start[0], start[1] + ROBOT_RADIUS + 0.04), ha="center", va="center", color=color)
        for k, c in enumerate(customers.get(port, [])):  # outline = already visited
            ax.plot(*c, "*", color=color, ms=18, mec=color if (port, c) in done else "black", zorder=6,
                    fillstyle="none" if (port, c) in done else "full")
            ax.annotate(f"C{number} (R{port % 100})", c, (9, -17 if k % 2 else 9), textcoords="offset points",
                        color=color, weight="bold", zorder=7)
            number += 1


def add_robot(ax, port, place, color):
    """A disc of the true size."""
    disc = ax.add_patch(Circle(place, ROBOT_RADIUS, facecolor=color, lw=0, alpha=0.65, zorder=4))
    return disc, ax.text(*place, f"{port % 100}\n{2 * ROBOT_RADIUS:.2f} m", color="black", weight="bold",
                         ha="center", va="center", zorder=5)


def info_box(ax):
    return ax.text(0.985, 0.975, "", transform=ax.transAxes, ha="right", va="top", zorder=8,
                   bbox={"facecolor": "white", "alpha": 0.9})


def write_info(box, places, error=None):
    """Distances between the robots right now, as in simulate.py."""
    gap = min((math.dist(a, b) for i, a in enumerate(places) for b in places[:i]), default=math.inf)
    lines = []
    if len(places) > 1:
        lines += [f"Between closest centres: {gap:.2f} m (required {NO_GO:.2f})",
                  f"Free space between them: {max(0, gap - 2 * ROBOT_RADIUS):.2f} m"]
    if error is not None:
        lines.append(f"Largest distance from plan: {100 * error:.1f} cm")
    if len(places) > 1:
        lines.append(f"Status: {'SAFE' if gap >= NO_GO - 0.005 else 'TOO CLOSE'}")
    box.set_text("\n".join(lines))
    box.set_color("darkgreen" if gap >= NO_GO - 0.005 else "red")


# ----------------------------------------------------------------------------
# Finished runs
# ----------------------------------------------------------------------------

def load(path):
    with open(path, encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["phase"] == "track"]
    return [{key: float(value) for key, value in row.items() if key != "phase"} for row in rows]


def draw_paths(ax, rows, log):
    """Arena to scale with the planned and driven paths. The robots stand where they ended."""
    ports = sorted({int(r["port"]) for r in rows})
    runs = {port: of(rows, port) for port in ports}
    draw_arena(ax, {port: (run[0]["x_ref"], run[0]["y_ref"]) for port, run in runs.items()},
               load_plan(Path(log).with_suffix(".json"))[1])
    for color, (port, run) in zip(COLORS, runs.items()):
        ax.plot([r["x_est"] for r in run], [r["y_est"] for r in run], color=color, lw=2, label=f"robot {port % 100}, driven")
        ax.plot([r["x_ref"] for r in run], [r["y_ref"] for r in run], "--", color=INK, lw=1,
                label="plan" if port == ports[-1] else None)
        add_robot(ax, port, (run[-1]["x_est"], run[-1]["y_est"]), color)


def errors(rows):
    """Distance between plan and smoothed position, in cm."""
    return [100 * math.dist((r["x_est"], r["y_est"]), (r["x_ref"], r["y_ref"])) for r in rows]


def of(rows, port):
    return [row for row in rows if row["port"] == port]


def gaps(rows):
    """(times, distance between the two closest robot centres)"""
    moments = {}
    for r in rows:
        moments.setdefault(r["t"], []).append((r["x_est"], r["y_est"]))
    found = [(t, min(math.dist(a, b) for i, a in enumerate(p) for b in p[:i])) for t, p in moments.items() if len(p) > 1]
    return tuple(zip(*found)) or ((), ())


def same_plan(a, b, ports):
    """Both runs must have asked for the same positions at the same times."""
    for port in ports:
        other = {round(r["t"], 1): (r["x_ref"], r["y_ref"]) for r in of(b, port)}
        for r in of(a, port):
            place = other.get(round(r["t"], 1))
            if place and math.dist(place, (r["x_ref"], r["y_ref"])) > 0.03:
                return False
    return True


def compare(fig, runs, logs):
    """Simulation left, reality right, the same plan in both. Also prints a table."""
    ports = sorted({int(r["port"]) for r in runs[0]})
    if ports != sorted({int(r["port"]) for r in runs[1]}) or not same_plan(*runs, ports):
        raise ValueError("the two runs did not use the same plan. Run both again.")
    axes = fig.subplots(2, 2, height_ratios=(1.7, 1))
    top = 1.1 * max(max(errors(rows)) for rows in runs)
    print(f"{'':22}{'simulation':>14}{'real':>14}")
    for name, log, rows, (ax, ae) in zip(("Simulation", "Real robots"), logs, runs, axes.T):
        draw_paths(ax, rows, log)
        for color, port in zip(COLORS, ports):
            mine = of(rows, port)
            ae.plot([r["t"] for r in mine], errors(mine), color=color, lw=1.5)
        ax.set_title(name, fontsize=12, color=INK)
        ae.set(xlabel="Time [s]", ylabel="Distance from plan [cm]", xlim=(0, None), ylim=(0, max(top, 1)))
        ae.grid(axis="y", color="#e6e6e6")
        for axis in (ax, ae):
            axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    for port in ports:
        e = [errors(of(rows, port)) for rows in runs]
        print(f"robot {port % 100}: mean error (RMS)" + "".join(f"{math.sqrt(sum(v * v for v in x) / len(x)):11.1f} cm" for x in e))
        print(f"robot {port % 100}: largest error   " + "".join(f"{max(x):11.1f} cm" for x in e))
    if len(ports) > 1:
        print("closest two robots     " + "".join(f"{min(gaps(rows)[1]):11.2f} m " for rows in runs))


def newest(*kinds):
    logs = [log for kind in kinds for log in RUNS.glob(f"*-{kind}.csv")]
    if not logs:
        raise ValueError(f"no {' or '.join(kinds)} run in runs/ yet")
    return max(logs, key=lambda log: log.name)


def draw_run(fig, rows, log):
    """Left the arena, right the error and the distance between the robots over time."""
    ports = sorted({int(r["port"]) for r in rows})
    grid = fig.add_gridspec(2, 2, width_ratios=(1.75, 1))
    ax, ae = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1])
    draw_paths(ax, rows, log)
    ax.set_title(f"Paths to scale, robots are {2 * ROBOT_RADIUS:.2f} m wide", fontsize=11, color=INK)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower left", ncol=4, frameon=False)
    for color, port in zip(COLORS, ports):
        mine = of(rows, port)
        e = errors(mine)
        ae.plot([r["t"] for r in mine], e, color=color, lw=1.5,
                label=f"robot {port % 100}: mean (RMS) {math.sqrt(sum(v * v for v in e) / len(e)):.1f}, max {max(e):.1f} cm")
    ae.set(xlabel="Time [s]", ylabel="Distance from plan [cm]", xlim=(0, None), ylim=(0, max(5, 1.6 * max(errors(rows)))))
    ae.set_title("Tracking error", fontsize=11, color=INK)
    ae.legend(loc="upper right", fontsize=9)
    panels = [ae]
    if len(ports) > 1:
        ag = fig.add_subplot(grid[1, 1])
        times, distance = gaps(rows)
        ag.plot(times, distance, color=INK, lw=1.5)
        for y, text in ((2 * ROBOT_RADIUS, "touching"), (NO_GO, "no-go")):
            ag.axhline(y, color="tab:red", lw=1, ls="--" if text == "no-go" else "-")
            ag.annotate(f"{text} {y:.2f} m", (1, y), (-3, 2), xycoords=("axes fraction", "data"), textcoords="offset points",
                        ha="right", color="tab:red", fontsize=9)
        ag.set(xlabel="Time [s]", ylabel="Between closest centres [m]", xlim=(0, None), ylim=(0.2, None))
        ag.set_title(f"Distance between robots, smallest {min(distance):.2f} m", fontsize=11, color=INK)
        panels.append(ag)
    for axis in panels:
        axis.grid(axis="y", color="#e6e6e6")
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(Path(log).stem, fontsize=11, color=INK)


def save_video(log, speed=3.0, fps=20):
    """Replay a log of run_tracking.py, simulated or real, as an mp4 next to it. Looks like simulate.py."""
    import imageio_ffmpeg
    from matplotlib.animation import FFMpegWriter

    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    with open(log, encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["phase"] == "track"]
    runs = {}
    for row in rows:
        runs.setdefault(int(row["port"]), []).append([float(row[k]) for k in ("t", "x_est", "y_est", "x_ref", "y_ref")])
    customers, end = load_plan(Path(log).with_suffix(".json"))[1], max(run[-1][0] for run in runs.values())
    kind = "Real robots" if log.stem.endswith("real") else "Simulation"

    fig, ax = plt.subplots(figsize=(12, 8.6))
    draw_arena(ax, {port: run[0][3:] for port, run in runs.items()}, customers)
    shown = {}
    for color, (port, run) in zip(COLORS, sorted(runs.items())):
        ax.plot([r[3] for r in run], [r[4] for r in run], "--", color=color, alpha=0.4)
        shown[port] = *add_robot(ax, port, run[0][1:3], color), ax.plot([], [], color=color, lw=2, label=f"Robot {port % 100}")[0]
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(runs))
    box = info_box(ax)

    video = Path(log).with_suffix(".mp4")
    writer = FFMpegWriter(fps=fps, bitrate=2500)
    with writer.saving(fig, str(video), dpi=110):
        for k in range(int(end * fps / speed) + fps):  # the last second stands still
            t, places, errors = min(end, k * speed / fps), [], []
            for port, run in runs.items():
                seen = [r for r in run if r[0] <= t] or run[:1]
                disc, text, trail = shown[port]
                _, x, y, x_ref, y_ref = seen[-1]
                disc.center = x, y
                text.set_position((x, y))
                trail.set_data([r[1] for r in seen], [r[2] for r in seen])
                places.append((x, y))
                errors.append(math.dist((x, y), (x_ref, y_ref)))
            write_info(box, places, max(errors))
            ax.set_title(f"{kind}, {speed:g}x speed    Time: {t:.1f} / {end:.1f} s")
            writer.grab_frame()
    plt.close(fig)
    print("saved", video)


# ----------------------------------------------------------------------------
# Live window of run_tracking.py
# ----------------------------------------------------------------------------

def read_status(since, last={}):
    """Plan, lag and activity per robot, written by run_tracking.py. Keeps the last good reading."""
    try:
        if STATUS.stat().st_mtime >= since:
            new = {int(port): s for port, s in json.loads(STATUS.read_text(encoding="utf-8")).items()}
            last.update(new)
    except (OSError, ValueError):
        pass  # not there yet, or being written right now
    return last


def behind(path, now):
    """How far a robot is from its timed plan, in centimetres and in seconds."""
    if now["phase"] == "start":
        return "driving to its start"
    error = math.dist(now["position"], now["target"])
    end = min(now["t"], path.duration)
    times = [end - 0.1 * k for k in range(int(10 * min(end, LATEST)) + 1)]
    # The planned moment that fits the present position best; the latest one if it stands still.
    best = min(times, key=lambda t: round(math.dist(path.sample(t)[0], now["position"]), 2), default=0.0)
    late = now["t"] - best if now["t"] < path.duration or error > 0.05 else 0.0
    return f"{100 * error:.0f} cm from the plan, " + (f"{late:.1f} s late" if error > 0.05 else "on time")


def served(path, customer):
    """When the planned stop at a customer ends."""
    stops = [b[0] for a, b in zip(path.points, path.points[1:]) if a[1:] == b[1:] == tuple(customer)]
    return min(stops, default=math.inf)


def draw_live(ax, plan, tracks, customers, status, title):
    ax.clear()
    done = {(port, c) for port in plan if port in status and status[port]["phase"] != "start"
            for c in customers.get(port, []) if served(plan[port], c) <= status[port]["t"]}
    draw_arena(ax, {port: path.points[0][1:] for port, path in plan.items()}, customers, done)

    places, errors = [], []
    for i, (port, path) in enumerate(sorted(plan.items())):
        color, now = COLORS[i], status.get(port)
        ax.plot(*zip(*(p[1:] for p in path.points)), "--", color=color, lw=1.5, alpha=0.5)
        place = path.sample(0)[0]
        if tracks.get(port):
            _, xs, ys, _ = zip(*tracks[port])
            ax.plot(xs, ys, color=color, lw=2)
            place = xs[-1], ys[-1]
        if now:
            place = now["position"]
            errors.append(math.dist(place, now["target"]))
            if errors[-1] > 0.02:
                ax.plot(*zip(place, now["target"]), color="black", lw=3, zorder=9)
                ax.plot(*now["target"], "x", color="black", ms=8, mew=2, zorder=9)
        add_robot(ax, port, place, color)
        places.append(place)
        if now:
            mine = customers.get(port, [])
            count = f"{sum((port, c) in done for c in mine)} of {len(mine)} customers done\n" if mine else ""
            ax.annotate(f"Robot {port % 100}: {count}{behind(path, now)}", (0.02 + 0.34 * i, -0.085),
                        xycoords="axes fraction", color=color, fontsize=12, weight="bold", va="top", annotation_clip=False)
    write_info(info_box(ax), places, max(errors, default=None))
    if status:
        title += f"    Time: {max(s['t'] for s in status.values()):.0f} / {max(p.duration for p in plan.values()):.0f} s"
    ax.set_title(title, fontsize=12)


def live(since, kind):
    from matplotlib.animation import FuncAnimation

    plan, customers = load_plan(PLAN)
    log = pose_log_path(kind == "sim", load_calibration())
    title = ("REAL ROBOTS" if kind == "real" else f"SIMULATION, {SIMULATION_SPEED:g}x speed") + (
        "    solid = driven, dashed = plan, black cross = should be here now\n")
    fig, ax = plt.subplots(figsize=(12, 9))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.93)
    fig.canvas.manager.set_window_title("Omnibot arena")

    def update(_):
        # Only samples of this run: the pose log also holds earlier ones.
        tracks = {port: [s for s in samples if s[0] >= since] for port, samples in read_poses(log).items()}
        draw_live(ax, plan, tracks, customers, read_status(since), title)
    animation = FuncAnimation(fig, update, interval=200, cache_frame_data=False)
    plt.show()
    del animation


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="*", help="none: compare the newest; one: show it; two: compare them")
    parser.add_argument("--video", action="store_true", help="make an mp4 of a run (default: the newest)")
    parser.add_argument("--save", metavar="FILE", help="save the plot (png or pdf) instead of showing it")
    parser.add_argument("--live", nargs=2, help=argparse.SUPPRESS)  # used by run_tracking.py
    args = parser.parse_args()
    try:
        if args.live:
            live(float(args.live[0]), args.live[1])
            return
        if args.video:
            save_video(Path(args.logs[0]) if args.logs else newest("sim", "real"))
            return
        logs = args.logs or [newest("sim"), newest("real")]
        if len(logs) > 2:
            raise ValueError("give at most two logs")
        runs = [load(log) for log in logs]
        if not all(runs):
            raise ValueError("the plan never started in this run")
        fig = plt.figure(figsize=(15, 7) if len(logs) == 1 else (14, 8), constrained_layout=True)
        if len(logs) == 1:
            draw_run(fig, runs[0], logs[0])
        else:
            print("comparing", *(Path(log).name for log in logs))
            compare(fig, runs, logs)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    fig.savefig(args.save, dpi=150) if args.save else plt.show()


if __name__ == "__main__":
    main()
