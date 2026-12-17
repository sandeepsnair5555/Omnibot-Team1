"""Show the arena, a plan and the robots, to scale.

    python show_arena.py                     # the empty arena
    python show_arena.py plans/line.json     # with a plan
    python show_arena.py --video             # mp4 of the newest run (needs: pip install imageio-ffmpeg)
    python show_arena.py --video runs/20261217-085302-sim.csv

run_tracking.py --show opens this window and updates it live.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from arena import load_calibration
from omnibot_lab import pose_log_path
from plot_live import read_poses
from tracking import Settings
from trajectory import load_customers, load_plan, slow_down
from workspace import DRIVE, FLOOR, MARGIN, ROBOT_RADIUS

COLORS = ("tab:blue", "tab:orange", "tab:green")  # as in simulate.py
NO_GO = Settings().min_distance
LONG, AHEAD = 150.0, 20.0  # s, of plans longer than LONG only the next and last AHEAD seconds are drawn
STATUS = Path(__file__).with_name("runs") / "status.json"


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
    times = [end - 0.1 * k for k in range(int(10 * min(end, AHEAD)) + 1)]
    # The planned moment that fits the present position best; the latest one if it stands still.
    best = min(times, key=lambda t: round(math.dist(path.sample(t)[0], now["position"]), 2), default=0.0)
    late = now["t"] - best if now["t"] < path.duration or error > 0.05 else 0.0
    return f"{100 * error:.0f} cm from the plan, " + (f"{late:.1f} s late" if error > 0.05 else "on time")


def served(path, customer):
    """When the planned stop at a customer ends."""
    stops = [b[0] for a, b in zip(path.points, path.points[1:]) if a[1:] == b[1:] == tuple(customer)]
    return min(stops, default=math.inf)


def draw_arena(ax, starts, customers, done=()):
    """Floor to scale with a 0.1 m grid, depots and customers, in the style of simulate.py."""
    from matplotlib.patches import Rectangle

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
    from matplotlib.patches import Circle

    disc = ax.add_patch(Circle(place, ROBOT_RADIUS, facecolor=color, lw=0, alpha=0.65, zorder=4))
    return disc, ax.text(*place, f"{port % 100}\n{2 * ROBOT_RADIUS:.2f} m", color="white", weight="bold",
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


def draw(ax, plan, tracks, customers=None, title="Arena", status=None, fast=1.0):
    customers = {port: [tuple(c) for c in places] for port, places in (customers or {}).items()}
    status = status or {}
    ax.clear()
    done = {(port, c) for port in plan if port in status and status[port]["phase"] != "start"
            for c in customers.get(port, []) if served(plan[port], c) <= status[port]["t"]}
    draw_arena(ax, {port: path.points[0][1:] for port, path in plan.items()}, customers, done)

    places, errors = [], []
    for i, port in enumerate(sorted(plan.keys() | tracks.keys())):
        color, now = COLORS[i % len(COLORS)], status.get(port)
        if port in plan:
            path, t = plan[port], now["t"] if now else 0.0
            begin, end = (0.0, path.duration) if path.duration < LONG or not now else (t, t + AHEAD)
            ahead = [path.sample(begin)[0], *(p[1:] for p in path.points if begin < p[0] <= end)]
            ax.plot(*zip(*ahead), "--", color=color, lw=1.5, alpha=0.5)
        if tracks.get(port):
            newest = tracks[port][-1][0]
            long = port in plan and plan[port].duration >= LONG
            _, xs, ys, _ = zip(*(s for s in tracks[port] if not long or s[0] > newest - AHEAD / fast))
            ax.plot(xs, ys, color=color, lw=2)
            place = xs[-1], ys[-1]
        elif port in plan:
            place = plan[port].sample(0)[0]
        else:
            continue
        if now:
            place = now["position"]
            errors.append(math.dist(place, now["target"]))
            if errors[-1] > 0.02:
                ax.plot(*zip(place, now["target"]), color="red", lw=3, zorder=9)
                ax.plot(*now["target"], "x", color="red", ms=8, mew=2, zorder=9)
        add_robot(ax, port, place, color)
        places.append(place)
        if now and port in plan:
            mine = customers.get(port, [])
            count = f"{sum((port, c) in done for c in mine)} of {len(mine)} customers done\n" if mine else ""
            ax.annotate(f"Robot {port % 100}: {count}{behind(plan[port], now)}", (0.02 + 0.34 * i, -0.085),
                        xycoords="axes fraction", color=color, fontsize=12, weight="bold", va="top", annotation_clip=False)
    if places:
        write_info(info_box(ax), places, max(errors, default=None))
    if status:
        title += f"    Time: {max(s['t'] for s in status.values()):.0f} / {max(p.duration for p in plan.values()):.0f} s"
    ax.set_title(title, fontsize=12)


def save_video(log, speed=3.0, fps=20):
    """Replay a log of run_tracking.py, simulated or real, as an mp4 next to it. Looks like simulate.py."""
    import imageio_ffmpeg
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    with open(log, encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["phase"] == "track"]
    runs = {}
    for row in rows:
        runs.setdefault(int(row["port"]), []).append([float(row[k]) for k in ("t", "x_est", "y_est", "x_ref", "y_ref")])
    customers, end = load_customers(Path(log).with_suffix(".json")), max(run[-1][0] for run in runs.values())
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan", nargs="?")
    parser.add_argument("--port", type=int)
    parser.add_argument("--hardware", action="store_true")
    parser.add_argument("--since", type=float, default=math.inf, help=argparse.SUPPRESS)
    parser.add_argument("--plan-speed", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--fast", type=float, default=1.0, help=argparse.SUPPRESS)
    parser.add_argument("--save", metavar="PNG", help="save a picture instead of opening a window")
    parser.add_argument("--video", nargs="?", const="newest", metavar="LOG", help="make an mp4 of a run")
    args = parser.parse_args()
    if args.video:
        logs = sorted(Path("runs").glob("*-sim.csv")) + sorted(Path("runs").glob("*-real.csv"))
        if args.video == "newest" and not logs:
            parser.error("no runs yet")
        save_video(max(logs, key=lambda p: p.name) if args.video == "newest" else Path(args.video))
        return
    customers = load_customers(args.plan) if args.plan else {}
    plan = load_plan(args.plan, args.port) if args.plan else {}
    if plan and args.plan_speed:  # the same slowing down as in run_tracking.py
        plan, _ = slow_down(plan, args.plan_speed)
    log = pose_log_path(not args.hardware, load_calibration())

    def tracks():  # ignore samples from earlier runs
        found = {port: [s for s in samples if s[0] >= args.since] for port, samples in read_poses(log).items()}
        return {port: samples for port, samples in found.items() if samples}

    title = "Arena" if math.isinf(args.since) else "REAL ROBOTS" if args.hardware else f"SIMULATION, {args.fast:g}x speed"
    if plan and not math.isinf(args.since):
        title += "    solid = driven, dashed = plan, red cross = should be here now\n"

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, ax = plt.subplots(figsize=(12, 9))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.93)
    fig.canvas.manager.set_window_title("Omnibot arena")
    draw(ax, plan, tracks(), customers, title, read_status(args.since), args.fast)
    if args.save:
        fig.savefig(args.save, dpi=120)
        return
    animation = FuncAnimation(fig, lambda _: draw(ax, plan, tracks(), customers, title, read_status(args.since), args.fast),
                              interval=200, cache_frame_data=False)
    plt.show()
    del animation


if __name__ == "__main__":
    main()
