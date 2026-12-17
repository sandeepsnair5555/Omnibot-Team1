"""Show how well a run was tracked: path to scale, and position error over time.

    python plot_results.py                  # newest log in runs/
    python plot_results.py --compare        # newest simulation against the newest real run
    python plot_results.py --compare runs/A-sim.csv runs/B-real.csv
"""

import argparse
import csv
import math
from pathlib import Path

from show_arena import COLORS, NO_GO, add_robot, draw_arena
from trajectory import load_customers
from workspace import ROBOT_RADIUS

INK, MUTED = "#191919", "#666666"


def load(path):
    with open(path, encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["phase"] == "track"]
    return [{key: float(value) for key, value in row.items() if key not in ("phase", "task")} for row in rows]


def draw_paths(ax, rows, log):
    """Arena to scale with the planned and driven paths. The robots stand where they ended."""
    plan, ports = Path(log).with_suffix(".json"), sorted({int(r["port"]) for r in rows})
    runs = {port: of(rows, port) for port in ports}
    draw_arena(ax, {port: (run[0]["x_ref"], run[0]["y_ref"]) for port, run in runs.items()},
               load_customers(plan) if plan.exists() else {})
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
        raise ValueError("the two runs did not use the same plan. Run both again with the same plan file.")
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


def newest(kind):
    logs = sorted(Path("runs").glob(f"*-{kind}.csv"))
    if not logs:
        raise ValueError(f"no {kind} run in runs/ yet")
    return logs[-1]


def draw(fig, rows, title, log):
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
    fig.suptitle(title, fontsize=11, color=INK)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", nargs="?")
    parser.add_argument("--title")
    parser.add_argument("--save", metavar="PNG")
    parser.add_argument("--compare", nargs="*", metavar="LOG", help="a simulated and a real log (default: the newest)")
    args = parser.parse_args()
    if args.compare is not None:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(14, 8), constrained_layout=True)
        fig.canvas.manager.set_window_title("Simulation against reality")
        try:
            logs = args.compare or [newest("sim"), newest("real")]
            if len(logs) != 2:
                raise ValueError("--compare needs two logs, or none for the newest")
            print("comparing", *logs)
            compare(fig, [load(log) for log in logs], logs)
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        fig.savefig(args.save, dpi=150) if args.save else plt.show()
        return
    log = args.log or max(Path("runs").glob("*.csv"), default=None)
    if log is None:
        parser.error("no logs in runs/")
    rows = load(log)
    if not rows:
        parser.error(f"{log}: the plan never started")

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15, 7), constrained_layout=True)
    fig.canvas.manager.set_window_title("Omnibot tracking result")
    draw(fig, rows, args.title or Path(log).stem, log)
    if args.save:
        fig.savefig(args.save, dpi=120)
    else:
        plt.show()


if __name__ == "__main__":
    main()
