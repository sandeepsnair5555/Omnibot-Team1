"""Smooth a time-stamped A* path (x, y, t) into reference positions and velocities."""

import casadi as ca
import matplotlib.pyplot as plt
import numpy as np

DT = 0.1  # control_loop period in seconds


def smooth(astar, stops=(), v_max=0.16, tube=0.005, w_tube=100.0):
    """Return reference positions p (N+1, 2) and velocities v (N, 2), one per DT.

    astar holds rows (x, y, t) in metres and seconds. The robot starts and stops
    at rest, keeps |v| <= v_max, and trades distance to the A* path against
    acceleration. The tube around the A* position is soft: leaving it costs
    w_tube per metre and step, so it holds wherever it can and gives way only
    where the A* path is too fast to follow.

    stops lists (x, y) points on the A* path in visiting order, such as customers.
    The robot reaches each one exactly when A* first gets there and pauses for one DT.
    """
    x, y, t_astar = np.asarray(astar, dtype=float).T
    n = int(np.ceil(t_astar[-1] / DT))
    t = DT * np.arange(n + 1)
    r = ca.DM(np.array([np.interp(t, t_astar, x), np.interp(t, t_astar, y)]))  # A* position at each step

    opti = ca.Opti()
    p = opti.variable(2, n + 1)
    v = opti.variable(2, n)
    s = opti.variable(2 * (n + 1))  # how far each position is outside the tube, per axis
    rest = ca.DM.zeros(2, 1)
    v_ext = ca.horzcat(rest, v, rest)  # at rest before the start and after the end
    a = (v_ext[:, 1:] - v_ext[:, :-1]) / DT

    opti.minimize(ca.sumsqr(p - r) + ca.sumsqr(a) + w_tube * ca.sum1(s))
    opti.subject_to(p[:, 0] == r[:, 0])
    opti.subject_to(p[:, 1:] == p[:, :-1] + DT * v)
    opti.subject_to(p[:, -1] == r[:, -1])
    opti.subject_to(ca.sum1(v**2) <= v_max**2)
    offset = ca.vec(p - r) 
    opti.subject_to(offset - s <= tube)  # |offset| <= tube + s
    opti.subject_to(offset + s >= -tube)
    opti.subject_to(s >= 0)
    row = 0
    for sx, sy in stops:
        row += np.flatnonzero(np.isclose(x[row:], sx) & np.isclose(y[row:], sy))[0]  # next A* visit
        k = int(round(t_astar[row] / DT))
        opti.subject_to(p[:, k] == ca.DM([sx, sy]))  # exactly at the stop
        opti.subject_to(v[:, min(k, n - 1)] == 0)  # and at rest there for one period
    opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes"})
    solution = opti.solve()
    return solution.value(p).T, solution.value(v).T


def reference(p, v, t):
    """Return the reference position and velocity at time t, in seconds on the A* clock."""
    k = int(t / DT)
    if k >= len(v):
        return p[-1], np.zeros(2)
    return p[k] + (t - k * DT) * v[k], v[k]


def plot(paths, plans):
    """Show each A* path with its smoothed reference, and the reference speeds.

    paths holds the A* rows of each robot, and plans the (p, v) that smooth returns for each.
    """
    fig, (path_ax, speed_ax) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    colors = ("#2a78d6", "#eb6834", "#1baf7a")
    for name, color, path, (p, v) in zip(("robot_a", "robot_b", "robot_c"), colors, paths, plans):
        path = np.array(path)
        path_ax.plot(path[:, 0], path[:, 1], "o--", color="#898781", lw=1, ms=3)
        path_ax.plot(p[:, 0], p[:, 1], color=color, lw=1.8, label=name)
        speed_ax.stairs(np.linalg.norm(v, axis=1), DT * np.arange(len(p)), color=color, lw=1.8)
        path_speed = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1) / np.diff(path[:, 2])
        speed_ax.stairs(path_speed, path[:, 2], color=color, lw=1, ls="--")
    path_ax.set(title="A* path (dashed) and smoothed reference", xlabel="x [m]", ylabel="y [m]", aspect="equal")
    speed_ax.set(title="Speed: smoothed reference (solid) and A* (dashed)", xlabel="Time [s]", ylabel="Speed [m/s]")
    for ax in (path_ax, speed_ax):
        ax.grid(alpha=0.3)
    fig.legend(loc="outside right upper")
    plt.show()
