# Omnibot Team 1: deliveries with three robots

Three omnibots deliver to six customers without colliding. The same plan runs in simulation and on the real robots, so the
two can be compared.

1. **Route:** OR-Tools decides in which order each robot visits its customers.
2. **Path:** space-time A* finds paths that keep the robots apart.
3. **Tracking:** the controller makes every robot follow its path on time.

## Setup

Windows, once, in this folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

| What | Command |
|---|---|
| Simulation | `.venv\Scripts\python run_tracking.py` |
| Real robots | `.venv\Scripts\python run_tracking.py --hardware` |
| Compare the newest simulation with the newest real run | `.venv\Scripts\python plot_results.py` |
| Stop at every depot and customer, to tape them on the floor | `.venv\Scripts\python run_tracking.py --mark --hardware` |
| Choose the origin (0, 0), only if the tracking system was moved | `.venv\Scripts\python run_tracking.py --set-depot` |

A live window opens during a run and a result plot opens after it. Logs are saved in `runs/`.

**Before a real run**

1. Make sure that no other team is using the robots. Connecting to a robot stops its wheels.
2. Connect to eduroam.
3. The first time on a computer, run `--set-depot`. The calibration file is not in the repository.
4. Put each robot near its depot, clear the floor and press Enter. The robots drive to their depots, wait 2 s and start.

**Ctrl+C stops all robots.**

## Places

Metres from the depot of robot 3. They are the same in every run (`DEPOTS` and `DELIVERIES` in `run_tracking.py`).

| Robot | Port | Depot (start and end) | First customer | Second customer |
|---|---|---|---|---|
| 3 (red) | 9003 | (0, 0) | (0.7, 0.9) | (1.4, 1.2) |
| 4 (green) | 9004 | (0, 0.6) | (1.0, 0.5) | (2.4, 0.2) |
| 5 (yellow) | 9005 | (0, 1.2) | (2.4, 0.7) | (1.9, 0.7) |

The floor is 3 x 2 m, and (0, 0) is 0.30 m inside its corner.

## Controller

Ten times per second, each robot drives at the planned velocity plus a correction toward the planned position:

    v = v_plan + kp * (p_plan - p),    kp = 1 per second,    at most 0.15 m/s

`p` is predicted from the last command and moved 20 % toward each tracker reading, which smooths out noise.

Safety:

- The plan keeps robot centres at least 0.45 m apart. A robot is assumed to be 0.30 m wide.
- Robots slow down when their centres come close to 0.40 m.
- All robots stop if two centres are closer than 0.32 m, if one robot is more than 0.30 m from its plan, or if a robot or its
  tracking is lost.

## Results

Distance from the plan in one simulation and the four complete real runs of 17 December 2026:

| Robot | RMS, simulation | RMS, real | Largest, simulation | Largest, real |
|---|---|---|---|---|
| 3 | 0.2 cm | 1.1 to 2.9 cm | 0.7 cm | 5.2 to 13.8 cm |
| 4 | 0.2 cm | 1.1 to 2.8 cm | 1.1 cm | 3.0 to 15.8 cm |
| 5 | 0.2 cm | 1.2 to 1.7 cm | 0.9 cm | 3.8 to 9.1 cm |

The closest two robot centres came was 0.49 m in simulation and 0.43 m in reality. Real errors are measured with the robots' own
tracking system.

## Files

| Part | File | Purpose |
|---|---|---|
| **Tracking: start here** | `run_tracking.py` | Plan, controller, safety checks and all run commands |
| | `plot_results.py` | Live window, result plots and comparison |
| Routing | `Problem1.py`, `problem2.py` | Vehicle routing with OR-Tools |
| | `matrix_creator.py`, `position_creator.py`, `position_creator2.py` | Distance matrices and random customers |
| Path planning | `path_planning.py`, `prioritized_planning.py`, `collision.py` | Space-time A* and collision checks |
| | `simulate.py`, `multi_robot_simulation.mp4` | Animation of the planned paths |
| Smoothing | `smoothing.py` | Path smoothing |
| Lab starter code | `omnibot_lab.py`, `arena.py`, `calibrate_arena.py`, `plot_live.py`, `student.py` | Robot connection, arena and example, from the lab |

---

## Original lab README

This text came with the lab's starter code. It describes the lab's example `student.py`, not our project.
To run our project, use the commands under [Run](#run).

Starter code for controlling several omnibots, with a planar simulator, arena calibration, and a live pose plot.

Install the dependencies listed in `requirements.txt`:

```sh
python -m pip install -r requirements.txt
```

Run `python student.py` to try the controller in simulation. Run `python plot_live.py` in a second terminal to view the poses. Simulation is enabled by default.

For hardware use, connect to eduroam, set `SIMULATE = False` in `student.py`, and use your assigned robot ports. Review the commands in `student.py` before running them on physical robots.

Calibration is optional. Run `python calibrate_arena.py --port YOUR_PORT` to create `arena_calibration.json` for your workspace.
