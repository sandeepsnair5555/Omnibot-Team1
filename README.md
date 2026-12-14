# Omnibot multi-agent lab

Starter code for controlling several omnibots, with a planar simulator, arena calibration, and a live pose plot.

Install the dependencies listed in `requirements.txt`:

```sh
python -m pip install -r requirements.txt
```

Run `python student.py` to try the controller in simulation. Run `python plot_live.py` in a second terminal to view the poses. Simulation is enabled by default.

For hardware use, set `SIMULATE = False` in `student.py` and use your assigned robot ports. Hardware use requires access to the department's omnibot network and client. Review the commands in `student.py` before running them on physical robots.

Calibration is optional. Run `python calibrate_arena.py --port YOUR_PORT` to create `arena_calibration.json` for your workspace. The file is ignored by Git because its tracker coordinates are specific to the lab setup.

No license has been assigned. The source is publicly readable and downloadable, but reuse requires permission from the copyright holder(s).
