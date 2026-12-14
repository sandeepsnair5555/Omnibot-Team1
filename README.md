# Omnibot multi-agent lab

Starter code for controlling several omnibots from one Python program, with a planar simulator, arena calibration, and a live pose plot.

## Requirements

- Python 3.10 or newer
- Matplotlib for the live plot
- Access to the department's omnibot network and the `omnibot` client package for hardware use

## Install

From this directory, create and activate a virtual environment, then install the public Python dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Try the simulator

The starter configuration uses simulation by default, so it does not connect to or move physical robots:

```sh
python student.py
```

In a second terminal with the same environment activated, start the live plot:

```sh
python plot_live.py
```

Press **Ctrl+C** once to stop the controller and let it finish cleanup.

## Use the robots

Hardware use is for authorized users on the department network. Install the department client using its [installation instructions](https://gitlab.control.lth.se/processes/omnibot/omnibot.py), edit the ports in `student.py` for your assignment, and set `SIMULATE = False`. Review the controller commands before running: this code sends wheel commands to physical robots. Press **Ctrl+C** once to request a stop; confirm the robots have stopped before approaching them.

## Calibration

Calibration is optional. It writes local tracker coordinates to `arena_calibration.json`, which is intentionally excluded from Git. With the robot assigned to you, run:

```sh
python calibrate_arena.py --port YOUR_PORT
```

Follow the prompts to mark the four arena corners counterclockwise, then restart the controller and plot. The generated calibration file is specific to the lab setup and should not be shared publicly.

## Files

- `student.py`: student controller loop
- `omnibot_lab.py`: robot interface, simulator, and control loop
- `arena.py`: coordinate conversion and calibration loading
- `calibrate_arena.py`: interactive workspace calibration
- `plot_live.py`: live view of simulated or measured poses

## License

No license has been assigned to this repository. The source is publicly readable and downloadable, but copyright remains with its respective owner(s); obtain permission before reusing or redistributing it.
