"""Run with python student.py. Put your algorithm inside the loop.

For a live view, run python plot_live.py in a second terminal.
To set the workspace origin and axes, first run calibrate_arena.py --port YOUR_PORT.
"""

from omnibot_lab import Omnibot, control_loop

SIMULATE = True  # Set False only when you are ready to control the assigned robots.


def main():
    with (
        Omnibot(port=9004, simulate=SIMULATE) as robot_a,
        Omnibot(port=9003, simulate=SIMULATE) as robot_b,
        Omnibot(port=9005, simulate=SIMULATE) as robot_c,
    ):
        for dt in control_loop(period=0.1, duration=100.0):
            # Each robot reports (x, y, yaw) in metres and radians.
            x_a, y_a, yaw_a = robot_a.pose()
            x_b, y_b, yaw_b = robot_b.pose()
            x_c, y_c, yaw_c = robot_c.pose()
            #print(f"A: ({x_a:.2f}, {y_a:.2f})  B: ({x_b:.2f}, {y_b:.2f})   C: ({x_c:.2f}, {y_c:.2f})")

            # Write your algorithm here. dt is time since the last cycle, in seconds.
            # vx and vy default to the arena axes (m/s). yaw_rate is counterclockwise (rad/s).
            # Pass frame="local" to use the robot's own x and y axes.
            robot_a.set_velocity(vx=0.0, vy=0.0, yaw_rate=0.5)
            robot_b.set_velocity(vx=0.2, vy=0.1, yaw_rate=0.5, frame="local")
            robot_c.set_velocity(vx=0., vy=0.0, yaw_rate=0.5)
            # For position control, replace a velocity line with e.g.
            # robot_b.move_toward(x=1.0, y=1.0)


if __name__ == "__main__":
    main()
