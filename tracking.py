"""The control law. Pure functions, no robot access, arena frame throughout.

    p = smoothed position
    v = clip(v_plan + KP * (p_plan - p))
    v = the closest velocity to this that respects the no-go distance

The motion plan already avoids collisions. The no-go rule is only a safety net,
for example when another robot gets stuck. It does nothing while all follow the plan.
"""

import math
from dataclasses import dataclass

from omnibot_lab import MAX_SPEED
from workspace import keep_inside


@dataclass
class Settings:
    kp: float = 1.0             # 1/s, position error to velocity
    k_yaw: float = 1.0          # 1/s, holds the heading the robot started with
    smoothing: float = 0.2      # share of each new measurement used; 1 = no smoothing
    min_distance: float = 0.40  # m between centres that must never be breached (no-go)
    brake: float = 2.0          # 1/s, closing speed allowed per metre left to the no-go distance
    velocity_gain: float = 1.0  # actual / commanded speed, measured 1.0 on robot 3


def clip(vx, vy, limit=MAX_SPEED):
    """Limit the speed and keep the direction."""
    speed = math.hypot(vx, vy)
    scale = limit / speed if speed > limit else 1.0
    return vx * scale, vy * scale


def estimate(previous, velocity, measurement, dt, smoothing):
    """Predict from the last velocity, then correct partly toward the measurement.

    This removes jitter. It cannot remove a constant offset of the tracker.
    """
    predicted = [p + v * dt for p, v in zip(previous, velocity)]
    return tuple(p + smoothing * (m - p) for p, m in zip(predicted, measurement))


def track(position, reference, reference_velocity, kp):
    """Planned velocity plus a correction proportional to the position error."""
    return clip(*(v + kp * (r - p)
                  for p, r, v in zip(position, reference, reference_velocity)))


def keep_distance(position, velocity, others, settings):
    """Remove any approach that could breach the no-go distance.

    Two robots may close in at most at brake * (distance - min_distance), half
    each. The allowed speed reaches zero at the no-go distance, and inside it
    the robots must separate. Even if a command stays active for 1 / brake
    seconds because the network stalls, the gap cannot close completely.
    """
    vx, vy = velocity
    for _ in range(5):  # repeat, as correcting for one robot may affect another
        for other in others:
            distance = max(math.dist(position, other), 1e-6)
            nx, ny = (position[0] - other[0]) / distance, (position[1] - other[1]) / distance
            allowed = settings.brake * (distance - settings.min_distance) / 2
            excess = -(vx * nx + vy * ny) - allowed
            if excess > 0:
                vx, vy = vx + excess * nx, vy + excess * ny
    return vx, vy


def control(position, reference, reference_velocity, others, settings):
    """Return the desired arena-frame (vx, vy) in m/s."""
    wanted = keep_inside(position, track(position, reference, reference_velocity, settings.kp))
    # The no-go rule comes last, so nothing can overrule it.
    return clip(*keep_distance(position, wanted, others, settings))
