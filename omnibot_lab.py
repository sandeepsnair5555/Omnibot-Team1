"""Omnibot connections, calibration, wheel control, and planar simulation.

Hardware uses the LTH omnibot pip client. Each robot has its own persistent
connection. The inspected client was 5b524b11395f23c587d8e2d5486c4a65fc7835e8
and the server was ca781ee68b3971819b2e287e9a698ce66e22b696.

Staff can enable logging at DEBUG level for cycle timing and pose receipt
times. The server replies with cached pose components without tracking
status. It configures a servo watchdog and sends no zero speeds on TCP EOF.
Verify shared tracking, physical wheel order, and stop behavior in the lab.
"""

import csv
import hashlib
import logging
import math
import signal
import tempfile
import time
from pathlib import Path

from arena import load_calibration, rotate

HOST = "130.235.83.171"

MAX_SPEED = 0.15  # m/s
MAX_YAW_RATE = 0.5  # rad/s
MAX_SERVO = 350  # Dynamixel setpoint units, below the local server cap of 1022.
# The server selects servos[id - 1], so ID 0 also reaches servo 3.
WHEEL_IDS = (1, 2, 3)

STARTUP_REPLY_TIMEOUT = 2.0
REPLY_TIMEOUT = 0.8
SLOW_REPLY_THRESHOLD = 0.2
CONNECT_ATTEMPTS = 3
CONNECT_RETRY_DELAY = 0.5
STOP_ATTEMPTS = 3
STOP_RETRY_DELAY = 0.25
_stop_requested = False

# One log per mode keeps the latest simulation available during a hardware run.
# Store the logs outside the handout, with a separate directory for each copy.
_lab_id = hashlib.sha256(str(Path(__file__).resolve().parent).encode()).hexdigest()[:16]
_pose_directory = Path(tempfile.gettempdir()) / f"omnibot-lab-{_lab_id}"
_written_pose_logs = set()


def pose_log_path(simulate, calibration=None):
    """Return the shared path used by the runner and the plot."""
    mode = "simulation" if simulate else "hardware"
    suffix = f"-{calibration.frame_id}" if calibration is not None else ""
    return _pose_directory / f"{mode}{suffix}.csv"


def _record_pose(port, simulate, pose, received_at, calibration):
    path = pose_log_path(simulate, calibration)
    first_sample = path not in _written_pose_logs
    try:
        path.parent.mkdir(mode=0o700, exist_ok=True)
        with path.open("w" if first_sample else "a", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            if first_sample:
                writer.writerow(("received_at", "port", "x", "y", "yaw"))
            writer.writerow((received_at, port, *pose))
        _written_pose_logs.add(path)
    except OSError as error:
        # A local plotting problem should leave the control loop usable.
        logging.debug("could not write pose log %s: %s", path, error)


def control_loop(period=0.1, duration=3.0):
    """Yield the elapsed seconds between cycle starts, with period on the first."""
    global _stop_requested
    if not (math.isfinite(period) and math.isfinite(duration) and period > 0 and duration > 0):
        raise ValueError("period and duration must be finite and positive")
    stop_at = time.monotonic() + duration
    previous_start = None
    previous_handler = signal.getsignal(signal.SIGINT)

    def request_stop(_signum, _frame):
        global _stop_requested
        _stop_requested = True

    _stop_requested = False
    signal.signal(signal.SIGINT, request_stop)
    try:
        while not _stop_requested and (start := time.monotonic()) < stop_at:
            yield period if previous_start is None else start - previous_start
            if _stop_requested:
                break
            previous_start = start
            finished = time.monotonic()
            logging.debug("cycle_start=%.6f cycle_duration=%.6f", start, finished - start)
            time.sleep(max(0.0, min(start + period, stop_at) - finished))
    finally:
        signal.signal(signal.SIGINT, previous_handler)


class Omnibot:
    """Use as a context manager so the robot stops and closes on exit."""

    def __init__(self, port, simulate=True, use_calibration=True):
        self.port = port
        self.simulate = simulate
        self._use_calibration = use_calibration
        self._client = None
        self._pose = None
        self._velocity = (0.0, 0.0, 0.0)
        self._velocity_frame = "arena"

    def __enter__(self):
        self._calibration = load_calibration() if self._use_calibration else None
        if self.simulate:
            self._pose = (0.5, 0.4 * (self.port % 100), 0.0)
            self._updated_at = time.monotonic()
            return self

        self._pose = None
        self._client = _open_client(self.port)
        try:
            # The server initializes the servos before answering the first request.
            reported = self._client.get_max_speed()
            for wheel_id in WHEEL_IDS:
                self._write_wheel(wheel_id, 0)
            if reported <= 0:
                raise ValueError(f"robot on port {self.port} reported an invalid servo limit")
            self._servo_limit = min(MAX_SERVO, reported, 1022)
        except BaseException:
            self._stop_and_close()
            raise
        return self

    def __exit__(self, *_):
        if self.simulate:
            self._advance_simulation()
            self._velocity = (0.0, 0.0, 0.0)
        else:
            self._stop_and_close()

    def pose(self):
        """Read the robot centre as (x, y, yaw) in the shared arena."""
        if self.simulate:
            self._advance_simulation()
            received_at = time.time()
        else:
            x, y, yaw = self.tracker_pose()
            received_at = time.time()
            logging.debug("port=%d pose_received=%.6f", self.port, time.monotonic())
            if self._calibration is not None:
                x, y = self._calibration.position(x, y)
                yaw = _wrap(yaw - self._calibration.bearing)
            self._pose = (x, y, yaw)
        _record_pose(self.port, self.simulate, self._pose, received_at, self._calibration)
        return self._pose

    def tracker_pose(self):
        """Read the robot centre and heading in the shared tracker frame."""
        if self.simulate:
            raise RuntimeError("tracker poses are only available on hardware")
        return _tracker_pose(self._client.get_state())

    def set_velocity(self, vx, vy, yaw_rate=0.0, *, frame="arena"):
        """Command vx and vy in m/s and a counterclockwise yaw rate in rad/s.

        For arena-frame commands, read pose each cycle to update the heading.
        Use frame="local" to command velocity along the robot's own axes.
        """
        if _stop_requested:
            return
        if frame not in ("arena", "local"):
            raise ValueError("frame must be 'arena' or 'local'")
        vx, vy, yaw_rate = float(vx), float(vy), float(yaw_rate)
        if not all(map(math.isfinite, (vx, vy, yaw_rate))):
            raise ValueError("velocity must contain finite values")
        # Limit the translational speed while keeping its direction.
        size = max(abs(vx), abs(vy))
        if size:
            ux, uy = vx / size, vy / size
            size = min(size, MAX_SPEED / math.hypot(ux, uy))
            vx, vy = size * ux, size * uy
        yaw_rate = max(-MAX_YAW_RATE, min(MAX_YAW_RATE, yaw_rate))
        if self.simulate:
            self._advance_simulation()
            self._velocity = (vx, vy, yaw_rate)
            self._velocity_frame = frame
        else:
            if frame == "arena":
                if self._pose is None:
                    self.pose()
                vx, vy = rotate(vx, vy, -self._pose[2])
            demands = _wheel_setpoints(vx, vy, yaw_rate, self._servo_limit)
            for wheel_id, demand in zip(WHEEL_IDS, demands):
                if _stop_requested:
                    break
                self._write_wheel(wheel_id, demand)

    def move_toward(self, x, y):
        """Send one velocity update toward an arena position in metres."""
        current_x, current_y, _ = self.pose()
        # Proportional position control with a gain of 1 per second.
        self.set_velocity(x - current_x, y - current_y)

    def _advance_simulation(self):
        now = time.monotonic()
        dt = now - self._updated_at
        x, y, yaw = self._pose
        vx, vy, yaw_rate = self._velocity
        turn = dt * yaw_rate
        travel_time = dt
        if self._velocity_frame == "local":
            # Integrate the rotating local velocity over the whole timestep.
            half_turn = turn / 2
            vx, vy = rotate(vx, vy, yaw + half_turn)
            if half_turn:
                travel_time *= math.sin(half_turn) / half_turn
        self._pose = (x + travel_time * vx, y + travel_time * vy, _wrap(yaw + turn))
        self._updated_at = now

    def _write_wheel(self, wheel_id, demand):
        reply = self._client.set_speed(wheel_id, demand)
        if reply != f"Operation w{wheel_id}{demand} successful.":
            raise OSError(f"port {self.port}, wheel {wheel_id}: unexpected acknowledgement {reply!r}")

    def _stop_wheels(self):
        stopped = True
        for wheel_id in WHEEL_IDS:
            try:
                self._write_wheel(wheel_id, 0)
            except Exception as error:
                stopped = False
                logging.error("port %d, wheel %d stop failed: %s", self.port, wheel_id, error)
                if self._client.reply_pending:
                    break
        return stopped

    def _stop_and_close(self):
        client = self._client
        self._client = None
        try:
            for attempt in range(1, STOP_ATTEMPTS + 1):
                if client is not None and client.reply_pending:
                    # A late reply on this stream could be mistaken for a stop acknowledgement.
                    client.__exit__(None, None, None)
                    client = None
                if client is None:
                    try:
                        client = _open_client(self.port)
                    except Exception as error:
                        logging.error("port %d could not reconnect to stop the wheels: %s", self.port, error)
                        if attempt < STOP_ATTEMPTS:
                            time.sleep(STOP_RETRY_DELAY)
                        continue
                self._client = client
                if self._stop_wheels():
                    break
                if client.reply_pending:
                    client.__exit__(None, None, None)
                    client = None
                if attempt < STOP_ATTEMPTS:
                    logging.warning(
                        "port %d: retrying wheel stop (%d/%d)",
                        self.port,
                        attempt + 1,
                        STOP_ATTEMPTS,
                    )
                    time.sleep(STOP_RETRY_DELAY)
            else:
                logging.error("port %d could not confirm all wheel stops after %d attempts", self.port, STOP_ATTEMPTS)
        finally:
            if client is not None:
                client.__exit__(None, None, None)
            self._client = None


def _wrap(angle):
    return (angle + math.pi) % math.tau - math.pi


def _tracker_pose(raw):
    x, y, tracker_yaw = raw  # Crazyflie x and y are metres. Yaw is degrees.
    if not all(map(math.isfinite, raw)):
        raise ValueError("tracker returned a nonfinite pose")
    tracker_yaw = math.radians(tracker_yaw)

    # Lab 1 mounting correction, from the tracker mount to the robot centre.
    x -= 0.11 * math.sin(tracker_yaw)
    y += 0.11 * math.cos(tracker_yaw)
    return x, y, _wrap(tracker_yaw + 5 * math.pi / 6)


def _wheel_setpoints(body_x, body_y, yaw_rate, limit):
    # Lab 1 omega(), with body-frame velocities and the three wheel angles.
    demands = [
        (-1 / 0.0005) * (-math.sin(angle) * body_x + math.cos(angle) * body_y + 0.13 * yaw_rate)
        for angle in (0.0, math.tau / 3, 2 * math.tau / 3)
    ]
    scale = limit / max(limit, *(abs(demand) for demand in demands))
    return [round(scale * demand) for demand in demands]


def _open_client(port):
    # Import the pip client only for hardware. Its read and write methods
    # handle request construction and parsing.
    from omnibot.tcp import Connection

    class TimedConnection(Connection):
        reply_pending = False
        _first_request = True

        def _send_and_receive(self, command):
            # One request at a time. The server delimits successful replies
            # with a newline and starts error replies with e:.
            if self.reply_pending:
                raise ConnectionError(f"port {port}: previous request left an incomplete reply")
            timeout = STARTUP_REPLY_TIMEOUT if self._first_request else REPLY_TIMEOUT
            self._first_request = False
            started_at = time.monotonic()
            deadline = started_at + timeout
            reply = bytearray()
            self.reply_pending = True
            try:
                self.sock.settimeout(timeout)
                self.sock.sendall(command.encode("ascii"))
                while len(reply) < 256:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    self.sock.settimeout(remaining)
                    chunk = self.sock.recv(256 - len(reply))
                    if not chunk:
                        raise ConnectionError(f"port {port}, {command}: server closed connection")
                    reply.extend(chunk)
                    if reply.startswith(b"e:"):
                        raise OSError(f"port {port}, {command}: {reply.decode(errors='replace')}")
                    if b"\n" in reply:
                        if len(reply) > 1 and reply.endswith(b"\n") and reply.count(b"\n") == 1:
                            result = reply[:-1].decode("ascii")
                            self.reply_pending = False
                            elapsed = time.monotonic() - started_at
                            if elapsed > SLOW_REPLY_THRESHOLD:
                                logging.debug("port %d, %s: reply took %.3f s", port, command, elapsed)
                            return result
                        break
            except TimeoutError as error:
                raise TimeoutError(
                    f"port {port}, {command}: timed out after {timeout:g} s "
                    f"(partial reply: {bytes(reply)!r})"
                ) from error
            raise OSError(f"port {port}, {command}: invalid reply framing {bytes(reply)!r}")

    for attempt in range(1, CONNECT_ATTEMPTS + 1):
        client = TimedConnection(HOST, port)
        try:
            client.sock.settimeout(1.0)
            return client.__enter__()
        except (TimeoutError, ConnectionRefusedError) as error:
            client.sock.close()
            if attempt == CONNECT_ATTEMPTS:
                reason = "timed out" if isinstance(error, TimeoutError) else "was refused"
                raise ConnectionError(
                    f"port {port}: connection {reason} after {CONNECT_ATTEMPTS} attempts"
                ) from error
            logging.warning(
                "port %d: connection attempt %d/%d failed (%s); retrying in %.1f s",
                port,
                attempt,
                CONNECT_ATTEMPTS,
                error,
                CONNECT_RETRY_DELAY,
            )
            time.sleep(CONNECT_RETRY_DELAY)
        except BaseException:
            client.sock.close()
            raise
