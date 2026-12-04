"""Held-pose, torque-limited joint controller with contact yielding.

The STS3215 servos run their own position loop. This module adds the parts
needed for a compliant arm:

* per-joint torque ceilings (``Torque_Limit``, 0..1000), so a joint behaves
  like a spring that saturates at a bounded effort instead of pushing harder;
* a 50 Hz supervision thread that streams a smooth minimum-jerk reference,
  removes gravity sag with a small clamped integral term, and watches
  tracking error, temperature, servo status and bus health;
* contact yielding: if a joint lags its reference by more than
  ``contact_error_ticks`` for ``contact_time_s`` (something is in the way)
  the reference is frozen at the measured pose, so the arm stops pushing and
  stays put, and the waiting call raises ``ContactError``;
* an independent heartbeat watchdog process that cuts torque on all joints
  if the supervision thread stops beating (crash, hang, killed process).

Torque stays on between moves, so poses are held for camera checks.
``park()`` returns to the pose captured at engage time before releasing.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import scservo_sdk as sdk

from .arm import JOINTS, Arm, SafetyError

NAMES = list(JOINTS)
GRIPPER = NAMES.index("gripper")
DEFAULT_TORQUE = {"shoulder_pan": 400, "shoulder_lift": 650, "elbow_flex": 700,
                  "wrist_flex": 400, "wrist_roll": 300, "gripper": 250}
# Gravity-loaded joints lag more while moving (servo P gain is soft), so their
# contact threshold is larger.
DEFAULT_CONTACT = {"shoulder_pan": 90, "shoulder_lift": 150, "elbow_flex": 150,
                   "wrist_flex": 110, "wrist_roll": 90, "gripper": 120}
# Folded rest pose of this arm (ticks); park() returns here before releasing.
REST = {"shoulder_pan": 2181, "shoulder_lift": 1000, "elbow_flex": 3135,
        "wrist_flex": 2583, "wrist_roll": 1994, "gripper": 2146}
# Transit pose with the claw high in front of the base (verified on camera).
READY = {"shoulder_pan": 2181, "shoulder_lift": 1600, "elbow_flex": 2535,
         "wrist_flex": 2583, "wrist_roll": 1994, "gripper": 2146}
_BLOCK = (56, 15)  # position .. current, one sync read per cycle


class ContactError(SafetyError):
    """Motion stopped because a joint met resistance; the arm is holding."""


@dataclass
class Limits:
    torque: dict = field(default_factory=lambda: dict(DEFAULT_TORQUE))
    torque_cap: int = 700           # hard ceiling for any joint
    contact_error: dict = field(default_factory=lambda: dict(DEFAULT_CONTACT))  # ticks of lag
    contact_time_s: float = 0.25
    integral_per_s: float = 2.0     # sag correction rate (fraction of error / s)
    integral_clamp_ticks: int = 70  # bounded extra effort from the integral
    temperature_c: int = 55
    max_speed: float = 400.0        # ticks/s for the fastest joint (~35 deg/s)
    margin_ticks: int = 15          # keep away from stored position limits
    settle_ticks: int = 12
    rate_hz: float = 50.0
    heartbeat_s: float = 0.5

    def __post_init__(self):
        for name in NAMES:
            if not 1 <= self.torque.get(name, 0) <= self.torque_cap <= 800:
                raise ValueError(f"{name}: torque must be 1..torque_cap (<=800)")


def _signed(value: int, sign_bit: int) -> int:
    return -(value & ((1 << sign_bit) - 1)) if value & (1 << sign_bit) else value


class Controller:
    def __init__(self, port: str = "/dev/tty_so100_follower", limits: Limits | None = None,
                 log: bool = False):
        self.limits = limits or Limits()
        self.arm = Arm(port)
        self.log = log
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._watchdog = None
        self.fault: BaseException | None = None  # hard: bus lost, torque already cut
        self.alarm: str | None = None  # soft: persistent heat/servo fault, arm holding
        self.contact: dict | None = None
        self.state: dict | None = None  # latest measurement (arrays by joint)

    # ------------------------------------------------------------------ setup
    def __enter__(self) -> "Controller":
        self.arm.__enter__()
        try:
            self._engage()
        except BaseException:
            self._release()
            raise
        return self

    def __exit__(self, exc_type, *_):
        try:
            if self.fault is None and self._thread and self._thread.is_alive():
                try:
                    self.park()
                except Exception as exc:  # parking failed: drop torque anyway
                    print(f"park failed ({exc}); releasing torque", file=sys.stderr)
        finally:
            self._release()

    def _engage(self):
        a, ph, pk = self.arm, self.arm.port_handler, self.arm.packet
        for name, motor_id in JOINTS.items():
            if a.read(motor_id, "torque_on"):
                raise SafetyError(f"{name} already has torque; another controller?")
            if a.read(motor_id, "mode") != 0:
                raise SafetyError(f"{name} is not in position mode")
        self.lo = np.array([a.read(i, "min") for i in JOINTS.values()]) + self.limits.margin_ticks
        self.hi = np.array([a.read(i, "max") for i in JOINTS.values()]) - self.limits.margin_ticks
        self._reader = sdk.GroupSyncRead(ph, pk, *_BLOCK)
        for motor_id in JOINTS.values():
            self._reader.addParam(motor_id)
        self._writer = sdk.GroupSyncWrite(ph, pk, 42, 2)
        s = self._read()
        # The servo clamps goals to its stored limits: a joint resting outside them
        # would jump as soon as torque comes on.
        for name, pos, lo, hi in zip(NAMES, s["pos"], self.lo, self.hi):
            if not lo <= pos <= hi:
                raise SafetyError(f"{name} is at {pos:.0f}, outside its stored limits {lo:.0f}..{hi:.0f} "
                                  "(with margin): torque would make it jump. Move it by hand or fix the "
                                  "limit (check_arm.py set-limit)")
        self.home = s["pos"].copy()
        self.state = s
        self._ref = s["pos"].astype(float)
        self._goal_ref = self._ref.copy()
        self._integral = np.zeros(6)
        self._traj = None
        self._path = None
        self._trace = []
        self._lag_since = np.full(6, np.nan)
        self._grip_free = False
        self._max_err = np.zeros(6)
        self._max_load = np.zeros(6)
        self._alarm_count = 0
        self._last_pos = s["pos"].copy()
        self._cerr = np.array([self.limits.contact_error[n] for n in NAMES], float)
        self._watchdog = subprocess.Popen(
            [sys.executable, "-m", "so101_stack.robot.watchdog", self.arm.port,
             str(os.getpid()), str(self.limits.heartbeat_s), "heartbeat"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True, cwd=os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        time.sleep(0.3)
        if self._watchdog.poll() is not None:
            raise SafetyError("heartbeat watchdog did not start")
        self._beat()
        for (name, motor_id), pos in zip(JOINTS.items(), s["pos"]):
            a.write(motor_id, "torque_limit", int(self.limits.torque[name]))
            a.write(motor_id, "goal_velocity", 0)  # follow our reference directly
            a.write(motor_id, "goal", int(pos))
        for motor_id in JOINTS.values():
            a.write(motor_id, "torque_on", 1)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _release(self):
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=1)
        try:
            if self.arm.connected:
                self.arm.stop()
        finally:
            self.arm.close()
            if self._watchdog is not None:
                try:
                    self._watchdog.stdin.close()  # EOF -> watchdog also cuts torque, exits
                    self._watchdog.wait(timeout=2)
                except Exception:
                    self._watchdog.kill()

    def _beat(self):
        self._watchdog.stdin.write(b".")
        self._watchdog.stdin.flush()

    # -------------------------------------------------------------- bus i/o
    def _read(self) -> dict:
        """One validated sync read; retries corrupted or implausible packets."""
        for _ in range(3):
            if self._reader.txRxPacket() != sdk.COMM_SUCCESS:
                continue
            if not all(self._reader.isAvailable(i, *_BLOCK) for i in JOINTS.values()):
                continue
            out = self._decode()
            last = getattr(self, "_last_pos", None)
            if ((out["temp"] < 5) | (out["temp"] > 90)).any() or (out["pos"] > 4095).any():
                continue
            if last is not None and (np.abs(out["pos"] - last) > 300).any():
                continue
            self._last_pos = out["pos"].copy()
            return out
        raise ConnectionError("three consecutive failed or implausible sync reads")

    def _decode(self) -> dict:
        out = {k: np.zeros(6, int) for k in ("pos", "speed", "load", "temp", "status", "current")}
        for j, motor_id in enumerate(JOINTS.values()):
            g = lambda addr, n: self._reader.getData(motor_id, addr, n)
            out["pos"][j] = g(56, 2)
            out["speed"][j] = _signed(g(58, 2), 15)
            out["load"][j] = _signed(g(60, 2), 10)
            out["temp"][j] = g(63, 1)
            out["status"][j] = g(65, 1)
            out["current"][j] = _signed(g(69, 2), 15)
        return out

    def _write_goals(self, goals: np.ndarray):
        self._writer.clearParam()
        for motor_id, goal in zip(JOINTS.values(), goals):
            v = int(round(goal))
            self._writer.addParam(motor_id, [v & 0xFF, (v >> 8) & 0xFF])
        if self._writer.txPacket() != sdk.COMM_SUCCESS:
            raise ConnectionError("sync write failed")

    # ---------------------------------------------------------------- loop
    def _loop(self):
        dt = 1.0 / self.limits.rate_hz
        next_t = time.monotonic()
        while not self._stop.is_set():
            try:
                self._tick(dt)
                self._beat()
            except BaseException as exc:
                self.fault = exc
                try:
                    self.arm.stop()
                except Exception:
                    pass
                self._stop.set()
                return
            next_t += dt
            time.sleep(max(0.0, next_t - time.monotonic()))

    def _tick(self, dt: float):
        L = self.limits
        s = self._read()
        now = time.monotonic()
        # Status bits 2 (temperature), 3 (current) and 5 (overload) mean the servo
        # protected itself. Heat changes slowly, so require ~1 s of persistence
        # (filters bus glitches) and then hold the pose rather than dropping the arm.
        bad = (s["temp"] >= L.temperature_c) | ((s["status"] & 0b101100) != 0)
        self._alarm_count = self._alarm_count + 1 if bad.any() else 0
        with self._lock:
            if self._alarm_count >= L.rate_hz and self.alarm is None:
                self.alarm = (f"temperature {dict(zip(NAMES, s['temp'].tolist()))} "
                              f"status {dict(zip(NAMES, s['status'].tolist()))}")
                self._traj = None
                self._path = None
                self._ref = s["pos"].astype(float)
            if self._path is not None:
                ts, pts, t0 = self._path
                t = now - t0
                self._ref = np.array([np.interp(t, ts, pts[:, j]) for j in range(6)])
                self._trace.append((t, s["pos"].copy()))
                if t >= ts[-1]:
                    self._path = None
            if self._traj is not None:
                start, goal, t0, T = self._traj
                u = min(1.0, (now - t0) / T)
                f = u**3 * (10 - 15*u + 6*u*u)  # minimum-jerk profile
                self._ref = start + (goal - start) * f
                if u >= 1.0:
                    self._traj = None
            err = self._ref - s["pos"]
            # Integral sag correction only while not lagging badly (no wind-up into contact).
            ok = np.abs(err) < self._cerr / 2
            ok[GRIPPER] = False
            self._integral[ok] += L.integral_per_s * err[ok] * dt
            np.clip(self._integral, -L.integral_clamp_ticks, L.integral_clamp_ticks,
                    out=self._integral)
            lag = np.abs(err) > self._cerr
            if self._grip_free:
                lag[GRIPPER] = False
            self._lag_since[~lag] = np.nan
            self._lag_since[lag & np.isnan(self._lag_since)] = now
            blocked = lag & (now - self._lag_since >= L.contact_time_s)
            if blocked.any() and self.contact is None:
                # Yield: hold where we are instead of pushing through.
                self.contact = {"joints": [NAMES[j] for j in np.flatnonzero(blocked)],
                                "error": dict(zip(NAMES, err.round().astype(int).tolist())),
                                "load": dict(zip(NAMES, s["load"].tolist()))}
                self._traj = None
                self._path = None
                self._ref = s["pos"].astype(float)
                self._integral[:] = 0
                err = np.zeros(6)
            self._max_err = np.maximum(self._max_err, np.abs(err))
            self._max_load = np.maximum(self._max_load, np.abs(s["load"]))
            goals = np.clip(self._ref + self._integral, self.lo, self.hi)
            self.state = s
        self._write_goals(goals)
        if self.log:
            print(" ".join(f"{p:4d}" for p in s["pos"]), "| err",
                  " ".join(f"{e:+4.0f}" for e in err), "| load",
                  " ".join(f"{x:+4d}" for x in s["load"]), file=sys.stderr)

    # ------------------------------------------------------------- commands
    def _check(self, allow_alarm: bool = False):
        if self.fault is not None:
            raise SafetyError(f"controller fault: {self.fault}") from self.fault
        if self.alarm is not None and not allow_alarm:
            raise SafetyError(f"alarm, holding pose: {self.alarm}")
        if self.contact is not None:
            info, self.contact = self.contact, None
            self.last_contact = info
            raise ContactError(f"contact, holding: {info}")

    def positions(self) -> dict[str, int]:
        self._check()
        with self._lock:
            return dict(zip(NAMES, self.state["pos"].tolist()))

    def move_to(self, target: dict[str, float], duration: float | None = None,
                settle_s: float = 1.0, grip_free: bool = False, _parking: bool = False) -> dict:
        """Smooth move of the named joints (ticks) and hold the result.

        Raises ContactError (arm holding at the blocked pose) or SafetyError.
        ``grip_free`` lets the gripper stall on an object without counting
        as a contact, for grasping.
        """
        self._check(allow_alarm=_parking)
        with self._lock:
            start = self._ref.copy()
            goal = start.copy()
            for name, value in target.items():
                j = NAMES.index(name)
                if not self.lo[j] <= value <= self.hi[j]:
                    raise SafetyError(f"{name} target {value:.0f} outside {self.lo[j]}..{self.hi[j]}")
                goal[j] = float(value)
            T = duration or max(0.6, float(np.max(np.abs(goal - start))) / self.limits.max_speed)
            if np.max(np.abs(goal - start)) / T > 2.5 * self.limits.max_speed:
                raise SafetyError("requested motion is too fast")
            self._grip_free = grip_free
            self._max_err[:] = 0
            self._max_load[:] = 0
            self._traj = (start, goal, time.monotonic(), T)
        deadline = time.monotonic() + T + settle_s
        while True:
            time.sleep(0.02)
            self._check(allow_alarm=_parking)
            with self._lock:
                done = self._traj is None
                err = goal - self.state["pos"]
            if self._grip_free:
                err[GRIPPER] = 0
            if done and (np.abs(err) <= self.limits.settle_ticks).all():
                break
            if time.monotonic() > deadline:
                break
        with self._lock:
            pos = self.state["pos"].copy()
            report = {"target": dict(zip(NAMES, goal.round().astype(int).tolist())),
                      "reached": dict(zip(NAMES, pos.tolist())),
                      "error": dict(zip(NAMES, (goal - pos).round().astype(int).tolist())),
                      "max_tracking_error": dict(zip(NAMES, self._max_err.round().astype(int).tolist())),
                      "max_load": dict(zip(NAMES, self._max_load.astype(int).tolist())),
                      "temperature": dict(zip(NAMES, self.state["temp"].tolist())),
                      "settled": bool((np.abs(err) <= self.limits.settle_ticks).all())}
        return report

    def follow(self, times, path, grip_free: bool = True) -> np.ndarray:
        """Track a time-stamped joint path (ticks, N x 6), e.g. a hand-taught motion.

        The path must start at the current reference (move_to its first row
        first). Same yielding and alarms as move_to. Returns the measured
        trajectory as rows of (t, six positions).
        """
        self._check()
        ts = np.asarray(times, float) - float(times[0])
        pts = np.clip(np.asarray(path, float), self.lo, self.hi)
        with self._lock:
            if np.abs(pts[0] - self._ref).max() > 40:
                raise SafetyError("path does not start at the current pose")
            speed = np.abs(np.diff(pts, axis=0)).max(axis=1) / np.maximum(np.diff(ts), 1e-3)
            if speed.max() > 2.5 * self.limits.max_speed:
                raise SafetyError(f"path too fast: {speed.max():.0f} ticks/s")
            self._grip_free = grip_free
            self._max_err[:] = 0
            self._max_load[:] = 0
            self._trace = []
            self._path = (ts, pts, time.monotonic())
        while True:
            time.sleep(0.02)
            self._check()
            with self._lock:
                if self._path is None:
                    break
        with self._lock:
            return np.array([np.r_[t, p] for t, p in self._trace])

    def hold(self, seconds: float):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self._check()
            time.sleep(0.02)

    def park(self):
        """Return to the rest pose through READY, then release torque.

        READY holds the claw high in front of the base; the READY <-> REST
        joint-space move was verified on this arm. Folding the elbow directly
        from an upright upper arm swings the claw down into the table.
        """
        self.contact = None
        with self._lock:
            ref = dict(zip(NAMES, self._ref))
        folded = (abs(ref["shoulder_lift"] - REST["shoulder_lift"]) < 250 and
                  abs(ref["elbow_flex"] - REST["elbow_flex"]) < 250)
        stages = [REST] if folded else [READY, REST]
        for stage in stages:
            try:
                self.move_to(stage, _parking=True, settle_s=1.5)
            except ContactError as exc:
                # Something is in the way; resting where we are is the safe choice.
                print(f"park stopped early: {exc}", file=sys.stderr)
                self.contact = None
                break
        time.sleep(0.3)
        self._stop.set()
        self._thread.join(timeout=1)
        self.arm.stop()
