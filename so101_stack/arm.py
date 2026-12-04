"""Feetech STS3215 bus access with scservo_sdk: register reads/writes and stop.

Positions are raw 0..4095 encoder ticks. No calibration or EEPROM writes.
Motion goes through ``control.Controller``.
"""

from __future__ import annotations

import glob
import os
import time

import scservo_sdk as sdk

JOINTS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}
REG = {
    "model": (3, 2), "min": (9, 2), "max": (11, 2),
    "mode": (33, 1), "torque_on": (40, 1), "goal": (42, 2),
    "goal_velocity": (46, 2), "torque_limit": (48, 2),
    "position": (56, 2), "load": (60, 2), "voltage": (62, 1),
    "temperature": (63, 1), "status": (65, 1), "current": (69, 2),
}


class SafetyError(RuntimeError):
    """A preflight or live safety condition failed."""


def serial_ports() -> dict[str, str]:
    """USB serial adapters present: device -> /dev/serial/by-id name (holds the adapter's serial number)."""
    by_id = {os.path.realpath(p): os.path.basename(p) for p in glob.glob("/dev/serial/by-id/*")}
    return {d: by_id.get(d, "") for d in sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))}


def resolve_port(port: str) -> str:
    """The named port if it exists (udev symlink on the P16), else the only USB serial adapter.

    With several adapters (leader and follower plugged in) there is no safe guess: name the port.
    """
    if os.path.exists(port):
        return port
    found = serial_ports()
    if len(found) == 1:
        return next(iter(found))
    raise ConnectionError(f"{port} does not exist and there are {len(found)} USB serial adapters {found}; "
                          "pass the port explicitly")


class Arm:
    def __init__(self, port: str = "/dev/tty_so100_follower", verify_models: bool = True):
        port = resolve_port(port)
        self.port = port
        self.verify_models = verify_models
        self.port_handler = sdk.PortHandler(port)
        self.packet = sdk.PacketHandler(0)  # STS protocol; little-endian registers.
        self.connected = False
        self._active_id: int | None = None

    def __enter__(self) -> Arm:
        if not self.port_handler.openPort():
            raise ConnectionError(f"cannot open {self.port}")
        self.connected = True
        if not self.port_handler.setBaudRate(1_000_000):
            self.close()
            raise ConnectionError("cannot set 1 Mbps bus baud rate")
        if self.verify_models:
            try:
                for name, motor_id in JOINTS.items():
                    model = self.read(motor_id, "model")
                    if model != 777:
                        raise SafetyError(f"{name}: expected STS3215 model 777, got {model}")
            except BaseException:
                self.close()
                raise
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        try:
            if self.connected and self._active_id is not None:
                self.write(self._active_id, "torque_on", 0)
                self._active_id = None
        finally:
            if self.connected:
                self.port_handler.closePort()
                self.connected = False

    def _check_reply(self, result, motor_id: int, register: str):
        if result[-2] != sdk.COMM_SUCCESS or result[-1] != 0:
            raise ConnectionError(
                f"motor {motor_id} {register}: comm={result[-2]} error={result[-1]}"
            )
        return result[0] if len(result) == 3 else None

    def read(self, motor_id: int, register: str) -> int:
        address, width = REG[register]
        method = self.packet.read1ByteTxRx if width == 1 else self.packet.read2ByteTxRx
        return self._check_reply(method(self.port_handler, motor_id, address), motor_id, register)

    def write(self, motor_id: int, register: str, value: int):
        address, width = REG[register]
        method = self.packet.write1ByteTxRx if width == 1 else self.packet.write2ByteTxRx
        self._check_reply(method(self.port_handler, motor_id, address, value), motor_id, register)

    def write_limit(self, name: str, which: str, value: int) -> int:
        """Change a joint's stored position limit (EEPROM; torque must be off). Returns the old value.

        The servo clamps every goal to its stored limits, so a limit that does not
        cover a pose the arm is in makes the joint jump when torque comes on.
        """
        motor_id = JOINTS[name]
        if which not in ("min", "max") or not 0 <= value <= 4095:
            raise ValueError("limit must be min or max, 0..4095")
        if self.read(motor_id, "torque_on"):
            raise SafetyError(f"{name} has torque; limits are changed with torque off")
        old = self.read(motor_id, which)
        self._check_reply(self.packet.write1ByteTxRx(self.port_handler, motor_id, 55, 0), motor_id, "unlock")
        try:
            try:
                self.write(motor_id, which, int(value))
            except ConnectionError:      # the reply can time out while the EEPROM cell is written
                time.sleep(0.05)
        finally:
            self._check_reply(self.packet.write1ByteTxRx(self.port_handler, motor_id, 55, 1), motor_id, "lock")
        if self.read(motor_id, which) != int(value):
            raise SafetyError(f"{name} {which} did not take the new value")
        return old

    def state(self, name: str) -> dict[str, int]:
        motor_id = JOINTS[name]
        return {key: self.read(motor_id, key) for key in (
            "position", "min", "max", "mode", "torque_on", "torque_limit",
            "current", "load", "temperature", "voltage", "status"
        )}

    def positions(self) -> dict[str, int]:
        return {name: self.read(motor_id, "position") for name, motor_id in JOINTS.items()}

    def stop(self):
        """Disable torque on all six joints; safe to call when already stopped."""
        failures = []
        for name, motor_id in JOINTS.items():
            try:
                self.write(motor_id, "torque_on", 0)
            except Exception as exc:
                failures.append(f"{name}: {exc}")
        self._active_id = None
        if failures:
            raise ConnectionError("stop failed: " + "; ".join(failures))
