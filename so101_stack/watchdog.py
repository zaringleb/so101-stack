"""Independent emergency torque cutoff for a controller process.

Two modes:
  timeout   - cut torque after ``timeout`` seconds or when the parent exits.
  heartbeat - the parent writes a byte to our stdin every control cycle; cut
              torque if no byte arrives for ``timeout`` seconds, on EOF, or
              when the parent exits.
"""

import os
import select
import sys
import time

import scservo_sdk as sdk


def _parent_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def main():
    port, parent_pid, timeout = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    mode = sys.argv[4] if len(sys.argv) > 4 else "timeout"
    if mode == "heartbeat":
        fd = sys.stdin.fileno()
        while _parent_alive(parent_pid):
            ready, _, _ = select.select([fd], [], [], timeout)
            if not ready or not os.read(fd, 4096):
                break  # missed heartbeat or EOF
    else:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and _parent_alive(parent_pid):
            time.sleep(0.1)
    handler = sdk.PortHandler(port)
    packet = sdk.PacketHandler(0)
    if handler.openPort():
        try:
            handler.setBaudRate(1_000_000)
            for _ in range(2):
                for motor_id in range(1, 7):
                    packet.write1ByteTxRx(handler, motor_id, 40, 0)
        finally:
            handler.closePort()


if __name__ == "__main__":
    main()
