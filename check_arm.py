"""Read-only motor status, or torque off on all six motors (works while a controller runs).

    python check_arm.py status | stop
    python check_arm.py set-limit <joint> <min|max> <ticks>    stored position limit (EEPROM, torque off);
                                                               the old value is appended to eeprom_changes.json
"""

import argparse
import json
import time
from pathlib import Path

from so101_stack.robot.arm import Arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/tty_so100_follower")
    parser.add_argument("action", choices=["status", "stop", "set-limit"])
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    with Arm(args.port, verify_models=args.action != "stop") as arm:
        if args.action == "stop":
            arm.stop()
            print("torque disabled on all six motors")
        elif args.action == "set-limit":
            joint, which, value = args.args[0], args.args[1], int(args.args[2])
            old = arm.write_limit(joint, which, value)
            log = Path(__file__).parent / "eeprom_changes.json"
            entries = json.loads(log.read_text()) if log.exists() else []
            entries.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "port": arm.port, "joint": joint,
                            "limit": which, "old": old, "new": value})
            log.write_text(json.dumps(entries, indent=1))
            print(f"{joint} {which}: {old} -> {value}")
        else:
            print(json.dumps({name: arm.state(name) for name in arm.positions()}, indent=2))


if __name__ == "__main__":
    main()
