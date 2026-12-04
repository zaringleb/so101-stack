# SO-101 cube stacking

An orange SO-101 stacks four 25 mm coloured cubes using a wrist-mounted RealSense D405. The control loop uses code only: observe, plan, move, check, retry or stop with saved evidence. The same task runs against a MuJoCo backend or the real arm.

**Evidence so far:** one real four-cube completion on 2026-12-03, in 309 seconds, starting with red already on green. It has not been repeated from four scattered cubes. Passing simulated scenes did not predict the hardware failures encountered during the live attempts. The real mount, cables, servo backlash, depth quality and grip behavior require physical checks.

## Layers

| Layer | Code | Responsibility |
| --- | --- | --- |
| Robot and sim | `so101_stack/robot/` | Feetech controller, RealSense RGB-D, common frame and kinematics, real and MuJoCo backends |
| Calibration and checks | `so101_stack/calibration/`, `check_arm.py`, `so101_stack/config.py` | Fit the camera mount and joint zeros; inspect hardware; check self-collision and work poses |
| Cube task and sim cases | `so101_stack/tasks/cubes/`, `stack_cubes.py` | Cube perception, stack decisions, action checks, scripted disturbances and video |

`Stacker` uses the same backend methods in real and sim: `q`, `move`, `wait`, `frame`, `status`, `note`, `truth`, and `close`. Simulator truth is for scoring and scripted disturbances; the task does not read true cube poses. The robot model and CAD assets are shared by planning and simulation, so sim success is **not** independent evidence that calibration or contact physics will work on hardware.

The SO-101 CAD/MJCF in `assets/so101/` comes from TheRobotStudio and retains its Apache-2.0 license and upstream README.

## Run in simulation

From this repository root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
MUJOCO_GL=egl .venv/bin/python -m so101_stack.calibration.safety_check
MUJOCO_GL=egl .venv/bin/python stack_cubes.py runs/sim1 --seed 3 --cameras wrist --video
```

The run writes `log.json` and, with `--video`, `video.mp4`. Exit 0 means the task reported a stack; `log.json` also contains the simulator's true cube poses for independent scoring. Exit 2 means the task stopped and wrote `help.json` and camera frames; exit 3 means an unexpected error. Watch the **whole** video and inspect the contact log; the first version visibly let the arm pass through itself despite successful numerical checks.

## Real arm

Install `requirements-real.txt`. Keep the calibrated `so101_stack/config.json` local; it contains arm-specific joint zeros, camera position and serial number, colour thresholds and table geometry. It is ignored by Git. `STACK_CONFIG` can select another local file. A real run refuses to start if this file is missing or still contains the simulation joint/camera placeholders.

Before motion, inspect the arm and work area, read `python check_arm.py status` with torque off, capture `python -m so101_stack.robot.realsense snap runs/rs_check`, and look at the colour **and depth** images. Run `python -m so101_stack.calibration.safety_check` with the real calibration and resolve failures before expanding the work area. The existing local calibration still fails the camera-housing roll sweep: the approximate box overlaps the modeled wrist by 1.7 mm at some roll angles. Runtime planning refuses such poses, but the real housing shape and cable route need measurement. `so101_stack/calibration/calibrate.py` holds the mount and joint-zero fitting code; its zero-pose capture **moves the arm** and requires a safe initial calibration.

The D405 uses the `Default` depth preset because `High Accuracy` returned valid depth on only 1.7% of pixels in the tested white-table scene. Depth zero means no measurement. The camera sees the two similar jaws; verify which one moves before accepting a fitted camera mount. Joint-zero fitting needs varied lift and elbow poses: similar poses can make incorrect zeros and table height look consistent.

The live loop checks commanded joint positions, jaw opening, cube visibility in the gripper, post-carry grip and placement. It can retry a step up to three times, then saves evidence and asks for help. The real controller limits torque and yields on sustained tracking error. The modeled self-collision guard rejects paths within 3 mm of non-neighboring arm parts. This guard depends on the physical calibration and geometry; it is not a guarantee against all real contacts. Do not kill an active real run: the watchdog cuts torque and the arm can fall.

The old black-arm webcam experiment and all run media remain in the original local workspace. This repository contains only the current stacker and its dependencies.
