# SO-101 cube stacker

Code-only wrist-camera loop for an orange SO-101, RealSense D405 and four 25 mm cubes. It measures, moves, checks the jaw and cube after each action, and stops with a reason and images when a step cannot be recovered.

`so101_stack/` is flat: `arm.py` and `control.py` handle servos, `camera.py` and `realsense.py` handle RGB-D, `model.py` handles geometry and collision checks, `cubes.py` measures cubes, `stack.py` decides and verifies actions, `real.py` and `sim.py` implement the same robot interface, and `calibrate.py` fits the physical setup. `run.py` is the entry point; `check_arm.py` and `safety_check.py` are diagnostics. The SO-101 CAD in `assets/so101/` is from TheRobotStudio under Apache 2.0.

## Simulation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
STACK_CONFIG=/nonexistent/so101-sim.json MUJOCO_GL=egl .venv/bin/python -m so101_stack.safety_check
MUJOCO_GL=egl .venv/bin/python run.py runs/sim --seed 3
```

The sim starts with separated, jaw-aligned cubes and checks the direct stack path. `log.json` includes the simulator's true cube poses and any modeled arm contacts. This is a software and geometry check; sim success has not predicted real grasp reliability.

## Real arm

Install `requirements-real.txt`. Put the arm's joint zeros, camera mount and serial, table geometry, and cube colours in local `so101_stack/config.json` (ignored by Git). `STACK_CONFIG` can point elsewhere. The real runner refuses placeholder zeros or camera settings.

Before motion: inspect the work area, run `python check_arm.py status` with torque off, capture `python -m so101_stack.realsense snap runs/camera-check`, and look at colour **and depth**. Run `MUJOCO_GL=egl .venv/bin/python -m so101_stack.safety_check` with the local calibration. The existing local mount approximation fails its full wrist-roll sweep by 1.7 mm; measure the housing and cable before assuming every roll is safe. Runtime guards refuse modeled collisions, but they depend on calibration.

```bash
MUJOCO_GL=egl .venv/bin/python run.py runs/real --real --arm-speed 0.8
```

`run.py` writes `log.json`, camera evidence and, on the real arm, `video.mp4`. Exit 0 means the camera loop accepted the stack, 2 means it stopped for help, and 3 means an unexpected error. Do not kill a live run: the watchdog cuts torque and the arm can fall. Use a controlled stop. The earlier code completed **one** live four-cube stack, starting with two cubes already stacked; this slimmed code has not been run on hardware.
