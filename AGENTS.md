# SO-101 stacker: agent notes

Read `README.md` first. This repo has three layers: `robot/` (real/sim backends and geometry), `calibration/` (fitting and safety checks), `tasks/cubes/` (perception and stack loop). Keep hardware-specific `so101_stack/config.json` and run media out of Git.

## Before any real motion

1. Confirm the arm, serial adapter and D405 are connected to **this** host. Read `python check_arm.py status` with torque off. A joint outside its stored min/max can jump when torque engages; the controller now refuses it. Never silently change EEPROM limits.
2. Capture and **look at** RealSense colour and depth. Zero depth means missing data. On the plain white table the D405 `High Accuracy` preset gave 1.7% valid pixels; `Default` gave 72.5% in the diagnostic capture. Use measured intrinsics and `get_depth_scale()`.
3. Check the local joint zeros, camera mount, table height, real obstacles and cable route. Run `python -m so101_stack.calibration.safety_check` after geometry or calibration changes. The camera housing is approximate and cables are absent from the model. Stop if the guard or view disagrees with reality.
4. Never kill a running real loop with a timeout or SIGKILL: the watchdog cuts torque and the arm may fall. Let it end, or use a controlled stop.

## Calibration and perception

- Fit the D405 mount to jaw depth points, but first identify the **black fixed jaw** and **orange moving jaw** by moving the gripper. A swapped fit put live grasps about 16 mm sideways.
- Use wrist-roll-only views of the table to constrain mount tilt. To fit joint zeros, vary lift and elbow widely and independently; 14 similar poses hid large zero/table errors, while 31 varied poses constrained them better. Base tilt versus lift zero still needs a level-base assumption. Backlash is about 1°.
- A placement verified close up outranks a later oblique scan of a partly hidden cube, while the pair remains on the right layers and near its recorded position. A scan can still overturn the memory if the stack has moved. This was learned from repeated red unstacking on hardware; it is not independent ground truth.
- The straight-down cube turn worked in sim but missed by over 1 cm on hardware. The real configuration uses a tilted squeeze and re-observation. Sim contact behavior did **not** reproduce that turn.

## Tests and claims

- Simulation is for software flow, reachable poses and modeled collision guards. Do not claim a passing sim run eliminated a hardware failure unless a real before/after test shows it.
- Watch whole videos and inspect image overlays, depth, `log.json`, failed checks and actual cube positions. The first sim videos showed self-intersection because self-collision was off and only a few frames were viewed. Keep arm self-collision enabled and run the guard check after model changes.
- One live four-cube completion exists, starting with two cubes already stacked. It is not a measured reliability rate. Report failed attempts and whether a metric came from camera estimates, simulator truth or independent physical measurement.
