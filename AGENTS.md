# Agent notes

- Read `README.md`. The real arm uses one wrist D405; local `so101_stack/config.json` and run media stay out of Git.
- Before torque-on, read `python check_arm.py status`. A joint outside stored servo limits can jump; the controller refuses it. Never silently change EEPROM limits.
- Look at actual colour **and depth** frames. The D405 Default preset worked on the white table; High Accuracy returned depth for only about 2% of pixels in one diagnostic capture.
- Verify fixed versus moving jaw before fitting the camera mount. A swapped jaw fit caused grasps about 16 mm off.
- Calibrate joint zeros with varied lift and elbow poses. Similar poses hid large errors. Real backlash is about 1 degree.
- Run `python -m so101_stack.safety_check` after geometry or calibration changes. The current camera housing is approximate, its full roll sweep fails locally, and cables are unmodeled.
- Check placement from close wrist views. A distant, partly occluded view caused repeated removal of a correctly placed cube; invalidate the close view if the stack moves.
- The real cube turn used a tilted squeeze. The sim did not reproduce it; a failed squeeze should stop with evidence.
- Watch complete run video and inspect images and logs. Simulator success did not eliminate any blocker encountered in the live attempts.
- Do not SIGKILL a live run: the watchdog drops torque. Use a controlled stop. Only one partial-start real stack has completed; no reliability claim.
