# ETS2 Dave2: first stable straight-lane milestone

**Recovery collection deferred.** The user chose an existing-normal-data, session-grouped cross-validation experiment first; see `normal-group-cv-runbook.md`. Do not start the board collector for that experiment.

## Observed, not assumed

- User's stationary three-position AI-G photos (speed 0): center -2.0, left offset +0.7, right offset +5.9. Negative joystick X turned left in the user's manual vehicle test. Thus the right-offset photo calls for a left correction but the model emits a further-right command. The road in the photos curves and the truck is stopped; repeat performance must be measured on a nearly straight route at driving speed.
- Road-v2 deadzone-zero trial still left the lane to the right. D3-G JSON remained `OK`; model target and serial send matched closely. The log lacks lane coordinates and any keyboard correction times.
- Existing road-v2 CSV has zero real recovery frames. Its held-out 5–30 km/h set has zero samples with abs(label_x)>=10. Existing synthetic horizontal-shift training worsened validation MAE. No new checkpoint has been trained or deployed.

## Gate 1: identify working collection programs (user, before any change)

On **D3-G**, run and send the complete output:

```bash
find /home/topst/TOPST_Education/ch11_Zonal_Application/Bridge_App/dave2 -maxdepth 5 \( -name collect_dave2_episode.sh -o -name collection_modules -o -name collection_modues \) -print 2>/dev/null
```

On **AI-G**, run and send the complete output:

```bash
find /home/root -maxdepth 5 -type f -name 'topst-nn-server.collect' -print 2>/dev/null
```

The archived local collector's `collection_modues` directory is misspelled relative to its `collection_modules` import, and the archived metadata ROI differs from the deployed model. Check actual board copies before giving a launch command. The collection sender transmits full-size JPEG frames; only the training preparation crops to the current `(170,360,940,310)` ROI. `straight_lane_overlay_config.json` records this contract; it does not crop frames itself.

Gate 1 was completed by the user: installed D3-G script `/home/topst/npudrive-collect-night/dave2/collection/collect_dave2_episode.sh` and `collection_modules` directory exist, and AI-G collection binary `/home/root/topst-nn-server.collect` exists. Existence does not yet prove that the binary can open the camera or that PC telemetry labels have the expected sign.

### Launch a short TRAIN smoke session (commands for user)

Copy this workspace's corrected metadata to D3-G from the **Ubuntu** terminal:

```bash
scp /home/oasis/NPUDrive/NPUDrive-training/validation/straight_lane_overlay_config.json topst@192.168.0.101:/home/topst/npudrive-collect-night/dave2/straight_lane_overlay_config.json
```

Start the **D3-G** collector in one terminal (keep it open):

```bash
cd /home/topst/npudrive-collect-night/dave2/collection
bash ./collect_dave2_episode.sh --dataset-root /home/topst/npudrive-collect-night/dave2/straight_lane_datasets_v1 --overlay-config /home/topst/npudrive-collect-night/dave2/straight_lane_overlay_config.json --session-name straight_train_recovery_01 --split train --driving-type recovery
```

On **AI-G**, stop the current inference process in its terminal with Ctrl+C, then in a separate active shell run:

```bash
/home/root/topst-nn-server.collect --d3g-host 192.168.0.101 --frame-port 10010 --send-every 3 -v
```

On **Windows PowerShell**, with ETS2 telemetry connected, run the existing PC1 training sender using the confirmed installed Python 3.11:

```powershell
& 'C:\Users\oasis\AppData\Local\Programs\Python\Python311\python.exe' '\\wsl.localhost\Ubuntu-22.04\home\oasis\NPUDrive\driving_data\pc1_collect_telemetry.py' --d3g-host 192.168.0.101
```

Leave AUTO off. Before toggling collection, turn the wheel manually left and right and check the PC sender's displayed `x=`: left must be negative and right positive. If the signs differ, stop and report them rather than collecting mislabeled data. Then drive on a nearly straight lane at 15–25 km/h, move gently toward one side while F8 collection is OFF, press F8 once with ETS2 in front, manually return to center, and press F8 again. Repeat for the opposite side. The D3 terminal should print `[episode] start`, `[sample] saved`, `speed`, `x`, and a small `age=...ms`; send those lines and the number of JPEGs in the new `straight_train_recovery_01/raw/frames_raw` folder after the short trial. This is a reversible first check. Do not launch inference and the collection binary simultaneously because both use the AI-G camera.

## Gate 2: acquire manual centering examples (user, after Gate 1)

Preserve the existing model and all recorded sessions. With AUTO off, drive a nearly straight section at about 15–25 km/h. Create distinct `train`, `val`, and `test` collection sessions, ideally at different road locations or times. Use the existing PC1 telemetry collector (`driving_data/pc1_collect_telemetry.py`, F8 toggles saving while ETS2 is focused), D3-G collector (UDP 10020 telemetry / TCP 10010 camera frames), and AI-G full-frame collection sender; the exact launch paths depend on Gate 1. In each recovery episode, start saving only when the truck is slightly left or right within the lane; manually steer smoothly toward the center, and turn saving off when centered. Alternate sides; collect centered manual driving as a separate normal session if possible. Do not label the placement/setup maneuver as recovery. Do not include AUTO intervention or keyboard corrections during evaluation sessions.

Before training, check that `raw/label.csv` has both positive and negative `label_x` at 5–30 km/h, nonempty unique `episode_id` values, matched JPEG files, and a correct ROI contract. Verify one manual right correction gives positive label and one left correction gives negative label; stop if sign disagrees. A session held out for test must never be reused for training or checkpoint selection.

## Gate 3: process, fine-tune, and measure (assistant prepares; user runs Ubuntu)

After copying the three D3-G session directories to Ubuntu, use the project's Linux Python environment. Insert their real absolute paths in the first command:

```bash
cd /home/oasis/NPUDrive/NPUDrive-training
./.venv/bin/python -m npu_train prepare --session-dirs /PATH/train_session /PATH/val_session /PATH/test_session --out data/straight-recovery-only-v1 --fps 10 --match-ms 100 --road-png
./.venv/bin/python validation/merge_recovery_dataset.py --base data/team-dec08-road --new data/straight-recovery-only-v1 --out data/straight-lane-v1
./.venv/bin/python -m npu_train train --data data/straight-lane-v1 --config validation/straight_lane_train_config.json --out runs/straight-lane-v1 --init-checkpoint runs/team-dec08-road-tuned/best.pt --selection-recovery-mix 0.5
./.venv/bin/python -m npu_train evaluate --data data/straight-lane-v1 --checkpoint runs/team-dec08-road-tuned/best.pt --out runs/straight-lane-v1-baseline-eval
./.venv/bin/python -m npu_train evaluate --data data/straight-lane-v1 --checkpoint runs/straight-lane-v1/best.pt --out runs/straight-lane-v1-eval
./.venv/bin/python validation/compare_recovery_predictions.py --baseline runs/straight-lane-v1-baseline-eval/test_predictions.csv --candidate runs/straight-lane-v1-eval/test_predictions.csv
```

These commands are prepared, not yet run. `merge_recovery_dataset.py` rejects reused session IDs and paths, checks independent splits, and does not modify the base set. The train CLI now supports recovery-weighted validation checkpoint selection without changing its prior default. The new config uses recovery weight 3 as a first experiment, zero synthetic shift, and starts from the preserved road-v2 checkpoint. Compare the held-out new recovery test episodes and their sign/MAE against road-v2 before ONNX export.

## Gate 4: candidate port and controlled drive

Only if the new held-out straight recovery behavior is better: export ONNX to a new artifact directory, verify PyTorch/ONNX parity, quantize/port into a new AI-G experiment directory, verify board replay parity, and run the same nearly straight segment at 15–25 km/h with AUTO. Record model hash, D3 settings, AUTO retention, time/distance to lane departure, departure side, and joystick sign. Retain the existing `/home/root/experiments/dave2-dec08-road-v2` for instant rollback. None of Gate 4 is complete yet.
