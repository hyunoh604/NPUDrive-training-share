# Recovery fine-tuning trial (December 9, 2026)

## Observed input and limitations

- Preserved base: `data/normal-group-cv-v1/all/train.csv` (10,337 normal frames).
- Preserved copied recovery: `../collected_recovery/latest/straight_lane_datasets_v1/straight_train_recovery_01/raw/label.csv` (3,143 frames, 85 episodes).
- The checked plan `validation/recovery-mild7-trial-plan.json` selects 2,401 recovery training frames and 528 recovery validation frames (17 held-out episodes). It rejects 67 frames below 5 km/h and 147 frames with camera/telemetry timestamp gap over 100 ms. There is **no upper speed cutoff**.
- Episode validation is within the same camera recording, route and session. It tests whether fine-tuning improves held-out manual actions on this capture, not independent-road lane keeping. The existing normal base is already included in the previous model's training; normal train metrics are retention checks only.
- Manual image spot checks show curves and a change of camera framing during the session. Compare raw camera framing to the live AUTO input before deployment. No model has been trained or driven for this trial yet.

## Run on the user's Ubuntu terminal

```bash
set -e
cd /home/oasis/NPUDrive/NPUDrive-training
python=/mnt/d/NPUDrive-venvs/dave2-cu121/bin/python
"$python" validation/build_recovery_mild7_trial.py \
  --base data/normal-group-cv-v1/all \
  --recovery ../collected_recovery/latest/straight_lane_datasets_v1/straight_train_recovery_01 \
  --out data/recovery-mild7-trial-v1

"$python" -m npu_train evaluate --split val \
  --data data/recovery-mild7-trial-v1 \
  --checkpoint runs/normal-group-all-mild7-gpu-v1/final.pt \
  --out runs/recovery-mild7-baseline-val-v1

"$python" -m npu_train train \
  --data data/recovery-mild7-trial-v1 \
  --config validation/recovery_mild7_trial_config.json \
  --out runs/recovery-mild7-finetune-v1 \
  --init-checkpoint runs/normal-group-all-mild7-gpu-v1/final.pt \
  --device cuda --allow-no-test \
  --low-speed-weight 1.5 --mild-steer-weight 2 \
  --selection-low-speed-mix 0.25

"$python" -m npu_train evaluate --split val \
  --data data/recovery-mild7-trial-v1 \
  --checkpoint runs/recovery-mild7-finetune-v1/best.pt \
  --out runs/recovery-mild7-candidate-val-v1

for band in '5 30' '30 60'; do
  read -r low high <<< "$band"
  "$python" validation/compare_recovery_predictions.py \
    --baseline runs/recovery-mild7-baseline-val-v1/val_predictions.csv \
    --candidate runs/recovery-mild7-candidate-val-v1/val_predictions.csv \
    --min-speed "$low" --max-speed "$high" --min-steer 2
done
```

Return the build report, training epoch logs, evaluation metrics, and both comparison outputs for review. Keep the existing AI-G deployment until the new checkpoint improves correction direction and size on both speed bands. The `best.pt` is selected from 17 held-out episodes and therefore must not be reported as a route-independent result. If the new camera view differs from the deployed one, collect matching frames or correct the camera before porting.
