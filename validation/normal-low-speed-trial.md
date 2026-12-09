# Normal-data-only low-speed Dave2 trial

**Superseded by `normal-group-cv-runbook.md`.** This earlier single-split fine-tune is retained as a record; do not run its commands for the current three-fold, all-data training plan.

Goal: compare one new checkpoint trained only from the existing normal-driving `data/team-dec08-road` split against the preserved road-v2 model. No recovery data, new capture, or board deployment is required for this offline trial.

## Evidence before training

- At 5–30 km/h, the existing split has 719 train, 98 validation, and 127 independent test images. The test set has 14 labels <=-2 (mean -5.34), no labels >=+2, and 113 near-zero labels. Road-v2 predictions on those 14 left labels average -0.07, mean absolute predicted magnitude ~0.31, versus target magnitude ~5.34. Its old test MAE on those 14 is 5.27; the earlier baseline had 8.60 and pointed the wrong way on all 14. This is evidence of understeering and limited directional coverage in that test, not proof of right-edge recovery behavior.
- The existing split IDs remain unchanged. The original road-v2 checkpoint and ONNX/AI-G package are not overwritten. Training selection uses only validation MAE, with half weight on its 5–30 km/h subset. The independent test is consulted once for this candidate.

## Prepared experiment

`normal_low_speed_config.json` initializes the existing road-v2 Dave2, trains five epochs at learning rate 1e-4, keeps the established RGB/ROI/top-speedbar contract, and does not enable synthetic shifts. New optional CLI weights in `npu_train/__main__.py` multiply the loss of 5–30 km/h images by 3 and mild steering labels (2 <= abs(label) < 10) by 2; all defaults remain 1 for old commands. Validation checkpoint selection uses half overall MAE and half 5–30 km/h MAE. Values are first-trial hypotheses, not confirmed optimum.

In the user's **Ubuntu** terminal (not AI-G or D3-G):

```bash
cd /home/oasis/NPUDrive/NPUDrive-training
./.venv/bin/python -m npu_train train \
  --data data/team-dec08-road \
  --config validation/normal_low_speed_config.json \
  --init-checkpoint runs/team-dec08-road-tuned/best.pt \
  --out runs/normal-low-speed-v1 \
  --low-speed-weight 3 \
  --mild-steer-weight 2 \
  --selection-low-speed-mix 0.5

./.venv/bin/python -m npu_train evaluate \
  --data data/team-dec08-road \
  --checkpoint runs/normal-low-speed-v1/best.pt \
  --out runs/normal-low-speed-v1-eval

./.venv/bin/python validation/compare_recovery_predictions.py \
  --baseline runs/team-dec08-road-tuned-eval/test_predictions.csv \
  --candidate runs/normal-low-speed-v1-eval/test_predictions.csv \
  --driving-type normal --min-steer 2
```

Send `runs/normal-low-speed-v1/history.json`, `runs/normal-low-speed-v1-eval/test_metrics.json`, and the final comparison output. Check whether the left-command mean magnitude and sign improve while overall error stays reasonable. Right-command test coverage is zero, so hold off on success claims. If the candidate merits a road test, export it to a new ONNX directory, verify parity, port to a new AI-G experiment folder, and compare lane departure on the same low-speed nearly straight route; preserve road-v2 as rollback. None of these commands has been run by the assistant because this session cannot execute WSL/PyTorch; only source syntax, JSON, and comparison tooling were checked with local Windows Python.
