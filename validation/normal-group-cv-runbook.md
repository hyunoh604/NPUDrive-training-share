# Normal-data-only Dave2, session-grouped cross-validation

**2026-12-09 result: pause before final all-data training.** The completed folds selected epochs 15, 1, and 2, so the mechanical median of two is not a reliable final duration. Fold 2's selected low-speed MAE (5.406) is slightly worse than always-zero steering (5.379). Fold 3's mild low-speed sign accuracy later falls to about 0.50. Keep all saved checkpoints and inspect left/right predictions before choosing a final training recipe. The final all-data command below is retained for reference, not ready to run.

## Decision

No separate offline test partition for this iteration. The existing six recorded sessions (10,337 selected images) are used in three session-held-out folds, then all images train the final model. Board driving on a chosen nearly straight route at 15–25 km/h is the acceptance test. An on-road test repeated while tuning becomes development feedback, so record route, start position, speed, AUTO status, departure direction and distance/time, and avoid claiming independent generalization from repeated attempts.

Frames in one session must stay in the same fold. The three held-out session groups are: (1) `05`, (2) `03`, `03_002`, `04_001`, and (3) `06`, `07`. Approximate validation sizes are 3827/3703/2807. They each contain low-speed steering examples of both signs. Repeated driving of the same road across sessions can still make CV optimistic. The old road-v2 checkpoint was already trained on some of these sessions and must **not** initialize the fold models. Each fold and the final all-data model start from fresh random initialization. No checkpointer reads the former test session as an independent test after it enters CV/training.

Checked from the existing CSV at 5–30 km/h (left/right means labels <=-2/>=+2): fold 1 has 220 frames, 157 left and 62 right; fold 2 has 368, 122 left and 75 right; fold 3 has 356, 49 left and 139 right. Checkpoint selection includes low-speed MAE; the summary additionally prints the sign accuracy for mild low-speed commands. This is a grouped validation of recorded normal driving, not a lane-departure test.

## Commands for the user's Ubuntu terminal

No AI-G, D3-G, or ETS2 operation is needed for this offline stage. The script keeps source images/CSVs intact and uses hard links in new directories. Run once; output paths deliberately refuse replacement.

```bash
cd /home/oasis/NPUDrive/NPUDrive-training
./.venv/bin/python validation/build_normal_group_cv.py \
  --source data/team-dec08-road --out data/normal-group-cv-v1
```

Train each fold with the same 20-epoch configuration, speed weight, mild-steer weight, and checkpoint selection rule. The previous scratch experiment's best validation score was still improving at its last (10th) epoch, so 12 epochs would be an especially weak scratch trial. This is three separate fresh models and may take a while on the MX250.

```bash
for fold in fold_1 fold_2 fold_3; do
  ./.venv/bin/python -m npu_train train \
    --data "data/normal-group-cv-v1/$fold" \
    --config validation/normal_group_cv_config.json \
    --out "runs/normal-group-cv-v1/$fold" \
    --allow-no-test \
    --low-speed-weight 3 \
    --mild-steer-weight 2 \
    --selection-low-speed-mix 0.5 || break
done
./.venv/bin/python validation/summarize_normal_group_cv.py --run-root runs/normal-group-cv-v1 --data-root data/normal-group-cv-v1
```

If one fold fails, stop there and share its error rather than training a final model. Review all three fold MAEs and low-speed counts. The earlier plan used the median best epoch for the final all-data fit; the completed results invalidate that shortcut, so do not run the final fit yet.

For the completed run this step is **on hold**. First evaluate the existing fold checkpoints (no retraining):

```bash
for fold in fold_1 fold_2 fold_3; do
  ./.venv/bin/python -m npu_train evaluate --split val \
    --data "data/normal-group-cv-v1/$fold" \
    --checkpoint "runs/normal-group-cv-v1/$fold/best.pt" \
    --out "runs/normal-group-cv-v1-diagnostics/$fold" || break
done
./.venv/bin/python validation/analyze_group_cv_predictions.py \
  --eval-root runs/normal-group-cv-v1-diagnostics
```

```bash
epochs="$(./.venv/bin/python validation/summarize_normal_group_cv.py --run-root runs/normal-group-cv-v1 --epochs-only)"
./.venv/bin/python -m npu_train train \
  --data data/normal-group-cv-v1/all \
  --config validation/normal_group_cv_config.json \
  --out runs/normal-group-all-v1 \
  --train-all --epochs "$epochs" --schedule-epochs 20 \
  --low-speed-weight 3 --mild-steer-weight 2
```

Share the fold summary, final `history.json`, and any errors. A lower offline validation MAE does not establish stable lane following. If the three folds show inconsistent low-speed error or one-sided predictions, reconsider the objective before board porting. If acceptable, export `final.pt` to a **new** ONNX/artifact directory using a fold dataset for input parity (not for model selection), quantize it under a new AI-G experiment directory, and compare real straight-lane drives against preserved road-v2. No training, export, port, or road drive has been executed in this session.

## What was checked locally

- The builder refuses unknown sessions, duplicate/missing images, and existing outputs. A synthetic six-session smoke check confirmed disjoint train/validation groups and all six sessions in final training.
- The summary script's median epoch rule passed a synthetic three-fold smoke check.
- Python source/JSON syntax was checked on Windows. The active PyTorch/WSL training environment is accessible to the user but not executable from this assistant's current terminal.
