# Dave2 small convolutional head trial

## Motivation and observed baseline

The existing speed model has 252,219 parameters: 131,348 convolutional feature
parameters and 120,871 FC head parameters. Its final feature map is 64x1x18.
Fine-tuning the FC model reached its lowest validation MAE at epoch 1/5; later
training loss continued to decline, while validation MAE rose. The same-session
validation split and weighted training loss mean this is compatible with, but
does not prove, overfitting.

Observed 50% *weight*-interpolated checkpoint on the identical 528 recovery
validation frames: overall MAE 3.664, 5–30 km/h MAE 4.413 versus original
4.183, and 13/55 near-zero-label low-speed frames predicted steering >= +3,
versus 0/55 for the original. This checkpoint is not a deployment candidate.

## New model

The original feature extractor is unchanged. A convolution-only head takes
64x1x18 through Conv(64,32,1x3), Conv(32,16,1x3), and Conv(16,1,1x14), with
ReLU between them and final flatten to [N,1]. The last full-width kernel keeps
horizontal position. It has 7,953 head parameters; total 139,301 (~44.8%
fewer than the original). The training input, speed bar, target sign, and
preprocessing remain identical. Transfer only the old convolutional backbone;
the new head starts randomly initialized. Preserve all existing checkpoints.

## GPU experiment (run on the user's Ubuntu terminal)

```bash
set -e
cd /home/oasis/NPUDrive/NPUDrive-training
python=/mnt/d/NPUDrive-venvs/dave2-cu121/bin/python
"$python" - <<'PY'
import torch
from npu_train.models import make_model
m = make_model('speed_fconv')
assert m(torch.zeros(2, 3, 66, 200)).shape == (2, 1)
print('fconv params', sum(p.numel() for p in m.parameters()))
PY

"$python" -m npu_train train \
  --data data/recovery-mild7-trial-v1 \
  --config validation/recovery_fconv_trial_config.json \
  --out runs/recovery-fconv-trial-v1 \
  --init-backbone-checkpoint runs/normal-group-all-mild7-gpu-v1/final.pt \
  --freeze-backbone-epochs 1 --backbone-lr-scale 0.2 \
  --device cuda --allow-no-test \
  --low-speed-weight 1.5 --mild-steer-weight 2 \
  --selection-low-speed-mix 0.4

"$python" -m npu_train evaluate --split val \
  --data data/recovery-mild7-trial-v1 \
  --checkpoint runs/recovery-fconv-trial-v1/best.pt \
  --out runs/recovery-fconv-trial-v1-val

for band in '5 30' '30 60'; do
  read -r low high <<< "$band"
  "$python" validation/compare_recovery_predictions.py \
    --baseline runs/recovery-mild7-baseline-val-v1/val_predictions.csv \
    --candidate runs/recovery-fconv-trial-v1-val/val_predictions.csv \
    --min-speed "$low" --max-speed "$high" --min-steer 2
done
```

## Observed result (user ran the GPU experiment)

- Shape [2,1] and 139,301 parameters confirmed; CUDA training completed for 6
  epochs. `best.pt` is epoch 1, when the feature extractor was still frozen.
  Train loss fell from 2.625 to 2.014 through epoch 6, while validation MAE
  worsened from 2.864 to 3.090. This trend alone cannot identify the cause.
- Overall validation MAE: old FC 4.526, FC fine-tune 3.116, FConv 2.864.
  A constant **zero output** scores 2.863 on these very same 528 labels, so
  the attractive overall FConv MAE is not useful evidence of lane recovery.
- At 5–30 km/h (102 frames), FConv MAE 3.582 versus zero-output 2.420 and
  original FC 4.183. On the 47 examples with |target|>=2, FConv predicted
  mean magnitude 0.93 versus target 4.59; right-sign accuracy fell from
  9/26 to 6/26. On 55 near-zero target frames, FConv predicted >=+3 on 20,
  versus 0 for the original FC.
- At 30–60 km/h, the 197 steering examples with |target|>=2 have FConv
  predicted magnitude 1.51 versus target 5.33. The model attenuates correction.
- The training set contains 7,575/12,738 frames with |label|<2 (6,342 normal
  and 1,233 recovery), despite extra loss weight on mild steering. The
  validation set has 284/528 near-zero labels. This distribution helps explain
  why overall MAE can reward small outputs, but it does not prove that class
  frequency alone caused the head collapse.
- **Decision:** do not export or deploy this FConv checkpoint. The small head
  has collapsed toward weak steering on this validation. Whether the cause is
  insufficient capacity, noisy/manual steering labels, camera changes, or
  imbalance cannot be determined from these logs alone. Preserve the original
  model on AI-G and use a separate, clear lane-offset evaluation before any
  architecture comparison is promoted to a driving test.

## Isolated live trial requested by the user

The user subsequently requested a short board trial before revising evaluation
criteria. The initial FConv ONNX exported successfully, but the Enlight SDK
reported its final 1x14 convolution incompatible with the NPU maximum 7x7
kernel. The SDK continued into quantization despite reporting incompatibility;
the Ubuntu session then ended. An out-of-memory cause for that shutdown has
not been verified. No binary or board trial was produced.

The original checkpoint and failed build logs remain intact. A new,
independently trained `speed_fconv_aig` architecture with kernels no larger
than 1x7 is prepared; export, porting, and driving evaluation are pending. The
revised staging script rejects nonzero SDK incompatibility before PTQ. Any
later live trial remains exploratory, with the original mild7 deployment
available for rollback.

## AI-G-compatible retraining result (2026-12-09)

The user trained `speed_fconv_aig` on CUDA with 12,738 training images and 528
held-out recovery images. The model has 140,217 parameters and output shape
[N,1]. Its best checkpoint is epoch 1 (validation MAE 2.778, RMSE 3.543);
validation MAE rose to 3.132 by epoch 6 as training loss fell. This is an
episode split within one recording session, not an independent road test.
The zero-output MAE on this split is about 2.863.

Comparing the same held-out frames with the original mild7 checkpoint:

| speed and target | count | mild7 correct sign | compatible FConv correct sign | mild7 MAE | compatible FConv MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5–30 km/h, target <= -2 | 21 | 17 | 6 | 3.43 | 4.29 |
| 5–30 km/h, target >= +2 | 26 | 9 | 21 | 6.36 | 3.68 |
| 30–60 km/h, target <= -2 | 109 | 105 | 84 | 4.10 | 4.21 |
| 30–60 km/h, target >= +2 | 88 | 47 | 74 | 4.98 | 4.22 |

At 5–30 km/h with near-zero target (|target|<2), the candidate predicted >=+3
on 23/55 images, compared with 0/55 for mild7. This creates a concrete
right-drift concern despite the lower overall MAE. No compatible bundle has
been built or driven yet.
