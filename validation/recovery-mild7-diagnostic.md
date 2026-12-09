# Recovery fine-tuning diagnostic

Inputs: `runs/recovery-mild7-baseline-val-v1/val_predictions.csv`,
`runs/recovery-mild7-candidate-val-v1/val_predictions.csv` on the same 528 held-out
recovery frames. This is an episode split within one capture, not a route-held-out test.

| Metric | Original mild7 | Fine-tuned epoch 1 |
| --- | ---: | ---: |
| Overall MAE | 4.526 | 3.116 |
| 5–30 km/h MAE (102) | 4.183 | 4.194 |
| 40–60 km/h MAE (207) | 4.586 | 2.529 |
| 5–30 km/h left sign, abs target >= 2 (21) | 17/21 | 14/21 |
| 5–30 km/h right sign, abs target >= 2 (26) | 9/26 | 11/26 |
| 30–60 km/h left sign (109) | 105/109 | 76/109 |
| 30–60 km/h right sign (88) | 47/88 | 77/88 |
| Near-zero label but prediction >= +3 (284) | 9 | 24 |

The fine-tuned model improves the global MAE mainly by shrinking previously
strong negative outputs and increasing positive signs. Some validation images
with near-zero human joystick labels contain a road curve, so `prediction >= +3`
is only a *label disagreement*, not a proven unsafe right turn. The low-speed
failure mode is not resolved by the five-epoch candidate. Do not replace the
current deployment solely on overall MAE.

An offline **prediction-only** linear blend suggests alpha=0.5 is a useful
middle point: overall MAE 3.61, 5–30 MAE 4.10, 30–60 MAE 3.49; left/right
sign across abs target >= 2 approximately 90%/58%; near-zero target prediction
>=+3 is 6/284. These numbers are *not* metrics for the weight-interpolated
checkpoint: the real network must be evaluated again. Source checkpoints and
the AI-G deployment are preserved.

Next trial: create weight interpolation alpha=0.5 and 0.75 using
`validation/interpolate_dave2_checkpoints.py`, evaluate both on the same
`data/recovery-mild7-trial-v1` validation set, and compare 5–30 and 30–60 km/h
left/right sign and MAE before choosing a board candidate. The final gate is a
low-speed shadow-inference comparison with the live camera and then a supervised
AUTO drive; neither has been performed for this candidate.
