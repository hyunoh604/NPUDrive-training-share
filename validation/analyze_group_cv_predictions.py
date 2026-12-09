"""Inspect held-out fold predictions for low-speed, mild left/right steering.

Input root contains fold_1/val_predictions.csv through fold_3/val_predictions.csv,
generated with `python -m npu_train evaluate --split val`.
"""

import argparse
import csv
from pathlib import Path, PurePosixPath


def summarize(name, rows):
    selected = [r for r in rows if 5 <= abs(float(r["speed_kmh"])) <= 30
                and 2 <= abs(float(r["target"])) < 10]
    if not selected:
        print(f"{name}: no low-speed mild examples")
        return
    for side, part in (("left", [r for r in selected if float(r["target"]) < 0]),
                       ("right", [r for r in selected if float(r["target"]) > 0])):
        if not part:
            print(f"{name} {side}: n=0")
            continue
        labels = [float(r["target"]) for r in part]
        predictions = [float(r["prediction"]) for r in part]
        n = len(part)
        baseline = sum(abs(y) for y in labels) / n
        mae = sum(abs(y - p) for y, p in zip(labels, predictions)) / n
        sign = sum(y * p > 0 for y, p in zip(labels, predictions)) / n
        print(f"{name} {side}: n={n} target_mean={sum(labels)/n:+.2f} "
              f"pred_mean={sum(predictions)/n:+.2f} MAE={mae:.2f} "
              f"zero_MAE={baseline:.2f} sign={sign:.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--eval-root", type=Path)
    inputs.add_argument("--predictions", type=Path,
                        help="Analyze one predictions CSV, including in-sample train predictions")
    args = parser.parse_args()
    if args.predictions:
        with args.predictions.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        summarize(args.predictions.name, rows)
        sessions = sorted({PurePosixPath(r["image_path"]).parts[1] for r in rows})
        for session in sessions:
            summarize(f"  {session}", [r for r in rows
                                     if PurePosixPath(r["image_path"]).parts[1] == session])
        return
    for fold in ("fold_1", "fold_2", "fold_3"):
        path = args.eval_root / fold / "val_predictions.csv"
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        summarize(fold, rows)
        sessions = sorted({PurePosixPath(r["image_path"]).parts[1] for r in rows})
        if len(sessions) > 1:
            for session in sessions:
                summarize(f"  {session}", [r for r in rows
                                         if PurePosixPath(r["image_path"]).parts[1] == session])


if __name__ == "__main__":
    main()
