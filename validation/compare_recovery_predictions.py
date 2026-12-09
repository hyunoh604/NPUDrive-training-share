"""Compare two checkpoints on the same held-out recovery frames.

Each argument is a test_predictions.csv emitted by `python -m npu_train evaluate`
using the same merged dataset. The CSVs must have matching image paths and targets.
"""

import argparse
import csv
import math
from pathlib import Path


def load(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {r["image_path"]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate image_path in {path}")
    return indexed


def summarize(rows, threshold, driving_type, min_speed, max_speed):
    band = [r for r in rows if r["driving_type"] == driving_type
            and min_speed <= abs(float(r["speed_kmh"])) <= max_speed]
    chosen = [r for r in band if abs(float(r["target"])) >= threshold]
    output = {}
    for side, part in (("all", chosen),
                       ("left_command", [r for r in chosen if float(r["target"]) < 0]),
                       ("right_command", [r for r in chosen if float(r["target"]) > 0])):
        if not part:
            output[side] = {"n": 0}
            continue
        pairs = [(float(r["target"]), float(r["prediction"])) for r in part]
        output[side] = {
            "n": len(pairs),
            "mae": sum(abs(y - p) for y, p in pairs) / len(pairs),
            "correct_sign_fraction": sum(y * p > 0 for y, p in pairs) / len(pairs),
            "mean_target_magnitude": sum(abs(y) for y, _ in pairs) / len(pairs),
            "mean_predicted_magnitude": sum(abs(p) for _, p in pairs) / len(pairs),
        }
    neutral = [r for r in band if abs(float(r["target"])) < threshold]
    output["near_zero_target"] = {
        "n": len(neutral),
        "prediction_ge_plus3": sum(float(r["prediction"]) >= 3 for r in neutral),
        "prediction_le_minus3": sum(float(r["prediction"]) <= -3 for r in neutral),
    }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--min-steer", type=float, default=2.0)
    parser.add_argument("--min-speed", type=float, default=5.0)
    parser.add_argument("--max-speed", type=float, default=30.0)
    parser.add_argument("--driving-type", choices=("normal", "recovery"), default="recovery")
    args = parser.parse_args()
    if not math.isfinite(args.min_steer) or args.min_steer <= 0:
        raise ValueError("--min-steer must be positive and finite")
    if not 0 <= args.min_speed <= args.max_speed or not math.isfinite(args.max_speed):
        raise ValueError("Invalid speed range")
    before, after = load(args.baseline), load(args.candidate)
    if before.keys() != after.keys():
        raise ValueError("Baseline/candidate evaluated on different image sets")
    for name in before:
        a, b = before[name], after[name]
        if (a["target"], a["speed_kmh"], a["driving_type"]) != (b["target"], b["speed_kmh"], b["driving_type"]):
            raise ValueError(f"Label or speed differs for {name}")
    for label, rows in (("baseline", before.values()), ("candidate", after.values())):
        print(label, summarize(rows, args.min_steer, args.driving_type,
                               args.min_speed, args.max_speed))


if __name__ == "__main__":
    main()
