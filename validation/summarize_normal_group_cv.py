"""Summarize three session-held-out training histories and choose a final epoch.

The fixed rule is the median best epoch across folds. The all-data training
then uses this epoch count without validation or a held-out offline test.
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--data-root", type=Path,
                        help="Add zero-steering baseline MAE for each held-out fold")
    parser.add_argument("--epochs-only", action="store_true")
    parser.add_argument("--epoch-metric", choices=("score", "mild"), default="score",
                        help="Choose best epoch by the training selection score or 5-30 km/h mild-steer MAE")
    args = parser.parse_args()
    best_epochs = []
    for name in ("fold_1", "fold_2", "fold_3"):
        history_path = args.run_root / name / "history.json"
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if not history or len({entry["epoch"] for entry in history}) != len(history):
            raise ValueError(f"Empty or duplicate epoch in {history_path}")
        if args.epoch_metric == "mild":
            best = min(history, key=lambda row: row["val"]["speed_5_30_mild"]["mae"])
        else:
            best = min(history, key=lambda row: row["selection_score"])
        val = best["val"]
        if "speed_5_30" not in val:
            raise ValueError(f"No low-speed validation in {history_path}")
        mild = val.get("speed_5_30_mild", {})
        zero_text = ""
        if args.data_root and not args.epochs_only:
            with (args.data_root / name / "val.csv").open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            low_rows = [r for r in rows if 5 <= float(r["speed_kmh"]) <= 30]
            if not rows or not low_rows:
                raise ValueError(f"Missing low-speed examples in {args.data_root / name}")
            zero_all = sum(abs(float(r["label_x"])) for r in rows) / len(rows)
            zero_low = sum(abs(float(r["label_x"])) for r in low_rows) / len(low_rows)
            zero_text = (f" zero_MAE={zero_all:.3f} zero_low_MAE={zero_low:.3f}"
                         f" low_gain={(zero_low - val['speed_5_30']['mae']) / zero_low:.1%}")
        best_epochs.append(best["epoch"])
        if not args.epochs_only:
            print(f"{name}: best_epoch={best['epoch']} score={best['selection_score']:.3f} "
                  f"overall_MAE={val['all']['mae']:.3f} "
                  f"5-30_kmh_MAE={val['speed_5_30']['mae']:.3f} "
                  f"5-30_n={val['speed_5_30']['n']} "
                  f"mild_n={mild.get('n', 0)} "
                  f"mild_sign={mild.get('sign_accuracy', float('nan')):.3f}"
                  f"{zero_text}")
    final_epochs = int(median(best_epochs))
    if args.epochs_only:
        print(final_epochs)
    else:
        print(f"final_all_data_epochs={final_epochs} "
              f"(median of {best_epochs}, metric={args.epoch_metric})")


if __name__ == "__main__":
    main()
