"""Build a reversible Dave2 fine-tuning trial from normal data and real recovery episodes.

The validation set consists of complete, previously unseen recovery episodes.
It is an episode-level diagnostic within one recording session, not a route-held-out test.
"""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import tempfile

FIELDS = ("image_path", "label_x", "speed_kmh", "session_id", "split",
          "driving_type", "episode_id", "frame_ts_ms", "telemetry_ts_ms", "sample_id")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path, required=FIELDS):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or set(required) - set(rows[0]):
        raise ValueError(f"Invalid manifest: {path}")
    return rows


def link_or_copy(src, dst):
    if not dst.parent.is_dir():
        dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path,
                        help="Existing all-normal prepared train-only dataset")
    parser.add_argument("--recovery", required=True, type=Path,
                        help="Copied session containing raw/label.csv")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-speed", type=float, default=5.0)
    parser.add_argument("--match-ms", type=float, default=100.0)
    parser.add_argument("--guard-ms", type=float, default=1500.0)
    parser.add_argument("--plan-only", type=Path,
                        help="Write counts and selected episodes without creating a dataset")
    args = parser.parse_args()
    # Windows Python can open WSL UNC paths, although realpath/resolve may fail
    # with WinError 65; all three command-line paths can be used directly.
    base, recovery, out = args.base, args.recovery, args.out
    if out.exists():
        raise FileExistsError(out)
    if (base / "val.csv").exists() or (base / "test.csv").exists():
        raise ValueError("Base must be the preserved train-only normal dataset")
    base_rows = read_csv(base / "train.csv")
    if any(r["split"] != "train" for r in base_rows):
        raise ValueError("Unexpected base partition")
    raw = recovery / "raw"
    source_rows = read_csv(raw / "label.csv", set(FIELDS) - {"image_path"} | {"frame_path"})
    groups = defaultdict(list)
    skipped = Counter()
    for row in source_rows:
        if row["driving_type"] != "recovery" or row["split"] != "train":
            raise ValueError("Recovery source must contain train-tagged recovery episodes")
        speed, label = float(row["speed_kmh"]), float(row["label_x"])
        frame_t, telemetry_t = float(row["frame_ts_ms"]), float(row["telemetry_ts_ms"])
        if not all(map(math.isfinite, (speed, label, frame_t, telemetry_t))) or abs(label) > 127:
            raise ValueError(f"Invalid source row {row['sample_id']}")
        if speed < args.min_speed:
            skipped["stationary_or_slow"] += 1
            continue
        if abs(frame_t - telemetry_t) > args.match_ms:
            skipped["stale_telemetry"] += 1
            continue
        if not row["episode_id"].startswith(recovery.name + "_ep"):
            raise ValueError(f"Unrecognized episode {row['episode_id']}")
        groups[row["episode_id"]].append(row)

    eligible = {key: value for key, value in groups.items() if len(value) >= 8}
    for key, value in groups.items():
        if key not in eligible:
            skipped["short_episode_frames"] += len(value)
    if len(eligible) < 10:
        raise ValueError("Too few complete recovery episodes for a diagnostic validation split")

    # Cover both steering directions and both speed regimes in validation.
    strata = defaultdict(list)
    for episode, rows in eligible.items():
        labels = [float(r["label_x"]) for r in rows]
        direction = "left" if sum(y < -3 for y in labels) > sum(y > 3 for y in labels) else "right"
        regime = "under30" if statistics.median(float(r["speed_kmh"]) for r in rows) < 30 else "over30"
        strata[(regime, direction)].append(episode)
    rng = random.Random(args.seed)
    validation = set()
    for names in strata.values():
        names.sort()
        rng.shuffle(names)
        validation.update(names[:max(1, round(len(names) * 0.2))])
    val_times = sorted(float(r["frame_ts_ms"]) for ep in validation for r in eligible[ep])
    selected = {"train": [], "val": []}
    for episode, rows in sorted(eligible.items()):
        split = "val" if episode in validation else "train"
        for row in rows:
            t = float(row["frame_ts_ms"])
            if split == "train":
                i = bisect_left(val_times, t)
                if any(abs(t - val_times[j]) < args.guard_ms for j in (i - 1, i) if 0 <= j < len(val_times)):
                    skipped["validation_time_guard"] += 1
                    continue
            source = raw / row["frame_path"]
            if not source.is_file() or source.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                raise ValueError(f"Missing or unexpected frame {source}")
            selected[split].append((source, {**row, "session_id": episode, "split": split,
                                     "image_path": f"images/{episode}/{row['sample_id']}{source.suffix.lower()}"}))
    if not selected["train"] or not selected["val"]:
        raise ValueError("Empty recovery partition")

    report = {"base_csv_sha256": sha256(base / "train.csv"),
              "recovery_csv_sha256": sha256(raw / "label.csv"),
              "original_recovery_frames": len(source_rows),
              "normal_train": len(base_rows), "recovery_train": len(selected["train"]),
              "recovery_val": len(selected["val"]),
              "train_episodes": len(eligible) - len(validation),
              "validation_episodes": sorted(validation), "skipped": dict(skipped),
              "speed_filter": f">={args.min_speed} km/h (no upper speed limit)",
              "match_ms": args.match_ms, "guard_ms": args.guard_ms,
              "evaluation_limit": "Same recording session and route; episode-level diagnostic, not independent road test"}
    if args.plan_only:
        args.plan_only.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".recovery-trial-", dir=out.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        for row in base_rows:
            source = base / row["image_path"]
            if not source.is_file():
                raise ValueError(f"Missing normal frame {source}")
            link_or_copy(source, stage / row["image_path"])
        for split in ("train", "val"):
            for source, row in selected[split]:
                link_or_copy(source, stage / row["image_path"])
            rows = (base_rows if split == "train" else []) + [r for _, r in selected[split]]
            with (stage / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
        (stage / "build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
