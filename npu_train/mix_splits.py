import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .prepare import SPLITS


BLOCK_MS = 10000
EDGE_MS = 750
RATIOS = np.array([0.70, 0.15, 0.15])


def categories(row):
    steer = float(row["label_x"])
    speed = float(row["speed_kmh"])
    return (0 if steer < -20 else 2 if steer > 20 else 1,
            0 if speed < 40 else 2 if speed >= 60 else 1)


def choose_splits(blocks, seed):
    rows = list(blocks.values())
    histograms = np.zeros((len(rows), 9), dtype=int)
    for i, part in enumerate(rows):
        for row in part:
            steer, speed = categories(row)
            histograms[i, 3 * steer + speed] += 1
    rng = np.random.default_rng(seed)
    candidates = rng.choice(3, size=(16384, len(rows)), p=RATIOS)
    assigned = candidates[:, None, :] == np.arange(3)[None, :, None]
    distribution = assigned @ histograms
    totals = histograms.sum(axis=0)
    expected = RATIOS[:, None] * totals
    cost = (((distribution - expected) / np.maximum(totals, 10)) ** 2).sum(axis=(1, 2))
    counts = distribution.sum(axis=2)
    cost += 8 * ((counts / totals.sum() - RATIOS) ** 2).sum(axis=1)
    joint = distribution.reshape(-1, 3, 3, 3)
    for grouped in (joint.sum(axis=2), joint.sum(axis=3)):
        total = grouped.sum(axis=1)
        deviation = (grouped - RATIOS[None, :, None] * total[:, None, :]) / np.maximum(total[:, None, :], 10)
        cost += 4 * (deviation ** 2).sum(axis=(1, 2))
    for steer in (0, 2):
        by_split = joint[:, :, steer, :].sum(axis=2)
        minimum = min(5, by_split[0].sum() // 3)
        cost += 2 * (by_split < minimum).sum(axis=1)
    for session in dict.fromkeys(key[0] for key in blocks):
        indices = [i for i, key in enumerate(blocks) if key[0] == session]
        if len(indices) >= 3:
            cost += 2 * (~assigned[:, :, indices].any(axis=2)).sum(axis=1)
    valid = (counts > 0).all(axis=1)
    if not valid.any():
        raise ValueError("Need enough time blocks to make three nonempty splits")
    best = np.argmin(np.where(valid, cost, np.inf))
    return candidates[best]


def mix(source, output, seed):
    source = source.resolve()
    if output.exists():
        raise FileExistsError(output)
    with (source / "labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames)
        rows = sorted(reader, key=lambda row: (row["session_id"], float(row["frame_ts_ms"])))
    if "split_block" in fields:
        raise ValueError("Use the original prepared dataset as input")
    blocks = defaultdict(list)
    starts = {}
    for row in rows:
        t = float(row["frame_ts_ms"])
        session = row["session_id"]
        block, phase = divmod(t - starts.setdefault(session, t), BLOCK_MS)
        if EDGE_MS <= phase < BLOCK_MS - EDGE_MS:
            blocks[session, int(block)].append(row)
    if len(blocks) < len(SPLITS):
        raise ValueError("Need at least three nonempty time blocks")
    split_indices = choose_splits(blocks, seed)
    result = {split: [] for split in SPLITS}
    for ((_, block), part), index in zip(blocks.items(), split_indices):
        split = SPLITS[index]
        result[split].extend({**row, "split": split, "split_block": str(block)} for row in part)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mixed-") as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        fields.append("split_block")
        for split, part in [*result.items(), ("labels", [r for part in result.values() for r in part])]:
            with (stage / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(part)
            if split == "labels":
                continue
            for row in part:
                relative = Path(row["image_path"])
                image = (source / relative).resolve()
                if relative.is_absolute() or ".." in relative.parts or not image.is_relative_to(source):
                    raise ValueError(f"Invalid image path {relative}")
                dest = stage / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(image, dest)
                except OSError:
                    with image.open("rb") as src, dest.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
        report = {"seed": seed, "block_ms": BLOCK_MS, "edge_guard_ms": EDGE_MS,
                  "excluded_at_edges": len(rows) - sum(map(len, result.values())), "splits": {}}
        for split, part in result.items():
            groups = np.zeros((3, 3), dtype=int)
            for row in part:
                groups[categories(row)] += 1
            report["splits"][split] = {
                "count": len(part), "sessions": sorted({r["session_id"] for r in part}),
                "steering_lt_minus20_middle_gt20": groups.sum(axis=1).tolist(),
                "speed_lt40_40to60_ge60": groups.sum(axis=0).tolist(),
            }
        (stage / "mix_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mix prepared driving sessions by guarded time blocks")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    mix(args.source, args.out, args.seed)
