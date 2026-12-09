"""Merge the preserved road dataset with new, session-disjoint recovery data.

Usage: python validation/merge_recovery_dataset.py --base data/team-dec08-road
       --new data/straight-recovery-only-v1 --out data/straight-lane-v1
Run from NPUDrive-training. Inputs and their train/val/test membership are unchanged.
"""

import argparse
import csv
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile

SPLITS = ("train", "val", "test")
FIELDS = ("image_path", "label_x", "speed_kmh", "session_id", "split",
          "driving_type", "episode_id", "frame_ts_ms", "telemetry_ts_ms", "sample_id")


def read_rows(root):
    result = {}
    sessions = {}
    images = set()
    for split in SPLITS:
        with (root / f"{split}.csv").open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if set(FIELDS) - set(reader.fieldnames or ()):
                raise ValueError(f"{root}/{split}.csv: missing fields")
            rows = list(reader)
        if not rows:
            raise ValueError(f"{root}: empty {split} partition")
        for row in rows:
            if row["split"] != split:
                raise ValueError(f"{root}: incorrect split tag for {row['image_path']}")
            session = row["session_id"]
            if not session or (session in sessions and sessions[session] != split):
                raise ValueError(f"{root}: session overlaps splits: {session}")
            sessions[session] = split
            rel = PurePosixPath(row["image_path"])
            if rel.is_absolute() or ".." in rel.parts or rel.parts[:1] != ("images",):
                raise ValueError(f"{root}: unsafe image path {rel}")
            if str(rel) in images or not (root / str(rel)).is_file():
                raise ValueError(f"{root}: missing or duplicate image {rel}")
            images.add(str(rel))
        result[split] = rows
    return result, sessions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--new", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    base, extra, out = (p.resolve() for p in (args.base, args.new, args.out))
    if out.exists():
        raise FileExistsError(out)
    base_rows, base_sessions = read_rows(base)
    new_rows, new_sessions = read_rows(extra)
    if base_sessions.keys() & new_sessions.keys():
        raise ValueError(f"Overlapping session IDs: {base_sessions.keys() & new_sessions.keys()}")
    if not any(row["driving_type"] == "recovery" for row in new_rows["train"]):
        raise ValueError("New training split has no real recovery data")
    if not any(row["driving_type"] == "recovery" for row in new_rows["test"]):
        raise ValueError("New held-out test split has no real recovery data")
    all_paths = [r["image_path"] for rows in base_rows.values() for r in rows]
    new_paths = [r["image_path"] for rows in new_rows.values() for r in rows]
    if set(all_paths) & set(new_paths):
        raise ValueError("Image output paths overlap; choose distinct session names")

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".merge-recovery-", dir=out.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        for source, paths in ((base, all_paths), (extra, new_paths)):
            for name in paths:
                destination = staging / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(source / name, destination)
                except OSError:
                    shutil.copy2(source / name, destination)
        report = {"base": str(base), "new": str(extra), "splits": {},
                  "base_sessions": base_sessions, "new_sessions": new_sessions}
        for split in SPLITS:
            rows = base_rows[split] + new_rows[split]
            with (staging / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            report["splits"][split] = {
                "base": len(base_rows[split]), "new": len(new_rows[split]),
                "new_recovery": sum(r["driving_type"] == "recovery" for r in new_rows[split]),
            }
        (staging / "merge_report.json").write_text(json.dumps(report, indent=2) + "\n")
        staging.rename(out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
