"""Build three session-held-out folds and one all-data train set from road-v2.

Uses hard links for existing images. Original CSVs, images, and checkpoints are
never changed. No test.csv is made; the acceptance test is a new board drive.
"""

import argparse
import csv
import errno
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile


FOLDS = {
    "fold_1": {"train_curve_pilot_05"},
    "fold_2": {"train_curve_pilot_03", "train_curve_pilot_03_002", "train_curve_pilot_04_001"},
    "fold_3": {"train_curve_pilot_06", "train_curve_pilot_07"},
}


def read_source(root):
    with (root / "labels.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        if not {"image_path", "session_id", "split", "label_x", "speed_kmh"} <= set(fields):
            raise ValueError("Source labels.csv is missing required columns")
        rows = list(reader)
    sessions = {r["session_id"] for r in rows}
    expected = set().union(*FOLDS.values())
    if sessions != expected or not rows:
        raise ValueError(f"Expected sessions {expected}, got {sessions}")
    paths = set()
    for row in rows:
        rel = PurePosixPath(row["image_path"])
        if rel.is_absolute() or ".." in rel.parts or rel.parts[:1] != ("images",):
            raise ValueError(f"Unsafe image path: {rel}")
        if str(rel) in paths or not (root / str(rel)).is_file():
            raise ValueError(f"Duplicate or missing image: {rel}")
        paths.add(str(rel))
    return fields, rows, paths


def link_images(source, target, paths):
    for name in paths:
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source / name, dest)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            shutil.copy2(source / name, dest)


def write_csv(path, fields, rows, split):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({**r, "split": split} for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    fields, rows, paths = read_source(source)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".group-cv-", dir=out.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        report = {"source": str(source), "total": len(rows), "folds": {}}
        for name, held_out in FOLDS.items():
            fold = stage / name
            fold.mkdir()
            link_images(source, fold, paths)
            val = [r for r in rows if r["session_id"] in held_out]
            train = [r for r in rows if r["session_id"] not in held_out]
            write_csv(fold / "train.csv", fields, train, "train")
            write_csv(fold / "val.csv", fields, val, "val")
            low_speed = [r for r in val if 5 <= float(r["speed_kmh"]) <= 30]
            report["folds"][name] = {"val_sessions": sorted(held_out),
                                    "train": len(train), "val": len(val),
                                    "val_speed_5_30": len(low_speed),
                                    "val_left_at_least_2": sum(float(r["label_x"]) <= -2 for r in low_speed),
                                    "val_right_at_least_2": sum(float(r["label_x"]) >= 2 for r in low_speed)}
        full = stage / "all"
        full.mkdir()
        link_images(source, full, paths)
        write_csv(full / "train.csv", fields, rows, "train")
        (stage / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
