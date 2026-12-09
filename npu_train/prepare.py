from collections import Counter, defaultdict
import csv
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile


FIELDS = ("image_path", "label_x", "speed_kmh", "session_id", "split", "driving_type",
          "episode_id", "frame_ts_ms", "telemetry_ts_ms", "sample_id")
SPLITS = ("train", "val", "test")


def safe_path(value):
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Unsafe archive path: {value}")
    return path


def read_labels(archive):
    sessions = []
    with tarfile.open(archive, "r|*") as tar:
        for member in tar:
            if member.isfile() and member.name.replace("\\", "/").endswith("raw/label.csv"):
                path = safe_path(member.name)
                if path.parts[-2:] != ("raw", "label.csv"):
                    continue
                with tar.extractfile(member) as source:
                    content = source.read().decode("utf-8-sig")
                with io.StringIO(content, newline="") as stream:
                    sessions.append((path.parent, read_csv_labels(stream, archive)))
    if not sessions:
        raise ValueError(f"{archive}: raw/label.csv not found")
    return sessions


def read_csv_labels(stream, source):
    reader = csv.DictReader(stream)
    required = set(FIELDS) - {"image_path"} | {"frame_path", "collect_on"}
    if missing := required - set(reader.fieldnames or ()):
        raise ValueError(f"{source}: missing columns {sorted(missing)}")
    return list(reader)


def store_image(source, destination, road_png):
    if road_png:
        from PIL import Image
        from .data import load_road

        with destination.open("xb") as stream:
            Image.fromarray(load_road(source)).save(stream, format="PNG", compress_level=1)
    else:
        with destination.open("xb") as stream:
            shutil.copyfileobj(source, stream)


def copy_selected(directory, root, selected, road_png):
    for relative, row in selected.items():
        source = (directory / relative).resolve()
        if not source.is_relative_to(directory) or not source.is_file():
            raise ValueError(f"Missing or invalid frame path: {source}")
        destination = root / row["image_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as stream:
            store_image(stream, destination, road_png)


def select_frames(archive, sessions, split_map, exclusions, fps, max_match, seen, counts):
    chosen = {}
    for raw, rows in sessions:
        buckets = {}
        origins = {}
        for row in sorted(rows, key=lambda r: float(r["frame_ts_ms"])):
            session = row["session_id"].strip()
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", session) or session in {".", ".."}:
                raise ValueError(f"Invalid session ID: {session}")
            if "do_not_train" in session.lower():
                counts["do_not_train"] += 1
                continue
            if row["collect_on"].strip().lower() not in {"1", "true"}:
                counts["collect_off"] += 1
                continue
            t, telemetry, y, speed = (float(row[k]) for k in ("frame_ts_ms", "telemetry_ts_ms", "label_x", "speed_kmh"))
            if not all(map(math.isfinite, (t, telemetry, y, speed))) or abs(y) > 127.01:
                raise ValueError(f"{archive}: invalid timestamp, speed or HID127 label at {row['sample_id']}")
            if any(lo <= t <= hi for lo, hi in exclusions.get(session, [])):
                counts["manually_excluded"] += 1
                continue
            if abs(t - telemetry) > max_match:
                counts["match_gap"] += 1
                continue
            split = split_map[session] if split_map is not None else row["split"].strip().lower()
            if split not in SPLITS:
                raise ValueError(f"{session}: expected train, val or test")
            if seen.setdefault(session, (archive, raw, split)) != (archive, raw, split):
                raise ValueError(f"{session}: repeated across archives, sources or splits")
            source = safe_path(row["frame_path"])
            if len(source.parts) == 1:
                source = PurePosixPath("frames_raw") / source
            source = raw / source
            sample = row["sample_id"].strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]+", sample):
                raise ValueError(f"{session}: invalid sample_id {sample}")
            output_path = f"images/{session}/{sample}{source.suffix.lower()}"
            item = {**row, "session_id": session, "split": split, "image_path": output_path}
            group = (session, row["driving_type"], row["episode_id"])
            if row["driving_type"] not in {"normal", "recovery"}:
                raise ValueError(f"{session}: invalid driving_type {row['driving_type']}")
            grid = (t - origins.setdefault(group, t)) * fps / 1000
            bucket = (*group, math.floor(grid + 0.5))
            distance = abs(grid - bucket[-1])
            if bucket not in buckets or distance < buckets[bucket][0]:
                buckets[bucket] = (distance, source, item)
            counts["matched"] += 1
        for _, source, item in buckets.values():
            if source in chosen:
                raise ValueError(f"{archive}: repeated frame {source}")
            chosen[source] = item
    return chosen


def unpack_selected(archive, root, selected, road_png):
    missing = set(selected)
    with tarfile.open(archive, "r|*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = safe_path(member.name)
            if name not in selected:
                continue
            if name not in missing:
                raise ValueError(f"{archive}: duplicate frame {name}")
            path = root / selected[name]["image_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source:
                store_image(source, path, road_png)
            missing.remove(name)
    if missing:
        raise ValueError(f"{archive}: {len(missing)} referenced images missing; example {next(iter(missing))}")


def prepare(args):
    if args.fps <= 0 or args.match_ms < 0:
        raise ValueError("fps must be positive and match-ms cannot be negative")
    if args.out.exists():
        raise FileExistsError(args.out)
    split_map = json.loads(args.splits.read_text(encoding="utf-8-sig")) if args.splits else None
    exclusions = json.loads(args.exclude.read_text(encoding="utf-8-sig")) if args.exclude else {}
    seen = {}
    counts = Counter()
    job = []
    for archive in args.archives or []:
        if "do_not_train" in archive.name.lower():
            raise ValueError(f"Excluded archive: {archive.name}")
        selected = select_frames(archive, read_labels(archive), split_map, exclusions,
                                 args.fps, args.match_ms, seen, counts)
        job.append((unpack_selected, archive, selected))
    for directory in args.session_dirs or []:
        directory = directory.resolve()
        manifest = directory / "raw" / "label.csv"
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            sessions = [(PurePosixPath("raw"), read_csv_labels(stream, manifest))]
        selected = select_frames(directory, sessions, split_map, exclusions,
                                 args.fps, args.match_ms, seen, counts)
        job.append((copy_selected, directory, selected))
    rows = [r for _, _, selected in job for r in selected.values()]
    if args.road_png:
        for row in rows:
            row["image_path"] = str(Path(row["image_path"]).with_suffix(".png"))
    splits = Counter(r["split"] for r in rows)
    required_splits = SPLITS[:2] if args.allow_no_test else SPLITS
    if any(not splits.get(split) for split in required_splits):
        raise ValueError(f"Session split has missing partitions: {dict(splits)}. Supply a reviewed session-to-split JSON.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".prepare-") as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        for extract, source, selected in job:
            extract(source, staging, selected, args.road_png)
        for key in ("labels", *(split for split in SPLITS if splits[split])):
            with (staging / f"{key}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(r for r in rows if key == "labels" or r["split"] == key)
        by_session = defaultdict(Counter)
        for r in rows:
            y, speed = float(r["label_x"]), float(r["speed_kmh"])
            by_session[r["session_id"]].update([
                r["split"],
                "recovery" if r["driving_type"] == "recovery" else "normal",
                "steer_lt-20" if y < -20 else "steer_gt20" if y > 20 else "steer_center",
                "speed_lt40" if speed < 40 else "speed_40_60" if speed < 60 else "speed_ge60",
            ])
        report = {"archives": [a.name for a in args.archives or []],
                  "session_dirs": [d.name for d in args.session_dirs or []], "counts": dict(counts),
                  "split_counts": {split: splits[split] for split in SPLITS},
                  "sessions": by_session, "target_fps": args.fps, "max_match_ms": args.match_ms,
                  "road_png": args.road_png}
        (staging / "dataset_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.out)
    print(json.dumps(report, indent=2))
