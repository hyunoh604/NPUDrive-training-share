import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def draw_input(road, speed, mode, background=64, foreground=192):
    if mode == "roi":
        return road
    result = road.copy()
    band = result[:4]
    band[:] = background
    half = math.floor(min(120.0, max(0.0, speed)) / 120.0 * 100 + 0.5)
    band[:, 100 - half:100 + half] = foreground
    return result


def load_road(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size == (1280, 720):
            image = image.crop((170, 360, 1110, 670))
            image = image.resize((200, 66), Image.Resampling.BILINEAR)
        if image.size != (200, 66):
            raise ValueError(f"{path}: expected 1280x720 raw or 200x66 ROI")
        return np.array(image, dtype=np.uint8)


def finite(row, field):
    value = float(row[field])
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite for {row['image_path']}")
    return value


class SteeringDataset(Dataset):
    def __init__(self, root, split, cfg):
        self.root = Path(root).resolve()
        self.cfg = cfg
        self.split = split
        self.flip_probability = cfg.get("flip_probability", 0.0) if split == "train" else 0.0
        self.brightness_jitter = cfg.get("brightness_jitter", 0.0) if split == "train" else 0.0
        self.shift_pixels = cfg.get("shift_pixels", 0) if split == "train" else 0
        self.shift_steering_per_pixel = cfg.get("shift_steering_per_pixel", 0.0)
        self.road_cache = {} if cfg.get("cache_road_images") else None
        manifest = self.root / f"{split}.csv"
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"image_path", "label_x", "session_id"}
            if cfg["model"] != "roi":
                required.add("speed_kmh")
            if cfg["offset_frames"] or cfg["common_margin"]:
                required.add("frame_ts_ms")
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{manifest}: missing columns {sorted(missing)}")
            rows = list(reader)
        self.sessions = set()
        self.paths = set()
        self.blocks = set()
        self.block_times = defaultdict(list)
        self.unblocked_sessions = set()
        groups = defaultdict(list)
        for row in rows:
            session = row["session_id"].strip()
            if not session or row.get("split", split).strip().lower() != split:
                raise ValueError(f"{manifest}: invalid session or split for {row}")
            path = (self.root / row["image_path"]).resolve()
            if not path.is_relative_to(self.root) or not path.is_file():
                raise ValueError(f"{manifest}: invalid image path {path}")
            if path in self.paths:
                raise ValueError(f"{manifest}: duplicate image path {path}")
            self.paths.add(path)
            self.sessions.add(session)
            target = finite(row, "label_x") * cfg["label_multiplier"]
            speed = finite(row, "speed_kmh") if row.get("speed_kmh") else 0.0
            if cfg["model"] != "roi" and not row.get("speed_kmh"):
                raise ValueError(f"Missing speed for {path}")
            kind = row.get("driving_type", "").strip()
            episode = row.get("episode_id", "").strip()
            if kind == "recovery" and not episode and (cfg["offset_frames"] or cfg["common_margin"]):
                raise ValueError(f"{manifest}: recovery offset requires episode_id")
            block = row.get("split_block", "")
            timestamp = finite(row, "frame_ts_ms") if block or cfg["offset_frames"] or cfg["common_margin"] else 0
            if block:
                self.blocks.add((session, block))
                self.block_times[session].append(timestamp)
            else:
                self.unblocked_sessions.add(session)
            groups[(session, block, kind, episode)].append((timestamp, path, speed, target, kind))
        self.records = []
        offset = cfg["offset_frames"]
        margin = max(abs(offset), cfg["common_margin"])
        for part in groups.values():
            part.sort(key=lambda row: row[0])
            start = 0
            for i in range(1, len(part) + 1):
                if i == len(part) or (margin and not 0 < part[i][0] - part[i - 1][0] <= cfg["max_gap_ms"]):
                    for j in range(start + margin, i - margin):
                        _, path, speed, _, kind = part[j]
                        self.records.append((path, speed, part[j + offset][3], kind))
                    start = i
        if not self.records:
            raise ValueError(f"{manifest}: no usable samples")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        path, speed, target, kind = self.records[idx]
        if self.road_cache is None:
            road = load_road(path)
        else:
            if path not in self.road_cache:
                self.road_cache[path] = load_road(path)
            road = self.road_cache[path]
        if self.brightness_jitter:
            gain = torch.empty(()).uniform_(1 - self.brightness_jitter, 1 + self.brightness_jitter).item()
            road = np.clip(road.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        if self.flip_probability and torch.rand(()).item() < self.flip_probability:
            road = np.ascontiguousarray(road[:, ::-1])
            target = -target
        if self.shift_pixels and torch.rand(()).item() < 0.35:
            shift = int(torch.randint(-self.shift_pixels, self.shift_pixels + 1, ()).item())
            columns = np.clip(np.arange(road.shape[1]) - shift, 0, road.shape[1] - 1)
            road = road[:, columns]
            # Moving the apparent road right calls for a positive (right) correction.
            target += shift * self.shift_steering_per_pixel
        pixels = draw_input(road, speed, self.cfg["model"], self.cfg["band_background"], self.cfg["band_foreground"])
        x = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0)
        return x, torch.tensor([target], dtype=torch.float32), kind or "unknown", speed


def check_splits(datasets):
    for i, left in enumerate(datasets):
        for right in datasets[i + 1:]:
            if left.paths & right.paths or left.blocks & right.blocks:
                raise ValueError(f"Block or image overlap between {left.split} and {right.split}")
            for session in left.sessions & right.sessions:
                left_times = left.block_times[session]
                right_times = right.block_times[session]
                if session in left.unblocked_sessions or session in right.unblocked_sessions:
                    raise ValueError(f"Session overlap without block assignments: {session}")
                tagged = sorted([(t, 0) for t in left_times] + [(t, 1) for t in right_times])
                if any(b - a < 1500 for (a, side_a), (b, side_b) in zip(tagged, tagged[1:])
                       if side_a != side_b):
                    raise ValueError(f"Split blocks are less than 1.5 seconds apart: {session}")
