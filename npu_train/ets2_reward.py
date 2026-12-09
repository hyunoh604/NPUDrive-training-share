"""Score a single ETS2 lane-following episode from Funbit telemetry JSONL."""

import argparse
import json
from pathlib import Path

import numpy as np


WEAR_FIELDS = ("wearEngine", "wearTransmission", "wearCabin", "wearChassis", "wearWheels")


class LaneReward:
    """Follow an ordered target-lane centerline from the start of the route."""

    def __init__(self, route):
        points = np.asarray(route["centerline_xz_m"], dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("The route needs at least two finite [x, z] points")
        self.vectors = np.diff(points, axis=0)
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        if np.any(self.lengths <= 0):
            raise ValueError("Consecutive centerline points must be distinct")
        self.starts = points[:-1]
        self.distances = np.r_[0, np.cumsum(self.lengths)]
        self.max_offset = float(route["max_center_offset_m"])
        if not np.isfinite(self.max_offset) or self.max_offset <= 0:
            raise ValueError("max_center_offset_m must be finite and positive")
        self.max_step = float(route.get("max_step_m", 5.0))
        if not np.isfinite(self.max_step) or self.max_step <= 0:
            raise ValueError("max_step_m must be finite and positive")
        self.previous = None
        self.done = False

    def step(self, telemetry):
        if self.done:
            raise ValueError("Start a new episode after termination")
        game, truck = telemetry["game"], telemetry["truck"]
        if not game["connected"] or game["paused"]:
            raise ValueError("An episode requires connected, unpaused telemetry")
        placement = truck["placement"]
        position = np.asarray([placement["x"], placement["z"]], dtype=float)
        steering = float(truck["gameSteer"])
        wear = np.asarray([truck[name] for name in WEAR_FIELDS], dtype=float)
        if not np.isfinite(position).all() or not np.isfinite(wear).all() or not -1 <= steering <= 1:
            raise ValueError("Invalid position, wear, or steering value")

        # Constrain projection by reachable distance along the ordered lane.
        # Nearby roads and the other leg of a hairpin can be far away along this route.
        last_progress = 0.0 if self.previous is None else self.previous[0]
        lower, upper = last_progress - self.max_step, last_progress + self.max_step
        indices = (self.distances[1:] >= lower) & (self.distances[:-1] <= upper)
        starts = self.starts[indices]
        vectors = self.vectors[indices]
        lengths = self.lengths[indices]
        base = self.distances[:-1][indices]
        fraction = np.sum((position - starts) * vectors, axis=1) / lengths**2
        fraction = np.clip(fraction, np.maximum(0, (lower - base) / lengths),
                           np.minimum(1, (upper - base) / lengths))
        projected = starts + vectors * fraction[:, None]
        offsets = np.linalg.norm(projected - position, axis=1)
        segment = int(np.argmin(offsets))
        offset = float(offsets[segment])
        progress = float(base[segment] + lengths[segment] * fraction[segment])

        advance = steering_change = damage = 0.0
        first = self.previous is None
        if self.previous is not None:
            previous_progress, previous_steering, previous_wear = self.previous
            advance = progress - previous_progress
            steering_change = abs(steering - previous_steering)
            damage = float(np.maximum(wear - previous_wear, 0).sum())
        self.previous = progress, steering, wear

        reason = None
        if damage > 0.001:
            reason = "damage_increase"
        elif offset > self.max_offset:
            reason = "lane_departure"
        elif self.distances[-1] - progress <= 0.25:
            reason = "route_finished"
        self.done = reason is not None
        # Use fixed-time steps. Bound the progress term so a position jump cannot dominate it.
        reward = 0.0 if first else float(np.clip(advance, -2, 2)) - 0.15 * offset**2 - 0.1 * steering_change
        if reason in ("damage_increase", "lane_departure"):
            reward -= 5.0
        return {"reward": reward, "advance_m": advance, "progress_m": progress, "lane_offset_m": offset,
                "damage_delta": damage, "terminated": self.done, "reason": reason}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", type=Path, help="JSON with centerline_xz_m and max_center_offset_m")
    parser.add_argument("telemetry", type=Path, help="JSONL of fixed-rate Funbit snapshots for one episode")
    args = parser.parse_args()
    scorer = LaneReward(json.loads(args.route.read_text(encoding="utf-8")))
    with args.telemetry.open(encoding="utf-8") as stream:
        for line in stream:
            result = scorer.step(json.loads(line))
            print(json.dumps(result))
            if result["terminated"]:
                break


if __name__ == "__main__":
    main()
