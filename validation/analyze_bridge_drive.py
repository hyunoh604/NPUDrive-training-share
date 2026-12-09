"""Summarize D3-G AIG target versus effective serial steering at driving speed.

The bridge prints one debug row about every 0.5 s. A log alone cannot identify
lane position, keyboard corrections, or the exact departure frame.
"""

import argparse
import re
from pathlib import Path


FIELDS = ("speed", "target_x", "smooth_x", "joystick_x", "send_x")


def rows_from(path):
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if "[d3g_serial]" not in line:
            continue
        row = {"line": number, "aig_ok": "aig_json=OK" in line}
        raw_model = re.search(r"(?:^|\s)model_x=(-?\d+(?:\.\d+)?)", line)
        if raw_model:
            row["model_x"] = float(raw_model.group(1))
        for field in FIELDS:
            match = re.search(rf"(?:^|\s){field}=(-?\d+(?:\.\d+)?)", line)
            if not match:
                break
            row[field] = float(match.group(1))
        else:
            yield row


def summarize(name, rows):
    print(f"{name}: {len(rows)} logged samples")
    if not rows:
        return
    for field in ("target_x", "send_x"):
        values = [row[field] for row in rows]
        left = [v for v in values if v < -0.001]
        right = [v for v in values if v > 0.001]
        print(f"  {field}: left={len(left)} right={len(right)} "
              f"zero={len(values)-len(left)-len(right)} "
              f"mean={sum(values)/len(values):+.2f} "
              f"left_mean={sum(left)/len(left) if left else 0:+.2f} "
              f"right_mean={sum(right)/len(right) if right else 0:+.2f}")
    suppressed = [r for r in rows if abs(r["target_x"]) >= 0.3
                  and abs(r["send_x"]) <= 0.001]
    print(f"  nontrivial target suppressed to zero: {len(suppressed)} "
          f"(left={sum(r['target_x'] < 0 for r in suppressed)}, "
          f"right={sum(r['target_x'] > 0 for r in suppressed)})")
    print(f"  AIG JSON OK: {sum(r['aig_ok'] for r in rows)}/{len(rows)}")
    if any("model_x" in r for r in rows):
        raw_positive = [r["model_x"] for r in rows if r.get("model_x", 0) > 0]
        target_positive = [r["target_x"] for r in rows if r["target_x"] > 0]
        print(f"  model right peak={max(raw_positive, default=0):+.2f}, "
              f"target right peak={max(target_positive, default=0):+.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--min-speed", type=float, default=5)
    parser.add_argument("--max-speed", type=float, default=30)
    args = parser.parse_args()
    all_rows = list(rows_from(args.log))
    moving = [r for r in all_rows if args.min_speed <= r["speed"] <= args.max_speed]
    print(f"file: {args.log}")
    summarize("all", all_rows)
    summarize(f"speed {args.min_speed:g}..{args.max_speed:g} km/h", moving)
    print("last 20 moving samples (log line, speed, target, sent):")
    for r in moving[-20:]:
        print(f"  {r['line']:6d} {r['speed']:5.1f} "
              f"{r['target_x']:+7.2f} {r['send_x']:+7.2f}")


if __name__ == "__main__":
    main()
