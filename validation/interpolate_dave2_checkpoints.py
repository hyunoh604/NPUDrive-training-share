"""Create an isolated weight interpolation between compatible Dave2 checkpoints.

Use held-out evaluation to test an interpolated checkpoint; interpolated model
predictions are not guaranteed to equal a linear blend of prediction CSVs.
"""

import argparse
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--alpha", type=float, required=True,
                    help="0=baseline, 1=candidate")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not 0 < args.alpha < 1 or args.out.exists():
        raise ValueError("Require 0<alpha<1 and a new output file")
    before = torch.load(args.baseline, map_location="cpu", weights_only=True)
    after = torch.load(args.candidate, map_location="cpu", weights_only=True)
    for field in ("model", "label_multiplier", "band_background", "band_foreground"):
        if before["config"][field] != after["config"][field]:
            raise ValueError(f"Incompatible checkpoint input contract: {field}")
    if before["model"].keys() != after["model"].keys():
        raise ValueError("Checkpoint tensor names differ")
    state = {}
    for name, old in before["model"].items():
        new = after["model"][name]
        if old.shape != new.shape or old.dtype != new.dtype:
            raise ValueError(f"Tensor mismatch: {name}")
        if old.is_floating_point():
            state[name] = torch.lerp(old, new, args.alpha)
        elif torch.equal(old, new):
            state[name] = old.clone()
        else:
            raise ValueError(f"Non-floating tensor differs: {name}")
    config = dict(before["config"])
    config["interpolation"] = {"alpha": args.alpha,
                               "baseline": str(args.baseline),
                               "candidate": str(args.candidate)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "config": config, "epoch": 0}, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
