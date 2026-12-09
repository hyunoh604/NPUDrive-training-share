import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import SteeringDataset, check_splits
from .models import make_model
from .prepare import prepare


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def loader(ds, cfg, shuffle=False):
    return DataLoader(ds, batch_size=cfg["batch_size"], num_workers=cfg["workers"],
                      shuffle=shuffle, generator=torch.Generator().manual_seed(cfg["seed"]))


def score(model, batches, device, cfg, output=None):
    acc = {}
    stream = output.open("w", encoding="utf-8", newline="") if output else None
    try:
        writer = csv.writer(stream) if stream else None
        if writer:
            writer.writerow(["image_path", "target", "prediction", "driving_type", "speed_kmh"])
        index = 0
        model.eval()
        with torch.inference_mode():
            for images, labels, kinds, speeds in batches:
                pred = model(images.to(device)).reshape_as(labels).cpu()
                if not torch.isfinite(pred).all():
                    raise ValueError("Predictions contain non-finite values")
                for y, p, kind, speed in zip(labels.flatten().tolist(), pred.flatten().tolist(), kinds, speeds.tolist()):
                    band = "speed_lt40" if speed < 40 else "speed_40_60" if speed < 60 else "speed_ge60"
                    magnitude = "large_steer" if abs(y) >= cfg["curve_threshold"] else "small_steer"
                    groups = ["all", f"driving_{kind}", band, magnitude]
                    if 5 <= speed <= 30:
                        groups.append("speed_5_30")
                        if 2 <= abs(y) < cfg["curve_threshold"]:
                            groups.append("speed_5_30_mild")
                    if magnitude == "large_steer":
                        groups.append("large_negative" if y < 0 else "large_positive")
                    for key in groups:
                        count, ae, se, correct_sign = acc.get(key, (0, 0.0, 0.0, 0))
                        acc[key] = count + 1, ae + abs(y - p), se + (y - p)**2, correct_sign + int(y * p > 0)
                    if writer:
                        path = batches.dataset.records[index][0].relative_to(batches.dataset.root)
                        writer.writerow([path.as_posix(), y, p, kind, speed])
                    index += 1
        return {k: {"n": n, "mae": ae / n, "rmse": (se / n)**0.5,
                    **({"sign_accuracy": sign / n}
                       if k.startswith("large_") or k == "speed_5_30_mild" else {})}
                for k, (n, ae, se, sign) in acc.items()}
    finally:
        if stream:
            stream.close()


def train(args):
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    for key in ("model", "epochs", "batch_size", "lr", "offset_frames", "common_margin", "curve_weight",
                "recovery_weight", "curve_threshold", "flip_probability", "brightness_jitter",
                "shift_pixels", "shift_steering_per_pixel"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.cache_road_images:
        cfg["cache_road_images"] = True
    if args.init_checkpoint and args.init_backbone_checkpoint:
        raise ValueError("Choose either a full checkpoint or a backbone checkpoint")
    if not 0 <= args.freeze_backbone_epochs < cfg["epochs"]:
        raise ValueError("--freeze-backbone-epochs must be between 0 and epochs-1")
    if args.freeze_backbone_epochs and not (args.init_checkpoint or args.init_backbone_checkpoint):
        raise ValueError("Freezing the backbone requires pretrained weights")
    if not 0 < args.backbone_lr_scale <= 1:
        raise ValueError("--backbone-lr-scale must be in (0,1]")
    if args.log_every < 0:
        raise ValueError("--log-every cannot be negative")
    if not 0 <= cfg.get("flip_probability", 0) <= 1 or not 0 <= cfg.get("brightness_jitter", 0) < 1:
        raise ValueError("Invalid flip probability or brightness jitter")
    shift_pixels = cfg.get("shift_pixels", 0)
    shift_gain = cfg.get("shift_steering_per_pixel", 0)
    if not 0 <= shift_pixels < 200 or not np.isfinite(shift_gain) or shift_gain < 0:
        raise ValueError("Invalid horizontal shift or steering correction")
    if bool(shift_pixels) != bool(shift_gain):
        raise ValueError("Horizontal shift and steering correction must both be enabled")
    if not np.isfinite(cfg["lr"]) or cfg["lr"] <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if not np.isfinite(cfg["curve_threshold"]) or cfg["curve_threshold"] <= 0:
        raise ValueError("Curve threshold must be finite and positive")
    if (args.selection_curve_mix < 0 or args.selection_recovery_mix < 0
            or args.selection_low_speed_mix < 0
            or args.selection_curve_mix + args.selection_recovery_mix + args.selection_low_speed_mix > 1):
        raise ValueError("Checkpoint selection mixes must be nonnegative and sum to at most 1")
    cfg["selection_curve_mix"] = args.selection_curve_mix
    cfg["selection_recovery_mix"] = args.selection_recovery_mix
    cfg["selection_low_speed_mix"] = args.selection_low_speed_mix
    cfg["low_speed_weight"] = args.low_speed_weight
    cfg["mild_steer_weight"] = args.mild_steer_weight
    cfg["freeze_backbone_epochs"] = args.freeze_backbone_epochs
    cfg["backbone_lr_scale"] = args.backbone_lr_scale
    if (not np.isfinite(args.low_speed_weight) or args.low_speed_weight <= 0
            or not np.isfinite(args.mild_steer_weight) or args.mild_steer_weight <= 0):
        raise ValueError("Training sample weights must be positive and finite")
    if (cfg["epochs"] < 1 or cfg["batch_size"] < 1 or cfg["common_margin"] < 0 or cfg["max_gap_ms"] <= 0
            or min(cfg["curve_weight"], cfg["recovery_weight"]) <= 0):
        raise ValueError("Invalid epoch count, margin or max gap")
    schedule_epochs = args.schedule_epochs or cfg["epochs"]
    if schedule_epochs < cfg["epochs"]:
        raise ValueError("--schedule-epochs must be at least the training epoch count")
    cfg["schedule_epochs"] = schedule_epochs
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.train_all:
        if (args.data / "val.csv").exists() or (args.data / "test.csv").exists():
            raise ValueError("--train-all requires a train-only dataset directory")
        if args.selection_curve_mix or args.selection_recovery_mix or args.selection_low_speed_mix:
            raise ValueError("--train-all cannot use validation checkpoint selection")
    train_data = SteeringDataset(args.data, "train", cfg)
    datasets = [train_data]
    if not args.train_all:
        val_data = SteeringDataset(args.data, "val", cfg)
        datasets.append(val_data)
        if not args.allow_no_test or (args.data / "test.csv").exists():
            datasets.append(SteeringDataset(args.data, "test", cfg))
    check_splits(datasets)
    training = loader(train_data, cfg, True)
    validation = None if args.train_all else loader(val_data, cfg)
    cfg["train_all"] = args.train_all
    model = make_model(cfg["model"]).to(device)
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        for key in ("model", "label_multiplier", "band_background", "band_foreground"):
            if initial["config"][key] != cfg[key]:
                raise ValueError(f"Checkpoint and training config differ in {key}")
        model.load_state_dict(initial["model"])
        cfg["initial_checkpoint"] = str(args.init_checkpoint)
    if args.init_backbone_checkpoint:
        initial = torch.load(args.init_backbone_checkpoint, map_location="cpu", weights_only=True)
        for key in ("label_multiplier", "band_background", "band_foreground"):
            if initial["config"][key] != cfg[key]:
                raise ValueError(f"Backbone checkpoint and training config differ in {key}")
        if initial["config"]["model"] not in {"speed", "speed_fconv"} or cfg["model"] not in {"speed_fconv", "speed_fconv_aig"}:
            raise ValueError("Backbone transfer requires speed/speed_fconv -> speed_fconv/speed_fconv_aig")
        features = {key[len("features."):]: value for key, value in initial["model"].items()
                    if key.startswith("features.")}
        model.features.load_state_dict(features, strict=True)
        cfg["initial_backbone_checkpoint"] = str(args.init_backbone_checkpoint)
    if args.backbone_lr_scale == 1:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    else:
        opt = torch.optim.AdamW([
            {"params": model.features.parameters(), "lr": cfg["lr"] * args.backbone_lr_scale},
            {"params": model.head.parameters(), "lr": cfg["lr"]},
        ], weight_decay=cfg["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, schedule_epochs)
    criterion = nn.SmoothL1Loss(beta=cfg["smooth_l1_beta"], reduction="none")
    amp = cfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", cfg)
    print("device", device, "samples", {ds.split: len(ds) for ds in datasets}, flush=True)
    best = float("inf")
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.features.requires_grad_(epoch > args.freeze_backbone_epochs)
        model.train()
        total = 0.0
        samples = 0
        for step, (images, labels, kinds, speeds) in enumerate(training, 1):
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                errors = criterion(model(images).reshape_as(labels), labels)
                is_large = labels.abs() >= cfg["curve_threshold"]
                is_recovery = torch.tensor([k == "recovery" for k in kinds], device=device).reshape_as(labels)
                weights = torch.where(is_large, cfg["curve_weight"], 1.0)
                weights = weights * torch.where(is_recovery, cfg["recovery_weight"], 1.0)
                is_low_speed = ((speeds >= 5) & (speeds <= 30)).to(device).reshape_as(labels)
                is_mild = (labels.abs() >= 2) & (labels.abs() < cfg["curve_threshold"])
                weights = weights * torch.where(is_low_speed, cfg["low_speed_weight"], 1.0)
                weights = weights * torch.where(is_mild, cfg["mild_steer_weight"], 1.0)
                loss = (errors * weights).sum() / weights.sum()
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach()) * len(images)
            samples += len(images)
            if args.log_every and step % args.log_every == 0:
                print(f"epoch {epoch:02d}/{cfg['epochs']}  batch {step}/{len(training)}  "
                      f"running_train_loss={total / samples:.4f}", flush=True)
        if args.train_all:
            record = {"epoch": epoch, "train_loss": total / len(train_data),
                      "lr": opt.param_groups[0]["lr"]}
            history.append(record)
            write_json(args.out / "history.json", history)
            print(f"epoch {epoch:02d}/{cfg['epochs']}  train_loss={record['train_loss']:.4f}", flush=True)
            schedule.step()
            if epoch == cfg["epochs"]:
                torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch}, args.out / "final.pt")
            continue
        metrics = score(model, validation, device, cfg)
        curve = metrics.get("large_steer", metrics["all"])["mae"]
        if args.selection_recovery_mix and "driving_recovery" not in metrics:
            raise ValueError("Recovery checkpoint selection requires recovery samples in validation")
        if args.selection_low_speed_mix and "speed_5_30" not in metrics:
            raise ValueError("Low-speed checkpoint selection requires 5-30 km/h validation samples")
        recovery = metrics.get("driving_recovery", metrics["all"])["mae"]
        low_speed = metrics.get("speed_5_30", metrics["all"])["mae"]
        selection_loss = ((1 - args.selection_curve_mix - args.selection_recovery_mix
                           - args.selection_low_speed_mix) * metrics["all"]["mae"]
                          + args.selection_curve_mix * curve
                          + args.selection_recovery_mix * recovery
                          + args.selection_low_speed_mix * low_speed)
        record = {"epoch": epoch, "train_loss": total / len(train_data), "val": metrics,
                  "lr": opt.param_groups[0]["lr"], "selection_score": selection_loss}
        print(f"epoch {epoch:02d}/{cfg['epochs']}  train_loss={record['train_loss']:.4f}  "
              f"val_MAE={metrics['all']['mae']:.4f}  val_RMSE={metrics['all']['rmse']:.4f}  "
              f"lr={record['lr']:.6g}", flush=True)
        history.append(record)
        write_json(args.out / "history.json", history)
        schedule.step()
        if selection_loss < best:
            best = selection_loss
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch}, args.out / "best.pt")


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    model = make_model(cfg["model"])
    model.load_state_dict(checkpoint["model"])
    return model.eval(), cfg


def evaluate(args):
    if args.split == "test" and not (args.data / "test.csv").is_file():
        raise ValueError("Evaluation requires test.csv from an independent test session")
    model, cfg = read_checkpoint(args.checkpoint)
    splits = (("train", "val", "test") if args.split == "test" else
              ("train", "val") if args.split == "val" else ("train",))
    ds = [SteeringDataset(args.data, s, cfg) for s in splits]
    check_splits(ds)
    args.out.mkdir(parents=True, exist_ok=False)
    metrics = score(model, loader(ds[-1], cfg), torch.device("cpu"), cfg,
                    args.out / f"{args.split}_predictions.csv")
    write_json(args.out / f"{args.split}_metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


def export(args):
    import onnx
    import onnxruntime as ort

    model, cfg = read_checkpoint(args.checkpoint)
    mode = cfg["model"]
    ds = SteeringDataset(args.data, args.split, cfg)
    indices = np.linspace(0, len(ds) - 1, min(32, len(ds)), dtype=int)
    example = ds[int(indices[0])][0].unsqueeze(0)
    with torch.inference_mode():
        expected = model(example)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / f"{mode}.onnx"
    torch.onnx.export(model, example, str(path), input_names=["input"], output_names=["steering"], opset_version=args.opset, dynamo=False)
    onnx.checker.check_model(str(path))
    runtime = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    max_abs = 0.0
    for index in indices:
        sample = ds[int(index)][0].unsqueeze(0)
        with torch.inference_mode():
            reference = model(sample).numpy()
        actual = runtime.run(["steering"], {"input": sample.numpy()})[0]
        np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=1e-4)
        max_abs = max(max_abs, float(np.max(np.abs(actual - reference))))
    write_json(args.out / "model_contract.json", {
        "input_name": "input", "input_shape": list(example.shape), "input_dtype": "float32",
        "input_pixel_range": [0, 1], "divide_by_255_in_model": False,
        "raw_roi_xywh": [170, 360, 940, 310], "input_color": "RGB",
        "speed_bar": ({"rows": [0, 1, 2, 3], "fill": "center-out",
                       "speed_kmh_range": [0, 120], "background": cfg["band_background"],
                        "foreground": cfg["band_foreground"]} if mode in {"speed", "speed_fconv", "speed_fconv_aig"} else None),
        "output_name": "steering", "output_shape": list(expected.shape),
        "training_target": "label_x multiplied by label_multiplier", "train_config": cfg,
        "opset": args.opset, "checkpoint": args.checkpoint.name,
        "parity_split": args.split,
        "parity_frames": len(indices), "parity_max_abs_error": max_abs,
    })
    print(path)


def main():
    parser = argparse.ArgumentParser(description="ETS2 steering training and export")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.set_defaults(handler=prepare)
    inputs = prepare_parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--archives", nargs="+", type=Path)
    inputs.add_argument("--session-dirs", nargs="+", type=Path,
                        help="Extracted session directories containing raw/label.csv")
    prepare_parser.add_argument("--splits", type=Path)
    prepare_parser.add_argument("--allow-no-test", action="store_true")
    prepare_parser.add_argument("--exclude", type=Path)
    prepare_parser.add_argument("--out", type=Path, required=True)
    prepare_parser.add_argument("--fps", type=float, default=10)
    prepare_parser.add_argument("--match-ms", type=float, default=100)
    prepare_parser.add_argument("--road-png", action="store_true",
                                help="Save lossless 200x66 road crops for faster training")
    for name, handler in (("train", train), ("evaluate", evaluate), ("export", export)):
        p = sub.add_parser(name)
        p.set_defaults(handler=handler)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--data", type=Path, required=True)
        if name != "train":
            p.add_argument("--checkpoint", type=Path, required=True)
            if name == "evaluate":
                p.add_argument("--split", choices=("train", "val", "test"), default="test",
                               help="Train evaluation is an in-sample diagnostic, not generalization")
        else:
            p.add_argument("--allow-no-test", action="store_true")
            p.add_argument("--train-all", action="store_true",
                           help="Train only from train.csv, save final.pt at the fixed final epoch")
            p.add_argument("--cache-road-images", action="store_true",
                           help="Keep decoded 200x66 RGB crops in memory across epochs")
            p.add_argument("--config", type=Path, default=Path("configs/base.json"))
            p.add_argument("--model", choices=["roi", "speed", "speed_fconv", "speed_fconv_aig"])
            p.add_argument("--device")
            p.add_argument("--epochs", type=int)
            p.add_argument("--batch-size", type=int,
                           help="Override batch size, useful for GPUs with limited VRAM")
            p.add_argument("--schedule-epochs", type=int,
                           help="Cosine LR schedule horizon, allowing final all-data fit to stop at the CV-selected epoch")
            p.add_argument("--lr", type=float)
            p.add_argument("--init-checkpoint", type=Path)
            p.add_argument("--init-backbone-checkpoint", type=Path,
                           help="Transfer only pretrained speed-model convolution features")
            p.add_argument("--freeze-backbone-epochs", type=int, default=0)
            p.add_argument("--backbone-lr-scale", type=float, default=1.0,
                           help="Backbone learning rate divided by head rate")
            p.add_argument("--flip-probability", type=float)
            p.add_argument("--brightness-jitter", type=float)
            p.add_argument("--shift-pixels", type=int, help="Maximum training-only horizontal road shift in pixels")
            p.add_argument("--shift-steering-per-pixel", type=float,
                           help="Additive steering correction per pixel of horizontal road shift")
            p.add_argument("--selection-curve-mix", type=float, default=0,
                           help="Share of large-steer MAE in checkpoint selection (default: 0)")
            p.add_argument("--selection-recovery-mix", type=float, default=0,
                           help="Share of validation recovery MAE in checkpoint selection (default: 0)")
            p.add_argument("--selection-low-speed-mix", type=float, default=0,
                           help="Share of 5-30 km/h validation MAE in checkpoint selection (default: 0)")
            p.add_argument("--low-speed-weight", type=float, default=1,
                           help="Weight for 5-30 km/h training examples (default: 1)")
            p.add_argument("--mild-steer-weight", type=float, default=1,
                           help="Weight for 2 <= abs(label) < curve threshold (default: 1)")
            p.add_argument("--log-every", type=int, default=0,
                           help="Print running training loss every N batches (0 disables batch logs)")
            p.add_argument("--offset-frames", type=int)
            p.add_argument("--common-margin", type=int)
            p.add_argument("--curve-weight", type=float)
            p.add_argument("--curve-threshold", type=float)
            p.add_argument("--recovery-weight", type=float)
        if name == "export":
            p.add_argument("--opset", type=int, default=11)
            p.add_argument("--split", choices=("train", "val", "test"), default="val",
                           help="Split used for ONNX parity frames; train is permitted for a train-only dataset")
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
