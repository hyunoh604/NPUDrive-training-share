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
                    for key in ("all", f"driving_{kind}", band, magnitude):
                        count, ae, se = acc.get(key, (0, 0.0, 0.0))
                        acc[key] = count + 1, ae + abs(y - p), se + (y - p)**2
                    if writer:
                        path = batches.dataset.records[index][0].relative_to(batches.dataset.root)
                        writer.writerow([path.as_posix(), y, p, kind, speed])
                    index += 1
        return {k: {"n": n, "mae": ae / n, "rmse": (se / n)**0.5} for k, (n, ae, se) in acc.items()}
    finally:
        if stream:
            stream.close()


def train(args):
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    for key in ("model", "epochs", "offset_frames", "common_margin", "curve_weight", "recovery_weight"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.cache_road_images:
        cfg["cache_road_images"] = True
    if args.log_every < 0:
        raise ValueError("--log-every cannot be negative")
    if (cfg["epochs"] < 1 or cfg["common_margin"] < 0 or cfg["max_gap_ms"] <= 0
            or min(cfg["curve_weight"], cfg["recovery_weight"]) <= 0):
        raise ValueError("Invalid epoch count, margin or max gap")
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_data, val_data = [SteeringDataset(args.data, s, cfg) for s in ("train", "val")]
    datasets = [train_data, val_data]
    if not args.allow_no_test or (args.data / "test.csv").exists():
        datasets.append(SteeringDataset(args.data, "test", cfg))
    check_splits(datasets)
    training, validation = loader(train_data, cfg, True), loader(val_data, cfg)
    model = make_model(cfg["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    criterion = nn.SmoothL1Loss(beta=cfg["smooth_l1_beta"], reduction="none")
    amp = cfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", cfg)
    print("device", device, "samples", {ds.split: len(ds) for ds in datasets}, flush=True)
    best = float("inf")
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        samples = 0
        for step, (images, labels, kinds, _) in enumerate(training, 1):
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                errors = criterion(model(images).reshape_as(labels), labels)
                is_large = labels.abs() >= cfg["curve_threshold"]
                is_recovery = torch.tensor([k == "recovery" for k in kinds], device=device).reshape_as(labels)
                weights = torch.where(is_large, cfg["curve_weight"], 1.0)
                weights = weights * torch.where(is_recovery, cfg["recovery_weight"], 1.0)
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
        metrics = score(model, validation, device, cfg)
        record = {"epoch": epoch, "train_loss": total / len(train_data), "val": metrics, "lr": opt.param_groups[0]["lr"]}
        print(f"epoch {epoch:02d}/{cfg['epochs']}  train_loss={record['train_loss']:.4f}  "
              f"val_MAE={metrics['all']['mae']:.4f}  val_RMSE={metrics['all']['rmse']:.4f}  "
              f"lr={record['lr']:.6g}", flush=True)
        history.append(record)
        write_json(args.out / "history.json", history)
        schedule.step()
        if metrics["all"]["mae"] < best:
            best = metrics["all"]["mae"]
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch}, args.out / "best.pt")


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    model = make_model(cfg["model"])
    model.load_state_dict(checkpoint["model"])
    return model.eval(), cfg


def evaluate(args):
    if not (args.data / "test.csv").is_file():
        raise ValueError("Evaluation requires test.csv from an independent test session")
    model, cfg = read_checkpoint(args.checkpoint)
    ds = [SteeringDataset(args.data, s, cfg) for s in ("train", "val", "test")]
    check_splits(ds)
    args.out.mkdir(parents=True, exist_ok=False)
    metrics = score(model, loader(ds[-1], cfg), torch.device("cpu"), cfg, args.out / "test_predictions.csv")
    write_json(args.out / "test_metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


def export(args):
    import onnx
    import onnxruntime as ort

    model, cfg = read_checkpoint(args.checkpoint)
    mode = cfg["model"]
    ds = SteeringDataset(args.data, "val", cfg)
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
                       "foreground": cfg["band_foreground"]} if mode == "speed" else None),
        "output_name": "steering", "output_shape": list(expected.shape),
        "training_target": "label_x multiplied by label_multiplier", "train_config": cfg,
        "opset": args.opset, "checkpoint": args.checkpoint.name,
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
    for name, handler in (("train", train), ("evaluate", evaluate), ("export", export)):
        p = sub.add_parser(name)
        p.set_defaults(handler=handler)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--data", type=Path, required=True)
        if name != "train":
            p.add_argument("--checkpoint", type=Path, required=True)
        else:
            p.add_argument("--allow-no-test", action="store_true")
            p.add_argument("--cache-road-images", action="store_true",
                           help="Keep decoded 200x66 RGB crops in memory across epochs")
            p.add_argument("--config", type=Path, default=Path("configs/base.json"))
            p.add_argument("--model", choices=["roi", "speed"])
            p.add_argument("--device")
            p.add_argument("--epochs", type=int)
            p.add_argument("--log-every", type=int, default=0,
                           help="Print running training loss every N batches (0 disables batch logs)")
            p.add_argument("--offset-frames", type=int)
            p.add_argument("--common-margin", type=int)
            p.add_argument("--curve-weight", type=float)
            p.add_argument("--recovery-weight", type=float)
        if name == "export":
            p.add_argument("--opset", type=int, default=11)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
