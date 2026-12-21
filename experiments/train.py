"""Paired CIFAR-10 ablation using a compact network of official Star Blocks."""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.datasets import CIFAR10

from imagenet.starnet import Block, ConvBN


class SumBlock(Block):
    """Use the upstream Block layers with addition at the fusion point."""

    def forward(self, x):
        features = self.dwconv(x)
        fused = self.act(self.f1(features)) + self.f2(features)
        return x + self.drop_path(self.dwconv2(self.g(fused)))


def build_model(operation, config):
    block_type = {"add": SumBlock, "mul": Block}[operation]
    previous = 3
    layers = []
    for width, depth in zip(config["widths"], config["depths"], strict=True):
        layers.extend([ConvBN(previous, width, 3, 2, 1), nn.ReLU6()])
        layers.extend(block_type(width, config["expansion"]) for _ in range(depth))
        previous = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(previous, 10))


class CifarBatches:
    def __init__(self, root, config, device):
        self.config = config
        self.device = device
        train = CIFAR10(root, train=True)
        test = CIFAR10(root, train=False)
        labels = torch.as_tensor(train.targets)
        generator = torch.Generator().manual_seed(config["seed"])
        train_ids, val_ids = [], []
        for label in range(10):
            ids = torch.where(labels == label)[0]
            ids = ids[torch.randperm(len(ids), generator=generator)]
            count = config["validation_per_class"]
            val_ids.append(ids[:count])
            train_ids.append(ids[count:])
        train_ids, val_ids = torch.cat(train_ids), torch.cat(val_ids)
        pixels = torch.from_numpy(train.data)
        self.train = pixels[train_ids].to(device), labels[train_ids].to(device)
        self.val = pixels[val_ids].to(device), labels[val_ids].to(device)
        self.test = torch.from_numpy(test.data).to(device), torch.as_tensor(test.targets, device=device)
        self.mean = torch.tensor(config["mean"], device=device)
        self.std = torch.tensor(config["std"], device=device)
        self.axis = torch.arange(32, device=device)

    def __call__(self, phase, seed=0, limit=0):
        pixels, labels = getattr(self, phase)
        order = torch.arange(len(labels), device=self.device)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        if phase == "train":
            order = torch.randperm(len(labels), device=self.device, generator=generator)
        if limit:
            order = order[:limit * self.config["batch_size"]]
        for ids in order.split(self.config["batch_size"]):
            values = pixels[ids]
            if phase == "train":
                values = self.augment(values, generator)
            normalized = (values.float() / 255 - self.mean) / self.std
            yield normalized.permute(0, 3, 1, 2), labels[ids]

    def augment(self, values, generator):
        pad = self.config["pad"]
        batch = len(values)
        padded = F.pad(values.permute(0, 3, 1, 2), (pad,) * 4).permute(0, 2, 3, 1)
        offsets = torch.randint(2 * pad + 1, (2, batch, 1), device=self.device, generator=generator)
        flipped = torch.randint(2, (batch, 1), device=self.device, generator=generator).bool()
        rows = offsets[0] + self.axis
        cols = offsets[1] + torch.where(flipped, self.axis.flip(0), self.axis)
        ids = torch.arange(batch, device=self.device)
        return padded[ids[:, None, None], rows[:, :, None], cols[:, None, :]]


def run_epoch(model, batches, phase, seed, limit, precision, optimizer=None):
    training = optimizer is not None
    model.train(training)
    device = batches.device
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.int64, device=device)
    total = 0
    with torch.set_grad_enabled(training):
        for x, y in batches(phase, seed, limit):
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                output = model(x)
                loss = F.cross_entropy(output, y)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach() * len(y)
            correct += (output.detach().argmax(1) == y).sum()
            total += len(y)
    return {"loss": (loss_sum / total).item(), "accuracy": correct.item() / total, "examples": total}


def run(args):
    config = json.loads(args.config.read_text())
    if args.seed is not None:
        config["seed"] = args.seed
    if args.smoke:
        config["epochs"] = 1
    device = torch.device(args.device)
    if config["precision"] == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("此 CUDA 裝置需支援 BF16，或在 config 選擇 fp32。")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    batches = CifarBatches(args.data, config, device)
    args.output.mkdir(parents=True, exist_ok=False)
    limit = 2 if args.smoke else 0
    summary = {
        "config": config,
        "smoke": args.smoke,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch": torch.__version__,
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "dataset": "CIFAR-10",
        "split": {name: len(getattr(batches, name)[1]) for name in ("train", "val", "test")},
        "models": {},
    }
    (args.output / "config.json").write_text(json.dumps({**summary, "batch_limit": limit}, indent=2) + "\n")
    torch.manual_seed(config["seed"])
    initial = build_model("mul", config).state_dict()
    fields = ["operation", "epoch", "lr", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds"]
    with (args.output / "epochs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for operation in ("add", "mul"):
            model = build_model(operation, config)
            model.load_state_dict(initial, strict=True)
            model.to(device=device, memory_format=torch.channels_last)
            optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"])
            best_accuracy, best_epoch = -1.0, 0
            checkpoint = args.output / f"{operation}.pt"
            for epoch in range(1, config["epochs"] + 1):
                start = time.perf_counter()
                train = run_epoch(model, batches, "train", config["seed"] + epoch, limit, config["precision"], optimizer)
                val = run_epoch(model, batches, "val", 0, limit, config["precision"])
                row = dict(operation=operation, epoch=epoch, lr=scheduler.get_last_lr()[0],
                           train_loss=train["loss"], train_accuracy=train["accuracy"],
                           val_loss=val["loss"], val_accuracy=val["accuracy"], seconds=round(time.perf_counter() - start, 3))
                writer.writerow(row)
                file.flush()
                print(json.dumps(row), flush=True)
                if val["accuracy"] > best_accuracy:
                    best_accuracy, best_epoch = val["accuracy"], epoch
                    torch.save({"state_dict": model.state_dict(), "epoch": epoch, "config": config}, checkpoint)
                scheduler.step()
            model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"], strict=True)
            test = run_epoch(model, batches, "test", 0, limit, config["precision"])
            summary["models"][operation] = {
                "best_epoch": best_epoch, "best_val_accuracy": best_accuracy, "test": test,
                "parameters": sum(p.numel() for p in model.parameters()),
            }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/cifar10.json"))
    parser.add_argument("--seed", type=int, help="override seed in the config")
    parser.add_argument("--data", type=Path, default=Path("data/cifar10"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
