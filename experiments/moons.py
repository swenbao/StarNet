"""Export an interactive repeat with official 2D models and a fresh holdout."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from timm import create_model
from timm.loss import LabelSmoothingCrossEntropy

datasets = importlib.import_module("2D_visual.create_dataset")
importlib.import_module("2D_visual.demonet_2d")


@torch.inference_mode()
def classify(model, x):
    model.eval()
    return torch.cat([model(chunk).argmax(1) for chunk in x.split(512)])


def run(seed, output):
    torch.set_num_threads(2)
    points = datasets.MoonDataset(n_samples=100, noise=0.4, random_state=0)
    held_out = datasets.MoonDataset(n_samples=1000, noise=0.4, random_state=1)
    x_test = torch.from_numpy(held_out.data).float()
    y_test = torch.from_numpy(held_out.labels)
    x_train = torch.from_numpy(points.data).float()
    y_train = torch.from_numpy(points.labels)
    bounds = [-2, 3, -2, 2.5]
    width, height = 100, 90
    grid_x = bounds[0] + (torch.arange(width) + 0.5) * 5 / width
    grid_y = bounds[3] - (torch.arange(height) + 0.5) * 4.5 / height
    gy, gx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1).reshape(-1, 2)
    results = {
        "dataset": {"training": len(points), "holdout": len(held_out), "noise": 0.4,
                    "training_random_state": 0, "holdout_random_state": 1},
        "seed": seed, "epochs": 30, "bounds": bounds, "grid": [width, height],
        "points": [[round(float(x), 4), round(float(y), 4), int(label)]
                   for (x, y), label in zip(points.data, points.labels, strict=True)],
        "models": {},
    }
    for operation, model_name in {"add": "demonet_2d_sum", "mul": "demonet_2d_mul"}.items():
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = create_model(model_name, num_classes=2)
        loader = torch.utils.data.DataLoader(points, batch_size=32, shuffle=True, drop_last=True, num_workers=0)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=2e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 30, eta_min=0.005)
        criterion = LabelSmoothingCrossEntropy()
        for _ in range(30):
            model.train()
            for x, target in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x), target.flatten())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
            scheduler.step()
        results["models"][operation] = {
            "training_accuracy": (classify(model, x_train) == y_train).float().mean().item(),
            "holdout_accuracy": (classify(model, x_test) == y_test).float().mean().item(),
            "cells": "".join(map(str, classify(model, grid).tolist())),
        }
    output.write_text(json.dumps(results, separators=(",", ":")) + "\n")
    for name, result in results["models"].items():
        print(name, "train", result["training_accuracy"], "holdout", result["holdout_accuracy"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--output", default=Path("results/moons.json"), type=Path)
    args = parser.parse_args()
    run(args.seed, args.output)
