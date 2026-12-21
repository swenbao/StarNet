"""Export real example predictions, stage shapes, activations and timed benchmarks."""
import argparse
import json
import platform
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F
import timm
import torchvision

from backend.model import (
    CHECKSUMS, ROOT, SAMPLES, SOURCES, TRANSFORM_OPTIONS, VARIANTS, Classifier, sha256,
)


@torch.inference_mode()
def trace(classifier, data):
    model = classifier.model
    block = model.stages[0][1]
    x = classifier.input_tensor(data)
    shapes = {"input": list(x.shape)}
    features = {}

    def record_shape(name):
        def hook(_module, _inputs, output):
            shapes[name] = list(output.shape)
        return hook

    def record_tensor(name):
        def hook(_module, _inputs, output):
            features[name] = output
        return hook

    modules = {"stem": model.stem, **{f"stage{i}": stage for i, stage in enumerate(model.stages, 1)},
               "pool": model.avgpool, "logits": model.head}
    block_steps = {"dwconv": block.dwconv, "f1": block.f1, "f2": block.f2, "relu6": block.act,
                   "g": block.g, "dwconv2": block.dwconv2, "residual_out": block}
    with ExitStack() as stack:
        for name, module in {**modules, **block_steps}.items():
            stack.callback(module.register_forward_hook(record_shape(name)).remove)
        for name, module in {"branch_a": block.act, "branch_b": block.f2}.items():
            stack.callback(module.register_forward_hook(record_tensor(name)).remove)

        def product_input(_module, inputs):
            features["product"] = inputs[0]

        stack.callback(block.g.register_forward_pre_hook(product_input).remove)
        model(x)

    a, b, product = (features[key] for key in ("branch_a", "branch_b", "product"))
    torch.testing.assert_close(a * b, product, rtol=0, atol=0)
    channel_ids = torch.topk(product[0].flatten(1).std(dim=1), 3).indices.tolist()
    y, x_index = (dim // 2 for dim in product.shape[-2:])
    maps = []
    for channel in channel_ids:
        pooled = {key: F.adaptive_avg_pool2d(value[0, channel][None], (12, 12))[0].cpu().tolist()
                  for key, value in features.items()}
        center = {key: value[0, channel, y, x_index].item() for key, value in features.items()}
        maps.append({"channel": channel, "pooled": pooled, "center": center})
    stage_depths = [len(stage) - 1 for stage in model.stages]
    return {"shapes": {**shapes, "product": list(product.shape)}, "stage_depths": stage_depths,
            "feature_maps": maps, "sample": "chelsea", "block": "stages[0][1]",
            "center_index_yx": [y, x_index], "pool_grid": [12, 12]}


def stats(values):
    ordered = sorted(values)
    return {"median": median(values), "p95": ordered[(95 * len(ordered) + 99) // 100 - 1]}


@torch.inference_mode()
def benchmark(classifier, data, warmup, repeats):
    x = classifier.input_tensor(data)
    on_cuda = classifier.device.type == "cuda"
    for _ in range(warmup):
        classifier.predict(data)
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(classifier.device)
    durations, complete = [], []
    for _ in range(repeats):
        classifier.synchronize()
        start = perf_counter()
        classifier.model(x)
        classifier.synchronize()
        durations.append((perf_counter() - start) * 1000)
        complete.append(classifier.predict(data)["end_to_end_ms"])
    peak = torch.cuda.max_memory_allocated(classifier.device) if on_cuda else None
    return {"warmup": warmup, "repeats": repeats, "model_ms": stats(durations),
            "end_to_end_ms": stats(complete), "peak_allocated_mib": peak / 2**20 if peak is not None else None}


def main(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    images = {key: ROOT / "frontend" / "samples" / f"{key}.png" for key in SAMPLES}
    summary = {
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "timm": timm.__version__,
                     "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version()},
        "platform": {"system": platform.system(), "kernel": platform.release()},
        "input": {**TRANSFORM_OPTIONS, "batch_size": 1},
        "precision": "FP32", "tf32": False,
        "samples": {key: {"name": SAMPLES[key], "sha256": sha256(path)} for key, path in images.items()},
        "models": {},
    }
    for key in args.variants:
        classifier = Classifier(key, args.device)
        trace_input = images["chelsea"].read_bytes()
        summary["models"][key] = {
            "device": classifier.name, "checkpoint_sha256": CHECKSUMS[key], "checkpoint_url": SOURCES[key],
            "parameters": classifier.parameter_count, "trace": trace(classifier, trace_input),
            "predictions": {sample: classifier.predict(path.read_bytes()) for sample, path in images.items()},
            "benchmark": benchmark(classifier, trace_input, args.warmup, args.repeats),
        }
        print(key, classifier.name, classifier.parameter_count, summary["models"][key]["benchmark"], flush=True)
        del classifier
    args.output.write_text(json.dumps(summary, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--output", type=Path, default=Path("results/inference.json"))
    arguments = parser.parse_args()
    if arguments.warmup < 0 or arguments.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    main(arguments)
