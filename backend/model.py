"""StarNet with the author's release weights and ImageNet evaluation transform."""
from argparse import Namespace
from hashlib import file_digest
from io import BytesIO
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from timm.data import create_transform
from torchvision.models import ResNet50_Weights

from imagenet.starnet import model_urls, starnet_s1, starnet_s2

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"s1": starnet_s1, "s2": starnet_s2}
CHECKSUMS = {
    "s1": "4d00fd7acab420dfe93d443222ebf5e89fac5caa4c6d43ebf423fcd8957ed23b",
    "s2": "1e5c533826c4b0eb63d6815776daec7bf9bf960a48543eab8fdd279e3c9869f4",
}
SOURCES = {key: model_urls[f"starnet_{key}"] for key in VARIANTS}
SAMPLES = {"chelsea": "Chelsea 貓", "coffee": "咖啡", "astronaut": "太空人"}
LABELS = ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000
TRANSFORM_OPTIONS = dict(
    input_size=(3, 224, 224), is_training=False, interpolation="bicubic", crop_pct=0.875,
    crop_mode="center", mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
)
TRANSFORM = create_transform(**TRANSFORM_OPTIONS)


class InvalidImage(ValueError):
    pass


def sha256(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def checkpoint_path(variant):
    return ROOT / "checkpoints" / f"starnet_{variant}.pth.tar"


def resolve_device(device):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def decode(data):
    if not data or len(data) > MAX_BYTES:
        raise InvalidImage("請選擇 8 MiB 以內的圖片。")
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > MAX_PIXELS or getattr(image, "n_frames", 1) != 1:
                raise InvalidImage("請使用 2000 萬像素以內的單張靜態圖片。")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as e:
        raise InvalidImage("無法解碼。請上傳有效的 JPEG、PNG 或 WebP。") from e


class Classifier:
    def __init__(self, variant, device):
        self.variant = variant
        self.device = resolve_device(device)
        self.name = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
        path = checkpoint_path(variant)
        if sha256(path) != CHECKSUMS[variant]:
            raise ValueError(f"官方權重校驗失敗：{path.name}")
        # The verified upstream bundles include training arguments alongside state_dict.
        with torch.serialization.safe_globals([Namespace]):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model = VARIANTS[variant]().eval()
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.to(self.device)
        self.parameter_count = sum(parameter.numel() for parameter in self.model.parameters())

    def input_tensor(self, data):
        return TRANSFORM(decode(data)).unsqueeze(0).to(self.device)

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, data):
        self.synchronize()
        start = perf_counter()
        x = self.input_tensor(data)
        self.synchronize()
        model_start = perf_counter()
        output = self.model(x)
        self.synchronize()
        model_ms = (perf_counter() - model_start) * 1000
        probabilities, indices = output.softmax(dim=1).topk(5, dim=1)
        pairs = zip(probabilities[0].tolist(), indices[0].tolist(), strict=True)
        predictions = [{"index": index, "label": LABELS[index], "probability": value} for value, index in pairs]
        return {
            "variant": self.variant, "device": self.name, "precision": "FP32",
            "predictions": predictions, "model_ms": model_ms, "end_to_end_ms": (perf_counter() - start) * 1000,
        }
