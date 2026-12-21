"""Local StarNet inference API and static report."""
import logging
import os
from threading import Lock
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from backend.model import MAX_BYTES, ROOT, SAMPLES, VARIANTS, Classifier, InvalidImage, checkpoint_path

Variant = Literal["s1", "s2"]
log = logging.getLogger(__name__)


def create_app(device=None):
    selected_device = device or os.getenv("STARNET_DEVICE", "auto")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models = {}
    lock = Lock()
    app = FastAPI(title="StarNet local demo", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/api/status")
    def status():
        return {"variants": [key for key in VARIANTS if checkpoint_path(key).is_file()]}

    def predict(variant, data):
        with lock:
            try:
                if variant not in models:
                    models[variant] = Classifier(variant, selected_device)
                return models[variant].predict(data)
            except InvalidImage as exc:
                raise HTTPException(422, str(exc)) from exc
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                log.exception("StarNet inference unavailable for %s", variant)
                raise HTTPException(503, "本機模型目前無法載入。可查看範例的實測備份。") from exc

    @app.get("/api/samples/{sample}")
    def sample_prediction(sample: str, variant: Variant = "s1"):
        if sample not in SAMPLES:
            raise HTTPException(404, "找不到示範圖片。")
        return predict(variant, (ROOT / "frontend" / "samples" / f"{sample}.png").read_bytes())

    @app.post("/api/predict")
    async def upload_prediction(request: Request, variant: Variant = "s1"):
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "圖片超過 8 MiB。")
            data.extend(chunk)
        return await run_in_threadpool(predict, variant, bytes(data))

    app.mount("/results", StaticFiles(directory=ROOT / "results"), name="results")
    app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
    return app


app = create_app()
