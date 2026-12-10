"""Local SHARP photo -> 3DGS HTTP service (OpenVINO GPU)."""
import hashlib
import io
import os
import threading
from pathlib import Path

import numpy as np
import openvino as ov
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image

import postprocess

MODEL = os.environ.get("SHARP_MODEL", r"C:\sharp-bench\sharp-fp16.xml")
DEVICE = os.environ.get("SHARP_DEVICE", "GPU")
PORT = int(os.environ.get("SHARP_PORT", "8787"))
CACHE_DIR = Path(os.environ.get("SHARP_CACHE", r"C:\sharp-service\cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

core = ov.Core()
_compiled = core.compile_model(core.read_model(MODEL), DEVICE)
_lock = threading.Lock()

app = FastAPI(title="SHARP 3DGS")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/healthz")
def health():
    try:
        name = core.get_property(DEVICE, "FULL_DEVICE_NAME")
    except Exception:
        name = DEVICE
    return {"ok": True, "device": DEVICE, "name": name}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    raw = file.file.read()
    digest = hashlib.sha256(raw).hexdigest()
    cached = CACHE_DIR / f"{digest}.ply"
    if cached.exists():
        return Response(content=cached.read_bytes(), media_type="application/octet-stream")
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"image decode failed: {e}")
    rgb, f_px = postprocess.rgb_and_focal(img)
    h, w = rgb.shape[:2]
    x, disparity = postprocess.preprocess(rgb, f_px)
    with _lock:
        result = _compiled([x, disparity])
    mean, singular, quat, colors, opacities = [np.asarray(result[i]) for i in range(5)]
    means, scales, quats = postprocess.ndc_to_metric(mean, singular, quat, f_px, w, h)
    out = io.BytesIO()
    postprocess.write_ply(out, means, scales, quats, colors, opacities, f_px, w, h)
    data = out.getvalue()
    # Unique temp file: concurrent misses may both compute, last rename wins.
    tmp = CACHE_DIR / f"{digest}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_bytes(data)
    tmp.replace(cached)
    return Response(content=data, media_type="application/octet-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("SHARP_HOST", "127.0.0.1"), port=PORT)
