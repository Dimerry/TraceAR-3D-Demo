"""SHARP photo -> 3DGS service using Apple's PyTorch model (CUDA or CPU).

This is the non-Intel backend. It does not bundle Apple's code or weights; it
imports the `sharp` package from a separate clone of
https://github.com/apple/ml-sharp (research model license).

    # in the ml-sharp clone (see its README)
    pip install -e .
    pip install torch --index-url https://download.pytorch.org/whl/cu124   # or cpu
    pip install fastapi uvicorn python-multipart plyfile pillow numpy

    set SHARP_CHECKPOINT=C:\\models\\sharp_2572gikvuh.pt
    set SHARP_DEVICE=cuda
    python serve_torch.py
"""
import io
import os
import threading

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image

import postprocess

CHECKPOINT = os.environ.get("SHARP_CHECKPOINT", "sharp_2572gikvuh.pt")
DEVICE = os.environ.get("SHARP_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
PORT = int(os.environ.get("SHARP_PORT", "8787"))

from sharp.models import PredictorParams, create_predictor  # noqa: E402

_model = create_predictor(PredictorParams())
_model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
_model.eval().to(DEVICE)
_lock = threading.Lock()

app = FastAPI(title="SHARP 3DGS (torch)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/healthz")
def health():
    name = torch.cuda.get_device_name(0) if DEVICE.startswith("cuda") and torch.cuda.is_available() else "CPU"
    return {"ok": True, "device": DEVICE, "name": name}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    raw = file.file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"image decode failed: {e}")
    rgb, f_px = postprocess.rgb_and_focal(img)
    h, w = rgb.shape[:2]
    x, disparity = postprocess.preprocess(rgb, f_px)
    with _lock, torch.inference_mode():
        g = _model(
            torch.from_numpy(x).to(DEVICE),
            torch.from_numpy(disparity).to(DEVICE),
        )
    mean = g.mean_vectors.cpu().numpy()
    singular = g.singular_values.cpu().numpy()
    quat = g.quaternions.cpu().numpy()
    colors = g.colors.cpu().numpy()
    opacities = g.opacities.cpu().numpy()

    means, scales, quats = postprocess.ndc_to_metric(mean, singular, quat, f_px, w, h)
    out = io.BytesIO()
    postprocess.write_ply(out, means, scales, quats, colors, opacities, f_px, w, h)
    return Response(content=out.getvalue(), media_type="application/octet-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)
