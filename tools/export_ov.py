#!/usr/bin/env python3
"""Export the SHARP Gaussian predictor to OpenVINO IR (no ONNX needed).

Run this inside a clone of https://github.com/apple/ml-sharp with its Python
package installed (`pip install -e .`) and the checkpoint downloaded. The
model is Apple's and is governed by its own research license.

    pip install openvino
    python tools/export_ov.py \
        --checkpoint sharp_2572gikvuh.pt \
        --out sharp.xml \
        --fp16
"""
import argparse

import torch
import openvino as ov

from sharp.models import PredictorParams, create_predictor


class Wrap(torch.nn.Module):
    """Flatten Gaussians3D to plain tensors so OpenVINO can consume them."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, image, disparity_factor):
        g = self.m(image, disparity_factor)
        return g.mean_vectors, g.singular_values, g.quaternions, g.colors, g.opacities


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True, help="output .xml (the .bin is written next to it)")
    ap.add_argument("--size", type=int, default=1536, help="internal square resolution")
    ap.add_argument("--fp16", action="store_true", help="compress weights to FP16")
    args = ap.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = create_predictor(PredictorParams())
    model.load_state_dict(state)
    model.eval()
    wrapped = Wrap(model).eval()

    image = torch.zeros(1, 3, args.size, args.size)
    disparity = torch.tensor([1602.3085 / 1924.0])
    with torch.no_grad():
        ov_model = ov.convert_model(wrapped, example_input=(image, disparity))
    ov.save_model(ov_model, args.out, compress_to_fp16=args.fp16)
    print(ov_model)


if __name__ == "__main__":
    main()
