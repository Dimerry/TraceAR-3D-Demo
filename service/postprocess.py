"""SHARP pre/post-processing without torch (numpy + Pillow + plyfile)."""
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image
from plyfile import PlyData, PlyElement

INTERNAL = 1536
SH_C0 = 0.28209479177387814


def load_rgb(path: Path):
    return rgb_and_focal(Image.open(path))


def rgb_and_focal(img: Image.Image):
    exif = img.getexif()
    sub = exif.get_ifd(0x8769) if exif else {}
    tags = {ExifTags.TAGS.get(k, k): v for k, v in sub.items()}
    orient = tags.get("Orientation", exif.get(274, 1) if exif else 1)
    if orient == 3:
        img = img.transpose(Image.ROTATE_180)
    elif orient == 6:
        img = img.transpose(Image.ROTATE_270)
    elif orient == 8:
        img = img.transpose(Image.ROTATE_90)
    f35 = tags.get("FocalLengthIn35mmFilm") or tags.get("FocalLenIn35mmFilm")
    if not f35 or f35 < 1:
        f35 = tags.get("FocalLength")
        if not f35:
            f35 = 30.0
        if f35 < 10.0:
            f35 *= 8.4
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    f_px = float(f35) * np.sqrt(w * w + h * h) / np.sqrt(36 * 36 + 24 * 24)
    return rgb, f_px


def _resize_align_corners(img: np.ndarray, oh: int, ow: int) -> np.ndarray:
    """Bilinear resize matching torch F.interpolate(align_corners=True)."""
    h, w = img.shape[:2]
    ys = np.linspace(0, h - 1, oh, dtype=np.float32)
    xs = np.linspace(0, w - 1, ow, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    return (top * (1 - wy) + bot * wy).astype(np.float32)


def preprocess(rgb: np.ndarray, f_px: float):
    h, w = rgb.shape[:2]
    x = _resize_align_corners(rgb.astype(np.float32) / 255.0, INTERNAL, INTERNAL)
    x = x.transpose(2, 0, 1)[None]
    disp = np.array([f_px / w], dtype=np.float32)
    return x, disp


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    ).reshape(-1, 3, 3)


def matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """(N,3,3) rotation matrices -> (N,4) quaternions, w first."""
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    trace = m00 + m11 + m22
    cand = np.stack(
        [
            1.0 + trace,
            1.0 + m00 - m11 - m22,
            1.0 - m00 + m11 - m22,
            1.0 - m00 - m11 + m22,
        ],
        axis=1,
    )
    case = np.argmax(cand, axis=1)
    out = np.empty((m.shape[0], 4), dtype=np.float64)
    for c in range(4):
        mask = case == c
        if not np.any(mask):
            continue
        if c == 0:
            qw = 0.5 * np.sqrt(np.maximum(cand[mask, 0], 0))
            qx = (m21[mask] - m12[mask]) / (4 * qw)
            qy = (m02[mask] - m20[mask]) / (4 * qw)
            qz = (m10[mask] - m01[mask]) / (4 * qw)
        elif c == 1:
            qx = 0.5 * np.sqrt(np.maximum(cand[mask, 1], 0))
            qw = (m21[mask] - m12[mask]) / (4 * qx)
            qy = (m01[mask] + m10[mask]) / (4 * qx)
            qz = (m02[mask] + m20[mask]) / (4 * qx)
        elif c == 2:
            qy = 0.5 * np.sqrt(np.maximum(cand[mask, 2], 0))
            qw = (m02[mask] - m20[mask]) / (4 * qy)
            qx = (m01[mask] + m10[mask]) / (4 * qy)
            qz = (m12[mask] + m21[mask]) / (4 * qy)
        else:
            qz = 0.5 * np.sqrt(np.maximum(cand[mask, 3], 0))
            qw = (m10[mask] - m01[mask]) / (4 * qz)
            qx = (m02[mask] + m20[mask]) / (4 * qz)
            qy = (m12[mask] + m21[mask]) / (4 * qz)
        out[mask] = np.stack([qw, qx, qy, qz], axis=1)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


def ndc_to_metric(mean, singular, quat, f_px, w, h):
    mean = mean.reshape(-1, 3).astype(np.float64)
    singular = singular.reshape(-1, 3).astype(np.float64)
    quat = quat.reshape(-1, 4).astype(np.float64)
    k = np.array(
        [[f_px, 0, w / 2, 0], [0, f_px, h / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    # The network runs at 1536x1536: scale both intrinsic rows like SHARP's
    # predict_image does before unprojecting.
    k[0] *= INTERNAL / w
    k[1] *= INTERNAL / h
    ndc = np.array(
        [[2 / INTERNAL, 0, -1, 0], [0, 2 / INTERNAL, -1, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    a = np.linalg.inv(ndc @ k)[:3]
    means = mean @ a[:, :3].T + a[:, 3]

    rot = quat_to_matrix(quat)
    scaled = rot * singular[:, None, :]
    cov = scaled @ scaled.transpose(0, 2, 1)
    a3 = a[:, :3]
    cov = a3 @ cov @ a3.T

    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = eigvals[:, ::-1]
    eigvecs = eigvecs[:, :, ::-1]
    scales = np.sqrt(np.maximum(eigvals, 0))
    det = np.linalg.det(eigvecs)
    eigvecs[det < 0, :, -1] *= -1
    quats = matrix_to_quat(eigvecs)
    return means.astype(np.float32), scales.astype(np.float32), quats.astype(np.float32)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def write_ply(out, means, scales, quats, colors, opacities, f_px, w, h):
    n = means.shape[0]
    sh = ((linear_to_srgb(colors.reshape(-1, 3)) - 0.5) / SH_C0).astype(np.float32)
    op = np.clip(opacities.reshape(-1), 1e-6, 1 - 1e-6)
    op = np.log(op / (1 - op)).astype(np.float32)
    sc = np.log(np.maximum(scales, 1e-12)).astype(np.float32)

    dtype = [
        (a, "f4")
        for a in ["x", "y", "z"]
        + [f"f_dc_{i}" for i in range(3)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    ]
    el = np.empty(n, dtype=dtype)
    el["x"], el["y"], el["z"] = means[:, 0], means[:, 1], means[:, 2]
    el["f_dc_0"], el["f_dc_1"], el["f_dc_2"] = sh[:, 0], sh[:, 1], sh[:, 2]
    el["opacity"] = op
    el["scale_0"], el["scale_1"], el["scale_2"] = sc[:, 0], sc[:, 1], sc[:, 2]
    el["rot_0"], el["rot_1"], el["rot_2"], el["rot_3"] = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    vertex = PlyElement.describe(el, "vertex")

    ext = np.empty(16, dtype=[("extrinsic", "f4")])
    ext["extrinsic"] = np.eye(4).flatten()
    intrinsic = np.empty(9, dtype=[("intrinsic", "f4")])
    intrinsic["intrinsic"] = [f_px, 0, w / 2, 0, f_px, h / 2, 0, 0, 1]
    image_size = np.empty(2, dtype=[("image_size", "u4")])
    image_size["image_size"] = [w, h]
    frame = np.empty(2, dtype=[("frame", "i4")])
    frame["frame"] = [1, n]
    disparity = np.empty(2, dtype=[("disparity", "f4")])
    disparity["disparity"] = np.quantile(1.0 / means[:, 2], [0.1, 0.9])
    color_space = np.empty(1, dtype=[("color_space", "u1")])
    color_space["color_space"] = [0]
    version = np.empty(3, dtype=[("version", "u1")])
    version["version"] = [1, 5, 0]

    PlyData(
        [
            vertex,
            PlyElement.describe(ext, "extrinsic"),
            PlyElement.describe(intrinsic, "intrinsic"),
            PlyElement.describe(image_size, "image_size"),
            PlyElement.describe(frame, "frame"),
            PlyElement.describe(disparity, "disparity"),
            PlyElement.describe(color_space, "color_space"),
            PlyElement.describe(version, "version"),
        ]
    ).write(out)


def npz_to_ply(npz: Path, out: Path):
    d = np.load(npz)
    f_px, w, h = float(d["f_px"]), int(d["width"]), int(d["height"])
    means, scales, quats = ndc_to_metric(d["mean"], d["singular"], d["quat"], f_px, w, h)
    write_ply(out, means, scales, quats, d["colors"], d["opacities"], f_px, w, h)
    print(f"{npz} -> {out}: {means.shape[0]} gaussians")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("out")
    args = ap.parse_args()
    npz_to_ply(Path(args.npz), Path(args.out))
