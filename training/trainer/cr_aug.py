from __future__ import annotations

import numpy as np

COMMON = {"hflip_p": 0.5, "vflip_p": 0.5, "hsv_h": 0.0, "hsv_s": 0.7, "hsv_v": 0.4}
NOAUG = {"hflip_p": 0.0, "vflip_p": 0.0, "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0}


def params(recipe: str) -> dict:
    if recipe == "commonaug":
        return dict(COMMON)
    if recipe == "noaug":
        return dict(NOAUG)
    raise ValueError(f"cr_aug covers commonaug and noaug only, not {recipe!r}")


def spec(recipe: str) -> dict:
    if recipe == "paper":
        return {"recipe": "paper", "note": "framework's paper recipe, unchanged"}
    p = params(recipe)
    return {"recipe": recipe, **p,
            "saturation_gain_range": [1 - p["hsv_s"], 1 + p["hsv_s"]],
            "value_gain_range": [1 - p["hsv_v"], 1 + p["hsv_v"]],
            "hsv_definition": "Ultralytics RandomHSV (>= 8.3.79, lut_sat[0] = 0), OpenCV 8-bit HSV on BGR",
            "geometric_other": "none (fixed training size, no scale/crop/rotate/shear/mosaic/erasing)"}


def draw_gains(rng: np.random.Generator | None, p: dict) -> np.ndarray:
    u = np.random.uniform(-1, 1, 3) if rng is None else rng.uniform(-1, 1, 3)
    return u * np.array([p["hsv_h"], p["hsv_s"], p["hsv_v"]])


def hsv_bgr(img: np.ndarray, r: np.ndarray) -> np.ndarray:
    import cv2
    if img.ndim != 3 or img.shape[-1] != 3 or not np.any(r):
        return img.copy()
    dtype = img.dtype
    x = np.arange(0, 256, dtype=r.dtype)
    lut_hue = ((x + r[0] * 180) % 180).astype(dtype)
    lut_sat = np.clip(x * (r[1] + 1), 0, 255).astype(dtype)
    lut_val = np.clip(x * (r[2] + 1), 0, 255).astype(dtype)
    lut_sat[0] = 0
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    return cv2.cvtColor(im_hsv, cv2.COLOR_HSV2BGR)


def hsv_rgb(img: np.ndarray, r: np.ndarray) -> np.ndarray:
    if img.ndim != 3 or img.shape[-1] != 3:
        return img.copy()
    return np.ascontiguousarray(hsv_bgr(np.ascontiguousarray(img[..., ::-1]), r)[..., ::-1])


def draw(rng: np.random.Generator, p: dict) -> dict:
    return {"hflip": bool(rng.random() < p["hflip_p"]), "vflip": bool(rng.random() < p["vflip_p"]),
            "gains": draw_gains(rng, p)}


def flip_array(a: np.ndarray, hflip: bool, vflip: bool, hw_axes=(0, 1)) -> np.ndarray:
    out = a
    if vflip:
        out = np.flip(out, axis=hw_axes[0])
    if hflip:
        out = np.flip(out, axis=hw_axes[1])
    return np.ascontiguousarray(out)
