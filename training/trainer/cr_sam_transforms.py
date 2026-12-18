from __future__ import annotations

import random

import numpy as np
from PIL import Image

import cr_aug


def draw(p: dict) -> dict:
    gains = cr_aug.draw_gains(None, p)
    vflip = random.random() < p["vflip_p"]
    hflip = random.random() < p["hflip_p"]
    return {"hflip": hflip, "vflip": vflip, "gains": gains}


def aug_image(img, d: dict):
    if not isinstance(img, Image.Image) or img.mode != "RGB":
        raise TypeError(f"commonaug runs on the RGB PIL image before ToTensorAPI, got {type(img).__name__} "
                        f"{getattr(img, 'mode', '')}")
    out = Image.fromarray(cr_aug.hsv_rgb(np.asarray(img), d["gains"]))
    if d["vflip"]:
        out = out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if d["hflip"]:
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return out


def flip_mask(m, d: dict):
    dims = [axis for axis, on in ((-2, d["vflip"]), (-1, d["hflip"])) if on]
    return m.flip(dims) if dims else m


def flip_boxes(b, w: int, h: int, d: dict):
    src = b.reshape(-1, 4)
    out = src[:, [0, 1, 2, 3]]
    if d["hflip"]:
        out[:, [0, 2]] = w - src[:, [2, 0]]
    if d["vflip"]:
        out[:, [1, 3]] = h - src[:, [3, 1]]
    return out.reshape(b.shape)


class _CommonAug:
    def __init__(self, hflip_p: float, vflip_p: float, hsv_h: float, hsv_s: float, hsv_v: float):
        self.p = {"hflip_p": hflip_p, "vflip_p": vflip_p, "hsv_h": hsv_h, "hsv_s": hsv_s, "hsv_v": hsv_v}

    def __call__(self, datapoint, **kwargs):
        return self.apply(datapoint, draw(self.p))

    def __repr__(self):
        return f"{type(self).__name__}({self.p})"


class Sam2CommonAug(_CommonAug):
    def apply(self, datapoint, d: dict):
        for frame in datapoint.frames:
            frame.data = aug_image(frame.data, d)
            for obj in frame.objects:
                if obj.segment is not None:
                    obj.segment = flip_mask(obj.segment, d)
        return datapoint


class Sam3CommonAug(_CommonAug):
    def apply(self, datapoint, d: dict):
        for q in datapoint.find_queries:
            if q.input_bbox is not None or q.input_points is not None or q.semantic_target is not None:
                raise ValueError("Sam3CommonAug expects text-only queries; this datapoint has a geometric prompt")
        for img in datapoint.images:
            w, h = img.data.size
            img.data = aug_image(img.data, d)
            for obj in img.objects:
                obj.bbox = flip_boxes(obj.bbox, w, h, d)
                if obj.segment is not None:
                    obj.segment = flip_mask(obj.segment, d)
        return datapoint
