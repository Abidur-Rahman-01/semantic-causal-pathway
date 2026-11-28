"""Image configurations ("how the image becomes tokens") and their exact token geometry.

A *configuration* maps one image to one or more *passes*; each pass is one forward with one image
and processor keyword arguments. Geometry functions apply the same view construction to a box
mask (nearest-neighbour) and then each model's processor geometry, and return which LLM visual
tokens overlap the object:

- LLaVA-1.5 (CLIPImageProcessor): resize shortest edge to 336, center crop 336; 14-px tokens (24 x 24).
- Qwen2.5-VL: ``smart_resize`` to multiples of 28 within [min_pixels, max_pixels]; one LLM token per
  28 x 28 pixels (2 x 2 merged 14-px patches).
- InternVL3 (GotOcr2 processor): either one 448 x 448 resize, or ``get_optimal_tiled_canvas`` tiles
  (row-major) plus a 448 x 448 thumbnail when there is more than one tile; one LLM token per 28 x 28
  pixels of a tile (pixel shuffle 0.5 on 14-px patches), i.e. 16 x 16 per tile.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
QWEN_TOKEN_CAP = 4096  # LLM visual tokens per image for the up-scaled Qwen configuration
QWEN_FACTOR = 28
INTERNVL_TILE = 448
INTERNVL_CELL = 28

CONFIGS = {
    "llava": {"base": {"view": "crop"}, "pad": {"view": "pad"}, "tiles": {"view": "tiles"}},
    "qwen": {"half": {"scale": 0.5}, "base": {"scale": 1.0}, "high": {"scale": 2.0}},
    "qwen7b": {"half": {"scale": 0.5}, "base": {"scale": 1.0}, "high": {"scale": 2.0}},
    "internvl": {"low": {"crop_to_patches": False}, "base": {"crop_to_patches": True}},
    "qwen3b_int8": {"base": {"scale": 1.0}},
}
# The configuration every earlier result used (feature stores, read-back, claims).
EARLIER = {"llava": "base", "qwen": "base", "qwen7b": "base", "internvl": "base", "qwen3b_int8": "base"}
# Cheap -> rich pair for Evidence-Budgeted Resolution.
METHOD_PAIR = {"llava": ("base", "tiles"), "qwen": ("base", "high"), "qwen7b": ("base", "high"),
               "internvl": ("low", "base")}


def family(model: str) -> str:
    return {"llava": "llava", "qwen": "qwen", "qwen7b": "qwen", "internvl": "internvl", "qwen3b_int8": "qwen"}[model]


# --- view construction (shared by images and masks) -------------------------------------------

def expand2square(image: Image.Image, fill) -> Image.Image:
    """Original LLaVA-1.5 'pad' preprocessing: centre the image on a square canvas."""
    width, height = image.size
    if width == height:
        return image
    side = max(width, height)
    canvas = Image.new(image.mode, (side, side), fill)
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return canvas


def _fill(image: Image.Image):
    if image.mode == "L":
        return 0
    return tuple(int(round(255 * m)) for m in CLIP_MEAN)


def scaled_size(size: tuple[int, int], scale: float) -> tuple[int, int]:
    width, height = size
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def passes(model: str, config: str, image: Image.Image) -> list[tuple[Image.Image, dict]]:
    """[(view image, processor kwargs)] for one image. Masks ("L" mode) are resized nearest."""
    spec = CONFIGS[model][config]
    resample = Image.Resampling.NEAREST if image.mode == "L" else Image.Resampling.BICUBIC
    kind = family(model)
    if kind == "llava":
        if spec["view"] == "crop":
            return [(image, {})]
        square = expand2square(image, _fill(image))
        if spec["view"] == "pad":
            return [(square, {})]
        side = square.size[0]
        half = side // 2
        tiles = [square.crop((x, y, x + half, y + half)) for y in (0, side - half) for x in (0, side - half)]
        return [(square, {})] + [(t, {}) for t in tiles]
    if kind == "qwen":
        if spec["scale"] == 1.0:
            return [(image, {})]
        view = image.resize(scaled_size(image.size, spec["scale"]), resample)
        kwargs = {"max_pixels": QWEN_TOKEN_CAP * QWEN_FACTOR * QWEN_FACTOR} if spec["scale"] > 1 else {}
        return [(view, kwargs)]
    return [(image, {"crop_to_patches": spec["crop_to_patches"]})]


# --- token geometry -----------------------------------------------------------------------------

def box_mask(size: tuple[int, int], boxes) -> Image.Image:
    """Union of COCO [x, y, w, h] boxes as an 'L' mask (inclusive pixel rectangles)."""
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for x, y, width, height in boxes:
        if not all(math.isfinite(v) for v in (x, y, width, height)) or width <= 0 or height <= 0:
            raise ValueError("Invalid object bounding box")
        draw.rectangle((math.floor(x), math.floor(y), math.ceil(x + width) - 1, math.ceil(y + height) - 1), fill=255)
    return mask


def _cells(array: np.ndarray, cell: int) -> np.ndarray:
    rows, cols = array.shape[0] // cell, array.shape[1] // cell
    if array.shape != (rows * cell, cols * cell):
        raise ValueError(f"Geometry {array.shape} is not a multiple of the {cell}-px token cell")
    return array.reshape(rows, cell, cols, cell).max(axis=(1, 3)) > 0


def _llava_geometry(mask: Image.Image, processor) -> tuple[np.ndarray, float]:
    array = np.asarray(mask)[..., None].repeat(3, axis=-1)
    if processor.do_resize:
        array = processor.resize(array, size=processor.size, resample=Image.Resampling.NEAREST)
    before = int((array[..., 0] > 0).sum())
    if processor.do_center_crop:
        array = processor.center_crop(array, size=processor.crop_size)
    after = int((array[..., 0] > 0).sum())
    return _cells(array[..., 0], 14), (after / before if before else 0.0)


def qwen_resized(size: tuple[int, int], processor, kwargs: dict) -> tuple[int, int]:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    width, height = size
    return smart_resize(height, width, factor=QWEN_FACTOR, min_pixels=kwargs.get("min_pixels", processor.min_pixels),
                        max_pixels=kwargs.get("max_pixels", processor.max_pixels))


def _qwen_geometry(mask: Image.Image, processor, kwargs) -> np.ndarray:
    height, width = qwen_resized(mask.size, processor, kwargs)
    return _cells(np.asarray(mask.resize((width, height), Image.Resampling.NEAREST)), QWEN_FACTOR)


def internvl_grid(size: tuple[int, int], processor, kwargs: dict) -> tuple[int, int]:
    """(columns, rows) of the tile canvas; (1, 1) without tiling."""
    crop = kwargs.get("crop_to_patches", processor.crop_to_patches)
    if not crop:
        return 1, 1
    from transformers.models.got_ocr2.image_processing_got_ocr2 import get_optimal_tiled_canvas
    width, height = size
    return get_optimal_tiled_canvas((height, width), (INTERNVL_TILE, INTERNVL_TILE),
                                    kwargs.get("min_patches", processor.min_patches),
                                    kwargs.get("max_patches", processor.max_patches))


def _internvl_geometry(mask: Image.Image, processor, kwargs) -> list[np.ndarray]:
    columns, rows = internvl_grid(mask.size, processor, kwargs)
    nearest = Image.Resampling.NEAREST
    if columns * rows == 1:
        return [_cells(np.asarray(mask.resize((INTERNVL_TILE, INTERNVL_TILE), nearest)), INTERNVL_CELL)]
    canvas = np.asarray(mask.resize((columns * INTERNVL_TILE, rows * INTERNVL_TILE), nearest))
    tiles = [canvas[r * INTERNVL_TILE:(r + 1) * INTERNVL_TILE, c * INTERNVL_TILE:(c + 1) * INTERNVL_TILE]
             for r in range(rows) for c in range(columns)]
    tiles.append(np.asarray(mask.resize((INTERNVL_TILE, INTERNVL_TILE), nearest)))
    return [_cells(t, INTERNVL_CELL) for t in tiles]


def pass_geometry(model: str, view: Image.Image, kwargs: dict, processor) -> dict:
    """Token occupancy of an 'L' mask view: per-view boolean grids, token count, visible fraction."""
    kind = family(model)
    if kind == "llava":
        grid, visible = _llava_geometry(view, processor)
        grids = [grid]
    elif kind == "qwen":
        grids, visible = [_qwen_geometry(view, processor, kwargs)], 1.0
    else:
        grids, visible = _internvl_geometry(view, processor, kwargs), 1.0
    if not np.asarray(view).any():
        visible = 0.0
    return {"grids": grids, "tokens": int(sum(g.sum() for g in grids)),
            "total_tokens": int(sum(g.size for g in grids)), "visible": float(visible)}


def coverage(model: str, config: str, size: tuple[int, int], boxes, processor) -> dict:
    """Object token coverage for one configuration.

    ``tokens``: LLM visual tokens overlapping the object, summed over the views of a pass, max over
    passes (LLaVA ``tiles`` runs five separate passes). ``visible``: largest fraction of the object's
    (resized) mask area kept by any pass (below 1 only for LLaVA's centre crop; the ``tiles``
    configuration always includes the full padded view).
    ``total_tokens``: visual tokens of the pass with the most object tokens.
    """
    mask = box_mask(size, boxes)
    if not np.asarray(mask).any():
        raise ValueError("Empty object mask")
    results = [pass_geometry(model, view, kwargs, processor) for view, kwargs in passes(model, config, mask)]
    best = max(results, key=lambda g: g["tokens"])
    return {"tokens": best["tokens"], "total_tokens": best["total_tokens"],
            "visible": max(g["visible"] for g in results), "per_pass": [g["tokens"] for g in results]}


def image_tokens(model: str, config: str, size: tuple[int, int], processor) -> int:
    """Total LLM visual tokens the configuration spends on an image (summed over passes)."""
    total = 0
    for view, kwargs in passes(model, config, Image.new("L", size, 0)):
        kind = family(model)
        if kind == "llava":
            total += 576
        elif kind == "qwen":
            height, width = qwen_resized(view.size, processor, kwargs)
            total += (height // QWEN_FACTOR) * (width // QWEN_FACTOR)
        else:
            columns, rows = internvl_grid(view.size, processor, kwargs)
            tiles = columns * rows
            total += 256 * (tiles + (1 if tiles > 1 else 0))
    return total
