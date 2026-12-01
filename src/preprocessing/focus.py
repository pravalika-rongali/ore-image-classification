"""
Ore focusing: find the ore specimen in a photo and make the image concentrate on it,
without deleting the background.

Steps
  1. Optimise:  fix orientation/mode, light CLAHE contrast boost on the L channel.
  2. Separate:  GrabCut foreground segmentation, initialised with a rectangle that excludes the
                image border (tables/backgrounds usually touch the border), then
                - skin-coloured pixels (hands, fingers) are removed from the ore mask (YCrCb rule),
                - the mask is cleaned with morphology and only the largest object(s) are kept.
  3. Focus:     crop to the ore bounding box (+ margin), pad to a square (no stretching), and
                soften the background: blur + desaturate + dim. Context stays visible but faint.

Everything uses OpenCV only (no model downloads), so it runs the same locally and on Colab.
"""
from typing import Dict, Tuple

import cv2
import numpy as np

IMG_SIZE = 224


# ------------------------------------------------------------------ 1. optimise
def clahe_rgb(img: np.ndarray, clip: float = 2.0) -> np.ndarray:
    """Contrast-limited histogram equalisation on lightness only (colours are preserved)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def pad_to_square(img: np.ndarray, value=None) -> np.ndarray:
    """Pad (not stretch) to a square; pad colour = median border colour so padding looks like background."""
    h, w = img.shape[:2]
    if h == w:
        return img
    if value is None:
        border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
        value = np.median(border, axis=0).astype(np.uint8).tolist()
    d = abs(h - w)
    a, b = d // 2, d - d // 2
    if h > w:
        return cv2.copyMakeBorder(img, 0, 0, a, b, cv2.BORDER_CONSTANT, value=value)
    return cv2.copyMakeBorder(img, a, b, 0, 0, cv2.BORDER_CONSTANT, value=value)


# ------------------------------------------------------------------ 2. separate
def skin_mask(img: np.ndarray) -> np.ndarray:
    """Classic YCrCb skin rule (Chai & Ngan). Returns uint8 0/1 mask of likely skin pixels."""
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycc[..., 1], ycc[..., 2]
    m = ((cr >= 135) & (cr <= 173) & (cb >= 80) & (cb <= 125)).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def ore_mask(img: np.ndarray, work: int = 256, border_frac: float = 0.06, iters: int = 5) -> np.ndarray:
    """Foreground (ore) mask at the original resolution, uint8 0/1."""
    h, w = img.shape[:2]
    s = work / max(h, w)
    small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    bx, by = int(sw * border_frac), int(sh * border_frac)
    mask = np.zeros((sh, sw), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, (bx, by, sw - 2 * bx, sh - 2 * by),
                    bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
        fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:
        fg = np.zeros((sh, sw), np.uint8)
    fg[skin_mask(small) == 1] = 0                       # hands are not ore
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # keep components that are at least 15% of the largest one (several specimens can be in one photo)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = [i + 1 for i, a in enumerate(areas) if a >= 0.15 * areas.max()]
        fg = np.isin(lab, keep).astype(np.uint8)
    # fallback: if segmentation failed (tiny or almost whole image), treat the centre region as the ore
    frac = fg.mean()
    if frac < 0.03 or frac > 0.97:
        fg = np.zeros_like(fg)
        fg[by:sh - by, bx:sw - bx] = 1
    return cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)


# ------------------------------------------------------------------ 3. focus
def focus_image(img: np.ndarray, size: int = IMG_SIZE, margin: float = 0.12, bg_alpha: float = 0.35,
                use_clahe: bool = True) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Returns (focused RGB uint8 size x size, ore mask size x size, info).
    The background is kept but softened: blurred, desaturated and dimmed to `bg_alpha` strength.
    """
    img = np.ascontiguousarray(img[..., :3]).astype(np.uint8)
    big = max(img.shape[:2])
    if big > 1024:  # very large photos: shrink first (saves memory and time; output is 224 px anyway)
        s = 1024 / big
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    if use_clahe:
        img = clahe_rgb(img)
    m = ore_mask(img)
    ys, xs = np.where(m > 0)
    h, w = m.shape
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my, mx = int((y1 - y0) * margin), int((x1 - x0) * margin)
    y0, y1, x0, x1 = max(0, y0 - my), min(h, y1 + my), max(0, x0 - mx), min(w, x1 + mx)
    crop, mcrop = img[y0:y1, x0:x1], m[y0:y1, x0:x1]

    # soften the background: blur + greyish + dimmed, blended with a feathered mask edge
    k = max(3, (min(crop.shape[:2]) // 25) | 1)
    bg = cv2.GaussianBlur(crop, (k, k), 0).astype(np.float32)
    grey = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB).astype(np.float32)
    bg = (0.5 * bg + 0.5 * grey) * bg_alpha + 255 * 0.08
    soft = cv2.GaussianBlur(mcrop.astype(np.float32), (k, k), 0)[..., None]
    out = np.clip(crop * soft + bg * (1 - soft), 0, 255).astype(np.uint8)

    out = cv2.resize(pad_to_square(out), (size, size), interpolation=cv2.INTER_AREA)
    msq = cv2.resize(pad_to_square((mcrop * 255).astype(np.uint8), value=0), (size, size),
                     interpolation=cv2.INTER_NEAREST) // 255
    info = {"ore_fraction_original": float(m.mean()), "crop_box": (int(x0), int(y0), int(x1), int(y1))}
    return out, msq.astype(np.uint8), info


def plain_resize(img: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Baseline: aspect-preserving resize (pad, no stretching), no focusing."""
    return cv2.resize(pad_to_square(np.ascontiguousarray(img[..., :3]).astype(np.uint8)), (size, size),
                      interpolation=cv2.INTER_AREA)
