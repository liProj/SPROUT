"""Leaf-centric canonical view: segment the leaf from the (plain) background, crop it tightly,
rotate its major axis to horizontal and return a square image on the estimated background colour.

No learned component and no labels: background colour = median of the image border in CIELAB,
foreground = Otsu threshold of the colour distance to it, largest connected component.
Falls back to the plain image when the mask is implausible (tight field crops, e.g. Jujube).
"""
import cv2
import numpy as np
from PIL import Image

WORK = 768          # segmentation is done on a copy whose long side is WORK pixels


def segment(rgb):
    """rgb uint8 (h, w, 3) -> (mask bool, ok flag)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    b = max(4, int(0.03 * min(h, w)))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(border, 0)
    d = lab - bg
    # chroma distance only: the paper/concrete background is near-neutral while a leaf is green or
    # yellow; lightness is left out because lens vignetting darkens the corners of the frame
    dist = np.sqrt(d[..., 1] ** 2 + d[..., 2] ** 2)
    dist = cv2.GaussianBlur(dist, (0, 0), 2)
    d8 = np.clip(dist * 6, 0, 255).astype(np.uint8)
    t, m = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return np.zeros((h, w), bool), False
    k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask = lab_cc == k
    frac = mask.mean()
    x, y, bw, bh = stats[k, :4]
    touches = (x <= 1) + (y <= 1) + (x + bw >= w - 1) + (y + bh >= h - 1)
    ok = 0.01 <= frac <= 0.70 and touches <= 1
    return mask, bool(ok)


def canon(im, size, margin=0.10, return_info=False):
    """PIL image -> canonical square PIL image of side `size` (and optional info dict)."""
    W0, H0 = im.size
    s = WORK / max(W0, H0)
    small = np.asarray(im.resize((max(1, round(W0 * s)), max(1, round(H0 * s))), Image.BILINEAR))
    mask, ok = segment(small)
    info = dict(ok=ok, frac=float(mask.mean()))
    if not ok:
        out = im.resize((size, size), Image.BICUBIC)
        return (out, info) if return_info else out
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    c = pts.mean(0)
    ev, evec = np.linalg.eigh(np.cov((pts - c).T))
    ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))          # major axis angle
    # rotate the full-resolution image about the leaf centre, then crop the rotated bounding box
    c0 = c / s
    M = cv2.getRotationMatrix2D((float(c0[0]), float(c0[1])), float(ang), 1.0)
    full = np.asarray(im)
    lab_bg = np.median(np.concatenate([small[:8].reshape(-1, 3), small[-8:].reshape(-1, 3)]), 0)
    rot = cv2.warpAffine(full, M, (W0, H0), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(int(v) for v in lab_bg))
    p = (pts / s) @ M[:, :2].T + M[:, 2]
    x0, y0 = p.min(0); x1, y1 = p.max(0)
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a = np.array([[side / size, 0, cx - side / 2], [0, side / size, cy - side / 2]], np.float32)
    out = cv2.warpAffine(rot, a, (size, size), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(int(v) for v in lab_bg))
    info.update(angle=float(ang), aspect=float(np.sqrt(ev[1] / max(ev[0], 1e-6))), side=float(side))
    out = Image.fromarray(out)
    return (out, info) if return_info else out
