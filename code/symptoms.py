"""Measured symptom descriptors: label-free, training-free image measurements on the segmented
leaf. They play the role of LUCID's VLM symptom observer (colour / lesion / texture / margin /
integrity dimensions), but are computed, not described.

    python symptoms.py <dataset>   -> data/feats/<dataset>__symp.npy  (+ results/symptom_names.txt)
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageFile

from common import FEAT, RES, manifest
from leafview import canon, segment

ImageFile.LOAD_TRUNCATED_IMAGES = True
cv2.setNumThreads(1)
S = 448
NAMES = []


def _add(out, name, v):
    out.append(float(v))
    if name not in NAMES:
        NAMES.append(name)


def describe(path):
    im = canon(Image.open(path).convert("RGB"), S)
    rgb = np.asarray(im)
    mask, ok = segment(rgb)
    if not ok or mask.sum() < 500:                      # tight field crop: the whole frame is leaf
        mask = np.ones(rgb.shape[:2], bool)
    m8 = mask.astype(np.uint8)
    # integrity: holes and margin damage
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    filled = np.zeros_like(m8); cv2.drawContours(filled, [c], -1, 1, -1)
    hull = cv2.convexHull(c)
    a_fill = max(filled.sum(), 1)
    holes = (filled == 1) & (m8 == 0)
    nh, _, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), 8)
    harea = st[1:, cv2.CC_STAT_AREA] if nh > 1 else np.array([0])
    harea = harea[harea >= 12] if (harea >= 12).any() else np.array([0])
    out = []
    _add(out, "hole_frac", harea.sum() / a_fill)
    _add(out, "hole_count", np.log1p((harea > 0).sum()))
    _add(out, "hole_max", harea.max() / a_fill)
    _add(out, "solidity", a_fill / max(cv2.contourArea(hull), 1))
    _add(out, "perim_ratio", cv2.arcLength(c, True) / max(cv2.arcLength(hull, True), 1))
    x, y, w, h = cv2.boundingRect(c)
    _add(out, "aspect", w / max(h, 1))
    # colour on leaf pixels
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = lab[..., 0][mask] * 100 / 255, lab[..., 1][mask] - 128, lab[..., 2][mask] - 128
    for n_, v in (("L", L), ("a", A), ("b", B)):
        _add(out, f"{n_}_mean", v.mean()); _add(out, f"{n_}_std", v.std())
        _add(out, f"{n_}_p05", np.percentile(v, 5)); _add(out, f"{n_}_p95", np.percentile(v, 95))
    hue = np.degrees(np.arctan2(B, A)) % 360
    chroma = np.hypot(A, B)
    _add(out, "chroma_mean", chroma.mean())
    hist = np.histogram(hue, bins=12, range=(0, 360), weights=chroma)[0]
    hist = hist / max(hist.sum(), 1e-6)
    for i, v in enumerate(hist):
        _add(out, f"hue{i * 30:03d}", v)
    _add(out, "yellow_frac", np.mean((hue > 75) & (hue < 110) & (chroma > 18) & (L > 45)))
    _add(out, "brown_frac", np.mean((hue > 30) & (hue < 75) & (chroma > 10)))
    _add(out, "dark_frac", np.mean(L < 25))
    _add(out, "pale_frac", np.mean((chroma < 8) & (L > 55)))
    # lesions: deviation from the leaf's own smooth appearance (speck / spot statistics)
    er = cv2.erode(m8, np.ones((9, 9), np.uint8)).astype(bool)
    if er.sum() < 200:
        er = mask
    Lf = lab[..., 0] * 100 / 255
    for k in (7, 21):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        top = cv2.morphologyEx(Lf, cv2.MORPH_TOPHAT, ker)[er]
        blk = cv2.morphologyEx(Lf, cv2.MORPH_BLACKHAT, ker)[er]
        for n_, v in ((f"bright{k}", top), (f"darkspot{k}", blk)):
            _add(out, f"{n_}_mean", v.mean()); _add(out, f"{n_}_p99", np.percentile(v, 99))
            _add(out, f"{n_}_frac", np.mean(v > 8))
    # colour heterogeneity at lesion scale: chroma-plane distance to the leaf's median colour
    med = np.median(np.stack([A, B], 1), 0)
    dev = np.hypot(lab[..., 1] - 128 - med[0], lab[..., 2] - 128 - med[1])[er]
    _add(out, "dev_mean", dev.mean()); _add(out, "dev_p95", np.percentile(dev, 95))
    _add(out, "dev_frac10", np.mean(dev > 10)); _add(out, "dev_frac20", np.mean(dev > 20))
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1), cv2.CV_32F)[er]
    _add(out, "lap_std", lap.std()); _add(out, "lap_p99", np.percentile(np.abs(lap), 99))
    _add(out, "leaf_frac", mask.mean()); _add(out, "seg_ok", float(ok))
    return out


def main(ds):
    df = manifest(ds)
    describe(df.path[0])                                   # fills NAMES in the parent
    with ProcessPoolExecutor(10) as ex:
        X = np.array(list(ex.map(describe, df.path, chunksize=16)), np.float32)
    np.save(f"{FEAT}/{ds}__symp.npy", X)
    open(f"{RES}/symptom_names.txt", "w").write("\n".join(NAMES))
    print(ds, X.shape, "nan:", np.isnan(X).sum())


if __name__ == "__main__":
    main(sys.argv[1])
