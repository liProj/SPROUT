"""Frozen-encoder features for one dataset.

    python extract.py <dataset> <encoder-tag> [--view leaf] [--views N] [--device cpu|cuda]

Encoder tags are defined in ENC. --views N adds N-1 deterministic augmented views per image
(flip / crops) and stores an (n, N, d) array.
Output: data/feats/<dataset>__<tag>[__vN].npy  (float16, L2-normalised per view)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
from common import JD
os.environ.setdefault("HF_HOME", os.path.join(JD, ".cache", "huggingface"))
import argparse
import sys

import numpy as np
import torch
from PIL import Image, ImageFile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FEAT, manifest
from leafview import canon

ImageFile.LOAD_TRUNCATED_IMAGES = True

# tag -> (library, model id, input size)
ENC = {
    "siglip_b16_224": ("hf", "google/siglip-base-patch16-224", 224),      # the article's encoder
    "clip_b16": ("hf", "openai/clip-vit-base-patch16", 224),              # the article's CLIP baseline
    "siglip2_so400m_384": ("hf", "google/siglip2-so400m-patch14-384", 384),
    "siglip2_b16_224": ("hf", "google/siglip2-base-patch16-224", 224),
    "dinov2_s14": ("timm", "vit_small_patch14_dinov2.lvd142m", 224),
    "dinov2_b14": ("timm", "vit_base_patch14_dinov2.lvd142m", 224),
    "dinov2_l14": ("timm", "vit_large_patch14_dinov2.lvd142m", 224),
    "dinov3_s16": ("timm", "vit_small_patch16_dinov3.lvd1689m", 224),
    "dinov3_b16": ("timm", "vit_base_patch16_dinov3.lvd1689m", 224),
    "dinov3_l16": ("timm", "vit_large_patch16_dinov3.lvd1689m", 224),
    "dinov3_l16_448": ("timm", "vit_large_patch16_dinov3.lvd1689m", 448),
    "dinov3_cnxt_t": ("timm", "convnext_tiny.dinov3_lvd1689m", 224),
    "resnet50": ("timm", "resnet50.a1_in1k", 224),                        # the article's ResNet-50
    "vit_b16_in21k": ("timm", "vit_base_patch16_224.augreg_in21k_ft_in1k", 224),
    "bioclip2": ("hf_openclip", "imageomics/bioclip-2", 224),
}


def load(tag, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    lib, mid, size = ENC[tag]
    if lib == "hf":
        from transformers import AutoModel, AutoProcessor
        m = AutoModel.from_pretrained(mid, torch_dtype=dtype).to(device).eval()
        cfg = AutoProcessor.from_pretrained(mid).image_processor
        mean, std = cfg.image_mean, cfg.image_std
        def fwd(x):
            o = m.get_image_features(pixel_values=x)
            return o if torch.is_tensor(o) else o.pooler_output
    elif lib == "timm":
        import timm
        m = timm.create_model(mid, pretrained=True, num_classes=0,
                              **({"img_size": size} if "vit" in mid else {})).to(device=device, dtype=dtype).eval()
        dc = timm.data.resolve_model_data_config(m)
        mean, std = dc["mean"], dc["std"]
        fwd = lambda x: m(x)
    else:
        import open_clip
        m, _, _ = open_clip.create_model_and_transforms("hf-hub:" + mid)
        m = m.to(device=device, dtype=dtype).eval()
        mean, std = open_clip.OPENAI_DATASET_MEAN, open_clip.OPENAI_DATASET_STD
        fwd = lambda x: m.encode_image(x)
    return fwd, size, np.array(mean, np.float32), np.array(std, np.float32)


def views(im, size, n, view="plain"):
    """view 0 = plain square resize (the article's preprocessing) or the canonical leaf view;
    the others are deterministic flips / rotations / crops of it."""
    if view == "leaf":
        im = canon(im, max(size, 448))
    out = [im.resize((size, size), Image.BICUBIC)]
    if n >= 2:
        out.append(out[0].transpose(Image.FLIP_LEFT_RIGHT))
    if n >= 3:
        out.append(out[0].transpose(Image.FLIP_TOP_BOTTOM))
    if n >= 4:
        out.append(out[0].transpose(Image.ROTATE_90))
    if n >= 5:
        w, h = im.size
        for fx, fy in [(0.0, 0.0), (0.2, 0.0), (0.0, 0.2), (0.2, 0.2), (0.1, 0.1)][: n - 4]:
            box = (int(fx * w), int(fy * h), int((fx + 0.8) * w), int((fy + 0.8) * h))
            out.append(im.crop(box).resize((size, size), Image.BICUBIC))
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds"); ap.add_argument("tag")
    ap.add_argument("--views", type=int, default=1, choices=range(1, 10))
    ap.add_argument("--device", default=None, help="Default: CUDA if available, otherwise CPU")
    ap.add_argument("--view", default="plain", choices=["plain", "leaf"])
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    out = (f"{FEAT}/{a.ds}__{a.tag}" + ("__leaf" if a.view == "leaf" else "")
           + (f"__v{a.views}" if a.views > 1 else "") + ".npy")
    if os.path.exists(out) and not os.environ.get("FORCE"):
        print("exists", out); return
    df = manifest(a.ds)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    fwd, size, mean, std = load(a.tag, device=device)
    feats = []
    buf = []

    def flush():
        if not buf:
            return
        x = np.stack(buf).astype(np.float32) / 255.0
        x = (x - mean) / std
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(device=device, dtype=dtype)
        with torch.no_grad():
            f = fwd(x).float()
        f = torch.nn.functional.normalize(f, dim=-1)
        feats.append(f.cpu().numpy().astype(np.float16))
        buf.clear()

    for i, p in enumerate(df.path):
        im = Image.open(p).convert("RGB")
        for v in views(im, size, a.views, a.view):
            buf.append(np.asarray(v))
        if len(buf) >= a.bs * a.views:
            flush()
        if i % 500 == 0:
            print(a.ds, a.tag, i, len(df), flush=True)
    flush()
    F = np.concatenate(feats)
    if a.views > 1:
        F = F.reshape(len(df), a.views, -1)
    tmp = out + ".tmp.npy"
    np.save(tmp, F); os.replace(tmp, out)
    print("saved", out, F.shape)


if __name__ == "__main__":
    main()
