"""Latency of the whole pipeline on this machine -> results/timing.json.
(leaf view on CPU, frozen encoder on the GPU, and the adaptation of the linear head)"""
import json
import time

import numpy as np
import torch
from PIL import Image

import core
import runner
from common import RES, manifest
from extract import load
from leafview import canon

PICK = json.load(open(f"{RES}/tune_pick.json"))
CFG = {k: PICK[k] for k in ("frac", "rounds", "C", "keep", "kappa", "wsup")}; CFG["rounds"] = int(CFG["rounds"])
TAG = PICK["tag"]


def main():
    df = manifest("neem").sample(256, random_state=0)
    t = time.time(); ims = [canon(Image.open(p).convert("RGB"), 448) for p in df.path]; t_view = (time.time() - t) / len(df)
    fwd, size, mean, std = load(TAG.split("__")[0])
    x = np.stack([np.asarray(i.resize((size, size))) for i in ims]).astype(np.float32) / 255
    x = torch.from_numpy((x - mean) / std).permute(0, 3, 1, 2).cuda().half()
    with torch.no_grad():
        fwd(x[:32]); torch.cuda.synchronize()
        t = time.time()
        for i in range(0, 256, 32):
            fwd(x[i:i + 32])
        torch.cuda.synchronize(); t_enc = (time.time() - t) / 256
    X, y, T, tmu = runner.load("neem", TAG)
    sup, pool, qry = runner.split("neem", y, 5, 620, "test")
    t = time.time(); core.run(X, T, tmu, sup, y[sup], pool, qry, CFG); t_fit = time.time() - t
    out = dict(view_s=t_view, encoder_s=t_enc, adapt_total_s=t_fit, n_pool=int(len(pool)), n_query=int(len(qry)),
               per_image_s=t_view + t_enc + t_fit / len(qry), gpu=torch.cuda.get_device_name(0),
               lucid_gpt_s=2.68, lucid_gpt_usd=0.00575, lucid_qwen_s=3.93, lucid_qwen_usd=0.00338)
    json.dump(out, open(f"{RES}/timing.json", "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
