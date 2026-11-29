"""Ablations and sensitivity analyses of the frozen configuration (test protocol, seeds 620-639
unless stated). Each design writes its own results/<name>.csv and is skipped when present."""
import json
import sys

import numpy as np

import runner
from common import RES, SHOTS

PICK = json.load(open(f"{RES}/tune_pick.json"))
CFG = {k: PICK[k] for k in ("frac", "rounds", "C", "keep", "kappa", "wsup")}
CFG["rounds"] = int(CFG["rounds"])
TAG = PICK["tag"]
ENC = TAG.split("__")[0]
SEEDS20 = list(range(620, 640))
MAIN = ["neem", "tulsi"]


def J(ds, k, s, name, tag=TAG, mode="test", **kw):
    extra = {x: kw.pop(x) for x in ("prompts", "pool_n", "pool_w") if x in kw}
    c = dict(CFG); c.update(kw)
    return dict(ds=ds, tag=tag, k=k, seed=s, cfg=c, mode=mode, name=name, **extra)


def components():
    """Remove or replace one component at a time."""
    V = {"full": {}, "no centring": dict(centre=False), "image centring only": dict(centre_txt=False),
         "text centring only": dict(centre_img=False), "single prompt": dict(ensemble=False),
         "no induced prototypes": dict(induce=False), "no confidence selection": dict(frac=1.0, keep=1.0),
         "no self-training": dict(rounds=0), "no text prior": dict(use_text=False),
         "no support images": dict(use_support=False), "class names only": dict(prompts="__name")}
    jobs = [J(ds, k, s, n, **v) for ds in MAIN for k in SHOTS for s in SEEDS20 for n, v in V.items()]
    jobs += [J(ds, k, s, "plain view", tag=ENC) for ds in MAIN for k in SHOTS for s in SEEDS20]
    return runner.grid(jobs, "abl_components")


def sensitivity():
    G = {"frac": [0.1, 0.2, 0.3, 0.5, 0.7, 1.0], "kappa": [0, 0.5, 1, 2, 4, 8, 16, 32],
         "keep": [0.3, 0.5, 0.7, 0.8, 0.9, 1.0], "C": [0.1, 0.3, 1, 3, 10, 30], "wsup": [1, 5, 20, 50, 200],
         "rounds": [0, 1, 2, 3, 5, 8]}
    jobs = [J(ds, k, s, f"{p}={v}", **{p: v}) for ds in MAIN for k in (1, 5) for s in range(620, 630)
            for p, vals in G.items() for v in vals]
    return runner.grid(jobs, "abl_sensitivity")


def pool_size():
    jobs = [J(ds, k, s, f"pool={m}", pool_n=m) for ds in MAIN for k in (1, 5) for s in range(620, 630)
            for m in (25, 50, 100, 200, 400, 800, 1600, 3000) if not (ds == "tulsi" and m > 800)]
    return runner.grid(jobs, "abl_pool_size")


def pool_shift():
    """Class mix of the unlabelled pool skewed towards one class (ratio r : 1 : 1 : ...)."""
    jobs = []
    for ds in MAIN:
        for c in range(4):
            for r in (1, 2, 4, 8):
                w = [1.0] * 4; w[c] = float(r)
                jobs += [J(ds, k, s, f"class{c}x{r}", mode="inductive", pool_n=(300 if ds == "neem" else 150), pool_w=tuple(w))
                         for k in (1, 5) for s in range(620, 630)]
    return runner.grid(jobs, "abl_pool_shift")


def pool_shift_nostd():
    """Same stress test without the per-class standardisation of the text scores."""
    jobs = []
    for ds in MAIN:
        for c in range(4):
            for r in (1, 2, 4, 8):
                w = [1.0] * 4; w[c] = float(r)
                jobs += [J(ds, k, s, f"class{c}x{r}", mode="inductive", pool_n=(300 if ds == "neem" else 150), pool_w=tuple(w), colstd=False)
                         for k in (1, 5) for s in range(620, 630)]
    return runner.grid(jobs, "abl_pool_shift_nostd")


def colstd():
    jobs = [J(ds, k, s, n, **v) for ds in MAIN for k in SHOTS for s in SEEDS20
            for n, v in {"full": {}, "no score standardisation": dict(colstd=False)}.items()]
    return runner.grid(jobs, "abl_colstd")


def encoders():
    jobs = []
    for enc in ("siglip_b16_224", "siglip2_b16_224", "clip_b16"):
        for view in ("", "__leaf"):
            for ds in MAIN:
                jobs += [J(ds, k, s, "frozen", tag=enc + view) for k in [0] + SHOTS for s in range(620, 630)]
    return runner.grid(jobs, "abl_encoders")


def species():
    jobs = [J(ds, k, s, "frozen", tag=t, mode=m) for ds in ("camphor", "sojina", "haritaki", "kalanchoe", "neem2", "jujube")
            for t in (TAG,) for m in ("test",) for k in [0] + SHOTS for s in SEEDS20]
    return runner.grid(jobs, "abl_species")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        df = globals()[name]()
        f = df[df.stage == "final"]
        print("=====", name)
        print(f.groupby(["ds", "cfg", "k"]).acc.mean().unstack().round(1).to_string())
