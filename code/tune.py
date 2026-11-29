"""Hyper-parameter selection on the Neem validation set only (the article does the same for its
fusion parameters). One-factor-at-a-time around DEFAULT, supports drawn with seeds 100-109 so
that no test support set (620-639) is involved. Writes results/tune.csv and results/tune_pick.json."""
import json

import numpy as np

import core
import runner
from common import RES, SHOTS

GRID = {"frac": [0.2, 0.3, 0.5, 0.7, 1.0], "kappa": [0.5, 1, 2, 4, 8, 16], "rounds": [0, 1, 2, 3, 5, 8],
        "keep": [0.3, 0.5, 0.7, 0.9, 1.0], "C": [0.1, 0.3, 1, 3, 10, 30], "wsup": [1, 5, 20, 50, 100]}
VIEWS = ["siglip_b16_224", "siglip_b16_224__leaf"]


def main():
    jobs = []
    for tag in VIEWS:
        for k in SHOTS:
            for s in range(100, 110):
                jobs.append(dict(ds="neem", tag=tag, k=k, seed=s, cfg={"rounds": 8}, mode="val", name="default"))
                for p, vals in GRID.items():
                    if p == "rounds":
                        continue                              # the default job reports every round
                    for v in vals:
                        if v != core.DEFAULT[p]:
                            jobs.append(dict(ds="neem", tag=tag, k=k, seed=s, cfg={p: v}, mode="val", name=f"{p}={v}"))
    df = runner.grid(jobs, "tune")
    fin = df[df.stage == "final"].groupby(["tag", "cfg"]).acc.mean().unstack(0)
    print(fin.round(2).to_string())
    rd = df[(df.cfg == "default") & df.stage.str.match(r"post|st\d")].groupby(["tag", "stage"]).acc.mean().unstack(0)
    print(rd.round(2).to_string())


if __name__ == "__main__":
    main()
