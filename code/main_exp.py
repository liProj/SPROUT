"""Main experiment: the frozen configuration on the article's protocol (and the inductive control).
Writes results/main.csv."""
import json

import runner
from common import RES, SHOTS

PICK = json.load(open(f"{RES}/tune_pick.json"))
CFG = {k: PICK[k] for k in ("frac", "rounds", "C", "keep", "kappa", "wsup")}
CFG["rounds"] = int(CFG["rounds"])
TAG = PICK["tag"]
DATASETS = ["neem", "tulsi", "jujube", "camphor", "sojina", "haritaki"]


def main():
    jobs = []
    for ds in DATASETS:
        for mode in ("test", "inductive"):
            for k in [0] + SHOTS:
                for s in range(620, 640):
                    jobs.append(dict(ds=ds, tag=TAG, k=k, seed=s, cfg=CFG, mode=mode, name="frozen"))
    df = runner.grid(jobs, "main")
    t = df[df.stage.isin(["proto", "zs_raw", "zs", "induced", "post", "final"])]
    for mode in ("test", "inductive"):
        print("=====", mode, "(20 seeds; accuracy)")
        print(t[t["mode"] == mode].groupby(["ds", "stage", "k"]).acc.mean().unstack().round(1).to_string())
    print("===== test, the article's five seeds 620-624")
    f = df[(df["mode"] == "test") & (df.stage == "final") & (df.seed <= 624)]
    print(f.groupby(["ds", "k"])[["acc", "mp", "mr", "mf1"]].agg(["mean", "std"]).round(2).to_string())


if __name__ == "__main__":
    main()
