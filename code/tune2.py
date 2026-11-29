"""Joint check of the one-factor picks, still on the Neem validation set only.
Writes results/tune2.csv and results/tune_pick.json (the frozen configuration)."""
import itertools
import json

import runner
from common import RES, SHOTS


def main():
    jobs = []
    for C, keep, kappa, wsup in itertools.product([3, 10], [0.8, 0.9], [4, 8], [5, 20]):
        for k in SHOTS:
            for s in range(100, 110):
                jobs.append(dict(ds="neem", tag="siglip_b16_224__leaf", k=k, seed=s, mode="val",
                                 cfg=dict(C=C, keep=keep, kappa=kappa, wsup=wsup, rounds=3),
                                 name=f"C={C},keep={keep},kappa={kappa},wsup={wsup}"))
    df = runner.grid(jobs, "tune2")
    t = df[df.stage.isin(["st1", "st2", "st3"])].groupby(["cfg", "stage"]).acc.mean().unstack()
    print(t.round(2).sort_values("st2", ascending=False).to_string())
    best = t.stack().idxmax()
    cfg = dict(kv.split("=") for kv in best[0].split(","))
    pick = dict(tag="siglip_b16_224__leaf", frac=0.5, rounds=int(best[1][2:]),
                **{k: float(v) for k, v in cfg.items()})
    pick["val_acc"] = float(t.stack().max())
    json.dump(pick, open(f"{RES}/tune_pick.json", "w"), indent=1)
    print("PICK", pick)


if __name__ == "__main__":
    main()
