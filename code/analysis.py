"""Per-image analyses of the frozen configuration -> results/analysis/*.csv|npz.
(confusions, per-class metrics, pseudo-label quality, embedding bias, symptom audit, statistics)"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import core
import runner
from common import FEAT, PUB_GEN, PUB_NEEM, RES, SEEDS, SHOTS, manifest, metrics, protocol

A = f"{RES}/analysis"
os.makedirs(A, exist_ok=True)
PICK = json.load(open(f"{RES}/tune_pick.json"))
CFG = {k: PICK[k] for k in ("frac", "rounds", "C", "keep", "kappa", "wsup")}
CFG["rounds"] = int(CFG["rounds"])
TAG = PICK["tag"]
ENC = TAG.split("__")[0]


def detail():
    """Confusion matrices, per-class metrics and pseudo-label quality (the article's 5 seeds)."""
    conf, cls_rows, pl_rows, dec_rows, img_rows = {}, [], [], [], []
    for ds in ("neem", "tulsi"):
        X, y, T, tmu = runner.load(ds, TAG)
        Xplain = runner.load(ds, ENC)[0]
        names = sorted(manifest(ds).cls.unique()); n = len(names)
        for k in SHOTS:
            for s in SEEDS:
                sup, pool, qry = runner.split(ds, y, k, s, "test")
                out = core.run(X, T, tmu, sup, y[sup], pool, qry, CFG)
                base = core.prototype(Xplain, sup, y[sup], qry, n)
                for nm, p in (("ours", out["final"]), ("proto", base), ("zs_raw", out["zs_raw"]), ("zs", out["zs"])):
                    M = np.zeros((n, n), int); np.add.at(M, (y[qry], p), 1)
                    conf[f"{ds}|{k}|{nm}"] = conf.get(f"{ds}|{k}|{nm}", 0) + M
                d = out["_diag"]; yp = y[pool]
                # pseudo-label quality at every step of the pipeline (labels used for scoring only)
                pl_rows.append(dict(ds=ds, k=k, seed=s, step="prior, all pool", n=len(pool), acc=100 * np.mean(d["prior_pred"] == yp)))
                kp = d["prior_keep"]
                pl_rows.append(dict(ds=ds, k=k, seed=s, step="prior, confident half", n=int(kp.sum()), acc=100 * np.mean(d["prior_pred"][kp] == yp[kp])))
                pl_rows.append(dict(ds=ds, k=k, seed=s, step="posterior prototypes", n=len(pool), acc=100 * np.mean(d["post_pool"] == yp)))
                for r, (kr, pr) in enumerate(d["rounds"]):
                    pl_rows.append(dict(ds=ds, k=k, seed=s, step=f"round {r + 1} training set", n=int(kr.sum()), acc=100 * np.mean(pr[kr] == yp[kr])))
                pl_rows.append(dict(ds=ds, k=k, seed=s, step="final head", n=len(pool), acc=100 * np.mean(d["final_pool"] == yp)))
                if k == 1:
                    sc = d["prior_scores"]; so = np.sort(sc, 1); mg = so[:, -1] - so[:, -2]
                    order = np.argsort(-mg)
                    for j, idx in enumerate(np.array_split(order, 10)):
                        dec_rows.append(dict(ds=ds, seed=s, decile=j + 1, acc=100 * np.mean(d["prior_pred"][idx] == yp[idx]), margin=mg[idx].mean()))
                if k == 5 and s == SEEDS[0]:
                    sc = out["_scores"]; e = np.exp(sc - sc.max(1, keepdims=True)); pr_ = e / e.sum(1, keepdims=True)
                    for i, q in enumerate(qry):
                        img_rows.append(dict(ds=ds, idx=int(q), y=int(y[q]), pred=int(out["final"][i]), proto=int(base[i]), conf=float(pr_[i].max())))
            for nm in ("ours", "proto"):
                M = conf[f"{ds}|{k}|{nm}"]
                for c in range(n):
                    tp = M[c, c]; pr = tp / max(M[:, c].sum(), 1); rc = tp / max(M[c].sum(), 1)
                    cls_rows.append(dict(ds=ds, k=k, method=nm, cls=names[c], precision=100 * pr, recall=100 * rc,
                                         f1=100 * 2 * pr * rc / max(pr + rc, 1e-9)))
    np.savez(f"{A}/confusions.npz", **conf)
    pd.DataFrame(cls_rows).to_csv(f"{A}/per_class.csv", index=False)
    pd.DataFrame(pl_rows).to_csv(f"{A}/pseudo_labels.csv", index=False)
    pd.DataFrame(dec_rows).to_csv(f"{A}/prior_deciles.csv", index=False)
    pd.DataFrame(img_rows).to_csv(f"{A}/per_image.csv", index=False)


def bias():
    """Why the raw text prior fails: a class-independent offset in the image-text similarities."""
    rows, proj = [], {}
    for ds in ("neem", "tulsi", "jujube", "camphor", "sojina", "haritaki"):
        for tag in (TAG, ENC):
            if not os.path.exists(f"{FEAT}/{ds}__{tag}.npy"):
                continue
            X, y, T, tmu = runner.load(ds, tag); n = T.shape[0]
            names = sorted(manifest(ds).cls.unique())
            Traw = core.nrm(T.mean(1))
            Xc = core.nrm(X - X.mean(0)); Tc = core.nrm(core.nrm(T - tmu).mean(1))
            zr, zc = X @ Traw.T, Xc @ Tc.T
            for c in range(n):
                rows.append(dict(ds=ds, tag=tag, cls=names[c], true_share=100 * np.mean(y == c),
                                 raw_share=100 * np.mean(zr.argmax(1) == c), centred_share=100 * np.mean(zc.argmax(1) == c),
                                 raw_recall=100 * np.mean(zr.argmax(1)[y == c] == c), centred_recall=100 * np.mean(zc.argmax(1)[y == c] == c),
                                 raw_mean_sim=zr[:, c].mean(), raw_sd_sim=zr[:, c].std(),
                                 between_class_sd=np.std([zr[y == j, c].mean() for j in range(n)]),
                                 img_mean_norm=float(np.linalg.norm(X.mean(0))),
                                 cos_imgmean_textmean=float(core.nrm(X.mean(0)) @ core.nrm(tmu))))
            if tag == TAG and ds in ("neem", "tulsi"):
                # 2-D picture: PCA of image embeddings (subsample) with the class text embeddings projected in
                r = np.random.RandomState(0).choice(len(X), min(1200, len(X)), replace=False)
                for nm, XX, TT in (("raw", X, Traw), ("centred", Xc, Tc)):
                    mu = XX[r].mean(0); U, S, Vt = np.linalg.svd(XX[r] - mu, full_matrices=False)
                    proj[f"{ds}|{nm}|img"] = (XX[r] - mu) @ Vt[:2].T
                    proj[f"{ds}|{nm}|txt"] = (TT - mu) @ Vt[:2].T
                    proj[f"{ds}|{nm}|y"] = y[r]
    pd.DataFrame(rows).to_csv(f"{A}/bias.csv", index=False)
    np.savez(f"{A}/bias_proj.npz", **proj)


def symptom_audit():
    """Measured symptoms vs labels and vs our errors (Neem): is the residual error label ambiguity?"""
    p = f"{FEAT}/neem__symp.npy"
    if not os.path.exists(p) or not os.path.exists(f"{A}/per_image.csv"):
        return
    S = np.load(p); names = open(f"{RES}/symptom_names.txt").read().split("\n")
    df = manifest("neem"); cls = sorted(df.cls.unique()); y = df.y.values
    col = {n_: S[:, i] for i, n_ in enumerate(names)}
    pi = pd.read_csv(f"{A}/per_image.csv"); pi = pi[pi.ds == "neem"]
    rows = []
    marker = {"Shot Hole Leaf": "hole_frac", "Yellow Leaf": "b_mean", "Powdery Mildew": "bright7_mean", "Healthy Leaf": "dev_mean"}
    from sklearn.metrics import roc_auc_score
    for c, name in enumerate(cls):
        m = marker[name]; v = col[m]
        auc = roc_auc_score(y == c, v)
        q = pi[pi.y == c]
        ok, bad = v[q.idx[q.pred == c].values], v[q.idx[q.pred != c].values]
        rows.append(dict(cls=name, marker=m, auc_vs_rest=auc if name != "Healthy Leaf" else 1 - auc,
                         median_in_class=float(np.median(v[y == c])), median_other=float(np.median(v[y != c])),
                         median_correct=float(np.median(ok)), median_wrong=float(np.median(bad)) if len(bad) else np.nan,
                         n_correct=len(ok), n_wrong=len(bad),
                         p_mwu=float(stats.mannwhitneyu(ok, bad).pvalue) if len(bad) > 5 else np.nan))
    pd.DataFrame(rows).to_csv(f"{A}/symptom_audit.csv", index=False)
    # shot-hole images with and without a measurable hole
    c = cls.index("Shot Hole Leaf"); q = pi[pi.y == c]
    has = col["hole_frac"][q.idx.values] > 0
    r2 = [dict(group="measurable hole", n=int(has.sum()), recall=100 * np.mean(q.pred.values[has] == c)),
          dict(group="no measurable hole", n=int((~has).sum()), recall=100 * np.mean(q.pred.values[~has] == c))]
    for cc, name in enumerate(cls):
        if cc != c:
            hh = col["hole_frac"][y == cc] > 0
            r2.append(dict(group=f"{name}: share with a measurable hole", n=int((y == cc).sum()), recall=100 * hh.mean()))
    r2.append(dict(group="Shot Hole Leaf: share with a measurable hole", n=int((y == c).sum()), recall=100 * np.mean(col["hole_frac"][y == c] > 0)))
    pd.DataFrame(r2).to_csv(f"{A}/shot_hole_audit.csv", index=False)


def statistics():
    """Our runs vs the printed numbers and vs the re-implemented prototype on identical supports."""
    m = pd.read_csv(f"{RES}/main.csv")
    m = m[(m["mode"] == "test")]
    rows, tally = [], []
    for ds in ("neem", "tulsi", "jujube"):
        pub = PUB_NEEM if ds == "neem" else PUB_GEN[ds]
        for k in SHOTS:
            f5 = m[(m.ds == ds) & (m.k == k) & (m.stage == "final") & (m.seed <= 624)].sort_values("seed")
            f20 = m[(m.ds == ds) & (m.k == k) & (m.stage == "final")].sort_values("seed")
            p20 = m[(m.ds == ds) & (m.k == k) & (m.stage == "proto")].sort_values("seed")
            lu = pub["LUCID"][k]
            d = f20.acc.values - p20.acc.values
            t1 = stats.ttest_1samp(f5.acc, lu[0])
            w = stats.ttest_ind_from_stats(f5.acc.mean(), f5.acc.std(ddof=1), 5, lu[0], lu[1], 5, equal_var=False)
            ci = stats.t.interval(0.95, 4, f5.acc.mean(), stats.sem(f5.acc))
            ci20 = stats.t.interval(0.95, len(f20) - 1, f20.acc.mean(), stats.sem(f20.acc))
            rows.append(dict(ds=ds, k=k, ours5=f5.acc.mean(), sd5=f5.acc.std(ddof=1), ci_lo=ci[0], ci_hi=ci[1],
                             ours20=f20.acc.mean(), sd20=f20.acc.std(ddof=1), ci20_lo=ci20[0], ci20_hi=ci20[1],
                             lucid=lu[0], lucid_sd=lu[1], diff=f5.acc.mean() - lu[0], p_one_sample=t1.pvalue, p_welch=w.pvalue,
                             share_seeds_above=100 * np.mean(f20.acc.values > lu[0]),
                             proto20=p20.acc.mean(), paired_diff=d.mean(), dz=d.mean() / d.std(ddof=1),
                             p_paired=stats.ttest_rel(f20.acc, p20.acc).pvalue, p_wilcoxon=stats.wilcoxon(d).pvalue))
            for meth, v in pub.items():
                vals = v[k]
                mets = ["acc", "mp", "mr", "mf1"] if ds == "neem" else ["acc"]
                for j, met in enumerate(mets):
                    tally.append(dict(ds=ds, k=k, method=meth, metric=met, published=vals[2 * j], ours=f5[met].mean(),
                                      win=bool(f5[met].mean() > vals[2 * j])))
    pd.DataFrame(rows).to_csv(f"{A}/stats.csv", index=False)
    t = pd.DataFrame(tally); t.to_csv(f"{A}/tally.csv", index=False)
    print(t.groupby("ds").win.agg(["sum", "count"]).to_string())
    print(t[t.method == "LUCID"].groupby("ds").win.agg(["sum", "count"]).to_string())
    print(pd.DataFrame(rows)[["ds", "k", "ours5", "sd5", "lucid", "diff", "p_one_sample", "p_welch", "share_seeds_above", "paired_diff"]].round(3).to_string())


if __name__ == "__main__":
    detail(); bias(); symptom_audit(); statistics()
