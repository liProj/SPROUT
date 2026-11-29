"""Experiment runner: one (dataset, encoder, shot, seed, config, mode) -> metrics of every stage.

modes
  test       the article's protocol; unlabelled pool = all non-validation images (queries included)
  val        hyper-parameter selection: pool = the 500 Neem validation images, scored on them
  inductive  the pool and the scored queries are disjoint halves of the non-validation images
"""
import functools
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import core
from common import FEAT, RES, manifest, metrics, protocol

STAGES = ["zs_raw", "zs", "induced", "post", "st1", "st2", "st3", "final"]


@functools.lru_cache(maxsize=64)
def load(ds, tag, prompts=""):
    y = manifest(ds).y.values
    X = core.nrm(np.load(f"{FEAT}/{ds}__{tag}.npy").astype(np.float32))
    enc = tag.split("__")[0]
    tp = f"{FEAT}/text__{enc}.npz"
    if os.path.exists(tp):
        tx = np.load(tp)
        T = tx[ds + prompts].astype(np.float32)
        tmu = np.concatenate([tx[ds].reshape(-1, T.shape[-1]), tx["bank"]]).mean(0)
    else:
        T, tmu = None, None
    return X, y, T, tmu


def split(ds, y, k, seed, mode):
    si, qi, vi = protocol(ds, y, k, seed)
    if mode == "test":
        return si, np.concatenate([si, qi]), qi
    if mode == "val":
        return si, np.concatenate([si, vi]), vi
    if mode == "inductive":
        r = np.random.RandomState(10_000 + seed).permutation(len(qi))
        a, b = qi[r[: len(qi) // 2]], qi[r[len(qi) // 2:]]
        return si, np.concatenate([si, a]), b
    raise ValueError(mode)


def one(ds, tag, k, seed, cfg, mode="test", prompts="", name="", pool_n=None, pool_w=None):
    X, y, T, tmu = load(ds, tag, prompts)
    n = int(y.max()) + 1
    sup, pool, qry = split(ds, y, max(k, 1), seed, mode)
    if k == 0:
        pool = pool[~np.isin(pool, sup)] if mode != "test" else pool
        sup = np.array([], int)
    if pool_n is not None or pool_w is not None:          # pool-size / pool-imbalance ablations
        r = np.random.RandomState(20_000 + seed)
        cand = pool[~np.isin(pool, sup)]
        if pool_w is not None:                             # class mix of the pool (labels used ONLY to build the stress test)
            w = np.asarray(pool_w, float)[y[cand]]
            cand = r.choice(cand, int(pool_n or len(cand) * w.mean() / w.max()), replace=False, p=w / w.sum())
        else:
            cand = r.choice(cand, min(pool_n, len(cand)), replace=False)
        pool = np.concatenate([sup, cand])
    out = core.run(X, T, tmu, sup, y[sup], pool, qry, cfg)
    rows = []
    for st, p in out.items():
        if st.startswith("_"):
            continue
        rows.append(dict(ds=ds, tag=tag, k=k, seed=seed, mode=mode, cfg=name, stage=st, n_qry=len(qry),
                         **metrics(y[qry], p, n)))
    if k:
        base = core.prototype(X, sup, y[sup], qry, n)
        rows.append(dict(ds=ds, tag=tag, k=k, seed=seed, mode=mode, cfg=name, stage="proto", n_qry=len(qry),
                         **metrics(y[qry], base, n)))
    return rows


def grid(jobs, out, n_jobs=10):
    """jobs: list of kwargs for `one`. Appends to results/<out>.csv, skipping it if present."""
    path = f"{RES}/{out}.csv"
    if os.path.exists(path) and not os.environ.get("FORCE"):
        return pd.read_csv(path)
    rows = Parallel(n_jobs=n_jobs)(delayed(one)(**j) for j in jobs)
    df = pd.DataFrame([r for rr in rows for r in rr])
    df.to_csv(path, index=False)
    return df
