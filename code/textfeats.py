"""Text-tower embeddings for the class prompts and the symptom bank.
Usage: textfeats.py <encoder-tag>   -> data/feats/text__<tag>.npz"""
import os
from common import FEAT, manifest
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from common import FEAT, manifest
from extract import ENC
from knowledge import CLASS_PROMPTS, bank, class_prompts, name_prompts

tag = sys.argv[1]
mid = ENC[tag][1]
m = AutoModel.from_pretrained(mid).eval()
tok = AutoTokenizer.from_pretrained(mid)


def emb(ps):
    with torch.no_grad():
        o = m.get_text_features(**tok(ps, padding="max_length", max_length=64, truncation=True, return_tensors="pt"))
    o = o if torch.is_tensor(o) else o.pooler_output
    return torch.nn.functional.normalize(o.float(), dim=-1).numpy()


out = {"bank": emb(bank())}
for ds in CLASS_PROMPTS:
    if not os.path.exists(f"{FEAT}/../manifest_{ds}.csv"):
        continue
    classes = sorted(manifest(ds).cls.unique())
    cp = class_prompts(ds, classes)
    assert len({len(c) for c in cp}) == 1
    out[ds] = emb([p for c in cp for p in c]).reshape(len(classes), len(cp[0]), -1)
    out[f"{ds}__name"] = emb([p for c in name_prompts(ds.rstrip("2"), classes) for p in c]).reshape(len(classes), 1, -1)
np.savez(f"{FEAT}/text__{tag}.npz", **out)
print(tag, {k: v.shape for k, v in out.items()})
