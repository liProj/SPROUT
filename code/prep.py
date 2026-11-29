"""Build data/manifest_<ds>.csv (path, cls, y) from the unpacked deposits and reconcile the
counts with the article. Usage: prep.py <neem|tulsi|jujube>"""
import glob
import os
import sys

import pandas as pd

from common import IMG_EXT, JD, PUB_N, RAW

NEEMZIP = f"{RAW}/neem/x/Resized Image"            # AI-MedLeafX "Original Image.zip" (4 species)
MEDLEAF = f"{RAW}/tulsi/x/Medicinal_leaf_dataset"   # Medicinal Plant Leaf Disease Dataset (3 species)
# dataset -> (root folder, class-folder prefix to strip)
SRC = {"neem": (f"{NEEMZIP}/Neem", ""), "camphor": (f"{NEEMZIP}/Camphor", ""),
       "sojina": (f"{NEEMZIP}/Sojina", ""), "haritaki": (f"{NEEMZIP}/HariTaki", ""),
       "tulsi": (MEDLEAF, "Tulsi_"), "kalanchoe": (MEDLEAF, "Kalanchoe_"), "neem2": (MEDLEAF, "Neem_"),
       "jujube": (f"{RAW}/jujube/x/Jujubi Dataset verification/Jujubi dataset", "")}


def main(ds):
    root, pre = SRC[ds]
    rows = []
    for p in sorted(glob.glob(f"{root}/*/*")):
        if not p.lower().endswith(IMG_EXT):
            continue
        cls = os.path.basename(os.path.dirname(p))
        if pre:
            if not cls.startswith(pre):
                continue
            cls = cls[len(pre):].replace("_", " ")
        rows.append((p, cls))
    d = pd.DataFrame(rows, columns=["path", "cls"])
    classes = sorted(d.cls.unique())
    d["y"] = d.cls.map({c: i for i, c in enumerate(classes)})
    d.to_csv(f"{JD}/data/manifest_{ds}.csv", index=False)
    print(ds, len(d), "images;", d.cls.value_counts().sort_index().to_dict(), "| article:", PUB_N.get(ds, "not used"))


if __name__ == "__main__":
    main(sys.argv[1])
