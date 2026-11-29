"""Build a dataset manifest from extracted class folders, without downloading images."""
import argparse
from pathlib import Path
import pandas as pd
from common import JD, IMG_EXT
from knowledge import CLASS_PROMPTS
from prep import SRC


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset', choices=sorted(CLASS_PROMPTS))
    ap.add_argument('--root', type=Path, help='Directory containing class folders')
    ap.add_argument('--prefix', help='Class-folder prefix to remove (e.g. Tulsi_)')
    a = ap.parse_args()
    default_root, default_prefix = SRC[a.dataset]
    root = (a.root or Path(default_root)).expanduser().resolve()
    prefix = default_prefix if a.prefix is None else a.prefix
    rows = []
    if not root.is_dir():
        ap.error(f'Dataset directory not found: {root}. See docs/DATASETS.md.')
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or (prefix and not folder.name.startswith(prefix)):
            continue
        cls = folder.name[len(prefix):].replace('_', ' ') if prefix else folder.name
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXT:
                rows.append((p.resolve(), cls))
    if not rows:
        ap.error('No images found. Check the root and class-folder prefix.')
    rows.sort(key=lambda row: str(row[0]))
    found = {cls for _, cls in rows}
    expected = set(CLASS_PROMPTS[a.dataset])
    if found != expected:
        ap.error(f'Class folders do not match prompts. Missing: {sorted(expected-found)}; unexpected: {sorted(found-expected)}')
    label = {c:i for i,c in enumerate(sorted(found))}
    base = Path(JD)
    def portable(p):
        try: return p.relative_to(base).as_posix()
        except ValueError: return str(p)
    df = pd.DataFrame([(portable(p),c,label[c]) for p,c in rows], columns=['path','cls','y'])
    dest = base/'data'/f'manifest_{a.dataset}.csv'
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest,index=False)
    print(df.groupby('cls').size().to_string())
    print(f'Saved {len(df)} images to {dest}')


if __name__ == '__main__':
    main()
