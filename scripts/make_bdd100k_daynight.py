import argparse, json, shutil
from pathlib import Path

def to_bin(label: str):
    t = (label or "").lower()
    if t == "daytime": return "day"
    if t in {"night", "dawn/dusk", "dawn", "dusk"}: return "night"
    return None  # skip unknown

def build(root: Path, out_root: Path, split: str, limit_per_class: int | None, copy: bool):
    img_dir = root / f"images/100k/{split}"
    ann_file = root / f"labels/classification_{split}.json"
    if not img_dir.exists():
        raise FileNotFoundError(f"Missing images dir: {img_dir}")
    if not ann_file.exists():
        raise FileNotFoundError(f"Missing annotations: {ann_file}")

    (out_root/split/"day").mkdir(parents=True, exist_ok=True)
    (out_root/split/"night").mkdir(parents=True, exist_ok=True)

    data = json.load(open(ann_file, "r"))
    counts = {"day":0, "night":0}
    for item in data:
        cls = to_bin(item["attributes"].get("timeofday"))
        if cls is None:
            continue
        if limit_per_class and counts[cls] >= limit_per_class:
            continue
        src = img_dir / item["name"]
        if not src.exists():
            continue
        dst = out_root / split / cls / src.name
        if copy:
            shutil.copy2(src, dst)
        else:
            try:
                dst.symlink_to(src)  # Windows may need developer mode
            except Exception:
                shutil.copy2(src, dst)
        counts[cls] += 1

    print(f"[{split}] day={counts['day']} night={counts['night']} -> {out_root/split}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/bdd100k", help="BDD100K root with images/ and labels/")
    ap.add_argument("--out", default="data/bdd100k_daynight", help="Output folder (ImageFolder layout)")
    ap.add_argument("--limit_train", type=int, default=200, help="Limit per class (train); 0 = no limit")
    ap.add_argument("--limit_val", type=int, default=100, help="Limit per class (val); 0 = no limit")
    ap.add_argument("--copy", action="store_true", help="Copy files instead of symlinks (default symlink+fallback)")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    lt = None if args.limit_train == 0 else args.limit_train
    lv = None if args.limit_val == 0 else args.limit_val

    build(root, out, "train", lt, copy=args.copy)
    build(root, out, "val",   lv, copy=args.copy)

if __name__ == "__main__":
    main()
