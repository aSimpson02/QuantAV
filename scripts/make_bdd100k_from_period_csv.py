#!/usr/bin/env python
import argparse, os, pathlib, shutil, csv

CAND_IMAGE_COLS = ["image", "img", "filename", "name", "image_name", "file"]
CAND_LABEL_COLS = ["label", "period", "timeofday", "class"]

def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists(): return
    try:
        os.link(src, dst)  # hardlink on NTFS
    except Exception:
        shutil.copy2(src, dst)

def parse_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c.lower() for c in reader.fieldnames]
        img_col = next((c for c in CAND_IMAGE_COLS if c in cols), None)
        lbl_col = next((c for c in CAND_LABEL_COLS if c in cols), None)
        if img_col is None or lbl_col is None:
            raise ValueError(f"Can't find image/label columns in {p}. Have: {reader.fieldnames}")
        rows = []
        for r in reader:
            img = r.get(img_col) or r.get(img_col.capitalize())
            lbl = (r.get(lbl_col) or r.get(lbl_col.capitalize()) or "").strip().lower()
            rows.append((img, lbl))
        return rows

def build_split(csv_path, images_dir, out_dir):
    rows = parse_csv(csv_path)
    images_dir = pathlib.Path(images_dir)
    out_dir = pathlib.Path(out_dir)
    kept = 0
    for img, lbl in rows:
        if not img: continue
        # normalize labels
        lbl = lbl.replace("daytime","day").replace("dawn/dusk","dawn_dusk")
        if lbl not in {"day","night","dawn_dusk","other"}:
            lbl = "day" if "day" in lbl else ("night" if "night" in lbl else lbl or "other")
        src = images_dir / img
        if not src.exists():
            for sub in ["", "train/", "val/"]:
                s2 = images_dir / sub / img
                if s2.exists():
                    src = s2
                    break
        if not src.exists(): 
            continue
        dst = out_dir / lbl / src.name
        link(src, dst)
        kept += 1
    print(f"Built {kept} files at {out_dir}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_root", required=True, help="data/bdd100k/images/100k")
    ap.add_argument("--csv_train", required=True)
    ap.add_argument("--csv_val", required=True)
    ap.add_argument("--out_dir", default="data/bdd100k/daynight_csv")
    args = ap.parse_args()

    build_split(args.csv_train, os.path.join(args.images_root, "train"), os.path.join(args.out_dir, "train"))
    build_split(args.csv_val,   os.path.join(args.images_root, "val"),   os.path.join(args.out_dir, "val"))
    print(f"ImageFolder ready at {args.out_dir}")

if __name__ == "__main__":
    main()
