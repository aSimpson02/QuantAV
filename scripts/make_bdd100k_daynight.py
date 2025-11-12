#!/usr/bin/env python
import argparse, json, os, pathlib, shutil

def load_labels(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    m = {}
    for item in data:
        name = item["name"]                 # e.g., "000001.jpg"
        tod  = item.get("attributes", {}).get("timeofday", "other")
        # normalize
        if tod in ("daytime","day"): cls = "day"
        elif tod in ("night"): cls = "night"
        elif tod in ("dawn/dusk","dusk","dawn"): cls = "dawn_dusk"
        else: cls = "other"
        m[name] = cls
    return m

def link(src, dst, prefer_hardlink=True):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        if prefer_hardlink:
            os.link(src, dst)  # hardlink (fast, no extra space on NTFS)
        else:
            os.symlink(src, dst, target_is_directory=False)
    except Exception:
        shutil.copy2(src, dst)  # fallback

def build_split(images_dir, labels_json, out_split_dir):
    labels = load_labels(labels_json)
    images_dir = pathlib.Path(images_dir)
    out_split_dir = pathlib.Path(out_split_dir)

    # ensure class dirs
    classes = ["day","night","dawn_dusk","other"]
    for c in classes:
        (out_split_dir / c).mkdir(parents=True, exist_ok=True)

    # iterate all images present
    for p in images_dir.iterdir():
        if not p.is_file(): continue
        if p.suffix.lower() not in {".jpg",".jpeg",".png",".webp"}: continue
        cls = labels.get(p.name, "other")
        dst = out_split_dir / cls / p.name
        link(p, dst, prefer_hardlink=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_root", required=True, help="e.g. data/bdd100k/images/100k")
    ap.add_argument("--labels_train", required=True, help="path to train labels json")
    ap.add_argument("--labels_val", required=True, help="path to val labels json")
    ap.add_argument("--out_dir", default="data/bdd100k/daynight")
    args = ap.parse_args()

    out_train = pathlib.Path(args.out_dir) / "train"
    out_val   = pathlib.Path(args.out_dir) / "val"

    build_split(os.path.join(args.images_root, "train"),
                args.labels_train, out_train)
    build_split(os.path.join(args.images_root, "val"),
                args.labels_val, out_val)

    print(f"Built ImageFolder at: {args.out_dir}")
    print("Structure:")
    print(f"{args.out_dir}/train/<day|night|dawn_dusk|other>/*.jpg")
    print(f"{args.out_dir}/val/<day|night|dawn_dusk|other>/*.jpg")

if __name__ == "__main__":
    main()
