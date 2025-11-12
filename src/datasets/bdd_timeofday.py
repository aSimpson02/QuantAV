from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import json, csv

TIME_CLASSES = ["daytime", "night", "dawn/dusk"]

def _norm_tod(x: str):
    x = (x or "").strip().lower()
    if x in {"day", "daytime"}: return "daytime"
    if x in {"night"}: return "night"
    if x in {"dawn", "dusk", "dawn/dusk", "twilight"}: return "dawn/dusk"
    return None

class BDDTimeOfDay(Dataset):
    """
    In-place BDD100K time-of-day loader.

    Images:
      root/images/100k/{train|val}/*.jpg

    Labels (any one of these per split is fine):
      root/labels/classification_{split}.json
      root/labels/bdd100k_labels_images_{split}.json
      root/labels/bdd100k_labels_{split}.json
      root/labels/*{split}*.jsonl
      root/labels/*{split}*.csv  (needs: name + timeofday|period|label)
    """
    def __init__(self, root: str, split="train", img_size=96, augment=True):
        self.root = Path(root)
        img_dir = self.root / f"images/100k/{split}"
        assert img_dir.exists(), f"Missing images: {img_dir}"
        labels_dir = self.root / "labels"
        assert labels_dir.exists(), f"Missing labels dir: {labels_dir}"

        # candidate label files
        cands = []
        cands += list(labels_dir.glob(f"classification_{split}.json"))
        cands += list(labels_dir.glob(f"bdd100k_labels_images_{split}.json"))
        cands += list(labels_dir.glob(f"bdd100k_labels_{split}.json"))
        cands += list(labels_dir.glob(f"*{split}*.json"))
        cands += list(labels_dir.glob(f"*{split}*.jsonl"))
        cands += list(labels_dir.glob(f"*{split}*.csv"))
        assert cands, f"No label files found for split={split} in {labels_dir}"

        items = None
        for f in cands:
            try:
                if f.suffix.lower() == ".csv":
                    with open(f, newline="", encoding="utf-8") as fh:
                        rdr = csv.DictReader(fh)
                        tmp = []
                        for r in rdr:
                            name = r.get("name") or r.get("image") or r.get("filename")
                            tod  = r.get("timeofday") or r.get("period") or r.get("label")
                            nt   = _norm_tod(tod)
                            if name and nt:
                                tmp.append({"name": name, "attributes": {"timeofday": nt}})
                        if tmp:
                            items = tmp
                            break
                else:
                    with open(f, "r", encoding="utf-8") as fh:
                        txt = fh.read().strip()
                        if not txt:
                            continue
                        if f.suffix.lower() == ".jsonl":
                            tmp = [json.loads(line) for line in txt.splitlines() if line.strip()]
                            items = tmp if tmp else None
                        else:
                            obj = json.loads(txt)
                            if isinstance(obj, list):
                                items = obj
                            elif isinstance(obj, dict):
                                for k in ("labels","annotations","data","items"):
                                    if isinstance(obj.get(k), list):
                                        items = obj[k]
                                        break
                if items:
                    break
            except Exception:
                continue
        assert items, f"Could not parse any labels from: {cands}"

        self.samples = []
        for it in items:
            name = it.get("name")
            attrs = it.get("attributes", {})
            tod = _norm_tod(attrs.get("timeofday") or attrs.get("period") or attrs.get("label"))
            if not name or not tod:
                continue
            p = img_dir / name
            if p.exists():
                self.samples.append((p, TIME_CLASSES.index(tod)))

        assert self.samples, f"No usable samples after parsing labels in {labels_dir}"

        tfs = [transforms.Resize((img_size, img_size))]
        if augment and split == "train":
            tfs = [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            ]
        tfs += [transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)]
        self.tf = transforms.Compose(tfs)
        self.idx_to_class = TIME_CLASSES

    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        p, y = self.samples[i]
        x = self.tf(Image.open(p).convert("RGB"))
        return x, y
