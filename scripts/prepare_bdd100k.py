# indexes BDD100K classification labels into CSVs (download BDD locally first)
import json, csv
from pathlib import Path

def main(root="data/bdd100k", split="train", field="scene"):
    root = Path(root)
    img_dir = root / f"images/100k/{split}"
    label_file = root / f"labels/classification_{split}.json"
    out_csv = root / f"class_{split}.csv"
    assert img_dir.exists() and label_file.exists()
    labels = json.load(open(label_file))
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path","label"])
        for item in labels:
            w.writerow([str(img_dir/item["name"]), item["attributes"][field]])
    print("Wrote", out_csv)

if __name__ == "__main__":
    main()
