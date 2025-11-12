import argparse, yaml, random
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.folder_ds import FolderDataset
from src.datasets.bdd_timeofday import BDDTimeOfDay
from src.models.cnn import SmallCNN
from src.models.qcnn import QCNN
from src.utils.metrics import top1_acc, multiclass_auroc

def set_seed(s):
    random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def get_device(d):
    return ("cuda" if torch.cuda.is_available() else "cpu") if d == "auto" else d

def make_loaders(cfg):
    kind = cfg["data"]["kind"]
    if kind == "folder":
        train_ds = FolderDataset(cfg["data"]["root"], "train", cfg["data"]["img_size"], True)
        val_ds   = FolderDataset(cfg["data"]["root"], "val",   cfg["data"]["img_size"], False)
    elif kind == "bdd_timeofday":
        root = cfg["data"]["root"]; sz = cfg["data"]["img_size"]
        train_ds = BDDTimeOfDay(root, "train", img_size=sz, augment=True)
        val_ds   = BDDTimeOfDay(root, "val",   img_size=sz, augment=False)
    else:
        raise NotImplementedError(f"dataset kind {kind}")
    dl_args = dict(batch_size=cfg["data"]["batch_size"], num_workers=cfg["data"]["num_workers"])
    train_ld = DataLoader(train_ds, shuffle=True, drop_last=True, **dl_args)
    val_ld   = DataLoader(val_ds, shuffle=False, **dl_args)
    return train_ld, val_ld, len(train_ds.idx_to_class), train_ds.idx_to_class

def train_one_epoch(model, ld, opt, device):
    model.train(); ce = nn.CrossEntropyLoss()
    loss_sum = acc_sum = n = 0
    for xb, yb in tqdm(ld, desc="train", leave=False):
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad(); logits = model(xb); loss = ce(logits, yb)
        loss.backward(); opt.step()
        bs = xb.size(0); loss_sum += loss.item()*bs; acc_sum += top1_acc(logits, yb)*bs; n += bs
    return loss_sum/n, acc_sum/n

@torch.no_grad()
def evaluate(model, ld, device, num_classes):
    model.eval(); ce = nn.CrossEntropyLoss()
    loss_sum = acc_sum = n = 0; all_logits=[]; all_y=[]
    for xb, yb in tqdm(ld, desc="val", leave=False):
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb); loss = ce(logits, yb)
        bs = xb.size(0); loss_sum += loss.item()*bs; acc_sum += top1_acc(logits, yb)*bs; n += bs
        all_logits.append(logits.cpu()); all_y.append(yb.cpu())
    logits = torch.cat(all_logits); labels = torch.cat(all_y)
    auc = multiclass_auroc(logits, labels)
    return loss_sum/n, acc_sum/n, auc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, "r"))
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device","auto"))
    train_ld, val_ld, num_classes, classes = make_loaders(cfg)

    if cfg["train"]["model"] == "cnn":
        model = SmallCNN(num_classes)
    else:
        q = cfg["quantum"]
        model = QCNN(num_classes, qbits=q["qbits"], n_layers=q["n_layers"], patch=q["patch"])

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]))

    best_acc = -1.0
    save_dir = Path(cfg["train"].get("save_dir", "checkpoints")); save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg["train"]["epochs"]+1):
        tr_loss, tr_acc = train_one_epoch(model, train_ld, opt, device)
        vl_loss, vl_acc, vl_auc = evaluate(model, val_ld, device, num_classes)
        print(f"[{epoch:02d}] train {tr_loss:.4f}/{tr_acc:.4f} | val {vl_loss:.4f}/{vl_acc:.4f} auc {vl_auc:.4f}")
        if vl_acc > best_acc:
            best_acc = vl_acc
            torch.save({"model":model.state_dict(), "classes":classes, "cfg":cfg},
                       save_dir / f"best_{cfg['train']['model']}.pt")

if __name__ == "__main__":
    main()
