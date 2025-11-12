from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

class FolderDataset(Dataset):
    """
    root/{train|val}/{class_name}/*.jpg
    """
    def __init__(self, root: str, split="train", img_size=64, augment=True):
        self.root = Path(root)
        self.split = split
        base = self.root / split
        classes = sorted([d.name for d in base.iterdir() if d.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.idx_to_class = classes
        self.samples = []
        for c in classes:
            for p in (base / c).rglob("*"):
                if p.suffix.lower() in IMG_EXTS:
                    self.samples.append((p, self.class_to_idx[c]))
        t = [transforms.Resize((img_size, img_size))]
        if augment and split == "train":
            t = [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            ]
        t += [transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)]
        self.tf = transforms.Compose(t)

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        x = self.tf(Image.open(p).convert("RGB"))
        return x, y
