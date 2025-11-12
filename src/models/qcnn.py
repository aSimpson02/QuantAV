#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Hybrid QCNN (PennyLane + PyTorch).
We downsample images -> 4 features, feed a 4-qubit variational circuit,
then classify with a small linear head.

Usage:
  python src/models/qcnn.py --data_dir data/bdd100k --epochs 5
"""

import argparse, json, os, time
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import pennylane as qml
from pennylane import numpy as pnp

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="data/bdd100k")
    p.add_argument("--img_size", type=int, default=64)  # smaller -> faster
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out_dir", type=str, default="artifacts")
    p.add_argument("--shots", type=int, default=None)   # None = analytic
    return p.parse_args()

# --- Quantum layer (4 qubits) ---
def make_qnode(n_qubits=4, shots=None):
    dev = qml.device("default.qubit", wires=n_qubits, shots=shots)

    @qml.qnode(dev, interface="torch")
    def circuit(features, weights):
        # Encode 4 features as rotations
        for i in range(n_qubits):
            qml.RY(features[i], wires=i)

        # Variational block
        for l in range(weights.shape[0]):
            for i in range(n_qubits):
                qml.RZ(weights[l, i, 0], wires=i)
                qml.RX(weights[l, i, 1], wires=i)
            # simple entanglement ring
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i+1) % n_qubits])

        # Measure expectation values
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit

class QuantumLayer(nn.Module):
    def __init__(self, shots=None, n_layers=2):
        super().__init__()
        self.n_qubits = 4
        self.qnode = make_qnode(n_qubits=self.n_qubits, shots=shots)

        # trainable weights: [layers, qubits, 2]
        w = 0.01 * torch.randn(n_layers, self.n_qubits, 2)
        self.weights = nn.Parameter(w)

    def forward(self, x_4):
        # x_4: [B, 4] (features mapped to angles)
        outputs = []
        for i in range(x_4.shape[0]):
            feats = x_4[i]
            out = self.qnode(feats, self.weights)  # -> length 4
            outputs.append(torch.stack(out))
        return torch.stack(outputs, dim=0)  # [B, 4]

class SmallPreprocessor(nn.Module):
    """
    Reduce image -> 4 features using tiny CNN + global avg pool.
    """
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 4),
            nn.Tanh()  # bound features for rotation stability
        )

    def forward(self, x):
        x = self.cnn(x)
        return self.head(x)

class QCNNModel(nn.Module):
    def __init__(self, num_classes: int, shots=None):
        super().__init__()
        self.encoder = SmallPreprocessor()
        self.quantum = QuantumLayer(shots=shots, n_layers=2)
        self.classifier = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        feats = self.encoder(x)       # [B, 4]
        qout  = self.quantum(feats)   # [B, 4]
        return self.classifier(qout)  # [B, C]

def make_loaders(data_dir, img_size, batch_size, workers):
    mean = [0.5, 0.5, 0.5]
    std  = [0.5, 0.5, 0.5]

    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    val_ds   = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_tf)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=workers)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=workers)

    return train_dl, val_dl, train_ds.classes

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    crit = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = crit(logits, y)
        loss_sum += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total

def train():
    args = get_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # Quantum devices run on CPU; keep full model on CPU for simplicity
    device = torch.device("cpu")

    train_dl, val_dl, classes = make_loaders(args.data_dir, args.img_size, args.batch_size, args.workers)
    model = QCNNModel(num_classes=len(classes), shots=args.shots).to(device)

    opt = optim.AdamW(model.parameters(), lr=args.lr)
    crit = nn.CrossEntropyLoss()

    best_acc, best_path = 0.0, os.path.join(args.out_dir, "qcnn_best.pt")
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)

        train_loss = running / len(train_dl.dataset)
        val_loss, val_acc = evaluate(model, val_dl, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"[{epoch}/{args.epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "classes": classes,
                "img_size": args.img_size,
            }, best_path)

    dur = time.time() - start
    with open(os.path.join(args.out_dir, "qcnn_metrics.json"), "w") as f:
        json.dump({"best_val_acc": best_acc, "epochs": args.epochs, "duration_sec": dur}, f, indent=2)

    print(f"Done. Best val acc={best_acc:.4f}. Saved: {best_path}")

if __name__ == "__main__":
    train()
