import torch
import torch.nn as nn
import pennylane as qml

class QuantumPatch(nn.Module):
    def __init__(self, qbits=4, n_layers=2, shots=None, diff_method="best"):
        super().__init__()
        self.qbits = qbits
        self.dev = qml.device("default.qubit", wires=qbits, shots=shots)
        wires = list(range(qbits))

        @qml.qnode(self.dev, interface="torch", diff_method=diff_method)
        def circuit(features, weights):
            for i, w in enumerate(wires):
                qml.RX(features[i], wires=w)
                qml.RY(features[i], wires=w)
            for l in range(weights.shape[0]):
                for i, w in enumerate(wires):
                    qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=w)
                qml.broadcast(unitary=qml.CZ, wires=wires, pattern="ring")
            return [qml.expval(qml.PauliZ(w)) for w in wires]

        self.circuit = circuit
        self.weights = nn.Parameter(torch.randn(n_layers, qbits, 3) * 0.01)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        outs = [self.circuit(feats[b], self.weights) for b in range(feats.size(0))]
        return torch.stack(outs, dim=0)

class QCNN(nn.Module):
    def __init__(self, num_classes: int, qbits=4, n_layers=2, patch=8):
        super().__init__()
        self.qbits, self.patch = qbits, patch
        self.pre = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.quant = QuantumPatch(qbits=qbits, n_layers=n_layers)
        self.post = nn.Sequential(nn.Linear(qbits, 64), nn.ReLU())
        self.head = nn.Linear(64, num_classes)

    def _patchify(self, x):
        B, C, H, W = x.shape
        ph = pw = self.patch
        Hc, Wc = (H // ph) * ph, (W // pw) * pw
        x = x[:, :, :Hc, :Wc]
        x = x.unfold(2, ph, ph).unfold(3, pw, pw)  # (B,C,Hp,Wp,ph,pw)
        B, C, Hp, Wp, ph, pw = x.shape
        x = x.contiguous().view(B, C, Hp*Wp, ph*pw).mean(dim=-1)  # (B,C,N)
        x = x.permute(0, 2, 1)  # (B,N,C)
        # map to qbits
        if x.shape[-1] < self.qbits:
            x = torch.nn.functional.pad(x, (0, self.qbits - x.shape[-1]))
        return x[..., :self.qbits]  # (B,N,qbits)

    def forward(self, x):
        x = self.pre(x)
        patches = self._patchify(x)    # (B,N,Q)
        B, N, Q = patches.shape
        qin = patches.reshape(B*N, Q)
        qout = self.quant(qin).reshape(B, N, Q).mean(dim=1)
        return self.head(self.post(qout))
