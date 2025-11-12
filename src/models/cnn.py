import torch.nn as nn
import torchvision.models as models

class SmallCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        self.m = m

    def forward(self, x):
        return self.m(x)
