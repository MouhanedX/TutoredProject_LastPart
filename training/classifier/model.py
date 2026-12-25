"""Compact VGG-style classifier (~0.6 M parameters), 3x48x48 -> 43 logits. Plain PyTorch, so the same
file is imported by the PC training (torch 2) and the Vitis AI 2.5 container (Python 3.7)."""
from torch import nn


def block(c_in, c_out, drop):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2), nn.Dropout2d(drop / 2))


class SignNet(nn.Module):
    def __init__(self, num_classes=43, drop=0.3):
        super(SignNet, self).__init__()
        self.features = nn.Sequential(block(3, 32, drop), block(32, 64, drop), block(64, 128, drop))
        self.pool = nn.AvgPool2d(2)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 9, 256), nn.ReLU(inplace=True),
                                  nn.Dropout(drop), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))
