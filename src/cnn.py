import torch
from torch import nn

class URLCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(257, 24, padding_idx=0)
        self.features = nn.Sequential(nn.Conv1d(24, 48, 5, padding=2), nn.ReLU(),
                                      nn.MaxPool1d(2), nn.Conv1d(48, 64, 5, padding=2), nn.ReLU(),
                                      nn.AdaptiveMaxPool1d(1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.ReLU(),
                                        nn.Dropout(.2), nn.Linear(32, 1))
    def forward(self, x):
        return self.classifier(self.features(self.embedding(x).transpose(1, 2))).squeeze(-1)
