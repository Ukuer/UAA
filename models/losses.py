import math

import torch
from torch import nn
from torch.nn import functional as F


class ArcFace(nn.Module):
    def __init__(self, in_features: int, out_features: int, s: float = 64.0, m: float = 0.50):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.kernel = nn.Parameter(torch.randn(in_features, out_features) * 0.01)

    def forward(self, embeddings: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        if label.numel() != embeddings.size(0):
            raise ValueError("ArcFace requires one label per embedding")
        prototypes = F.normalize(self.kernel, dim=0)
        scores = (F.normalize(embeddings, dim=1) @ prototypes).clamp(-1, 1)
        if self.m == 0:
            return self.s * scores

        targets = label.reshape(-1, 1)
        columns = torch.where(targets == -1, 0, targets)
        cosine = scores.gather(1, columns)
        # Avoid the singular derivative of sqrt at exact alignment.

        squared_sine = (1 - cosine) * (1 + cosine)
        aligned = squared_sine == 0
        sine = squared_sine.masked_fill(aligned, 1).sqrt().masked_fill(aligned, 0)
        adjusted = cosine * math.cos(self.m) - sine * math.sin(self.m)
        selected = torch.where(targets == -1, cosine, adjusted)
        return self.s * scores.scatter(1, columns, selected)
