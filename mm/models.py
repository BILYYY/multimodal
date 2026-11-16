"""The trainable network: one small projection per modality, joined by concatenation.

The same class is used for the text-only model, the image-only model and the fusion model,
so the only thing that differs between them is which inputs they get.
"""
from __future__ import annotations

import torch
from torch import nn


class FusionClassifier(nn.Module):
    """
    text vector  --linear, ReLU, dropout--> 256 --+
                                                  +--concatenate--> linear, ReLU, dropout --> linear --> one logit per genre
    image vector --linear, ReLU, dropout--> 256 --+

    A missing input is represented by a vector of zeros. Features are standardised with the
    training mean and standard deviation, so zeros mean "an average movie": no information.
    """

    def __init__(self, dims: dict, n_labels: int, proj: int = 256, hidden: int = 512, dropout: float = 0.3):
        super().__init__()
        self.modalities = sorted(dims)          # e.g. ["image", "text"]
        self.proj = nn.ModuleDict({m: nn.Sequential(nn.Linear(dims[m], proj), nn.ReLU(), nn.Dropout(dropout))
                                   for m in self.modalities})
        self.head = nn.Sequential(nn.Linear(proj * len(self.modalities), hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_labels))

    def forward(self, inputs: dict) -> torch.Tensor:
        return self.head(torch.cat([self.proj[m](inputs[m]) for m in self.modalities], dim=1))
