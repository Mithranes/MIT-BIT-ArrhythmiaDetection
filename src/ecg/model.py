# src/ecg/model.py
import torch, torch.nn as nn


class ECGNetRR_2ch(nn.Module):
    """CNN on [beat, residual] + 9 RR timing features -> 4 classes."""
    def __init__(self, n_classes=4, n_rr=9):
        super().__init__()
        def block(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k//2), nn.BatchNorm1d(o),
                                 nn.ReLU(), nn.MaxPool1d(2))
        self.features = nn.Sequential(block(2, 16, 7), block(16, 32, 5), block(32, 64, 3), nn.Flatten())
        self.classifier = nn.Sequential(nn.Linear(64*26 + n_rr, 64), nn.ReLU(),
                                        nn.Dropout(0.3), nn.Linear(64, n_classes))

    def forward(self, beat, rr):
        return self.classifier(torch.cat([self.features(beat), rr], dim=1))


def augment(xb, max_shift=6, scale=(0.8, 1.2), noise=0.05, p_flip=0.2):
    """Training only. Same shift/scale/flip for both channels of a beat."""
    B, C, L = xb.shape
    shift = torch.randint(-max_shift, max_shift + 1, (B, 1, 1)).expand(B, C, L)
    xb = torch.gather(xb, 2, (torch.arange(L).view(1, 1, L) + shift).clamp(0, L - 1))
    xb = xb * torch.empty(B, 1, 1).uniform_(*scale)
    xb = xb * ((torch.rand(B, 1, 1) < p_flip).float() * -2 + 1)
    return xb + noise * torch.randn_like(xb)