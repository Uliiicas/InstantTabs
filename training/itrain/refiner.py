"""Refinador residual sobre la cabeza original de Basic Pitch.

La cabeza original queda congelada (contorno de afinación idéntico) y una red
chica corrige los logits de ``onset`` y ``note``:

    salida = sigmoid(logit_original + delta)

La última capa empieza en cero, así que antes de entrenar el modelo es
exactamente Basic Pitch: el entrenamiento solo puede mover el resultado a
partir de ahí. Ve ±12 semitonos (para separar fundamental de armónicos y
octavas) y ±9 cuadros (≈100 ms) de contexto.
"""
from __future__ import annotations

import torch
from torch import nn


def _logit(p):
    p = p.clamp(1e-5, 1 - 1e-5)
    return torch.log(p) - torch.log1p(-p)


class Refiner(nn.Module):
    def __init__(self, head: nn.Module, ch: int = 32):
        super().__init__()
        self.head = head
        for p in self.head.parameters():
            p.requires_grad_(False)
        # 8 armónicos × 3 bins/semitono → 1 bin/semitono (stride 3 en frecuencia)
        self.pool = nn.Conv2d(8, 8, kernel_size=(1, 3), stride=(1, 3))
        self.net = nn.Sequential(
            nn.Conv2d(10, ch, (5, 5), padding=(2, 2)), nn.ReLU(),
            nn.Conv2d(ch, ch, (1, 13), padding=(0, 12), dilation=(1, 2)), nn.ReLU(),
            nn.Conv2d(ch, ch, (7, 1), padding=(3, 0)), nn.ReLU(),
            nn.Conv2d(ch, ch, (3, 3), padding=(1, 1)), nn.ReLU(),
        )
        self.out = nn.Conv2d(ch, 2, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feat):
        with torch.no_grad():
            onset, note, contour = self.head(feat)
        lo, ln = _logit(onset), _logit(note)          # (B, T, 88)
        f = self.pool(feat)                            # (B, 8, T, 88)
        x = torch.cat([f, lo.unsqueeze(1), ln.unsqueeze(1)], dim=1)
        d = self.out(self.net(x))                      # (B, 2, T, 88)
        return torch.sigmoid(lo + d[:, 0]), torch.sigmoid(ln + d[:, 1]), contour


class RefinerXL(Refiner):
    """Refinador más grande (≈0,4 M parámetros con ch=64) con más contexto.

    Además de lo que ve ``Refiner``, suma convoluciones dilatadas en el tiempo (≈±0,5 s)
    y en frecuencia (±24 semitonos). Con ese contexto puede distinguir la guitarra que
    lleva la melodía (más fuerte, más aguda, frases que siguen) del acompañamiento que
    repite acordes debajo, sin suponer una sola nota a la vez.
    """

    def __init__(self, head: nn.Module, ch: int = 64):
        super().__init__(head, ch)
        self.net = nn.Sequential(
            nn.Conv2d(10, ch, (5, 5), padding=(2, 2)), nn.ReLU(),
            nn.Conv2d(ch, ch, (1, 13), padding=(0, 12), dilation=(1, 2)), nn.ReLU(),
            nn.Conv2d(ch, ch, (1, 13), padding=(0, 24), dilation=(1, 4)), nn.ReLU(),
            nn.Conv2d(ch, ch, (7, 1), padding=(3, 0)), nn.ReLU(),
            nn.Conv2d(ch, ch, (5, 1), padding=(8, 0), dilation=(4, 1)), nn.ReLU(),
            nn.Conv2d(ch, ch, (5, 1), padding=(16, 0), dilation=(8, 1)), nn.ReLU(),
            nn.Conv2d(ch, ch, (3, 3), padding=(1, 1)), nn.ReLU(),
        )
