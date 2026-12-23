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


class RefinerC(Refiner):
    """``Refiner`` (inicios y notas, como e3) + una rama que corrige el contorno de afinación.

    El contorno de e3 es el de Basic Pitch original, nunca entrenado, y con distorsión casi no muestra
    los bends. Esta rama ve el apilado armónico a resolución completa (3 bins por semitono) y el contorno
    original, con contexto de ±7 semitonos y ≈±0,2 s (para seguir una subida continua). Su última capa empieza en cero: antes de entrenar es exactamente e3. Con
    ``freeze_notes()`` solo se entrena el contorno y las notas quedan idénticas a las del modelo de base.
    """

    def __init__(self, head: nn.Module, ch: int = 48, cch: int = 24, notes_in: bool = False):
        super().__init__(head, ch)
        # ``notes_in``: la rama también ve las notas (3 bins por semitono). Con eso y la pérdida de antes, a los
        # 500 pasos la curva empeoró justo en las subidas (bends), donde la altura cae entre semitonos (2026-12-23).
        self.notes_in = notes_in
        self.cnet = nn.Sequential(
            nn.Conv2d(10 if notes_in else 9, cch, (5, 7), padding=(2, 3)), nn.ReLU(),
            nn.Conv2d(cch, cch, (1, 13), padding=(0, 18), dilation=(1, 3)), nn.ReLU(),
            nn.Conv2d(cch, cch, (9, 1), padding=(4, 0)), nn.ReLU(),
            nn.Conv2d(cch, cch, (5, 1), padding=(8, 0), dilation=(4, 1)), nn.ReLU(),
            nn.Conv2d(cch, cch, (3, 3), padding=(1, 1)), nn.ReLU(),
        )
        self.cout = nn.Conv2d(cch, 1, 1)
        nn.init.zeros_(self.cout.weight)
        nn.init.zeros_(self.cout.bias)

    def freeze_notes(self):
        for name, p in self.named_parameters():
            if not name.startswith(("cnet.", "cout.")):
                p.requires_grad_(False)

    def forward(self, feat):
        with torch.no_grad():
            onset, note, contour = self.head(feat)
        lo, ln, lc = _logit(onset), _logit(note), _logit(contour)
        f = self.pool(feat)
        x = torch.cat([f, lo.unsqueeze(1), ln.unsqueeze(1)], dim=1)
        d = self.out(self.net(x))
        on, nt = lo + d[:, 0], ln + d[:, 1]
        xc = [feat, lc.unsqueeze(1)]
        if self.notes_in:
            b, t, _ = nt.shape
            # cada semitono → sus 3 bins de contorno (el del medio es el centro de la nota)
            xc.append(nt.unsqueeze(-1).expand(b, t, 88, 3).reshape(b, t, 264).unsqueeze(1))
        dc = self.cout(self.cnet(torch.cat(xc, dim=1)))[:, 0]
        self.last_contour_logits = lc + dc  # para la pérdida de ubicación del pico (no es una salida del ONNX)
        return torch.sigmoid(on), torch.sigmoid(nt), torch.sigmoid(lc + dc)
