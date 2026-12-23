"""Red de la mano que pisa (``engine/models/hand_neck.onnx``).

Entra el mástil enderezado (``instanttabs.hand_net.view``: color de 0 a 1 y qué parte cae dentro del
cuadro) y salen un mapa por punto de la mano, a un cuarto de la resolución, y un número que dice si
hay una mano pisando. Es una pirámide chica (1,8 millones de parámetros) sin pesos ajenos."""
import torch
import torch.nn as nn
import torch.nn.functional as F

POINTS = 21   # numeración de MediaPipe: 0 muñeca, 4/8/12/16/20 yemas


def conv(cin, cout, stride=1, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(conv(c, c), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.f(x))


class HandNet(nn.Module):
    def __init__(self, widths=(20, 40, 72, 112, 144), points=POINTS, drop=0.1):
        super().__init__()
        c0, c1, c2, c3, c4 = widths
        self.d2 = conv(4, c0, 2, 5)
        self.d4 = nn.Sequential(conv(c0, c1, 2), Res(c1))
        self.d8 = nn.Sequential(conv(c1, c2, 2), Res(c2), Res(c2))
        self.d16 = nn.Sequential(conv(c2, c3, 2), Res(c3), Res(c3))
        self.d32 = nn.Sequential(conv(c3, c4, 2), Res(c4), nn.Dropout2d(drop), Res(c4))
        self.l32, self.l16, self.l8, self.l4 = (nn.Conv2d(a, b, 1) for a, b in ((c4, 64), (c3, 64), (c2, 64), (c1, 48)))
        self.m16, self.m8 = conv(64, 64), conv(64, 64)
        self.narrow = nn.Conv2d(64, 48, 1)
        self.m4 = nn.Sequential(conv(48, 48), conv(48, 48))
        self.maps = nn.Conv2d(48, points, 1)
        self.hand = nn.Sequential(nn.Linear(c4 * 2, 64), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x):
        """``x``: B×4×128×432 → (B×21×32×108 sin normalizar, B)."""
        inside = x[:, 3:]
        x4 = self.d4(self.d2(torch.cat([(x[:, :3] - 0.4) * 3 * inside, inside], 1)))
        x8 = self.d8(x4)
        x16 = self.d16(x8)
        x32 = self.d32(x16)

        def up(a, like):
            return F.interpolate(a, size=like.shape[-2:], mode="nearest")

        y = self.m16(up(self.l32(x32), x16) + self.l16(x16))
        y = self.m8(up(y, x8) + self.l8(x8))
        y = self.m4(up(self.narrow(y), x4) + self.l4(x4))
        return self.maps(y), self.hand(torch.cat([x32.mean((2, 3)), x32.amax((2, 3))], 1))[:, 0]
