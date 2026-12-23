"""Pasa HandNet a ONNX: ``python export.py salida.pt ../../engine/models/hand_neck.onnx``.

El modelo exportado recibe color en orden RGB (la red se entrena con fotos de OpenCV, que son BGR) y
devuelve el logaritmo de la probabilidad de cada casilla y el número de «hay mano»."""
import sys

import torch

from instanttabs import hand_net as hn
from model import HandNet


class Wrapped(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        maps, hand = self.net(torch.cat([x[:, 2:3], x[:, 1:2], x[:, 0:1], x[:, 3:]], 1))
        return torch.log_softmax(maps.flatten(2), -1).reshape(-1, maps.shape[1], maps.shape[2], maps.shape[3]), hand


net = HandNet()
net.load_state_dict(torch.load(sys.argv[1], map_location="cpu"))
torch.onnx.export(Wrapped(net).eval(), torch.zeros(1, 4, hn.HEIGHT, hn.WIDTH), sys.argv[2], input_names=["view"],
                  output_names=["logp", "hand"], opset_version=17, dynamo=False,
                  dynamic_axes={"view": {0: "n"}, "logp": {0: "n"}, "hand": {0: "n"}})
print("ok", sys.argv[2])
