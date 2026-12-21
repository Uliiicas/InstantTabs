"""Exporta best.pt a ONNX (entrada 1×3×512×512 en 0–1, salida logits 1×3×512×512)."""
import sys

import torch

from model import NeckNet

m = NeckNet(pretrained=False)
m.load_state_dict(torch.load(sys.argv[1], map_location="cpu"))
m.eval()
torch.onnx.export(m, torch.zeros(1, 3, 512, 512), sys.argv[2], input_names=["image"], output_names=["logits"],
                  opset_version=17, dynamo=False)
# float16 (keep_io_types: entrada y salida siguen en float32): la mitad de tamaño, mismas máscaras.
import onnx
from onnxconverter_common import float16

m16 = float16.convert_float_to_float16(onnx.load(sys.argv[2]), keep_io_types=True)
onnx.save(m16, sys.argv[2])
print("ok", sys.argv[2])
