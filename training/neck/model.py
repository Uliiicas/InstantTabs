"""U-Net con codificador ResNet-18 (torchvision, BSD; pesos ImageNet) que segmenta diapasón,
trastes y cejuela. Salida a resolución completa para no perder los trastes finos."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class NeckNet(nn.Module):
    def __init__(self, pretrained=True, n_out=3):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # /2, 64
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4 64, /8 128, /16 256, /32 512
        self.u3 = Up(512, 256, 256)
        self.u2 = Up(256, 128, 128)
        self.u1 = Up(128, 64, 64)
        self.u0 = Up(64, 64, 32)
        self.head = nn.Sequential(nn.Conv2d(32 + 3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, n_out, 1))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):  # x: B×3×H×W en 0–1
        xn = (x - self.mean) / self.std
        s0 = self.stem(xn)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        s4 = self.l4(s3)
        y = self.u3(s4, s3)
        y = self.u2(y, s2)
        y = self.u1(y, s1)
        y = self.u0(y, s0)
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat([y, x], 1))


def without_norm(net: NeckNet) -> NeckNet:
    """La misma red sin BatchNorm: al exportar a ONNX cada convolución absorbió la suya."""
    def strip(module):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                setattr(module, name, nn.Identity())
            elif isinstance(child, nn.Conv2d) and child.bias is None:
                setattr(module, name, nn.Conv2d(child.in_channels, child.out_channels, child.kernel_size,
                                                child.stride, child.padding, bias=True))
            else:
                strip(child)

    strip(net)
    return net


def from_onnx(path) -> NeckNet:
    """La red publicada, para seguir entrenándola: los pesos del ONNX van a las convoluciones en el orden en que se usan."""
    import onnx
    from onnx.numpy_helper import to_array

    graph = onnx.load(str(path)).graph
    weights = {i.name: to_array(i) for i in graph.initializer}
    saved = [n.input[1:3] for n in graph.node if n.op_type == "Conv"]
    net, used = without_norm(NeckNet(pretrained=False)), []
    hooks = [m.register_forward_hook(lambda m, *_: used.append(m)) for m in net.modules() if isinstance(m, nn.Conv2d)]
    with torch.no_grad():
        net.eval()(torch.zeros(1, 3, 64, 64))
        for conv, (w, b) in zip(used, saved, strict=True):
            conv.weight.copy_(torch.tensor(weights[w]))
            conv.bias.copy_(torch.tensor(weights[b]))
    for h in hooks:
        h.remove()
    return net
