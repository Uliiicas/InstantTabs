"""Entrena NeckNet. Uso: python train.py <datos_npz> <salida> [--epochs N]"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import NeckNet

S = 512


def load(p):
    d = np.load(p)
    return d["images"], np.unpackbits(d["masks"], axis=-1, count=3)


def augment(img, msk, rng):
    """img: H×W×3 float 0–1, msk: H×W×3. Simula escenario y video viejo: oscuro, contraste,
    color, desenfoque, ruido, compresión baja, recorte y escala, giro."""
    import cv2

    h, w = img.shape[:2]
    # escala y recorte (acerca o aleja la toma) + rotación
    sc = rng.uniform(0.6, 1.6)
    ang = rng.uniform(-25, 25)
    M = cv2.getRotationMatrix2D((w / 2 + rng.uniform(-60, 60), h / 2 + rng.uniform(-60, 60)), ang, sc)
    M[:, 2] += rng.uniform(-80, 80, 2)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    msk = cv2.warpAffine(msk.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    if rng.random() < 0.5:
        img, msk = img[:, ::-1], msk[:, ::-1]
    # luz de escenario
    img = img ** rng.uniform(0.7, 2.2)  # gamma (>1 oscurece)
    img = img * rng.uniform(0.5, 1.2) + rng.uniform(-0.08, 0.08)
    img = img * rng.uniform(0.75, 1.25, 3)  # tinte de color
    if rng.random() < 0.3:
        g = img.mean(-1, keepdims=True)
        img = g + (img - g) * rng.uniform(0.2, 1.0)
    img = np.clip(img, 0, 1).astype(np.float32)
    # resolución baja (video SD reescalado) y desenfoque de movimiento
    if rng.random() < 0.6:
        f = rng.uniform(0.3, 0.7)
        small = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.4:
        k = int(rng.integers(3, 9))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1 / k
        ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2, k / 2), rng.uniform(0, 180), 1), (k, k))
        img = cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-6))
    img = img + rng.normal(0, rng.uniform(0, 0.04), img.shape).astype(np.float32)
    if rng.random() < 0.5:
        q = int(rng.integers(25, 80))
        ok, enc = cv2.imencode(".jpg", (np.clip(img, 0, 1) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR).astype(np.float32) / 255
    return np.clip(img, 0, 1).astype(np.float32), np.ascontiguousarray(msk)


def batch(images, masks, idx, rng, aug):
    xs, ys = [], []
    for i in idx:
        im = images[i].astype(np.float32) / 255
        m = masks[i]
        if aug:
            im, m = augment(im, m, rng)
        xs.append(np.ascontiguousarray(im.transpose(2, 0, 1)))
        ys.append(np.ascontiguousarray(m.transpose(2, 0, 1)).astype(np.float32))
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


POS_W = torch.tensor([1.0, 4.0, 8.0]).view(1, 3, 1, 1)  # trastes y cejuela son pocos píxeles


def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=POS_W.to(y.device))
    p = torch.sigmoid(logits)
    inter = (p * y).sum((2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)
    return bce + dice.mean()


@torch.no_grad()
def evaluate(model, images, masks, dev, bs=8):
    model.eval()
    inter = np.zeros(3)
    union = np.zeros(3)
    for s in range(0, len(images), bs):
        x, y = batch(images, masks, range(s, min(len(images), s + bs)), None, False)
        p = (torch.sigmoid(model(x.to(dev))) > 0.5).cpu().numpy()
        y = y.numpy() > 0.5
        inter += (p & y).sum((0, 2, 3))
        union += (p | y).sum((0, 2, 3))
    model.train()
    return (inter / np.maximum(union, 1)).round(3).tolist()  # IoU diapasón, trastes, cejuela


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tri, trm = load(Path(a.data) / "train.npz")
    vai, vam = load(Path(a.data) / "valid.npz")
    model = NeckNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * math.ceil(len(tri) / a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(0)
    log, best = [], -1
    t0 = time.time()
    for ep in range(a.epochs):
        perm = rng.permutation(len(tri))
        tot = 0.0
        for s in range(0, len(perm) - a.bs + 1, a.bs):
            x, y = batch(tri, trm, perm[s:s + a.bs], rng, True)
            loss = loss_fn(model(x.to(dev)), y.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        iou = evaluate(model, vai, vam, dev)
        score = iou[0] + iou[1] + iou[2]
        log.append({"epoch": ep + 1, "loss": round(tot / (len(perm) // a.bs), 4), "iouVal": iou,
                    "min": round((time.time() - t0) / 60, 1)})
        print(log[-1], flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), out / "best.pt")
        (out / "log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
