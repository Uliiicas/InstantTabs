"""Entrena HandNet. Guarda cada época y, si se corta, sigue donde estaba al repetir el mismo comando.

    PYTHONPATH=../../engine python train.py <datos> <salida.pt> [--epochs 26] [--start otra.pt]

``<datos>`` es la carpeta que arma ``labels.py``: ``labels.pkl`` y ``views/``."""
import argparse
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import views
from instanttabs import hand_net as hn
from model import HandNet

cv2.setNumThreads(0)
TIPS = views.TIPS
# Las yemas son lo que importa; las falanges de al lado ayudan a ubicarlas
IMPORTANCE = np.full(21, 0.5, np.float32)
IMPORTANCE[TIPS] = 2
IMPORTANCE[[7, 11, 15, 19]] = 1
IMPORTANCE[[0, 1, 2, 3, 4]] = 0.3


def held_out(row) -> bool:
    """Fotos que no se usan para entrenar: las de validación y examen de Open Images y una de cada diez."""
    return row["split"] != "train" or int(row["id"][:4], 16) % 10 == 0


def target(q, h, w, sigma=1.15):
    """Campana alrededor de cada punto, en casillas del mapa, que suma 1."""
    u = (q + 0.5) / hn.STEP - 0.5
    gx = torch.exp(-((torch.arange(w)[None, None] - u[..., :1]) ** 2) / (2 * sigma ** 2))
    gy = torch.exp(-((torch.arange(h)[None, None] - u[..., 1:]) ** 2) / (2 * sigma ** 2))
    t = gy[..., None] * gx[:, :, None]
    return t / t.sum((-1, -2), keepdim=True).clamp(min=1e-6)


@torch.no_grad()
def evaluate(net, rows, data):
    """Distancia de las yemas a la marca, en mm, y si acierta que hay (o no hay) mano."""
    net.eval()
    dist, yes, no = [], [], []
    for a in range(0, len(rows), 48):
        items = [data[i] for i in rows[a:a + 48]]
        plain = [views.plain(img, inside, pts) for img, inside, pts, _ in items]
        maps, hand = net(torch.from_numpy(np.stack([x for x, _ in plain])))
        logp = torch.log_softmax(maps.flatten(2), -1).view_as(maps).numpy()
        for (x, q), lp, z in zip(plain, logp, hand.tolist()):
            if q is None:
                no.append(z < 0)
                continue
            yes.append(z > 0)
            xy = views.apply(hn.view_matrix(), hn.points(lp)[0])
            i = np.round(q).astype(int)
            ok = (i[:, 0] >= 0) & (i[:, 0] < views.W) & (i[:, 1] >= 0) & (i[:, 1] < views.H)
            ok[ok] &= x[3][i[ok, 1], i[ok, 0]] > 0
            dist += [np.linalg.norm(xy[k] - q[k]) * hn.MM for k in TIPS if ok[k]]
    net.train()
    d = np.array(dist)
    return (f"yemas: mediana {np.median(d):.1f} mm, <10 mm {(d < 10).mean():.3f}, <20 mm {(d < 20).mean():.3f} | "
            f"mano {np.mean(yes):.3f}, sin mano {np.mean(no) if no else float('nan'):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--epochs", type=int, default=26)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--start", type=Path, help="pesos de los que partir")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    t0 = time.time()
    labels = pickle.loads((a.data / "labels.pkl").read_bytes())
    data = []
    for r in labels:
        img = cv2.imread(str(a.data / "views" / f"{r['id']}_{r['n']}.jpg"))
        inside = cv2.resize(cv2.imread(str(a.data / "views" / f"{r['id']}_{r['n']}.png"), 0), views.WIDE, interpolation=cv2.INTER_NEAREST)
        pts = None if r["points"] is None else views.apply(views.wide_matrix(), r["points"])
        data.append((img, inside, pts, np.ones(21, np.float32) if pts is None else r["weight"].astype(np.float32)))
    test = [i for i, r in enumerate(labels) if held_out(r)]
    train = np.array([i for i, r in enumerate(labels) if not held_out(r)])
    print(f"{len(train)} fotos para entrenar, {len(test)} para medir", flush=True)

    net, mean = HandNet(), HandNet()
    if a.start:
        net.load_state_dict(torch.load(a.start))
    mean.load_state_dict(net.state_dict())        # promedio de los pesos en el tiempo: es lo que se entrega
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.02)
    steps = a.epochs * (len(train) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps + 1, pct_start=0.12)
    first, done, saved = 0, 0, a.out.with_suffix(".resume")
    if saved.exists():
        z = torch.load(saved)
        for part, state in ((net, z["net"]), (mean, z["mean"]), (opt, z["opt"]), (sched, z["sched"])):
            part.load_state_dict(state)
        first, done = z["epoch"] + 1, z["done"]
        print("sigue en la época", first + 1, flush=True)
    importance = torch.from_numpy(IMPORTANCE)

    for epoch in range(first, a.epochs):
        order = np.random.default_rng((a.seed, epoch)).permutation(train)

        def batch(k):
            g = np.random.default_rng((a.seed, epoch, k))
            rows = [data[i] for i in order[k:k + a.batch]]
            made = [views.augment(img, inside, pts, g) for img, inside, pts, _ in rows]
            x, q, seen = (torch.from_numpy(np.stack([m[c] for m in made])) for c in range(3))
            return x, q, seen, torch.tensor([m[3] for m in made]).float(), torch.from_numpy(np.stack([r[3] for r in rows]))

        losses = []
        with ThreadPoolExecutor(2) as pool:
            for x, q, seen, hand, weight in pool.map(batch, range(0, len(order) - a.batch + 1, a.batch)):
                maps, z = net(x)
                w = seen * importance * weight
                logp = F.log_softmax(maps.flatten(2), -1)
                l_map = (-(target(q, *maps.shape[2:]).flatten(2) * logp).sum(-1) * w).sum() / w.sum().clamp(min=1)
                sure = hand >= 0
                l_hand = F.binary_cross_entropy_with_logits(z, hand.clamp(min=0) * 0.97 + 0.015, reduction="none")
                loss = l_map + 0.4 * (l_hand * sure).sum() / sure.sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
                opt.step()
                sched.step()
                done += 1
                keep = min(0.998, done / (done + 20))
                with torch.no_grad():
                    for m, n in zip(mean.state_dict().values(), net.state_dict().values()):
                        m.copy_(m * keep + n * (1 - keep) if m.is_floating_point() else n)
                losses.append(loss.item())
        tmp = saved.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "mean": mean.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch, "done": done}, tmp)
        os.replace(tmp, saved)
        torch.save(mean.state_dict(), a.out)
        print(f"{epoch + 1}/{a.epochs} pérdida {np.mean(losses):.3f} | {evaluate(mean, test, data)} | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
