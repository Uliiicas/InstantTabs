"""De fotos de guitarristas a etiquetas para HandNet: baja las fotos, endereza el mástil y marca la mano
que pisa con MediaPipe. Se puede cortar y repetir: lo ya hecho no se vuelve a hacer.

    PYTHONPATH=../../engine python labels.py fotos.txt <datos>
    PYTHONPATH=../../engine python labels.py fotos.txt <datos> --net red.onnx    # segunda vuelta

``fotos.txt`` trae una guitarra por línea: id de Open Images, conjunto, número de guitarra, homografía del
mástil (del plano de ``neck_model`` a los píxeles) y ``-`` si se revisó a ojo que no hay una mano encima.
Los mástiles salieron de ``neck_seg.onnx`` y ``fret_comb``, numerados por la cejuela y los puntos.

MediaPipe pierde la mayoría de las manos que pisan si mira la foto entera. Se le muestran además
ventanas ampliadas y giradas con el mástil, y vale la mano en la que coinciden varias. Con ``--net``
una red ya entrenada revisa esas marcas (baja el peso de las que no comparte) y completa las fotos que
MediaPipe no supo leer."""
import argparse
import os
import pickle
import urllib.request
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "3")

import cv2
import numpy as np

import views
from instanttabs import hand_net as hn
from instanttabs import neck_model as nm
from instanttabs import vision
from instanttabs.neck_video import EDGE

URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"
MILLIMETRES = np.array([hn.SCALE_MM, hn.SPAN_MM])
TIPS = views.TIPS
WINDOW = 384
_HANDS = None


def rows(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            name, split, n, *rest = line.split()
            neck = np.array([*map(float, rest[:8]), 1.0]).reshape(3, 3)
            out.append({"id": name, "split": split, "n": int(n), "neck": neck, "none": "-" in rest})
    return out


def photo(row, folder: Path) -> np.ndarray | None:
    f = folder / "photos" / f"{row['id']}.jpg"
    if not f.exists():
        tmp = f.with_suffix(f".{os.getpid()}.part")
        try:
            with urllib.request.urlopen(URL.format(**row), timeout=60) as r:
                tmp.write_bytes(r.read())
        except OSError:
            return None
        tmp.replace(f)
    return cv2.imread(str(f))


def _detect(rgb) -> list[np.ndarray]:
    global _HANDS
    import mediapipe as mp
    if _HANDS is None:
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision as v
        _HANDS = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(vision.model_path())), running_mode=v.RunningMode.IMAGE,
            num_hands=2, min_hand_detection_confidence=0.25, min_hand_presence_confidence=0.3))
    h, w = rgb.shape[:2]
    found = _HANDS.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    return [np.array([[p.x * w, p.y * h] for p in one]) for one in found.hand_landmarks]


def _windows(rgb, neck) -> list[np.ndarray]:
    """MediaPipe en ventanas cuadradas a lo largo del mástil, giradas para que quede horizontal."""
    out = []
    for size, step in ((5.5, 2.0), (4.0, 1.8)):      # en anchos de mástil
        x = 0.0
        while x < 0.72:
            half = EDGE * (1 + nm.TAPER * x)
            low, high, ahead = nm.apply(neck, [[x, half], [x, -half], [x + 0.01, 0.0]])
            mid, width = (low + high) / 2, np.linalg.norm(low - high)
            along = (ahead - mid) / max(np.linalg.norm(ahead - mid), 1e-9)
            up = low - high - along * ((low - high) @ along)
            up /= max(np.linalg.norm(up), 1e-9)
            c, k = mid - 0.5 * width * up, WINDOW / (size * width)
            m = np.array([[*(k * along), WINDOW / 2 - k * (c @ along)], [*(-k * up), WINDOW / 2 + k * (c @ up)]])
            back = cv2.invertAffineTransform(m)
            crop = cv2.warpAffine(rgb, m, (WINDOW, WINDOW), flags=cv2.INTER_LINEAR if k > 0.7 else cv2.INTER_AREA)
            out += [p @ back[:, :2].T + back[:, 2] for p in _detect(crop)]
            x += 0.01 * step * width / max(np.linalg.norm(ahead - mid), 1e-9)
    return out


def _fretting(p) -> bool:
    """¿Es la mano que pisa? ``p``: 21 puntos en el plano del mástil."""
    x, y = p[TIPS].T
    over = (np.abs(y) < 1 + nm.TAPER * np.clip(x, 0, 0.8)) & (x > -0.05) & (x < 0.74)
    return over.sum() >= 3 and p[0, 0] < 0.66 and np.ptp(p[:, 0]) < 0.5 and np.ptp(p[:, 1]) < 6


def agree(hands: list[np.ndarray]):
    """Mano en la que coinciden más detecciones (yemas a menos de 12 mm): puntos y peso, o ``None``."""
    if not hands:
        return None
    p = np.array(hands) * MILLIMETRES
    d = np.median(np.linalg.norm(p[:, None, TIPS] - p[None, :, TIPS], axis=-1), -1)
    i = int(np.argmax((d < 12).sum(1) - d.mean(1) * 1e-3))
    group = p[d[i] < 12]
    mid = np.median(group, 0)
    spread = np.median(np.linalg.norm(group - mid, axis=-1), 0)
    weight = min(1, len(group) / 3) * np.exp(-max(0, np.median(spread[TIPS]) - 2) / 6)
    return (mid / MILLIMETRES, float(weight)) if weight > 0.25 else None


def label(job):
    row, folder = job
    name = f"{row['id']}_{row['n']}"
    note = folder / "marks" / f"{name}.pkl"
    if not note.exists():
        bgr, neck, hand = photo(row, folder), row["neck"], None
        if bgr is None:
            return None        # no se pudo bajar: se intenta de nuevo la próxima vez
        if not row["none"]:
            rgb, inv = np.ascontiguousarray(bgr[:, :, ::-1]), np.linalg.inv(neck)
            hands = [nm.apply(inv, p) for p in _detect(rgb) + _windows(rgb, neck)]
            hand = agree([p for p in hands if _fretting(p)])
        img, inside = views.wide(bgr, neck)
        cv2.imwrite(str(folder / "views" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(folder / "views" / f"{name}.png"), cv2.resize(inside, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST))
        out = {"id": row["id"], "n": row["n"], "split": row["split"], "none": row["none"], "hand": hand}
        note.write_bytes(pickle.dumps(out))
    return pickle.loads(note.read_bytes())


# ------------------------------------------------------------------ segunda vuelta

LOOKS = ((1, 0, 0, 0), (1.1, 0, 0, 0), (0.92, 0, 0, 0), (1, 14, 5, 1.5), (1, -14, -5, -1.5), (1.05, 24, 0, 0))


def ask_net(img, inside):
    """Puntos según la red, como mediana de seis miradas algo distintas: posición, confianza y cuánto varían (mm)."""
    xs, backs = [], []
    for scale, dx, dy, deg in LOOKS:
        a, c = np.deg2rad(deg), np.array([views.W / 2, views.H * 0.41])
        m = np.eye(3)
        m[:2, :2] = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        m[:2, 2] = c - m[:2, :2] @ c + [dx, dy]
        m = m @ views.TO_NET
        s = cv2.warpPerspective(img, m, (views.W, views.H), flags=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255
        k = cv2.warpPerspective(inside, m, (views.W, views.H), flags=cv2.INTER_NEAREST) > 0
        xs.append(np.concatenate([s, k[..., None].astype(np.float32)], -1).transpose(2, 0, 1))
        backs.append(np.linalg.inv(m @ views.wide_matrix()) @ hn.view_matrix())
    xy, conf = hn.points(hn.look(np.stack(xs))[0])
    p = np.stack([views.apply(b, q) for b, q in zip(backs, xy)])
    mid = np.median(p, 0)
    return mid, conf.mean(0), np.median(np.linalg.norm((p - mid) * MILLIMETRES, axis=-1), 0)


def merge(mark, folder: Path) -> dict | None:
    """Etiqueta final de una foto: puntos (o ``None`` si no hay mano) y peso de cada punto."""
    out = {k: mark[k] for k in ("id", "n", "split")}
    if mark["none"]:
        return {**out, "points": None, "weight": np.ones(21)}
    if not hn.available():
        return None if mark["hand"] is None else {**out, "points": mark["hand"][0], "weight": np.full(21, mark["hand"][1])}
    name = f"{mark['id']}_{mark['n']}"
    img = cv2.imread(str(folder / "views" / f"{name}.jpg"))
    inside = cv2.resize(cv2.imread(str(folder / "views" / f"{name}.png"), 0), views.WIDE, interpolation=cv2.INTER_NEAREST)
    p, conf, spread = ask_net(img, inside)
    if mark["hand"] is None:
        sure = conf[TIPS].mean() - spread[TIPS].mean() / 40
        piled = np.abs(np.diff(p[TIPS, 0])).sum() * hn.SCALE_MM < 14      # las cuatro yemas en un mismo lugar
        return None if sure < 0.35 or piled else {**out, "points": p, "weight": 0.75 * np.clip(conf / 0.5, 0, 1) * np.exp(-spread / 15)}
    q, w = mark["hand"]
    same = np.clip((30 - np.linalg.norm((p - q) * MILLIMETRES, axis=1)) / 15, 0, 1)      # 1 a menos de 15 mm, 0 a más de 30
    trust = np.clip((conf - 0.25) / 0.3, 0, 1) * np.exp(-spread / 20)
    return {**out, "points": q + (p - q) * (0.35 * same * trust)[:, None], "weight": w * (same + (1 - same) * (1 - 0.88 * trust))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--net", type=Path, help="red de la vuelta anterior, en ONNX")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--limit", type=int, help="solo las primeras fotos, para probar")
    a = ap.parse_args()
    for d in ("photos", "views", "marks"):
        (a.data / d).mkdir(parents=True, exist_ok=True)
    todo, marks = rows(a.list)[:a.limit], []
    with Pool(a.jobs) as pool:
        for i, m in enumerate(pool.imap(label, [(r, a.data) for r in todo], chunksize=4), 1):
            marks += [m] if m else []
            if i % 200 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}: listas {len(marks)}, con mano {sum(m['hand'] is not None for m in marks)}", flush=True)
    os.environ["INSTANTTABS_FRETHAND_MODEL"] = str(a.net) if a.net else "none"
    out = [x for x in (merge(m, a.data) for m in marks) if x]
    tmp = a.data / "labels.tmp"
    tmp.write_bytes(pickle.dumps(out))
    tmp.replace(a.data / "labels.pkl")
    print(f"{len(out)} etiquetas: {sum(x['points'] is not None for x in out)} con mano, {sum(x['points'] is None for x in out)} sin mano")


if __name__ == "__main__":
    main()
