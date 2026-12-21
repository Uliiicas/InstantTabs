"""Video sintético original para probar el modo audiovisual con verdad conocida.

Dibuja un mástil en perspectiva (cejuela, trastes con temperamento igual, marcadores,
cuerdas) y compone una mano real fotografiada (imagen de prueba de MediaPipe, Apache-2.0,
ver ``assets/NOTICE``) con la yema del índice sobre la casilla de cada nota. El audio sale
del mismo sintetizador que ``fixtures``. Se guarda la verdad: cuerda y traste de cada nota,
si la mano es visible y la homografía real del mástil.

La frase está pensada para que el audio solo no baste: la primera parte se toca en la
posición 12 y la segunda en la 7, donde la digitación por audio prefiere posiciones bajas.
En la tercera parte la mano desaparece (el sistema debe volver al audio y avisar).

Uso:
    python -m instanttabs.vision_fixtures salida_dir [--espejo]
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

from . import neck_model as nm
from .fixtures import SR, STANDARD_TUNING, RefNote, render

ASSETS = Path(__file__).parent / "assets"
HAND_IMAGE = ASSETS / "mano_mediapipe_pointing_up.jpg"
HAND_TIP = (169.0, 74.0)  # landmark 8 (yema del índice) medido con MediaPipe en la foto original
W, H = 1280, 720
FPS = 30
N_STR = 6


def score() -> list[tuple[RefNote, bool]]:
    """(nota, mano visible)."""
    e = 0.35
    parts = [
        # Posición 12 (visible)
        [(2, 13), (2, 15), (1, 12), (1, 15), (1, 12), (2, 15), (2, 13), (3, 14), (3, 12)],
        # Posición 7 (visible)
        [(4, 9), (3, 7), (3, 9), (2, 8), (2, 10), (1, 7), (2, 10), (2, 8)],
        # Posición 5 con la mano oculta
        [(2, 5), (1, 5), (1, 3), (2, 5), (3, 4)],
        # Posición 5 (visible otra vez): Mi4 en la 2.ª cuerda, no al aire
        [(2, 5), (2, 8), (1, 5), (2, 5)],
    ]
    out = []
    t = 0.5
    for pi, part in enumerate(parts):
        for i, (s, f) in enumerate(part):
            last = i == len(part) - 1
            out.append((RefNote(round(t, 3), (0.6 if last else e * 0.92), s, f).resolve(STANDARD_TUNING), pi != 2))
            t += 0.6 if last else e
        t += 0.4
    return out


SCENES = {
    # Inclinado unos 6° y con perspectiva (el extremo del cuerpo más cerca de la cámara).
    "frontal": [[40, 470], [1250, 405], [70, 310], [1235, 140]],
    # Más girado (≈ 20°), con zoom: la cejuela queda fuera del cuadro y solo quedan los
    # marcadores para saber en qué traste está la mano.
    "inclinado": [[-420, 760], [1180, 250], [-470, 560], [1110, 40]],
}


def scene_homography(scene: str = "frontal") -> np.ndarray:
    """Plano del mástil → imagen."""
    src = np.array([[-0.28, -1.25], [0.75, -1.25], [-0.28, 1.25], [0.75, 1.25]])
    return nm.homography(src, np.array(SCENES[scene], float))


# ------------------------------------------------------------------ dibujo

_KX, _KY = 1300.0, 70.0  # píxeles de textura por unidad de plano (≈ 2 px/mm)
_X0, _Y0 = -0.3, -1.3


def _tex(x, y):
    return ((np.asarray(x) - _X0) * _KX, (np.asarray(y) - _Y0) * _KY)


def _neck_texture(rng) -> tuple[np.ndarray, np.ndarray]:
    tw, th = int((0.78 - _X0) * _KX), int(2.6 * _KY)
    img = np.zeros((th, tw, 3), np.uint8)
    mask = np.zeros((th, tw), np.uint8)

    def poly(pts, color):
        p = np.array([_tex(x, y) for x, y in pts], np.float32).round().astype(np.int32)
        cv2.fillPoly(img, [p], color, cv2.LINE_AA)
        cv2.fillPoly(mask, [p], 255, cv2.LINE_AA)

    # Pala y diapasón
    poly([(-0.28, -1.05), (0, -0.62), (0, 0.62), (-0.28, 1.15)], (52, 92, 138))
    xs = np.linspace(0, 0.76, 30)
    top = [(x, -(nm.span(x) / 2 + 0.13)) for x in xs]
    bot = [(x, nm.span(x) / 2 + 0.13) for x in xs[::-1]]
    poly(top + bot, (28, 36, 48))
    # Veta de la madera
    grain = rng.normal(0, 1, (img.shape[0], img.shape[1] // 8 + 1)).astype(np.float32)
    grain = cv2.resize(cv2.GaussianBlur(grain, (0, 3), 2), (img.shape[1], img.shape[0]))
    img = np.clip(img.astype(np.int16) + ((grain * 6).astype(np.int16) * (mask > 0))[..., None], 0, 255).astype(np.uint8)
    # Cejuela
    poly([(-0.012, -0.62), (0, -0.62), (0, 0.62), (-0.012, 0.62)], (205, 222, 228))
    # Marcadores
    for f in (3, 5, 7, 9, 15, 17):
        cx = (nm.fret_x(f - 1) + nm.fret_x(f)) / 2
        cv2.circle(img, tuple(int(v) for v in _tex(cx, 0)), 6, (210, 220, 225), -1, cv2.LINE_AA)
    cx = (nm.fret_x(11) + nm.fret_x(12)) / 2
    for yy in (-0.33, 0.33):
        cv2.circle(img, tuple(int(v) for v in _tex(cx, yy)), 6, (210, 220, 225), -1, cv2.LINE_AA)
    # Trastes
    for f in range(1, 24):
        x = nm.fret_x(f)
        if x > 0.76:
            break
        hw = nm.span(x) / 2 + 0.13
        a, b = _tex(x, -hw), _tex(x, hw)
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (170, 175, 178), 5, cv2.LINE_AA)
        cv2.line(img, (int(a[0]) - 1, int(a[1])), (int(b[0]) - 1, int(b[1])), (225, 228, 230), 1, cv2.LINE_AA)
    # Cuerdas
    for s in range(1, N_STR + 1):
        pts = [_tex(x, nm.string_y(s, x, N_STR)) for x in (-0.2, 0.78)]
        thick = 1 if s <= 2 else 2 if s <= 4 else 3
        col = (205, 210, 212) if s <= 2 else (150, 175, 190)
        cv2.line(img, tuple(int(v) for v in pts[0]), tuple(int(v) for v in pts[1]), col, thick, cv2.LINE_AA)
        mask_pts = [tuple(int(v) for v in p) for p in pts]
        cv2.line(mask, mask_pts[0], mask_pts[1], 255, thick, cv2.LINE_AA)
    return img, mask


def _background(rng) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bg = np.empty((H, W, 3), np.float32)
    bg[..., 0] = 40 + 25 * yy / H
    bg[..., 1] = 38 + 15 * xx / W
    bg[..., 2] = 36 + 10 * yy / H
    # Torso y cuerpo de la guitarra (manchas suaves)
    cv2.ellipse(bg, (980, 520), (330, 260), -10, 0, 360, (40, 70, 120), -1)
    cv2.ellipse(bg, (500, 650), (420, 180), 0, 0, 360, (60, 58, 70), -1)
    bg = cv2.GaussianBlur(bg, (0, 0), 6)
    bg += rng.normal(0, 3, bg.shape).astype(np.float32)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _hand_sprite():
    img = cv2.imread(str(HAND_IMAGE))
    b, _, r = (img[..., i].astype(int) for i in range(3))
    m = ((r - b) > 18).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8) * 255
    m = cv2.GaussianBlur(m, (5, 5), 0)
    return img, m


def _place_hand(frame, sprite, mask, tip_img, up_vec, scale):
    """Compone la mano con la yema del índice en ``tip_img`` y el dedo apuntando a ``up_vec``."""
    ang = np.degrees(np.arctan2(up_vec[0], -up_vec[1]))  # 0° = hacia arriba en la imagen
    m = cv2.getRotationMatrix2D(HAND_TIP, -ang, scale)
    m[:, 2] += np.asarray(tip_img) - np.asarray(HAND_TIP)
    warped = cv2.warpAffine(sprite, m, (W, H), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpAffine(mask, m, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255
    frame[:] = (frame * (1 - alpha) + warped * alpha).astype(np.uint8)


def render_video(out_dir: Path, name: str = "mastil_sintetico", mirror: bool = False,
                 scene: str = "frontal") -> Path:
    rng = np.random.default_rng(11)
    notes = score()
    total = notes[-1][0].t + notes[-1][0].dur + 0.8
    hmat = scene_homography(scene)
    tex, tmask = _neck_texture(rng)
    # textura → plano → imagen
    t2p = np.array([[1 / _KX, 0, _X0], [0, 1 / _KY, _Y0], [0, 0, 1]])
    m = hmat @ t2p
    neck = cv2.warpPerspective(tex, m, (W, H), flags=cv2.INTER_LINEAR)
    nmask = cv2.warpPerspective(tmask, m, (W, H)).astype(np.float32)[..., None] / 255
    base = (_background(rng) * (1 - nmask) + neck * nmask).astype(np.uint8)
    sprite, smask = _hand_sprite()

    def target(i):
        n = notes[i][0]
        x, y = nm.cell_x(n.fret), nm.string_y(n.string, nm.cell_x(n.fret), N_STR)
        return np.array([x, y])

    out_dir.mkdir(parents=True, exist_ok=True)
    wav = Path(tempfile.mkstemp(suffix=".wav")[1])
    sf.write(wav, render([n for n, _ in notes], total), SR, subtype="PCM_16")
    suffix = ("" if scene == "frontal" else f"_{scene}") + ("_espejo" if mirror else "")
    path = out_dir / f"{name}{suffix}.mp4"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", str(wav), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    onsets = [n.t for n, _ in notes]
    for k in range(int(total * FPS)):
        t = k / FPS
        frame = base.copy()
        # Nota vigente: la mano llega 60 ms antes del ataque.
        i = max([j for j, o in enumerate(onsets) if o - 0.06 <= t], default=-1)
        if i >= 0 and notes[i][1]:
            p = target(i)
            j = i + 1
            if j < len(notes) and notes[j][1] and onsets[j] - 0.06 - 0.08 <= t:
                a = np.clip((t - (onsets[j] - 0.14)) / 0.08, 0, 1)
                p = (1 - a) * p + a * target(j)
            tip = nm.apply(hmat, [p])[0]
            up = nm.apply(hmat, [p + [0, 0.3]])[0] - tip
            _place_hand(frame, sprite, smask, tip, up / np.linalg.norm(up), 1.25)
        if mirror:
            frame = frame[:, ::-1]
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("FFmpeg falló al codificar el video sintético")
    wav.unlink(missing_ok=True)
    h_true = hmat
    if mirror:
        h_true = np.array([[-1, 0, W], [0, 1, 0], [0, 0, 1]]) @ hmat
    ref = {
        "name": path.stem,
        "width": W,
        "height": H,
        "mirror": mirror,
        "scene": scene,
        "durationSec": total,
        "tuning": STANDARD_TUNING,
        "homography": (h_true / h_true[2, 2]).tolist(),
        "notes": [{**asdict(n), "handVisible": vis} for n, vis in notes],
    }
    path.with_suffix(".ref.json").write_text(json.dumps(ref, indent=1))
    return path


if __name__ == "__main__":
    target_dir = Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "samples")
    scene = next((a[len("--escena="):] for a in sys.argv if a.startswith("--escena=")), "frontal")
    print(render_video(target_dir, mirror="--espejo" in sys.argv, scene=scene))
