"""Fotos ya enderezadas para entrenar, y las deformaciones que las hacen parecer cuadros de video.

Cada foto se guarda una sola vez, a 1 mm por píxel y con margen (``wide``); de ahí salen todas las
versiones que ve la red, así entrenar no vuelve a leer las fotos originales."""
import cv2
import numpy as np

from instanttabs import hand_net as hn

X0, X1, TOP, BOTTOM = -90.0, 560.0, 110.0, -150.0     # mm del plano que se guardan
WIDE = (int(X1 - X0), int(TOP - BOTTOM))               # 650 × 260, a 1 mm por píxel
W, H = hn.WIDTH, hn.HEIGHT
TIPS = list(hn.TIPS)


def wide_matrix() -> np.ndarray:
    """Plano del mástil → píxeles de la vista guardada."""
    return np.array([[hn.SCALE_MM, 0, -X0], [0, -hn.SPAN_MM, TOP], [0, 0, 1.0]])


TO_NET = hn.view_matrix() @ np.linalg.inv(wide_matrix())   # vista guardada → entrada de la red


def apply(m, p):
    q = np.c_[np.asarray(p, float), np.ones(len(p))] @ m.T
    return q[:, :2] / q[:, 2:3]


def wide(bgr, neck):
    """Vista para guardar y qué parte cae dentro de la foto. ``neck``: plano → píxeles de la foto."""
    m = wide_matrix() @ np.linalg.inv(neck)
    inside = cv2.warpPerspective(np.full(bgr.shape[:2], 255, np.uint8), m, WIDE, flags=cv2.INTER_NEAREST)
    return cv2.warpPerspective(bgr, m, WIDE, flags=cv2.INTER_LINEAR), inside


def plain(img, inside, pts=None):
    """Entrada de la red sin deformar (para medir)."""
    s = cv2.warpPerspective(img, TO_NET, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    k = cv2.warpPerspective(inside, TO_NET, (W, H), flags=cv2.INTER_NEAREST) > 0
    x = np.concatenate([s * k[..., None], k[..., None].astype(np.float32)], -1).transpose(2, 0, 1)
    return x, None if pts is None else apply(TO_NET, pts)


def motion_blur(s, g):
    n = int(g.integers(3, 22)) | 1
    a = np.deg2rad(g.normal(0, 18) if g.random() < 0.7 else g.uniform(0, 180))
    k = np.zeros((n, n), np.float32)
    c, d = n // 2, np.array([np.cos(a), np.sin(a)]) * n / 2
    cv2.line(k, tuple(np.round(c - d).astype(int).tolist()), tuple(np.round(c + d).astype(int).tolist()), 1.0)
    return cv2.filter2D(s, -1, k / max(k.sum(), 1e-6))


def camera_like(s, g):
    """Luz, color, desenfoque, poca resolución, compresión y ruido."""
    if g.random() < 0.3:
        s = s[:, :, ::-1] * g.uniform(0.7, 1.3, 3)
    grey = s.mean(-1, keepdims=True)
    s = grey + (s - grey) * (g.uniform(0, 1.3) if g.random() < 0.6 else 1.0)
    s = np.clip(s, 0, 1) ** g.uniform(0.5, 2.2)
    s = s * g.uniform(0.45, 1.4) * (1 + g.normal(0, 0.12, 3)) + g.uniform(-0.08, 0.1)
    if g.random() < 0.35:
        s = s * np.interp(np.arange(W), np.linspace(0, W, 5), g.uniform(0.5, 1.5, 5))[None, :, None]
    s = s.astype(np.float32)
    if g.random() < 0.35:
        s = motion_blur(s, g)
    if g.random() < 0.25:
        s = cv2.GaussianBlur(s, (0, 0), float(g.uniform(0.5, 2.6)))
    if g.random() < 0.5:
        e = g.uniform(0.18, 0.8)
        small = cv2.resize(s, (max(20, int(W * e)), max(10, int(H * e))), interpolation=cv2.INTER_AREA)
        s = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR if g.random() < 0.6 else cv2.INTER_CUBIC)
    if g.random() < 0.35:
        _, b = cv2.imencode(".jpg", (np.clip(s, 0, 1) * 255).astype(np.uint8), [1, int(g.integers(12, 70))])
        s = cv2.imdecode(b, 1).astype(np.float32) / 255
    return s + g.normal(0, g.uniform(0, 0.06), s.shape).astype(np.float32)


def tablature(x, g):
    """Seis líneas con números encima, como en los videos que muestran la tablatura en pantalla."""
    layer = np.zeros((H * 2, W * 2), np.uint8)
    gap, thick = g.uniform(6, 20), int(g.integers(1, 3))
    y0 = g.uniform(-3 * gap, H * 2)
    for j in range(6):
        cv2.line(layer, (0, int(y0 + j * gap)), (W * 2, int(y0 + j * gap)), 255, thick)
    for _ in range(int(g.integers(4, 26))):
        at = (int(g.uniform(0, W * 2)), int(y0 + int(g.integers(0, 6)) * gap + gap * 0.4))
        text, size = str(int(g.integers(0, 23))), gap / 24 * g.uniform(0.8, 1.3)
        cv2.putText(layer, text, at, 0, size, 0, thick + 4)
        cv2.putText(layer, text, at, 0, size, 255, thick)
    turn = cv2.getRotationMatrix2D((W, H), float(g.normal(0, 14)), float(g.uniform(0.7, 1.5)))
    a = cv2.resize(cv2.warpAffine(layer, turn, (W * 2, H * 2)), (W, H), interpolation=cv2.INTER_AREA)
    a = a.astype(np.float32) / 255 * g.uniform(0.5, 1)
    colour = (g.uniform(0.8, 1, 3) if g.random() < 0.75 else g.uniform(0, 0.3, 3)).astype(np.float32)[:, None, None]
    dim = g.uniform(0.3, 0.8) if g.random() < 0.3 else 1
    x[:3] = (x[:3] * dim * (1 - a) + colour * a) * x[3]
    return x


def cut_hand_away(inside, pts, g):
    """Corta el cuadro del lado de la mano: queda mástil sin mano."""
    yy, xx = np.mgrid[0:inside.shape[0], 0:inside.shape[1]]
    lo, hi = pts[:, 0].min(), pts[:, 0].max()
    slant, gap = g.normal(0, 0.12) * (yy - inside.shape[0] / 2), g.uniform(8, 70)
    left = (lo + hi) / 2 < WIDE[0] * g.uniform(0.35, 0.65)
    out = inside.copy()
    out[(xx + slant < hi + gap) if left else (xx + slant > lo - gap)] = 0
    return out


def augment(img, inside, pts, g):
    """Una versión deformada. ``pts``: 21 puntos en la vista guardada, o ``None`` si no hay mano.
    Devuelve (entrada, puntos, cuáles se ven, hay mano: 1, 0 o −1 si no está claro)."""
    if pts is not None and g.random() < 0.09:
        inside = cut_hand_away(inside, pts, g)
    # Error del mástil: corrimiento, escala, giro y algo de perspectiva
    sx, sy, a = np.exp(g.normal(0, 0.10)), np.exp(g.normal(0, 0.09)), np.deg2rad(g.normal(0, 2.0))
    shift = np.array([g.normal(0, 14) + (g.uniform(-110, 110) if g.random() < 0.35 else 0), g.normal(0, 5)])
    c = np.array([W / 2, H * 0.41])
    m = np.eye(3)
    m[:2, :2] = [[np.cos(a) * sx, -np.sin(a) * sy + g.normal(0, 0.07)], [np.sin(a) * sx, np.cos(a) * sy]]
    m[:2, 2] = c - m[:2, :2] @ c + shift
    m[2, :2] = g.normal(0, 0.00012), g.normal(0, 0.0004)
    m[2, 2] = 1 - m[2, :2] @ c
    m = m @ TO_NET
    s = cv2.warpPerspective(img, m, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    k = cv2.warpPerspective(inside, m, (W, H), flags=cv2.INTER_NEAREST) > 0
    q = np.zeros((21, 2)) if pts is None else apply(m, pts)
    # Bordes del cuadro: a veces la imagen corta la mano por abajo, o la cejuela
    yy, xx = np.mgrid[0:H, 0:W]
    slant = g.normal(0, 0.12, 4)
    if g.random() < 0.35:
        k &= yy < g.uniform(0.52, 0.95) * H + slant[0] * (xx - W / 2)
    if g.random() < 0.3:
        k &= xx > g.uniform(0, 0.45) * W + slant[1] * 3 * (yy - H / 2)
    if g.random() < 0.2:
        k &= xx < g.uniform(0.6, 1) * W + slant[2] * 3 * (yy - H / 2)
    if g.random() < 0.08:
        k &= yy > g.uniform(0, 0.22) * H + slant[3] * (xx - W / 2)
    s, seen = camera_like(s, g), np.ones(21, bool)
    for _ in range(int(g.integers(0, 3))):          # cosas delante: soportes, carteles
        x0, y0 = int(g.uniform(0, W)), int(g.uniform(-20, H))
        w, h = (int(g.uniform(5, 26)), H) if g.random() < 0.5 else (int(g.uniform(10, 120)), int(g.uniform(6, 40)))
        s[max(0, y0):max(0, y0 + h), x0:x0 + w] = g.uniform(0, 1, 3)
        if w > 26:
            seen &= ~((q[:, 0] > x0) & (q[:, 0] < x0 + w) & (q[:, 1] > y0) & (q[:, 1] < y0 + h))
    x = np.concatenate([np.clip(s, 0, 1) * k[..., None], k[..., None]], -1).transpose(2, 0, 1).astype(np.float32)
    if g.random() < 0.14:
        x = tablature(x, g)
    if pts is None:
        return x, q.astype(np.float32), np.zeros(21, np.float32), 0.0 if k.mean() > 0.12 else -1.0
    i = np.round(q).astype(int)
    near = (i[:, 0] >= -3) & (i[:, 0] < W + 3) & (i[:, 1] >= -3) & (i[:, 1] < H + 3)
    i = i.clip(0, [W - 1, H - 1])
    grown = cv2.dilate(k.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    visible = seen & near & k[i[:, 1], i[:, 0]] & (np.abs(q - i).max(1) <= 0.51)
    if visible[TIPS].sum() >= 2:
        hand = 1.0
    else:                                             # sin ningún punto a la vista ni tapado: no hay mano
        hand = 0.0 if not visible.any() and not (near & grown[i[:, 1], i[:, 0]]).any() else -1.0
    return x, q.astype(np.float32), visible.astype(np.float32), hand if k.mean() > 0.12 else -1.0
