"""Vistas para que NeckNet encuentre también el mástil que corta el borde del cuadro o que lo llena.

``train.py`` rellena los bordes con la imagen en espejo y marca ese reflejo como fondo: la red aprende a
desconfiar de un mástil que llega al borde, que es lo que pasa en los primeros planos. Acá se parte de fotos
que traen el mástil ya ubicado y numerado (``../hand/fotos.txt`` y ``mas_fotos.txt``): se recortan como si la
cámara estuviera en otro lado y la etiqueta se dibuja con esa geometría: diapasón, trastes y cejuela.

La geometría no sabe todo: ni qué tapa una mano ni dónde termina el diapasón. Por eso cada foto se mira
antes con la red de la primera etapa y donde las dos no coinciden no se corrige nada (peso 0).

Con esto solo, la red empieza a ver mástiles en cortinas, teclados y rejas: ``empty`` arma vistas de fotos
sin ninguna guitarra (``sin_guitarra.txt``) para que aprenda la diferencia, y ``again`` repite las vistas en
las que se equivocó (``mistakes.py``)."""
import cv2
import numpy as np

from instanttabs import neck_model as nm
from instanttabs.neck_learned import EDGE, SIZE

BOARD, FRETS, NUT = 0, 1, 2
VIEWS = {"whole": 0.27, "close": 0.23, "cut": 0.45, "none": 0.05}
SHAPES = ((16 / 9, 0.45), (4 / 3, 0.25), (1, 0.12), (3 / 4, 0.08), (9 / 16, 0.10))   # ancho/alto y frecuencia


def fret_line(H, x, half=EDGE):
    """Extremos (px) de la recta que cruza el mástil en la posición ``x`` del plano."""
    h = half * (1 + nm.TAPER * x)
    return nm.apply(H, [[x, h], [x, -h]])


def outline(H, x0, x1, half=EDGE):
    """Contorno (px) del diapasón entre dos posiciones."""
    x = np.linspace(x0, x1, 24)
    h = half * (1 + nm.TAPER * x)
    return nm.apply(H, np.r_[np.c_[x, h], np.c_[x, -h][::-1]])


def agreement(H, prob):
    """Compara la máscara de la primera etapa (alto×ancho×3, de 0 a 1) con los trastes de la geometría.
    Devuelve (primer traste claro, último sobre el diapasón, ¿se ve la cejuela?) o ``None`` si no coinciden."""
    y = np.linspace(-0.5, 0.5, 41)
    rows = []
    for k in range(25):
        x, gap = nm.fret_x(k), nm.fret_x(k + 1) - nm.fret_x(k)
        at = np.stack([nm.apply(H, np.c_[np.full(41, x + d * gap), y * (1 + nm.TAPER * x)]) for d in (-0.12, 0, 0.12, 0.5)])
        v = cv2.remap(prob, *at.astype(np.float32).transpose(2, 0, 1), cv2.INTER_LINEAR, borderValue=(-1, -1, -1))
        ok = v[1, :, BOARD] >= 0
        line = v[:3].max(0)[ok]
        rows.append([ok.mean(), 0, 0, 0] if not ok.any() else
                    [ok.mean(), v[1, ok, BOARD].mean(), (line[:, FRETS] - v[3, ok, FRETS]).mean(), line[:, NUT].mean()])
    seen, on, sharp, nut = np.array(rows).T
    good = (seen > 0.5) & (on > 0.5) & (np.arange(25) > 0)
    if good.sum() < 4 or np.median(sharp[good]) < 0.45:
        return None
    clear, last = np.flatnonzero(good & (sharp > 0.3)), np.flatnonzero((seen > 0.3) & (on > 0.45))[-1]
    return (int(clear[0]), int(last), bool(seen[0] > 0.8 and nut[0] > 0.45)) if last >= 7 else None


# ------------------------------------------------------------------ de la foto a la vista

def camera(w, h, g, kind, neck=None):
    """Matriz foto → vista de 512×512, estirada como la mira el motor, o ``None`` si el recorte queda chico.
    ``neck``: (H, primer traste, último, cejuela)."""
    a = np.deg2rad(g.normal(0, 7) if g.random() < 0.7 else g.uniform(-28, 28))
    m = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    if g.random() < 0.5:
        m = np.diag([-1.0, 1, 1]) @ m
    if g.random() < 0.08:                                 # filmado desde la cabeza del guitarrista
        m = np.diag([-1.0, -1, 1]) @ m
    if g.random() < 0.3:
        tilt = np.array([[1, g.normal(0, 0.05), 0], [0, 1, 0], [g.normal(0, 1.2e-4), g.normal(0, 1.2e-4), 1]])
        m = tilt @ m @ np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])
    corners = nm.apply(m, [[0, 0], [w, 0], [w, h], [0, h]])
    low, high = corners.min(0), corners.max(0)            # hasta dónde llega la foto
    H, last = (m @ neck[0], neck[2]) if neck else (None, None)
    shape = g.choice([s for s, _ in SHAPES], p=[p for _, p in SHAPES]) * np.exp(g.normal(0, 0.08))
    if kind == "whole":                                   # casi toda la foto
        size = (high - low) * g.uniform(0.5, 1, 2).mean()
        c = g.uniform(low + size / 2, high - size / 2)
        box = np.r_[c - size / 2, c + size / 2]
    elif kind == "close":                                 # el mástil entero, ampliado: la segunda mirada del motor
        q = outline(H, 0, nm.fret_x(last))
        length = np.ptp(q, 0).max()
        c, side = (q.min(0) + q.max(0)) / 2 + g.uniform(-0.18, 0.18, 2) * length, length * g.uniform(1, 1.9)
        box = np.r_[c - side / 2, c + side / 2]
    elif kind == "none":                                  # un pedazo cualquiera, casi siempre sin mástil
        part = g.uniform(0.2, 0.6) if neck else g.uniform(0.3, 1) if g.random() < 0.5 else g.uniform(0.1, 0.35)
        size = np.array([1, 1 / shape]) * part * w        # la segunda mirada del motor también amplía mucho
        c = g.uniform(low, high)
        box = np.r_[c - size / 2, c + size / 2]
    else:                                                 # el borde del cuadro corta el mástil
        f0, f1, u = -1.0, last + 1.0, g.random()
        if u < 0.62 or u > 0.85:
            f0 = g.uniform(0.4, min(11, last - 6))        # cortado del lado de la cejuela
        if u >= 0.62:
            f1 = g.uniform(f0 + 5, max(f0 + 5.5, last))   # …o del lado del cuerpo
        p0, p1 = nm.apply(H, [[nm.fret_x(max(f0, 0)), 0], [nm.fret_x(f1), 0]])
        along = int(np.argmax(np.abs(p1 - p0)))
        length, way = abs(p1 - p0)[along] + 1e-6, np.sign((p1 - p0)[along]) or 1.0
        i = p0[along] - way * (0 if f0 > 0 else length * g.uniform(0.05, 0.6))
        j = p1[along] + way * (0 if f1 < last else length * g.uniform(0.02, 0.9))
        i, j = max(min(i, j), low[along]), min(max(i, j), high[along])
        across = (j - i) / shape if along == 0 else (j - i) * shape
        c = (p0 + p1)[1 - along] / 2 + g.uniform(-0.38, 0.38) * across
        box = np.array([i, c - across / 2, j, c + across / 2]) if along == 0 else np.array([c - across / 2, i, c + across / 2, j])
    x0, y0, x1, y1 = np.r_[np.maximum(box[:2], low), np.minimum(box[2:], high)]
    if min(x1 - x0, y1 - y0) < 40:
        return None
    sx, sy = SIZE / (x1 - x0), SIZE / (y1 - y0)
    return np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy], [0, 0, 1.0]]) @ m


# ------------------------------------------------------------------ etiqueta

def _line(H, x, thick, half=EDGE):
    out = np.zeros((SIZE, SIZE), np.uint8)
    p = fret_line(H, x, half)
    if np.abs(p).max() < 6000:
        cv2.line(out, *[tuple(np.round(q * 16).astype(int).tolist()) for q in p], 1, thick, cv2.LINE_8, 4)
    return out > 0


def _filled(points):
    out = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(out, [np.round(points.clip(-4000, 4000) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    return out > 0


def label(m, necks, seen, inside, hands=()):
    """Etiqueta de una vista. ``necks``: [(H, primero, último, cejuela) o (H, None)…]; ``seen``: máscara de la
    primera etapa llevada a la vista; ``hands``: contornos de las manos, en px de la foto.
    Devuelve (3×512×512 de 0 y 1, pesos de 0 y 1)."""
    y, w = np.zeros((3, SIZE, SIZE), bool), np.ones((3, SIZE, SIZE), bool)
    between = np.zeros((SIZE, SIZE), bool)              # sobre el diapasón y lejos de cualquier traste
    zones = [(H := m @ n[0], _filled(outline(H, -0.02, nm.fret_x(min(24, (n[2] if n[1] else 22) + 1.5)), EDGE * 1.25))) for n in necks]
    known = np.any([z for _, z in zones], 0)
    near = cv2.dilate((seen > 0.25).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    for c in (BOARD, FRETS, NUT):                       # otra guitarra que no está en la lista: no se opina
        w[c][near[..., c] & ~known] = False
    for (H, zone), (_, first, *rest) in zip(zones, necks):
        if first is None:
            w[:, zone] = False
            continue
        last, nut = rest
        wood = seen[..., BOARD] >= 0.5
        area = _filled(outline(H, 0 if nut else nm.fret_x(first - 1), nm.fret_x(last)))
        rim = zone & ~area
        y[BOARD] |= area & wood
        w[BOARD][(area & ~wood) | (rim & wood)] = False
        w[FRETS][(rim & (seen[..., FRETS] > 0.25)) | (area & ~wood)] = False
        w[NUT][rim & (seen[..., NUT] > 0.25)] = False
        width = np.linalg.norm(np.diff(fret_line(H, nm.fret_x(5)), axis=0))
        thick = 3.6 + 0.053 * width                     # como los dibuja la primera etapa
        lines = np.zeros((SIZE, SIZE), np.uint8)
        for k in range(1, last + 1):
            gap = np.linalg.norm(np.diff(nm.apply(H, [[nm.fret_x(k), 0], [nm.fret_x(k + 1), 0]]), axis=0))
            line = _line(H, nm.fret_x(k), max(2, round(min(thick, 0.42 * gap))))
            lines |= line
            if k < first:
                w[FRETS][line] = False
            else:
                y[FRETS] |= line & zone
                w[FRETS][line & ~wood] = False
        between |= area & (cv2.dilate(lines, np.ones((2 * round(thick) + 1,) * 2, np.uint8)) == 0)
        at, size = nm.apply(H, [[0, 0], [0.01, 0]]), max(3, round(1.35 * thick))
        behind = -0.35 * size * 0.01 / max(np.linalg.norm(at[1] - at[0]), 1e-6)      # la cejuela está del lado del clavijero
        strip = _line(H, behind, size if nut else 3 * size, EDGE * 0.97)
        w[:NUT, strip] = False
        if nut:
            y[NUT] |= strip
            y[FRETS] &= ~strip
        else:
            w[NUT][strip] = False
    for q in hands:
        q = nm.apply(m, q)
        if np.abs(q).max() < 6000:
            cover = np.zeros((SIZE, SIZE), np.uint8)
            cv2.fillConvexPoly(cover, cv2.convexHull(np.round(q).astype(np.int32)), 1)
            cover = cv2.dilate(cover, np.ones((9, 9), np.uint8)) > 0
            w[:, cover] = False                         # no se sabe qué deja ver la mano…
            w[FRETS][cover & between & (seen[..., FRETS] < 0.25)] = True       # …pero sí dónde no hay un traste: ni un dedo ni un anillo lo son
    w[:, ~inside], y[:, ~inside] = True, False
    return y, w


# ------------------------------------------------------------------ aspecto de video

def glare(img, H, last, g):
    """Reflejo de una lámpara o una ventana sobre el diapasón: una mancha que aclara parte de los trastes."""
    x = nm.fret_x(g.uniform(0, last))
    at, ahead, base = nm.apply(H, [[x, g.uniform(-0.5, 0.5)], [x + 0.01, 0], [x, 0]])
    if not np.isfinite([at, ahead]).all() or np.abs(at).max() > 2 * SIZE:
        return img
    way, width = ahead - base, np.linalg.norm(np.diff(fret_line(H, x), axis=0))
    spot = np.zeros((SIZE // 4, SIZE // 4), np.float32)
    axes = max(2, int(np.linalg.norm(way) * 25 * g.uniform(0.05, 0.35))), max(1, int(width / 4 * g.uniform(0.15, 0.7)))
    cv2.ellipse(spot, (int(at[0] / 4), int(at[1] / 4)), axes, float(np.degrees(np.arctan2(way[1], way[0]))), 0, 360, 1.0, -1)
    spot = cv2.resize(cv2.GaussianBlur(spot, (0, 0), max(0.6, width / 4 * g.uniform(0.03, 0.25))), (SIZE, SIZE))
    spot = spot[..., None] * g.uniform(0.3, 0.85)
    return (img * (1 - spot) + g.uniform(200, 255) * spot).astype(np.uint8)


def video_like(img, g):
    """Luz, color, poca resolución, desenfoque, ruido y compresión."""
    s = img.astype(np.float32) / 255
    if g.random() < 0.9:
        s = s ** g.uniform(0.6, 2.2) * g.uniform(0.45, 1.25) + g.uniform(-0.08, 0.08)
        s = s * g.uniform(0.75, 1.25, 3).astype(np.float32)
    if g.random() < 0.35:
        grey = s.mean(-1, keepdims=True)
        s = grey + (s - grey) * g.uniform(0, 1)
    if g.random() < 0.2:
        s = s * np.interp(np.arange(SIZE), np.linspace(0, SIZE, 5), g.uniform(0.5, 1.5, 5))[None, :, None]
    s = np.clip(s, 0, 1).astype(np.float32)
    if g.random() < 0.55:
        f = g.uniform(0.22, 0.8)
        s = cv2.resize(cv2.resize(s, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (SIZE, SIZE),
                       interpolation=cv2.INTER_LINEAR if g.random() < 0.6 else cv2.INTER_CUBIC)
    if g.random() < 0.35:
        n = int(g.integers(3, 12))
        k = np.zeros((n, n), np.float32)
        k[n // 2] = 1
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), g.uniform(0, 180), 1), (n, n))
        s = cv2.filter2D(s, -1, k / max(k.sum(), 1e-6))
    if g.random() < 0.5:
        s = s + g.normal(0, g.uniform(0, 0.04), (SIZE, SIZE, 1)).astype(np.float32)
    s = (np.clip(s, 0, 1) * 255).astype(np.uint8)
    if g.random() < 0.5:
        s = cv2.imdecode(cv2.imencode(".jpg", s, [cv2.IMWRITE_JPEG_QUALITY, int(g.integers(18, 80))])[1], 1)
    return s


def tablature(img, w, g):
    """Tablatura encima del video, a veces sobre una franja que tapa lo de atrás (ahí no se corrige nada)."""
    layer, gap, thick = np.zeros((SIZE, SIZE), np.uint8), g.uniform(8, 24), int(g.integers(1, 3))
    y0, banner = g.uniform(-2 * gap, SIZE - 2 * gap), g.random() < 0.5
    for j in range(6):
        cv2.line(layer, (0, int(y0 + j * gap)), (SIZE, int(y0 + j * gap)), 255, thick)
    for _ in range(int(g.integers(4, 22))):
        at = (int(g.uniform(0, SIZE)), int(y0 + int(g.integers(0, 6)) * gap + gap * 0.4))
        text, size = str(int(g.integers(0, 23))), gap / 24 * g.uniform(0.8, 1.3)
        cv2.putText(layer, text, at, 0, size, 0, thick + 4)
        cv2.putText(layer, text, at, 0, size, 255, thick)
    if banner:
        a, b, solid = int(max(0, y0 - gap)), int(min(SIZE, y0 + 6 * gap)), g.uniform(0.55, 1)
        img[a:b] = (img[a:b] * (1 - solid) + g.uniform(0, 255) * solid).astype(np.uint8)
        w[:, a:b] = False
    ink = g.uniform(0, 60, 3) if banner and g.random() < 0.5 else g.uniform(190, 255, 3)
    alpha = ((layer > 0) * g.uniform(0.6, 1))[..., None]
    return (img * (1 - alpha) + ink * alpha).astype(np.uint8), w


def _warp(img, m, w, h, how, value=0):
    """``img``, una versión a cualquier tamaño de la foto de ``w×h``, llevada a la vista."""
    return cv2.warpPerspective(img, m @ np.diag([w / img.shape[1], h / img.shape[0], 1]), (SIZE, SIZE), flags=how, borderValue=value)


def _look(bgr, m, g):
    """La foto vista por la cámara ``m``. Si hay que achicarla mucho, primero se promedia, para que no quede dentada."""
    h, w = bgr.shape[:2]
    zoom = np.sqrt(abs(np.linalg.det(m[:2, :2])))
    small = cv2.resize(bgr, None, fx=max(0.2, zoom * 1.15), fy=max(0.2, zoom * 1.15), interpolation=cv2.INTER_AREA) if zoom < 0.62 else bgr
    fill = [0, 0, 0] if g.random() < 0.6 else bgr.reshape(-1, 3).mean(0).tolist()
    return _warp(small, m, w, h, cv2.INTER_LINEAR if zoom < 1.6 or g.random() < 0.5 else cv2.INTER_CUBIC, fill)


def sample(bgr, necks, seen, hands, g):
    """Una vista al azar de una foto: (imagen RGB 512×512, etiqueta, pesos), o ``None`` si no salió ninguna útil.
    ``seen``: máscara de la primera etapa sobre la foto, uint8 y a cualquier tamaño."""
    h, w = bgr.shape[:2]
    good = [n for n in necks if n[1] is not None]
    for _ in range(4):
        m = camera(w, h, g, g.choice(list(VIEWS), p=list(VIEWS.values())), good[int(g.integers(len(good)))])
        if m is not None:
            break
    else:
        return None
    img = _look(bgr, m, g)
    y, weight = label(m, necks, _warp(seen, m, w, h, cv2.INTER_LINEAR).astype(np.float32) / 255,
                      _warp(np.full((h, w), 255, np.uint8), m, w, h, cv2.INTER_NEAREST) > 0, hands)
    if g.random() < 0.18:
        lit = good[int(g.integers(len(good)))]
        img = glare(img, m @ lit[0], lit[2], g)
    return _as_video(img, y, weight, g)


def empty(bgr, g):
    """Una vista de una foto sin guitarra: todo es fondo."""
    m = camera(bgr.shape[1], bgr.shape[0], g, "none")
    if m is None:
        return None
    return _as_video(_look(bgr, m, g), np.zeros((3, SIZE, SIZE), bool), np.ones((3, SIZE, SIZE), bool), g)


def again(bgr, box, g):
    """Una vista en la que la red marcó un mástil que no existe, apenas movida. ``box``: x0, y0, x1, y1 de 0 a 1."""
    h, w = bgr.shape[:2]
    low, high = np.array(box).reshape(2, 2) * [w, h]
    size = (high - low) * np.exp(g.uniform(-0.25, 0.25)) * [np.exp(g.normal(0, 0.06)), 1]
    c = (low + high) / 2 + g.normal(0, 0.07, 2) * (high - low)
    a = np.deg2rad(g.normal(0, 5)) if g.random() < 0.6 else 0.0
    turn = np.array([[np.cos(a), -np.sin(a), SIZE / 2], [np.sin(a), np.cos(a), SIZE / 2], [0, 0, 1]])
    m = turn @ np.diag([*SIZE / size, 1]) @ np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, 1.0]])
    return _as_video(_look(bgr, m, g), np.zeros((3, SIZE, SIZE), bool), np.ones((3, SIZE, SIZE), bool), g, g.random() < 0.25)


def _as_video(img, y, weight, g, worse=True):
    img = video_like(img, g) if worse else img
    if g.random() < 0.12:
        img, weight = tablature(img, weight, g)
    return img[:, :, ::-1], y, weight
