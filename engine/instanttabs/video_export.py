"""Video de práctica 1920×1080 a 30 fps con audio sincronizado.

Cada fotograma del panel (frase, tablatura con cursor y mástil) se dibuja con
Pillow a partir del reloj del medio (t = inicio + i/30) y FFmpeg superpone el
video original y copia el audio del mismo intervalo, así que audio, tab y
mástil comparten referencia temporal.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFont

from .analysis import beat_grid
from .errors import EngineError
from .exports import active, base_name
from .media import ffmpeg_bin, probe
from .tab_layout import ScrollLayout, bend_text, is_bend, kinds, label_em

W, H, FPS = 1920, 1080, 30
BG = (8, 12, 24)
PANEL = (14, 21, 38)
TEXT = (226, 232, 240)
MUTED = (140, 152, 172)
CYAN = (34, 211, 238)
MINT = (110, 231, 183)
CORAL = (251, 113, 133)
AMBER = (251, 191, 36)
LINE = (70, 82, 104)
VID = (24, 24, 1120, 630)
TAB = (1168, 170, 728, 300)
FB = (24, 690, 1872, 330)


def _font(size: int, bold: bool = False):
    cands = (["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
             if bold else ["/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
    for c in cands:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default(size=size)


def fret_x(f: float, frets: int, x0: float, width: float) -> float:
    """Posición de un traste: mezcla de escala real (logarítmica) y lineal para legibilidad.
    Debe coincidir con app/src/lib/fretboard.ts."""
    real = (1 - 2 ** (-f / 12)) / (1 - 2 ** (-frets / 12))
    lin = f / frets
    return x0 + width * (0.55 * real + 0.45 * lin)


def export_video(project: dict, media_path: Path, out_dir: Path, progress: Callable[[str, float, str], None],
                 cancel: Callable[[], bool], phrase_id: str | None = None) -> Path:
    ver = active(project)
    notes = sorted(ver.get("notes", []), key=lambda n: n["t"])
    phrases = ver.get("phrases", [])
    settings = project["settings"]
    offset = settings.get("tabOffsetMs", 0) / 1000.0
    n_str = len(settings["tuning"])
    frets = min(24, settings.get("frets", 24))
    left = settings.get("leftHanded", False)
    info = probe(media_path)
    if phrase_id:
        ph = next((p for p in phrases if p["id"] == phrase_id), None)
        if not ph:
            raise EngineError("not_found", "Frase no encontrada.")
        t0, t1 = max(0.0, ph["start"] - 1.0), ph["end"] + 1.0
    else:
        t0 = settings.get("trimStart") or 0.0
        t1 = settings.get("trimEnd") or info.duration
    t1 = min(t1, info.duration or t1)
    if t1 - t0 < 0.5:
        raise EngineError("bad_params", "El intervalo a exportar es demasiado corto.")
    n_frames = int(math.ceil((t1 - t0) * FPS))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / base_name(project, "mp4")

    f_title, f_big, f_med, f_small, f_fret = _font(34, True), _font(26, True), _font(22), _font(18), _font(22, True)
    f_bend = _font(17, True)

    # Capa estática
    base = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(base)
    d.rectangle([VID[0], VID[1], VID[0] + VID[2], VID[1] + VID[3]], fill=(0, 0, 0))
    d.rounded_rectangle([TAB[0] - 12, 24, TAB[0] + TAB[2] + 12, VID[1] + VID[3]], 14, fill=PANEL)
    d.rounded_rectangle([FB[0], FB[1], FB[0] + FB[2], FB[1] + FB[3]], 14, fill=PANEL)
    d.text((W - 24, H - 34), "InstantTabs · transcripción estimada", fill=MUTED, font=f_small, anchor="ra")
    fb_x0, fb_w = FB[0] + 60, FB[2] - 90
    fb_y0, fb_h = FB[1] + 50, FB[3] - 100

    def fx(f: float) -> float:
        x = fret_x(f, frets, fb_x0, fb_w)
        return fb_x0 + fb_w - (x - fb_x0) if left else x

    def sy(s: int) -> float:
        return fb_y0 + (s - 1) * fb_h / (n_str - 1)

    for f in range(frets + 1):
        x = fx(f)
        d.line([x, fb_y0 - 10, x, fb_y0 + fb_h + 10], fill=TEXT if f == 0 else LINE, width=6 if f == 0 else 2)
        if f:
            d.text(((x + fx(f - 1)) / 2, fb_y0 + fb_h + 26), str(f), fill=MUTED, font=f_small, anchor="mm")
    for f in (3, 5, 7, 9, 15, 17, 19, 21):
        if f <= frets:
            d.ellipse(_circle((fx(f) + fx(f - 1)) / 2, fb_y0 + fb_h / 2, 7), fill=(40, 50, 70))
    for f in (12, 24):
        if f <= frets:
            cx = (fx(f) + fx(f - 1)) / 2
            d.ellipse(_circle(cx, fb_y0 + fb_h * 0.3, 7), fill=(40, 50, 70))
            d.ellipse(_circle(cx, fb_y0 + fb_h * 0.7, 7), fill=(40, 50, 70))
    for s in range(1, n_str + 1):
        d.line([fb_x0, sy(s), fb_x0 + fb_w, sy(s)], fill=(160, 170, 190), width=1 + s // 2)
    notes_by_id = {n["id"]: n for n in notes}

    def phrase_at(t: float):
        for i, p in enumerate(phrases):
            if p["start"] - 0.3 <= t <= p["end"] + 0.3:
                return i, p
        prev = [i for i, p in enumerate(phrases) if p["start"] <= t]
        return (prev[-1], phrases[prev[-1]]) if prev else (0, phrases[0]) if phrases else (None, None)

    layout = ScrollLayout(notes, bar_times(project, notes, offset), px_per_s=None, em=f_fret.size)

    cmd = [ffmpeg_bin(), "-nostdin", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    if info.has_video:
        cmd += ["-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", str(media_path)]
        filt = (f"[1:v]scale={VID[2]}:{VID[3]}:force_original_aspect_ratio=decrease,"
                f"pad={VID[2]}:{VID[3]}:(ow-iw)/2:(oh-ih)/2:color=black,fps={FPS},setpts=PTS-STARTPTS[v];"
                f"[0:v][v]overlay={VID[0]}:{VID[1]}:eof_action=pass,format=yuv420p[out]")
        cmd += ["-filter_complex", filt, "-map", "[out]"]
    else:
        cmd += ["-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", str(media_path), "-map", "0:v",
                "-vf", "format=yuv420p"]
    if info.has_audio:
        cmd += ["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-r", str(FPS), "-movflags", "+faststart",
            "-shortest", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            if cancel():
                proc.kill()
                raise EngineError("cancelled", "Exportación cancelada.")
            t = t0 + i / FPS
            img = base.copy()
            dr = ImageDraw.Draw(img)
            idx, ph = phrase_at(t)
            tx, ty, tw, th = TAB
            if ph:
                dr.text((tx, 44), f"Frase {idx + 1} de {len(phrases)}", fill=CYAN, font=f_med)
                title_lines = _wrap(dr, ph.get("title", ""), f_big, tw)[:2]
                for li, line in enumerate(title_lines):
                    dr.text((tx, 74 + li * 30), line, fill=TEXT, font=f_big)
                meta = " · ".join(x for x in [ph.get("key") or "", ph.get("scale") or "",
                                             ", ".join(ph.get("techniques") or [])] if x)
                dr.text((tx, 140), meta[:70], fill=MINT, font=f_small)
                for li, line in enumerate(_wrap(dr, ph.get("hint") or "", f_small, tw)[:4]):
                    dr.text((tx, TAB[1] + TAB[3] + 30 + li * 26), line, fill=MUTED, font=f_small)
            active_ids = {n["id"] for n in notes
                          if n.get("string") and n["t"] + offset <= t < n["t"] + offset + n["dur"]}
            img.paste(_draw_tab(layout, layout.x(t - offset), active_ids, n_str, f_fret, f_small, f_bend), (tx, ty))
            # Mástil: escala, tónicas y notas activas
            if ph and ph.get("scaleSteps") is not None and ph.get("tonic") is not None:
                sset = {(ph["tonic"] + st) % 12 for st in ph["scaleSteps"]}
                for s in range(1, n_str + 1):
                    open_m = settings["tuning"][n_str - s] + settings.get("capo", 0)
                    for f in range(0, frets + 1):
                        pc = (open_m + f) % 12
                        if pc in sset:
                            cx = fx(f) - (0 if f == 0 else (fx(f) - fx(f - 1)) / 2)
                            if f == 0:
                                cx = fx(0) - 22 if not left else fx(0) + 22
                            if pc == ph["tonic"]:
                                dr.rectangle([cx - 9, sy(s) - 9, cx + 9, sy(s) + 9], outline=CORAL, width=3)
                            else:
                                dr.ellipse(_circle(cx, sy(s), 8), outline=MINT, width=3)
            for nid in active_ids:
                n = notes_by_id[nid]
                f = n["fret"]
                cx = fx(f) - (0 if f == 0 else (fx(f) - fx(f - 1)) / 2)
                if f == 0:
                    cx = fx(0) - 22 if not left else fx(0) + 22
                dr.ellipse(_circle(cx, sy(n["string"]), 17), fill=CYAN)
                dr.text((cx, sy(n["string"])), str(f), fill=BG, font=f_fret, anchor="mm")
            proc.stdin.write(img.tobytes())
            if i % 15 == 0:
                progress("render", i / n_frames, f"Renderizando video: {i}/{n_frames} fotogramas")
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise EngineError("export_failed", "FFmpeg no pudo generar el video.", detail=err[-400:])
    chk = probe(out)
    if not chk.has_video or chk.width != W or chk.height != H:
        raise EngineError("export_failed", "El video exportado no tiene 1920×1080.")
    if abs((chk.fps or 0) - FPS) > 0.1:
        raise EngineError("export_failed", "El video exportado no tiene 30 fps.")
    progress("render", 1.0, "Video exportado")
    return out


def bar_times(project: dict, notes: list[dict], offset: float) -> list[float]:
    """Líneas de compás (en el reloj de las notas) alrededor de ``notes``, sobre los pulsos detectados."""
    if not notes:
        return []
    grid, per_bar = beat_grid(project["timing"]), project["timing"].get("beatsPerBar", 4)
    k0 = math.floor(grid.pos(min(n["t"] for n in notes) + offset) / per_bar) - 1
    k1 = math.ceil(grid.pos(max(n["t"] for n in notes) + offset) / per_bar) + 2
    return [grid.at(k * per_bar) - offset for k in range(k0, min(k1, k0 + 20000))]


TAB_TOP, TAB_BOTTOM = 62, 20  # arriba queda lugar para las flechas de bend


def _draw_tab(layout: ScrollLayout, x_now: float, active_ids: set, n_str: int, f_fret, f_small, f_bend) -> Image.Image:
    """Tablatura desplazable bajo un cursor fijo, con los mismos signos que la app."""
    tw, th = TAB[2], TAB[3]
    img = Image.new("RGB", (tw, th), PANEL)
    dr = ImageDraw.Draw(img)
    em = f_fret.size
    cursor = tw * 0.3
    gap = (th - TAB_TOP - TAB_BOTTOM) / (n_str - 1)

    def sy(s: int) -> float:
        return TAB_TOP + (s - 1) * gap

    for s in range(1, n_str + 1):
        dr.line([0, sy(s), tw, sy(s)], fill=LINE, width=2)
    for bx in layout.bars:
        x = cursor + bx - x_now
        if 0 <= x <= tw:
            dr.line([x, sy(1), x, sy(n_str)], fill=(110, 122, 146), width=2)
    dr.line([cursor, 0, cursor, th], fill=CYAN, width=3)
    last: dict[int, tuple[float, dict]] = {}  # última nota de cada cuerda, para los ligados
    for ci, col in enumerate(layout.columns):
        x = cursor + col.x - x_now
        if x - col.left > tw + 60:
            break
        for n in col.notes:
            prev = last.get(n["string"])
            last[n["string"]] = (x, n)
            if x + col.right < -60 and x + n["dur"] * layout.pxs < -60:
                continue
            y, k, bend, on = sy(n["string"]), kinds(n), is_bend(n), n["id"] in active_ids
            half = label_em(n) * em / 2 + 2
            r = x + half
            if n["dur"] >= 0.25 and not bend:
                end = cursor + layout.x(n["t"] + n["dur"]) - x_now
                for later in layout.columns[ci + 1:]:
                    lx = cursor + later.x - later.left - x_now - 6
                    if lx >= end:
                        break
                    if any(m["string"] == n["string"] for m in later.notes):
                        end = lx
                        break
                if end > r:
                    dr.line([r, y, end, y], fill=CYAN if on else (90, 104, 132), width=5)
            if bend:
                tip, peak = r + 1.1 * em, 28
                if "bend" in k:
                    dr.line(_curve((r, y), (tip, y), (tip, peak + 8)), fill=AMBER, width=3, joint="curve")
                    dr.polygon([(tip, peak), (tip - 7, peak + 12), (tip + 7, peak + 12)], fill=AMBER)
                else:
                    dr.line([(x, y), (x, peak), (tip, peak)], fill=AMBER, width=2)
                if "release" in k:
                    dr.line(_curve((tip, peak), (tip + 22, peak), (tip + 22, y - 12)), fill=AMBER, width=3, joint="curve")
                    dr.polygon([(tip + 22, y - 2), (tip + 15, y - 14), (tip + 29, y - 14)], fill=AMBER)
                dr.text((tip, 13), bend_text(n), fill=AMBER, font=f_bend, anchor="mm")
            if on:
                fill, line, ink = CYAN, CYAN, BG
            elif bend:
                fill, line, ink = (58, 44, 12), AMBER, AMBER
            else:
                fill, line, ink = PANEL, PANEL, TEXT
            dr.rounded_rectangle([x - half, y - 16, x + half, y + 16], 8, fill=fill, outline=line, width=2)
            dr.text((x, y), str(n["fret"]), fill=ink, font=f_fret, anchor="mm")
            if "vibrato" in k:
                wx = r + (1.1 * em + dr.textlength(bend_text(n), font=f_bend) / 2 + 4 if bend else 0)
                wy = 13 if bend else y - 20
                dr.line([(wx + i, wy + 4 * math.sin(i / 1.6)) for i in range(30)], fill=MINT, width=2)
            if k & {"slide_up", "slide_down"}:
                s = 1 if "slide_up" in k else -1
                dr.line([x - half - 20, y + 9 * s, x - half - 4, y - 9 * s], fill=MINT, width=3)
            if k & {"hammer", "pull"}:
                near = prev and n["t"] - prev[1]["t"] < 1.5
                x1 = prev[0] + label_em(prev[1]) * em / 2 if near else x - half - 18
                x2 = x - half + 2
                dr.line(_curve((x1, y - 15), ((x1 + x2) / 2, y - 27), (x2, y - 15)), fill=MINT, width=2)
                dr.text(((x1 + x2) / 2, y - 31), "h" if "hammer" in k else "p", fill=MINT, font=f_small, anchor="mm")
    return img


def _curve(a, b, c, steps: int = 14):
    """Puntos de una curva cuadrática con control en ``b``."""
    return [tuple((1 - u) ** 2 * p + 2 * u * (1 - u) * q + u * u * r for p, q, r in zip(a, b, c))
            for u in (i / steps for i in range(steps + 1))]


def _wrap(dr, text: str, font, width: float) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        cand = (cur + " " + w).strip()
        if dr.textlength(cand, font=font) <= width:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _circle(x: float, y: float, r: float):
    return [x - r, y - r, x + r, y + r]
