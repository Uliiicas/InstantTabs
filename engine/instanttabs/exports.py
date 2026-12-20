"""Exportaciones: proyecto editable (JSON), MIDI, MusicXML (con cuerda y traste) y PDF."""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from xml.sax.saxutils import escape

from .errors import EngineError

STEP_NAMES = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
STEP_ALTER = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
TECH_SYMBOL = {"bend": "b", "vibrato": "~", "slide_up": "/", "slide_down": "\\", "hammer": "h", "pull": "p",
               "release": "r"}


def active(project: dict) -> dict:
    return project["versions"][project["activeVersion"]]


def sorted_notes(project: dict) -> list[dict]:
    return sorted(active(project).get("notes", []), key=lambda n: (n["t"], -n["midi"]))


def base_name(project: dict, ext: str) -> str:
    stem = re.sub(r"[^\w\-]+", "_", project.get("title") or "proyecto", flags=re.UNICODE).strip("_")[:60] or "proyecto"
    return f"{stem}_{project['id'][-6:]}_{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}.{ext}"


def export(project: dict, fmt: str, out_dir: Path) -> Path:
    from .store import validate_project

    validate_project(project)
    out_dir.mkdir(parents=True, exist_ok=True)
    fn = {"json": export_json, "midi": export_midi, "musicxml": export_musicxml, "pdf": export_pdf}.get(fmt)
    if not fn:
        raise EngineError("bad_format", f"Formato de exportación desconocido: {fmt}")
    return fn(project, out_dir)


# ------------------------------------------------------------------ JSON

def export_json(project: dict, out_dir: Path) -> Path:
    p = out_dir / base_name(project, "instanttabs.json")
    p.write_text(json.dumps(project, ensure_ascii=False, indent=1))
    json.loads(p.read_text())  # verificación
    return p


# ------------------------------------------------------------------ MIDI

def export_midi(project: dict, out_dir: Path) -> Path:
    import pretty_midi

    timing = project["timing"]
    offset = project["settings"].get("tabOffsetMs", 0) / 1000.0
    pm = pretty_midi.PrettyMIDI(initial_tempo=float(timing.get("bpm", 120)))
    n_strings = len(project["settings"]["tuning"])
    # Una pista por cuerda (canal propio) para que los bends no afecten a otras cuerdas.
    instruments = {}
    for s in range(1, n_strings + 1):
        inst = pretty_midi.Instrument(program=27, name=f"Cuerda {s}")
        instruments[s] = inst
    extra = pretty_midi.Instrument(program=27, name="Sin cuerda")
    for n in sorted_notes(project):
        inst = instruments.get(n.get("string")) or extra
        start = max(0.0, n["t"] + offset)
        end = start + max(0.03, n["dur"])
        vel = int(max(1, min(127, round(n.get("velocity", 0.7) * 127))))
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=int(n["midi"]), start=start, end=end))
        curve = n.get("pitchCurve") or []
        if any(abs(c) >= 25 for _, c in curve):
            for dt, cents in curve[:: max(1, len(curve) // 40)]:
                val = int(max(-8192, min(8191, cents / 200.0 * 8191)))
                inst.pitch_bends.append(pretty_midi.PitchBend(pitch=val, time=start + dt))
            inst.pitch_bends.append(pretty_midi.PitchBend(pitch=0, time=end))
    for inst in list(instruments.values()) + [extra]:
        if inst.notes:
            pm.instruments.append(inst)
    beats = timing.get("beatsPerBar", 4)
    pm.time_signature_changes.append(pretty_midi.TimeSignature(beats, timing.get("beatUnit", 4), 0))
    p = out_dir / base_name(project, "mid")
    pm.write(str(p))
    check = pretty_midi.PrettyMIDI(str(p))  # verificación
    if sum(len(i.notes) for i in check.instruments) != len(sorted_notes(project)):
        raise EngineError("export_failed", "El MIDI generado no contiene todas las notas.")
    return p


# ------------------------------------------------------------------ MusicXML

def _xml_text(s: str) -> str:
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(s))


DUR_TYPES = [(16, "whole", 0), (12, "half", 1), (8, "half", 0), (6, "quarter", 1), (4, "quarter", 0),
             (3, "eighth", 1), (2, "eighth", 0), (1, "16th", 0)]


def _split_dur(units: int) -> list[tuple[int, str, int]]:
    out = []
    while units > 0:
        for u, typ, dots in DUR_TYPES:
            if u <= units:
                out.append((u, typ, dots))
                units -= u
                break
    return out


def quantized_events(project: dict, sub: int = 4) -> tuple[list[dict], int]:
    """Agrupa notas por posición cuantizada (en semicorcheas) desde el primer pulso."""
    timing = project["timing"]
    offset = project["settings"].get("tabOffsetMs", 0) / 1000.0
    bar_units = timing.get("beatsPerBar", 4) * sub
    groups: dict[int, list[dict]] = {}
    from .analysis import beat_position

    for n in sorted_notes(project):
        pos = round(beat_position(n["t"] + offset, timing) * sub)
        if pos < 0:
            pos = 0
        groups.setdefault(pos, []).append(n)
    events = []
    positions = sorted(groups)
    for i, pos in enumerate(positions):
        notes = groups[pos]
        dur = max(1, round(max(beat_position(n["t"] + offset + n["dur"], timing)
                                - beat_position(n["t"] + offset, timing) for n in notes) * sub))
        nxt = positions[i + 1] if i + 1 < len(positions) else None
        if nxt is not None:
            dur = min(dur, nxt - pos)
        bar_end = (pos // bar_units + 1) * bar_units
        dur = max(1, min(dur, bar_end - pos))  # sin ligaduras entre compases
        events.append({"pos": pos, "dur": dur, "notes": notes})
    return events, bar_units


def export_musicxml(project: dict, out_dir: Path) -> Path:
    s = project["settings"]
    tuning = s["tuning"]
    timing = project["timing"]
    events, bar_units = quantized_events(project)
    n_bars = max(1, (events[-1]["pos"] + events[-1]["dur"] + bar_units - 1) // bar_units) if events else 1
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
             '"http://www.musicxml.org/dtds/partwise.dtd">',
             '<score-partwise version="4.0">',
             f'<work><work-title>{escape(_xml_text(project.get("title") or "InstantTabs"))}</work-title></work>',
             '<identification><encoding><software>InstantTabs</software></encoding></identification>',
             '<part-list><score-part id="P1"><part-name>Guitarra</part-name></score-part></part-list>',
             '<part id="P1">']
    by_bar: dict[int, list[dict]] = {}
    for ev in events:
        by_bar.setdefault(ev["pos"] // bar_units, []).append(ev)
    for b in range(n_bars):
        lines.append(f'<measure number="{b + 1}">')
        if b == 0:
            lines.append('<attributes><divisions>4</divisions><key><fifths>0</fifths></key>'
                         f'<time><beats>{timing.get("beatsPerBar", 4)}</beats><beat-type>{timing.get("beatUnit", 4)}</beat-type></time>'
                         '<clef><sign>TAB</sign><line>5</line></clef>'
                         f'<staff-details><staff-lines>{len(tuning)}</staff-lines>')
            for i, m in enumerate(tuning):
                lines.append(f'<staff-tuning line="{i + 1}"><tuning-step>{STEP_NAMES[m % 12]}</tuning-step>'
                             + (f'<tuning-alter>{STEP_ALTER[m % 12]}</tuning-alter>' if STEP_ALTER[m % 12] else '')
                             + f'<tuning-octave>{m // 12 - 1}</tuning-octave></staff-tuning>')
            if s.get("capo"):
                lines.append(f'<capo>{s["capo"]}</capo>')
            lines.append('</staff-details></attributes>')
            lines.append(f'<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit>'
                         f'<per-minute>{round(timing["bpm"])}</per-minute></metronome></direction-type>'
                         f'<sound tempo="{round(timing["bpm"], 2)}"/></direction>')
        cursor = b * bar_units
        for ev in by_bar.get(b, []):
            if ev["pos"] > cursor:
                for u, typ, dots in _split_dur(ev["pos"] - cursor):
                    lines.append(f'<note><rest/><duration>{u}</duration><type>{typ}</type>{"<dot/>" * dots}</note>')
            u, typ, dots = _split_dur(ev["dur"])[0]
            for k, n in enumerate(sorted(ev["notes"], key=lambda x: x["midi"])):
                m = n["midi"]
                tech = []
                if n.get("string"):
                    tech.append(f'<string>{n["string"]}</string><fret>{n["fret"]}</fret>')
                kinds = {t["type"]: t for t in n.get("techniques", [])}
                if "bend" in kinds:
                    tech.append(f'<bend><bend-alter>{kinds["bend"].get("cents", 200) / 100:g}</bend-alter></bend>')
                if "hammer" in kinds:
                    tech.append('<hammer-on type="stop">H</hammer-on>')
                if "pull" in kinds:
                    tech.append('<pull-off type="stop">P</pull-off>')
                orn = '<ornaments><wavy-line type="single"/></ornaments>' if "vibrato" in kinds else ""
                slide = '<slide type="stop" line-type="solid"/>' if "slide_up" in kinds or "slide_down" in kinds else ""
                notations = f'<notations>{slide}<technical>{"".join(tech)}</technical>{orn}</notations>' if tech or orn or slide else ""
                alter = f'<alter>{STEP_ALTER[m % 12]}</alter>' if STEP_ALTER[m % 12] else ""
                lines.append(f'<note>{"<chord/>" if k else ""}<pitch><step>{STEP_NAMES[m % 12]}</step>{alter}'
                             f'<octave>{m // 12 - 1}</octave></pitch><duration>{u}</duration>'
                             f'<type>{typ}</type>{"<dot/>" * dots}{notations}</note>')
            cursor = ev["pos"] + u
        end = (b + 1) * bar_units
        if cursor < end:
            for u, typ, dots in _split_dur(end - cursor):
                lines.append(f'<note><rest/><duration>{u}</duration><type>{typ}</type>{"<dot/>" * dots}</note>')
        lines.append('</measure>')
    lines += ['</part>', '</score-partwise>']
    p = out_dir / base_name(project, "musicxml")
    p.write_text("\n".join(lines), encoding="utf-8")
    from xml.dom import minidom

    minidom.parse(str(p))  # verificación de XML bien formado
    return p


# ------------------------------------------------------------------ PDF

def export_pdf(project: dict, out_dir: Path) -> Path:
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    p = out_dir / base_name(project, "pdf")
    c = canvas.Canvas(str(p), pagesize=A4)
    W, H = A4
    margin = 40
    ver = active(project)
    notes_by_id = {n["id"]: n for n in ver.get("notes", [])}
    timing = project["timing"]
    period = 60.0 / timing["bpm"]
    bpb = timing.get("beatsPerBar", 4)
    offset = project["settings"].get("tabOffsetMs", 0) / 1000.0
    n_strings = len(project["settings"]["tuning"])
    line_gap = 9
    y = H - margin

    def header():
        nonlocal y
        c.setFont("Helvetica-Bold", 16)
        c.drawString(margin, y, project.get("title") or "InstantTabs")
        y -= 18
        c.setFont("Helvetica", 9)
        k = project.get("key") or {}
        info = (f"Tempo ≈ {timing['bpm']:.0f} BPM · {bpb}/{timing.get('beatUnit', 4)} · "
                f"Tonalidad probable: {k.get('key', '—')} ({k.get('scale', '—')}) · "
                f"Cejilla: {project['settings'].get('capo', 0)} · Transcripción estimada por InstantTabs")
        c.drawString(margin, y, info)
        y -= 22

    header()
    phrases = ver.get("phrases", []) or [{"title": "Todo", "noteIds": list(notes_by_id), "start": 0, "end": 0}]
    usable = W - 2 * margin - 20
    for idx, ph in enumerate(phrases):
        notes = [notes_by_id[i] for i in ph["noteIds"] if i in notes_by_id]
        if not notes:
            continue
        from .analysis import beat_position

        beats = [beat_position(n["t"] + offset, timing) for n in notes]
        bar0 = int(min(beats) // bpb)
        bar1 = int(max(b + n["dur"] / period for b, n in zip(beats, notes)) // bpb) + 1
        bars_per_line = 2
        sys_h = (n_strings - 1) * line_gap + 34
        for line_start in range(bar0, bar1, bars_per_line):
            need = sys_h + (30 if line_start == bar0 else 0)
            if y - need < margin:
                c.showPage()
                y = H - margin
            if line_start == bar0:
                c.setFont("Helvetica-Bold", 11)
                c.drawString(margin, y, f"Frase {idx + 1} de {len(phrases)} · {ph.get('title', '')}")
                y -= 13
                c.setFont("Helvetica", 8)
                tech = ", ".join(ph.get("techniques") or []) or "—"
                c.drawString(margin, y, f"{ph.get('key') or ''} {('· ' + ph['scale']) if ph.get('scale') else ''} · "
                                        f"Técnicas: {tech} · {ph.get('hint', '')}"[:150])
                y -= 14
            top = y - 8
            x0 = margin + 20
            c.setFont("Helvetica-Bold", 8)
            for si in range(n_strings):
                ly = top - si * line_gap
                c.setStrokeColor(HexColor("#888888"))
                c.setLineWidth(0.5)
                c.line(x0, ly, x0 + usable, ly)
            c.drawString(margin, top - (n_strings - 1) * line_gap / 2 - 3, "TAB")
            span_beats = bars_per_line * bpb
            for bl in range(bars_per_line + 1):
                bx = x0 + usable * bl / bars_per_line
                c.setLineWidth(0.8)
                c.setStrokeColor(HexColor("#333333"))
                c.line(bx, top, bx, top - (n_strings - 1) * line_gap)
                if bl < bars_per_line:
                    c.setFont("Helvetica", 6)
                    c.drawString(bx + 2, top + 4, str(line_start + bl + 1))
            for b, n in zip(beats, notes):
                rel = b - line_start * bpb
                if not (0 <= rel < span_beats) or not n.get("string"):
                    continue
                x = x0 + 6 + (usable - 12) * rel / span_beats
                ly = top - (n["string"] - 1) * line_gap
                txt = str(n["fret"])
                tw = c.stringWidth(txt, "Helvetica-Bold", 8)
                c.setFillColor(HexColor("#FFFFFF"))
                c.rect(x - tw / 2 - 1, ly - 3.5, tw + 2, 7, stroke=0, fill=1)
                c.setFillColor(HexColor("#000000"))
                c.setFont("Helvetica-Bold", 8)
                c.drawCentredString(x, ly - 2.8, txt)
                sym = "".join(TECH_SYMBOL.get(t["type"], "") for t in n.get("techniques", []))
                if sym:
                    c.setFont("Helvetica", 6)
                    c.drawString(x + tw / 2 + 1, ly + 1, sym)
            y = top - (n_strings - 1) * line_gap - 22
        y -= 6
    c.setFont("Helvetica", 7)
    c.drawString(margin, 22, "b = bend · ~ = vibrato · / = slide · h = hammer-on · p = pull-off. "
                             "Cuerda y traste estimados a partir del audio.")
    c.save()
    if p.stat().st_size < 800 or not p.read_bytes().startswith(b"%PDF"):
        raise EngineError("export_failed", "El PDF generado parece vacío.")
    return p


def export_video(*args, **kwargs):
    from .video_export import export_video as _ev

    return _ev(*args, **kwargs)
