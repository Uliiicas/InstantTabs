"""Pruebas de los solos rápidos (niveles 13 y 14) sin red ni audio de terceros: el banco de notas se sintetiza acá.

    cd training && python -m pytest tests -q
"""
import io
import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("numba")
pytest.importorskip("soxr")
sf = pytest.importorskip("soundfile")

from itrain.solos import amp, bank, build, phrases, pitch, stretch, zenodo  # noqa: E402

SR = bank.SR


def pluck(midi, dur, rng):
    """Cuerda pulsada: armónicos que caen, con un golpe de púa al empezar."""
    t = np.arange(int(dur * SR)) / SR
    f = 440 * 2 ** ((midi - 69) / 12)
    y = sum(np.sin(2 * np.pi * k * f * t + k) / k ** 1.2 * np.exp(-t * (1.2 + 0.4 * k)) for k in range(1, 9) if k * f < 16000)
    n = int(0.004 * SR)
    y[:n] += rng.normal(size=n) * np.linspace(0.8, 0, n)
    return y


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """Banco de mentira: dos tomas por posición en las cuerdas 1 a 4, una de cada una para validación."""
    d = tmp_path_factory.mktemp("banco")
    rng = np.random.default_rng(0)
    rows, k = [], 0
    for s in (1, 2, 3, 4):
        for f in range(0, 23, 2):
            want = {False: 2, True: 1}
            while any(want.values()):
                k += 1
                name = f"g/{s}-{f}-{k}.wav"
                h = bank.held_out(name)
                if not want[h]:
                    continue
                want[h] -= 1
                p = d / name
                p.parent.mkdir(exist_ok=True)
                sf.write(p, np.concatenate([np.zeros(SR // 50), 0.3 * pluck(bank.OPEN[s] + f, 2.0, rng)]), SR)
                rows.append([name, s, f, 0.02, 1.9])
    return d, {"pua": {"bridge": rows}, "ligado": {"bridge": []}, "zips": {}}


@pytest.fixture
def guitar(root, monkeypatch):
    monkeypatch.setattr(bank, "index", lambda: root[1])
    return bank.Bank(root[0], "bridge", "train")


def found(notes, y, sr, tol=0.03):
    """Fracción de las notas que el anotador encuentra a su tiempo y altura."""
    seen, _ = pitch.annotate(y, sr)
    ok = [any(abs(m["t"] - n["t"]) < tol and m["midi"] == n["midi"] for m in seen) for n in notes]
    return float(np.mean(ok))


def test_las_notas_de_una_frase_suenan_donde_dice_la_etiqueta(guitar):
    rng = np.random.default_rng(1)
    events = phrases.runs(rng, 10, 5)
    y, notes = bank.assemble(events, guitar, rng)
    straight = [n for n in notes if "cents" not in n]
    assert len(notes) > 35
    assert found(straight, y, SR) > 0.9


def test_pua_repetida_marca_cada_ataque(guitar):
    rng = np.random.default_rng(2)
    y, notes = bank.assemble(phrases.picked(rng, 12, 4), guitar, rng)
    again = [b for a, b in zip(notes, notes[1:]) if a["midi"] == b["midi"]]
    assert len(again) > 15
    assert found([n for n in again if "cents" not in n], y, SR) > 0.85


def test_el_bend_lleva_su_curva_y_el_audio_la_sigue(guitar):
    curve = phrases._bend(2, 0.10, 0.10)
    ev = [dict(t=0.1, s=2, f=14, dur=0.8, art="p", db=0.0, curve=curve, chain=[0, 2])]
    y, notes = bank.assemble(ev, guitar, np.random.default_rng(3))
    n = notes[0]
    assert n["bendChain"] == [73, 75] and n["cents"][0] == 0 and abs(n["cents"][-1] - 200) < 1
    _, c = pitch.annotate(y, SR)
    at = lambda t: np.nanmedian(c["midi"][(c["t"] > t - 0.02) & (c["t"] < t + 0.02)])  # noqa: E731
    assert abs(at(0.15) - 73) < 0.15 and abs(at(0.6) - 75) < 0.15


def test_replica_respeta_el_mastil_y_no_pasa_de_17_por_segundo():
    rng = np.random.default_rng(4)
    notes = [[0.06 * i, 0.055, int(60 + 40 * np.sin(i / 5)), -20, 20 if i % 3 else 2, 0] for i in range(60)]
    # en el medio, un pedacito de 30 ms de los que deja el anotador
    notes = notes[:30] + [[1.8, 0.03, 60, -20, 2, 0]] + [[n[0] + 0.03, *n[1:]] for n in notes[30:]]
    ev = phrases.replica(notes, 2.0, 12, rng)
    assert len(ev) == 60 and all(0 <= e["f"] <= bank.MAX_FRET for e in ev)
    assert np.diff([e["t"] for e in ev]).min() > 0.045


def test_acelerar_conserva_altura_y_lleva_los_tiempos(guitar):
    rng = np.random.default_rng(5)
    ev = [dict(t=0.1 + 0.2 * i, s=2, f=8 + 2 * (i % 4), dur=0.19, art="p", db=0.0, curve=None, chain=None) for i in range(16)]
    y, notes = bank.assemble(ev, guitar, rng)
    z, ti, to = stretch.speed_up(y, SR, [n["t"] for n in notes], 1.6, 1.3)
    moved, spans = build._warp(notes, [[1.0, 1.5]], lambda t: float(np.interp(t, ti, to)), lambda t: float(np.interp(t, to, ti)))
    assert len(z) < 0.8 * len(y)
    assert found(moved, z, SR) > 0.9
    assert 0.2 < spans[0][1] - spans[0][0] < 0.5


def test_acelerar_dice_donde_cayo_cada_ataque():
    rng = np.random.default_rng(8)
    onsets = 0.1 + np.cumsum(rng.uniform(0.07, 0.25, 40))
    x = np.zeros(int((onsets[-1] + 0.4) * SR))
    for i, t in enumerate(onsets):
        s = np.arange(int(0.25 * SR)) / SR
        k = int(t * SR)
        x[k:k + len(s)] += 0.3 * np.sin(2 * np.pi * 440 * 2 ** (i % 7 / 12) * s) * np.exp(-6 * s)
        x[k:k + 4] += 1.0  # golpe de púa
    z, ti, to = stretch.speed_up(x, SR, onsets, 1.7, 1.3)
    hit = np.abs(np.diff(z))
    miss = []
    for t in np.interp(onsets, ti, to):
        a = int((t - 0.015) * SR)
        miss.append((a + np.argmax(hit[a:a + int(0.03 * SR)])) / SR - t)
    assert np.abs(np.median(miss)) < 0.001 and np.percentile(np.abs(miss), 90) < 0.004


def test_una_toma_desafinada_se_lee_reafinada(tmp_path, monkeypatch):
    high = 2 ** (40 / 1200)  # 40 cents alta, como muchas de Oslo
    t = np.arange(3 * SR) / SR
    x = 0.3 * np.sin(2 * np.pi * 440 * high * t) * (t >= 1.5)
    (tmp_path / "Oslo").mkdir()
    sf.write(tmp_path / "Oslo" / "x.flac", np.stack([x, x], axis=1), SR)
    raw, _ = pitch.annotate(x, SR)
    assert abs(pitch.tuning([{**raw[0], "t": i} for i in range(8)]) - 40) < 4
    monkeypatch.setattr(build, "takes", lambda: {"archivos": {"p99": [0, 0, 0, 0, "x.flac"]}})
    y = build.recording(tmp_path, {"toma": "p99", "inicio": 1.0, "dura": 1.5, "afina": 40})
    ns, _ = pitch.annotate(y, SR)
    assert [n["midi"] for n in ns] == [69] and abs(ns[0]["cent"]) < 5
    assert abs(ns[0]["t"] - (1.5 * high - 1.0)) < 0.012


def test_releer_como_cinta_sube_notas_y_acorta(guitar, tmp_path):
    rng = np.random.default_rng(6)
    y, notes = bank.assemble(phrases.runs(rng, 8, 3), guitar, rng)

    class Quiet:  # sin chorus ni banda
        random = staticmethod(lambda: 0.99)
        uniform = staticmethod(lambda a, b: b)

    build._write(tmp_path, "x", y, notes, 14, Quiet, ratio=2 ** (3 / 12), shift=3, nps=8)
    ref = json.loads((tmp_path / "x.json").read_text())
    z, sr = sf.read(tmp_path / "x.wav")
    assert sr == 22050 and ref["semitonos"] == 3
    assert [n["midi"] - 3 for n in ref["notes"]] == [n["midi"] for n in notes]
    assert found([n for n in ref["notes"] if "cents" not in n], z, sr) > 0.85


@pytest.mark.parametrize("kind", list(amp.TONES))
def test_el_amplificador_no_corre_los_ataques(guitar, kind):
    rng = np.random.default_rng(7)
    y, notes = bank.assemble(phrases.picked(rng, 9, 3), guitar, rng)
    z, desc = amp.tone(y, rng, kind, spacious=False)
    assert desc["tipo"] == kind and len(z) == len(y) and np.isfinite(z).all() and abs(np.abs(z).max() - 1) < 1e-6
    assert found([n for n in notes if "cents" not in n], z, SR) > 0.85


def test_contraste_descarta_lo_que_el_modelo_no_ve(guitar):
    rng = np.random.default_rng(8)
    ev = [dict(t=0.1 + 0.25 * i, s=1, f=4 + 2 * i, dur=0.24, art="p", db=0.0, curve=None, chain=None) for i in range(8)]
    y, notes = bank.assemble(ev, guitar, rng)
    seen, curves = pitch.annotate(y, SR)
    t = np.arange(int(len(y) / SR * 86)) / 86
    model = dict(t=t, note=np.zeros((len(t), 88)), onset=np.zeros((len(t), 88)))
    for i, n in enumerate(notes):
        a, b = np.searchsorted(t, [n["t"], n["t"] + n["dur"]])
        if i != 4:  # el modelo no ve la quinta nota
            model["note"][a:b, n["midi"] - 21] = 0.9
            model["onset"][a, n["midi"] - 21] = 0.95
    good, doubt = pitch.agree(seen, curves, model)
    hidden = notes[4]
    assert hidden["midi"] not in [n["midi"] for n in good]
    assert any(a <= hidden["t"] and b >= hidden["t"] + 0.2 for a, b in doubt)
    assert {n["midi"] for i, n in enumerate(notes) if i != 4} <= {n["midi"] for n in good}


def test_en_los_tramos_dudosos_no_se_entrena():
    pytest.importorskip("onnx")
    from itrain import features

    notes = [{"t": 0.5, "dur": 0.4, "midi": 70}, {"t": 1.2, "dur": 0.3, "midi": 72}]
    onset, note, contour = features.targets(notes, 0.0, ignore=[[1.0, 1.6]])
    a, b = int(round(1.0 * features.FPS)), int(round(1.6 * features.FPS))
    for x in (onset, note, contour):
        assert (x[a:b] == features.IGNORE).all() and (x[:a - 1] != features.IGNORE).any()
    assert onset[int(round(0.5 * features.FPS)), 49] == 1 and not (onset == 1)[a:b].any()
    assert features.REAL_DIRS[13] == "sg_frases" and features.REAL_DIRS[14] == "impro_rapida"


def test_lo_dudoso_no_cuenta_al_medir(monkeypatch):
    pytest.importorskip("mir_eval")
    pytest.importorskip("onnx")
    from itrain import evaluate

    ref = {"notes": [{"t": 0.5, "dur": 0.4, "midi": 70}, {"t": 2.0, "dur": 0.3, "midi": 72}], "ignore": [[1.0, 1.6]]}
    heard = [{"t": 0.51, "dur": 0.4, "midi": 70}, {"t": 1.3, "dur": 0.2, "midi": 65}, {"t": 2.01, "dur": 0.3, "midi": 72}]
    monkeypatch.setattr(evaluate, "to_notes", lambda *a: heard)
    r = evaluate.score([(None, ref, None, None)])
    assert r["precision"] == 1 and r["recall"] == 1
    r = evaluate.score([(None, {"notes": ref["notes"]}, None, None)])
    assert r["precision"] < 1 and r["recall"] == 1


def test_baja_solo_lo_pedido_de_un_zip(tmp_path, monkeypatch):
    def wav(n):
        b = io.BytesIO()
        sf.write(b, np.random.default_rng(n).normal(size=n) * 0.1, 48000, subtype="PCM_24", format="WAV")
        return b.getvalue()

    data = {"a/uno.wav": wav(4000), "a/dos.wav": wav(60000), "a/tres.wav": wav(5000)}
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for k, v in data.items():
            f.writestr(k, v)
    raw = z.getvalue()
    pos = {i.filename: [i.header_offset, i.compress_size, i.file_size, i.compress_type] for i in zipfile.ZipFile(z).infolist()}
    asked = []

    def fake(url, a, b):
        asked.append((a, b))
        return raw[a:min(b, len(raw))]

    monkeypatch.setattr(zenodo, "_range", fake)
    want = {k: pos[k] for k in ("a/uno.wav", "a/dos.wav")}
    assert zenodo.fetch("1", "x.zip", want, tmp_path, max_raw=30_000) == 2
    assert len(asked) == 1 and not (tmp_path / "a/tres.wav").exists()
    assert (tmp_path / "a/uno.wav").read_bytes() == data["a/uno.wav"]
    y, sr = sf.read(tmp_path / "a/dos.wav")  # cortado, pero sigue siendo un wav válido
    assert sr == 48000 and 9000 < len(y) < 10_001
    head = (tmp_path / "a/dos.wav").read_bytes()
    assert struct.unpack("<I", head[4:8])[0] == len(head) - 8
    assert zenodo.fetch("1", "x.zip", want, tmp_path, max_raw=30_000) == 0


def test_los_datos_guardados_son_coherentes():
    ix, tk = bank.index(), build.takes()
    names = {n for z, d in ix["zips"].items() for n in (f"{z}/{k}" for k in d["files"])}
    assert {r[0] for v in list(ix["pua"].values()) + list(ix["ligado"].values()) for r in v} == names
    assert {p["toma"] for p in tk["tramos"]} <= set(tk["archivos"])
    for p in tk["tramos"]:
        assert all(0 <= n[0] < p["dura"] and n[1] > 0 for n in p["notas"])
    both = [{p["toma"][:3] for p in build.passages(s)} for s in ("train", "val")]
    assert both[1] == set(build.VAL_PLAYERS) and not both[0] & both[1]
