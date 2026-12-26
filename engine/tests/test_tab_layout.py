"""La tablatura exportada (PDF y video) no encima notas y distingue los bends."""
import pytest

from instanttabs.tab_layout import ScrollLayout, bend_text, columns_of, is_bend, lines_of, measures


def _solo(n=1500):
    notes, t = [], 2.0
    for i in range(n):
        tech = [{"type": "bend", "cents": 200}] if i % 9 == 0 else []
        notes.append({"id": f"n{i}", "t": t, "dur": 0.1, "string": 1 + i % 6, "fret": i % 23, "techniques": tech})
        t += 0.01 if i % 11 == 0 else 0.05 + (i * 37 % 10) / 100
    return notes


def test_video_sin_notas_encimadas_y_cursor_exacto():
    lay = ScrollLayout(_solo(), [k * 0.7 for k in range(300)], 200, 22)
    cols = lay.columns
    assert all(b.x - b.left - (a.x + a.right) >= 13 for a, b in zip(cols, cols[1:]))
    assert all(abs(lay.x(c.t) - c.x) < 1e-6 for c in cols)
    assert not any(c.x - c.left <= x <= c.x + c.right for x in lay.bars for c in cols)


def test_video_avanza_a_velocidad_constante():
    ts = [0, 0.6, 1.2, 1.8] + [2.4 + i * 0.12 for i in range(30)] + [6.4, 7]
    notes = [{"id": f"n{i}", "t": t, "dur": 0.1, "string": 1 + i % 3, "fret": 12 + i % 5, "techniques": []}
             for i, t in enumerate(ts)]
    lay = ScrollLayout(notes, [0, 2.4, 4.8, 7.2], None, 22)
    assert 7.5 * 22 < lay.pxs <= 17.5 * 22
    assert all(abs(c.x - c.t * lay.pxs) / lay.pxs < 0.05 for c in lay.columns)
    assert ScrollLayout([], [], None, 22).x(1) == 7.5 * 22


@pytest.mark.parametrize("bpm", [60, 140])
def test_pdf_reparte_sin_encimar_ni_perder_notas(bpm):
    notes = _solo(400)
    cols = columns_of(notes, 9)
    n_bars = int((notes[-1]["t"] + 1) * bpm / 60 // 4) + 1
    ms = measures(cols, lambda t: t * bpm / 60, 0, n_bars, 4, 40, 9, 495)
    assert sum(len(c.notes) for m in ms for c in m.columns) == len(notes)
    assert sorted({m.bar for m in ms}) == list(range(n_bars))
    for m in ms:
        assert m.width <= 495
        assert all(c.x + c.right <= m.width for c in m.columns)
        assert all(b.x - b.left > a.x + a.right for a, b in zip(m.columns, m.columns[1:]))
    assert all(sum(m.width for m in line) <= 495 + 1e-6 for line in lines_of(ms, 495))


def test_texto_del_bend():
    def b(**k):
        return {"techniques": [{"type": "bend", **k}]}

    assert [bend_text(b(cents=c)) for c in (100, 200, 300)] == ["½ tono", "1 tono", "1½ tonos"]
    assert bend_text(b()) == "1 tono"
    assert is_bend(b()) and not is_bend({"techniques": [{"type": "vibrato"}]})
