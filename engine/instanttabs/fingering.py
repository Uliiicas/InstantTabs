"""Digitación: asigna cuerda y traste a cada nota optimizando la secuencia.

Algoritmo: las notas que empiezan juntas (±35 ms) forman un grupo. Para cada
grupo se enumeran las combinaciones válidas (una nota por cuerda, todas
alcanzables). Después un Viterbi sobre los grupos minimiza:

* coste estático: trastes altos, extensión de la mano, cuerdas al aire;
* coste de transición: desplazamiento de la posición de la mano, saltos de
  cuerda, cortar una nota que sigue sonando en la misma cuerda, y romper un
  ligado (hammer-on/pull-off/slide/bend deben seguir en la misma cuerda).

Con guitarras de seis cuerdas y el modelo de posición instalado, ``assign`` usa lo aprendido de
guitarristas reales (``position.py``); las reglas de este archivo quedan para el resto.

La cuerda que sale de aquí es una inferencia a partir del audio; la interfaz
la presenta como estimación.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

STANDARD_TUNING = [40, 45, 50, 55, 59, 64]
LEGATO = {"hammer", "pull", "slide_up", "slide_down"}


@dataclass
class Instrument:
    tuning: list[int]  # grave → aguda, MIDI de cada cuerda al aire
    capo: int = 0
    frets: int = 24

    @property
    def n_strings(self) -> int:
        return len(self.tuning)

    def open_midi(self, string: int) -> int:
        """``string`` 1 = cuerda más aguda (línea superior de la tablatura)."""
        return self.tuning[self.n_strings - string] + self.capo

    def candidates(self, midi: int) -> list[tuple[int, int]]:
        out = []
        for s in range(1, self.n_strings + 1):
            fret = midi - self.open_midi(s)
            if 0 <= fret <= self.frets - self.capo:
                out.append((s, fret))
        return out


def _shape_cost(combo: tuple[tuple[int, int], ...]) -> float:
    fretted = [f for _, f in combo if f > 0]
    cost = 0.0
    for _, f in combo:
        cost += 0.04 * f  # preferir posiciones bajas levemente
        if f == 0:
            cost -= 0.1  # cuerda al aire: cómoda en posiciones bajas
    if fretted:
        span = max(fretted) - min(fretted)
        if span > 3:
            cost += 2.5 * (span - 3) ** 1.5
        if len(combo) > 1 and span > 5:
            cost += 50  # acorde imposible
    return cost


def _position(combo, prev_hand: float | None = None) -> float | None:
    """Traste del dedo índice: la mano cubre cuatro trastes sin desplazarse.

    Si la mano anterior ya alcanza la forma, no se mueve.
    """
    fretted = [f for _, f in combo if f > 0]
    if not fretted:
        return None
    lo, hi = min(fretted), max(fretted)
    lo_h, hi_h = max(1, hi - 3), lo
    if lo_h > hi_h:
        return float(lo)
    if prev_hand is None:
        return float(hi_h)
    return float(min(max(prev_hand, lo_h), hi_h))


def _transition(prev, cur, prev_notes, cur_notes, prev_hand: float | None) -> float:
    cost = 0.0
    p0, p1 = prev_hand, _position(cur, prev_hand)
    if p0 is not None and p1 is not None:
        d = abs(p1 - p0)
        cost += 0.45 * d + (1.5 if d > 4 else 0.0)
    if p0 is not None:
        # Una cuerda al aire lejos de la posición de la mano cambia el timbre y
        # obliga a soltar: penalización suave proporcional a la posición.
        cost += sum(0.3 * max(0.0, p0 - 3) for _, f in cur if f == 0)
    for (s, f), n in zip(cur, cur_notes):
        kinds = {t["type"] for t in n.get("techniques", [])}
        if f == 0 and kinds & {"bend", "vibrato", "slide_up", "slide_down", "hammer"}:
            cost += 6.0  # no se puede doblar, vibrar ni deslizar hacia una cuerda al aire
    ps = sum(s for s, _ in prev) / len(prev)
    cs = sum(s for s, _ in cur) / len(cur)
    cost += 0.12 * abs(ps - cs)
    prev_strings = {s: (n, f) for (s, f), n in zip(prev, prev_notes)}
    for (s, f), n in zip(cur, cur_notes):
        # Ligado: la nota debe tocarse en la misma cuerda que la anterior.
        if n.get("_legato_from") is not None:
            src = n["_legato_from"]
            same = any(pn is src for pn, _ in prev_strings.values())
            src_string = next((ps_ for ps_, (pn, _) in prev_strings.items() if pn is src), None)
            if same and src_string != s:
                cost += 8.0
        if s in prev_strings:
            pn, _ = prev_strings[s]
            overlap = pn["t"] + pn["dur"] - n["t"]
            if overlap > 0.08 and n.get("_legato_from") is not pn:
                cost += 2.0  # cortaría una nota que sigue sonando
    return cost


def _note_candidates(n: dict, inst: Instrument) -> list[tuple[int, int]]:
    """Candidatos de una nota. Una digitación fijada (``_pin``) por el usuario es la única."""
    pin = n.get("_pin")
    if pin is not None:
        return [tuple(pin)]
    return inst.candidates(n["midi"])


def _combos(playable: list[dict], inst: Instrument, beam: int, extra=None) -> list[tuple]:
    """Combinaciones válidas (una nota por cuerda) construidas nota a nota con poda en haz,
    para que acordes densos no exploten combinatoriamente.

    ``extra(n, cuerda, traste)`` añade un coste por candidato (evidencia visual)."""
    partial: list[tuple[tuple[tuple[int, int], ...], float, float]] = [((), 0.0, 0.0)]
    for n in playable:
        nxt = []
        for combo, _, ex in partial:
            used = {s for s, _ in combo}
            for s, f in _note_candidates(n, inst):
                if s in used:
                    continue
                c = combo + ((s, f),)
                e = ex + (extra(n, s, f) if extra else 0.0)
                nxt.append((c, _shape_cost(c) + e, e))
        nxt.sort(key=lambda x: x[1])
        partial = nxt[: beam * 4]
        if not partial:
            return []
    return [(c, cost) for c, cost, _ in partial[:beam]]


def _unassign(n: dict, *, out_of_range: bool, unplayable: bool) -> None:
    n["string"], n["fret"] = None, None
    n["alternatives"] = []
    n["fingeringConfidence"] = 0.0
    n["outOfRange"] = out_of_range
    n["unplayable"] = unplayable


def assign(notes: list[dict], inst: Instrument, beam: int = 60, cancel=None, extra=None,
           seen=None) -> list[dict]:
    """Rellena ``string``, ``fret``, ``alternatives``, ``fingeringConfidence``, ``outOfRange``
    y ``unplayable`` (nota en rango que no cabe en una cuerda libre de su acorde).

    ``notes`` debe estar ordenada por tiempo. Se modifica en el sitio. Toda nota sale con
    las claves ``string`` y ``fret`` (``None`` si no se pudo asignar).

    ``extra(n, cuerda, traste)`` suma un coste por candidato (evidencia visual) y ``seen(n)``
    indica si la nota tiene esa evidencia: solo entonces la confianza puede superar 0,85.
    """
    from . import position
    from .errors import EngineError

    if not notes:
        return notes
    for n in notes:
        n.setdefault("string", None)
        n.setdefault("fret", None)
        n["unplayable"] = False
    if position.usable(inst):
        position.assign(notes, inst, extra=extra, seen=seen, cancel=cancel)
        return notes
    # Agrupar por ataque simultáneo
    groups: list[list[dict]] = []
    for n in notes:
        if groups and abs(n["t"] - groups[-1][0]["t"]) <= 0.035:
            groups[-1].append(n)
        else:
            groups.append([n])

    group_states: list[list[tuple]] = []
    for gi, g in enumerate(groups):
        if cancel and gi % 50 == 0 and cancel():
            raise EngineError("cancelled", "Análisis cancelado.")
        playable = []
        for n in g:
            if _note_candidates(n, inst):
                n["outOfRange"] = False
                playable.append(n)
            else:
                _unassign(n, out_of_range=True, unplayable=False)
        # Si no caben todas en cuerdas distintas, se deja sin cuerda la de menor confianza
        # (marcada como «unplayable», no como fuera de rango) hasta que haya solución.
        playable.sort(key=lambda n: -n.get("confidence", 0))
        while True:
            ordered = sorted(playable, key=lambda n: n["midi"])
            combos = _combos(ordered, inst, beam, extra) if ordered else []
            if combos or not playable:
                break
            _unassign(playable.pop(), out_of_range=False, unplayable=True)
        group_states.append([(c, cost, ordered) for c, cost in combos])

    # Viterbi
    INF = float("inf")
    prev_costs: list[float] = []
    prev_hands: list[float | None] = []
    back: list[list[int]] = []
    last_valid: list[tuple] | None = None
    for gi, states in enumerate(group_states):
        if not states or not states[0][0]:
            back.append([])
            prev_costs_tmp = prev_costs
            group_states[gi] = []
            prev_costs = prev_costs_tmp
            continue
        costs = []
        ptrs = []
        hands = []
        for combo, scost, pl in states:
            if last_valid is None:
                costs.append(scost)
                ptrs.append(-1)
                hands.append(_position(combo))
                continue
            best, arg = INF, -1
            for pi, (pcombo, _, ppl) in enumerate(last_valid):
                c = prev_costs[pi] + _transition(pcombo, combo, ppl, pl, prev_hands[pi])
                if c < best:
                    best, arg = c, pi
            costs.append(best + scost)
            ptrs.append(arg)
            pos = _position(combo, prev_hands[arg])
            hands.append(pos if pos is not None else prev_hands[arg])
        back.append(ptrs)
        prev_costs = costs
        prev_hands = hands
        last_valid = states

    # Retroceso
    valid_idx = [i for i, s in enumerate(group_states) if s]
    if not valid_idx:
        return notes
    choice: dict[int, int] = {}
    last = valid_idx[-1]
    cur = min(range(len(prev_costs)), key=lambda i: prev_costs[i])
    final_costs = prev_costs
    for k in range(len(valid_idx) - 1, -1, -1):
        gi = valid_idx[k]
        choice[gi] = cur
        cur = back[gi][cur]
    del last, final_costs

    for gi in valid_idx:
        states = group_states[gi]
        combo, scost, pl = states[choice[gi]]
        for (s, f), n in zip(combo, pl):
            n["string"], n["fret"] = s, f
        # Alternativas por nota y confianza: compara con la mejor combinación
        # que cambia la cuerda de esa nota.
        for idx, n in enumerate(pl):
            alts = []
            for c2, sc2, _ in states:
                if c2[idx][0] != combo[idx][0]:
                    alt = {"string": c2[idx][0], "fret": c2[idx][1], "cost": round(sc2 - scost, 2)}
                    if all(a["string"] != alt["string"] for a in alts):
                        alts.append(alt)
            alts.sort(key=lambda a: a["cost"])
            n["alternatives"] = [{"string": a["string"], "fret": a["fret"]} for a in alts[:3]]
            margin = alts[0]["cost"] if alts else 5.0
            # Sin evidencia visual, la cuerda nunca es certeza: tope 0,85. Con la mano vista, 0,97.
            cap = 0.97 if seen and seen(n) else 0.85
            n["fingeringConfidence"] = round(min(cap, 1 - math.exp(-max(0.0, margin) - 0.3)), 2)
    return notes
