import type { Timing } from "../types";

// Cuadrícula de pulsos. En una grabación real el tempo se mueve, así que las líneas de compás y el
// metrónomo siguen los pulsos detectados; un BPM fijo se corre hasta un segundo a mitad de canción.
// engine/instanttabs/analysis.py (beat_grid) hace lo mismo para las exportaciones.

/** Fracción de pulso que se perdona entre el primer pulso marcado y el pulso detectado. */
const SNAP = 0.15;

export interface BeatGrid {
  /** Instante del pulso k (0 = primer pulso del compás 1); acepta fracciones. */
  at: (k: number) => number;
  /** Pulso que suena en el instante t, con decimales. */
  pos: (t: number) => number;
  /** Pulsos detectados que se usan; vacío = cuadrícula fija al BPM. */
  beats: number[];
  /** Número de pulso de `beats[0]`. */
  k0: number;
}

export function beatGrid(timing: Timing): BeatGrid {
  const period = 60 / timing.bpm;
  const first = timing.firstBeatSec;
  let b = timing.beats ?? [];
  const gaps = b.slice(1).map((t, i) => t - b[i]);
  const median = [...gaps].sort((x, y) => x - y)[gaps.length >> 1];
  // Si el BPM ya no es el de los pulsos (corregido a mano en un proyecto viejo), manda el BPM.
  if (b.length < 4 || gaps.some((g) => g <= 0) || Math.abs(median / period - 1) > 0.2) {
    return { at: (k) => first + k * period, pos: (t) => (t - first) / period, beats: [], k0: 0 };
  }
  const last = b.length - 1;
  const index = (t: number) => {
    if (t <= b[0]) return (t - b[0]) / period;
    if (t >= b[last]) return last + (t - b[last]) / period;
    let lo = 0;
    let hi = last;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (b[mid] <= t) lo = mid;
      else hi = mid;
    }
    return lo + (t - b[lo]) / (b[hi] - b[lo]);
  };
  const time = (i: number) => {
    if (i <= 0) return b[0] + i * period;
    if (i >= last) return b[last] + (i - last) * period;
    const lo = Math.floor(i);
    return b[lo] + (i - lo) * (b[lo + 1] - b[lo]);
  };
  // El pulso 0 es el detectado en el que cae (o que precede a) el primer pulso.
  const i0 = Math.floor(index(first) + SNAP);
  const off = index(first) - i0;
  if (timing.source === "user" && off > SNAP) {
    // Marcado a mano lejos de un pulso detectado: los pulsos estaban corridos, se mueven todos.
    const shift = first - time(off > 0.5 ? i0 + 1 : i0);
    b = b.map((t) => t + shift);
    const k = off > 0.5 ? i0 + 1 : i0;
    return { at: (n) => time(n + k), pos: (t) => index(t) - k, beats: b, k0: -k };
  }
  return { at: (n) => time(n + i0), pos: (t) => index(t) - i0, beats: b, k0: -i0 };
}

/** Cambia el tempo o el primer pulso a mano sin perder los pulsos detectados cuando siguen sirviendo. */
export function retime(timing: Timing, patch: Partial<Timing>): Timing {
  const g = beatGrid(timing);
  const next: Timing = { ...timing, firstBeatSec: +g.at(0).toFixed(4), beats: g.beats, ...patch, source: "user" };
  if (patch.bpm != null && patch.bpm !== timing.bpm) {
    const ratio = patch.bpm / timing.bpm;
    const round = (t: number) => +t.toFixed(4);
    if (Math.abs(ratio - 2) < 0.01) next.beats = g.beats.flatMap((t, i) => (i ? [round((g.beats[i - 1] + t) / 2), t] : [t]));
    else if (Math.abs(ratio - 0.5) < 0.005) next.beats = g.beats.filter((_, i) => (i + g.k0) % 2 === 0);
    else next.beats = []; // un BPM escrito a mano es un tempo fijo
  }
  return next;
}
