import type { NoteEvent, TechniqueType } from "../types";
import { TECH_LABEL } from "./music";

// Cómo se mueven el dedo y la cuerda del mástil con cada técnica, en función del reloj del medio.

/** Píxeles que baja la cuerda por cada semitono de bend (la separación entre cuerdas es de 30). */
export const BEND_PX = 15;
/** Tope del dibujo: 3 semitonos, el bend más amplio que detecta el motor. */
const MAX_PX = 3 * BEND_PX;
/** Separación mínima que conserva una cuerda vecina cuando la empujan. */
const PUSH_GAP = 9;
/** Recorrido del vibrato en píxeles: exagerado a propósito, el real (±30 cents) apenas se vería. */
const VIBRATO_PX = 10;
/** Duración mínima dibujada de un slide: los reales de 50 ms no se alcanzan a ver. */
const SLIDE_MIN_S = 0.15;

const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
const smooth = (x: number) => {
  const k = clamp(x, 0, 1);
  return k * k * (3 - 2 * k);
};

const tech = (n: NoteEvent, type: TechniqueType) => n.techniques.find((t) => t.type === type);

/** Cuánto sube el bend de la nota en cents (0 = la nota no tiene bend). */
export function bendTarget(n: NoteEvent): number {
  const b = tech(n, "bend");
  // Release sin bend: la nota empieza ya estirada y se suelta.
  if (!b) return tech(n, "release") ? 200 : 0;
  return b.cents ?? Math.max(0, ...n.pitchCurve.map(([, c]) => c));
}

/** Cents que lleva subidos el bend `dt` segundos después del ataque.
 * Sigue la curva de afinación medida; si no la refleja (bend añadido a mano), usa una subida estándar. */
export function bendCentsAt(n: NoteEvent, dt: number): number {
  const target = bendTarget(n);
  if (target <= 0) return 0;
  const curve = n.pitchCurve;
  if (curve.some(([, c]) => c >= target * 0.6)) {
    // Media de ±30 ms: la curva viene en escalones y la cuerda se movería a saltos.
    let sum = 0;
    let k = 0;
    let nearest = curve[0];
    for (const p of curve) {
      if (Math.abs(p[0] - dt) <= 0.03) {
        sum += p[1];
        k++;
      }
      if (Math.abs(p[0] - dt) < Math.abs(nearest[0] - dt)) nearest = p;
    }
    return clamp(k ? sum / k : nearest[1], 0, target + 50);
  }
  if (!tech(n, "bend")) return target * (1 - smooth((dt - n.dur * 0.2) / (n.dur * 0.4)));
  const up = smooth(dt / Math.min(0.25, n.dur * 0.4));
  const down = tech(n, "release") ? smooth((dt - n.dur * 0.6) / (n.dur * 0.3)) : 0;
  return target * up * (1 - down);
}

export const bendPx = (cents: number) => Math.min(MAX_PX, (cents / 100) * BEND_PX);

/** Desplazamiento vertical del vibrato, en px. Sobre un bend afloja la cuerda; si no, la baja y la suelta. */
export function vibratoPx(n: NoteEvent, dt: number): number {
  const v = tech(n, "vibrato");
  if (!v) return 0;
  const bent = bendTarget(n) > 0;
  const start = bent ? 0.3 : Math.min(0.12, n.dur * 0.2);
  if (dt <= start) return 0;
  const phase = 2 * Math.PI * clamp(v.rateHz ?? 5.5, 3, 9) * (dt - start);
  return ((bent ? -1 : 1) * VIBRATO_PX * smooth((dt - start) / 0.1) * (1 - Math.cos(phase))) / 2;
}

/** Traste desde el que llega un slide, o null. Si no se midió (slide añadido a mano), dos trastes. */
export function slideFrom(n: NoteEvent): number | null {
  if (!n.fret) return null;
  const up = tech(n, "slide_up");
  if (!up && !tech(n, "slide_down")) return null;
  const c0 = n.pitchCurve[0]?.[1] ?? 0;
  const steps = up?.fromMidi != null ? n.midi - up.fromMidi : Math.round(Math.abs(c0) / 100);
  const known = up?.fromMidi != null || (up ? c0 <= -50 : c0 >= 50);
  const from = Math.max(1, n.fret + (up ? -1 : 1) * (known ? Math.max(1, steps) : 2));
  return from === n.fret ? null : from;
}

/** Traste (continuo) donde está el dedo `dt` segundos después del ataque. */
export function fretAt(n: NoteEvent, dt: number): number {
  const from = slideFrom(n);
  if (from == null) return n.fret ?? 0;
  const arrive = n.pitchCurve.find(([, c]) => Math.abs(c) < 30)?.[0] ?? 0;
  const dur = Math.min(Math.max(arrive, SLIDE_MIN_S), n.dur * 0.6);
  return from + (n.fret! - from) * smooth(dt / dur);
}

/** Píxeles que baja la cuerda bajo el dedo. Una cuerda al aire no tiene dedo que la mueva. */
export function dipAt(n: NoteEvent, dt: number): number {
  return n.fret ? Math.max(0, bendPx(bendCentsAt(n, dt)) + vibratoPx(n, dt)) : 0;
}

/** Nota de la que sale un hammer-on o pull-off: la que indicó el motor o la anterior en esa cuerda. */
export function legatoSource(n: NoteEvent, notes: NoteEvent[]): NoteEvent | null {
  if (!tech(n, "hammer") && !tech(n, "pull")) return null;
  const ok = (p: NoteEvent) => p.string === n.string && p.fret != null && p.fret !== n.fret;
  const marked = notes.find((p) => p.id === n.legatoFrom);
  if (marked && ok(marked)) return marked;
  let best: NoteEvent | null = null;
  for (const p of notes) if (ok(p) && p.t < n.t && n.t - (p.t + p.dur) < 0.15 && (!best || p.t > best.t)) best = p;
  return best;
}

/** Animación breve (1 → 0) de los golpes de dedo: caída del hammer-on y tirón del pull-off. */
export const tapFade = (dt: number, dur = 0.25) => 1 - smooth(dt / dur);

/** Texto junto al dedo: «bend 1 tono · vibrato». */
export function techniqueText(n: NoteEvent): string {
  return n.techniques.map((t) => (t.type === "bend" ? `bend ${bendLabel(bendTarget(n))}` : TECH_LABEL[t.type])).join(" · ");
}

/** «½ tono», «1 tono», «1½ tonos»… */
export function bendLabel(cents: number): string {
  const quarters = Math.round(cents / 50);
  const whole = Math.floor(quarters / 4);
  const frac = ["", "¼", "½", "¾"][quarters % 4];
  return `${whole || !frac ? whole : ""}${frac} ${quarters > 4 ? "tonos" : "tono"}`;
}

/** Punto donde el dedo tira de una cuerda y cuántos píxeles la baja. */
export interface Pull {
  x: number;
  dy: number;
}

/** Deformación de cada cuerda (índice 0 = 1ª cuerda). Una cuerda estirada empuja a las de abajo,
 * como en la guitarra; así el dedo nunca parece pisar la cuerda vecina. */
export function stringPulls(bends: (Pull & { string: number })[], nStr: number, spacing: number): (Pull | null)[] {
  const out: (Pull | null)[] = [];
  for (let s = 1; s <= nStr; s++) {
    let best: Pull | null = null;
    for (const b of bends) if (b.string === s && b.dy > (best?.dy ?? 0)) best = { x: b.x, dy: b.dy };
    const above = out[s - 2];
    const pushed = above ? above.dy - spacing + PUSH_GAP : 0;
    if (above && pushed > (best?.dy ?? 0)) best = { x: above.x, dy: pushed };
    out.push(best);
  }
  return out;
}

/** Cuánto baja la cuerda en la posición x (recta entre los extremos y el dedo). */
export function pullAt(p: Pull | null, x: number, x0: number, x1: number): number {
  if (!p) return 0;
  const end = x < p.x ? x0 : x1;
  return end === p.x ? p.dy : p.dy * clamp((x - end) / (p.x - end), 0, 1);
}
