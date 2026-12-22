import type { NoteEvent, TechniqueType } from "../types";
import { noteName } from "./music";

// Dónde va cada nota de la tablatura. El eje sigue siendo el tiempo, pero ninguna nota queda a menos de
// `GAP_PX` de la siguiente: los pasajes rápidos se ensanchan en lugar de encimarse.
// engine/instanttabs/tab_layout.py hace lo mismo para el PDF y el video exportados.

/** Aire mínimo entre lo que ocupa una nota (con su bend, slide…) y lo que ocupa la siguiente. */
const GAP_PX = 22;
/** Aire extra donde cae una línea de compás. */
const BAR_PX = 16;
/** Ataques a menos de esto son un acorde y comparten columna (igual que en la digitación del motor). */
const CHORD_S = 0.035;
/** Distancia del número a la punta de la flecha del bend. */
export const BEND_ARROW_PX = 18;

export const hasTech = (n: NoteEvent, type: TechniqueType) => n.techniques.some((t) => t.type === type);
/** Un release sin bend es una nota que se ataca ya estirada: también se dibuja como bend. */
export const isBend = (n: NoteEvent) => hasTech(n, "bend") || hasTech(n, "release");

/** «½ tono», «1 tono», «1½ tonos»… */
export function bendText(n: NoteEvent): string {
  const bend = n.techniques.find((t) => t.type === "bend");
  const measured = Math.max(0, ...n.pitchCurve.map(([, c]) => c));
  const cents = bend?.cents ?? (measured >= 50 ? measured : 200);
  const quarters = Math.max(1, Math.round(cents / 50));
  const whole = Math.floor(quarters / 4);
  return `${whole || ""}${["", "¼", "½", "¾"][quarters % 4]} ${quarters > 4 ? "tonos" : "tono"}`;
}

export const isUnassigned = (n: NoteEvent) => n.string == null || n.fret == null;
export const noteLabel = (n: NoteEvent) => (isUnassigned(n) ? `?${noteName(n.midi)}` : String(n.fret));
export const labelWidth = (n: NoteEvent) => 10 + 9 * noteLabel(n).length;

function extents(n: NoteEvent): [number, number] {
  const half = labelWidth(n) / 2;
  let left = half;
  let right = half;
  if (hasTech(n, "slide_up") || hasTech(n, "slide_down")) left += 16;
  if (hasTech(n, "hammer") || hasTech(n, "pull")) left += 8;
  if (hasTech(n, "vibrato")) right += 22;
  if (isBend(n)) right += BEND_ARROW_PX + Math.max(bendText(n).length * 3.4, hasTech(n, "release") ? 22 : 0);
  return [left, right];
}

export interface TabColumn {
  t: number;
  x: number;
  /** Bordes de lo que ocupan sus notas. */
  left: number;
  right: number;
  notes: NoteEvent[];
}

export interface TabLayout {
  columns: TabColumn[];
  columnOf: Map<string, number>;
  /** Tiempo → x. Pasa exactamente por cada nota y nunca retrocede. */
  xAt: (t: number) => number;
  /** x de cada línea de compás, siempre entre dos notas y nunca encima de una. */
  bars: number[];
}

/** `barTimes` en el mismo reloj que las notas; `pxs` = píxeles por segundo cuando sobra lugar. */
export function layoutTab(notes: NoteEvent[], barTimes: number[], pxs: number, gapScale = 1): TabLayout {
  const columns: TabColumn[] = [];
  const columnOf = new Map<string, number>();
  let rows = new Set<number | string>();
  for (const n of [...notes].sort((a, b) => a.t - b.t)) {
    const row = isUnassigned(n) ? "?" : n.string!;
    let c = columns[columns.length - 1];
    if (!c || n.t - c.t >= CHORD_S || rows.has(row)) {
      c = { t: Math.max(n.t, c ? c.t + 0.001 : -Infinity), x: 0, left: 0, right: 0, notes: [] };
      columns.push(c);
      rows = new Set();
    }
    rows.add(row);
    c.notes.push(n);
    const [l, r] = extents(n);
    c.left = Math.max(c.left, l);
    c.right = Math.max(c.right, r);
    columnOf.set(n.id, columns.length - 1);
  }

  // Columna que sigue a cada compás. El primer tiempo tocado un pelo antes va después de la línea.
  const nextCol = barTimes.map((b) => {
    let lo = 0;
    let hi = columns.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (columns[mid].t >= b - 0.06) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  });
  const barsBefore = new Array(columns.length + 1).fill(0);
  for (const i of nextCol) barsBefore[i]++;

  columns.forEach((c, i) => {
    const p = columns[i - 1];
    // Aquí left/right todavía son anchos; se pasan a posiciones cuando x está fijada.
    c.x = p ? p.x + Math.max((c.t - p.t) * pxs, p.right - p.x + GAP_PX * gapScale + barsBefore[i] * BAR_PX + c.left) : c.t * pxs;
    c.left = c.x - c.left;
    c.right = c.x + c.right;
  });

  const xAt = smoothMap(columns, pxs);
  const bars = barTimes.map((b, k) => {
    const prev = columns[nextCol[k] - 1];
    const next = columns[nextCol[k]];
    let x = xAt(b);
    if (prev) x = Math.max(x, prev.right + 8);
    if (next) x = Math.min(x, next.left - 10);
    return x;
  });
  return { columns, columnOf, xAt, bars };
}

/** Interpolación cúbica monótona (Fritsch–Carlson): con tramos rectos el desplazamiento daría un tirón en cada nota. */
function smoothMap(cols: TabColumn[], pxs: number): (t: number) => number {
  const n = cols.length;
  if (!n) return (t) => t * pxs;
  const slope: number[] = [];
  for (let i = 0; i < n - 1; i++) slope.push((cols[i + 1].x - cols[i].x) / (cols[i + 1].t - cols[i].t));
  const m = cols.map((_, i) => {
    if (i === 0 || i === n - 1) return pxs;
    const h0 = cols[i].t - cols[i - 1].t;
    const h1 = cols[i + 1].t - cols[i].t;
    const w0 = 2 * h1 + h0;
    const w1 = h1 + 2 * h0;
    return (w0 + w1) / (w0 / slope[i - 1] + w1 / slope[i]);
  });
  return (t) => {
    if (t <= cols[0].t) return cols[0].x + (t - cols[0].t) * pxs;
    if (t >= cols[n - 1].t) return cols[n - 1].x + (t - cols[n - 1].t) * pxs;
    let lo = 0;
    let hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (cols[mid].t <= t) lo = mid;
      else hi = mid;
    }
    const h = cols[hi].t - cols[lo].t;
    const s = (t - cols[lo].t) / h;
    const s2 = s * s;
    const s3 = s2 * s;
    return (
      (2 * s3 - 3 * s2 + 1) * cols[lo].x + (s3 - 2 * s2 + s) * h * m[lo] + (3 * s2 - 2 * s3) * cols[hi].x + (s3 - s2) * h * m[hi]
    );
  };
}

/** Línea ondulada del vibrato entre dos x. */
export function wavePath(x1: number, x2: number, y: number): string {
  const n = Math.max(2, Math.round((x2 - x1) / 5));
  const step = (x2 - x1) / n;
  let d = `M${x1.toFixed(1)} ${y}`;
  for (let i = 0; i < n; i++) d += `q${(step / 2).toFixed(1)} ${i % 2 ? 6 : -6} ${step.toFixed(1)} 0`;
  return d;
}
