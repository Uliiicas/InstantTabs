import { describe, expect, it } from "vitest";
import type { NoteEvent, Technique } from "../../types";
import { bendText, isBend, layoutTab } from "../tabLayout";

let id = 0;
const note = (t: number, string: number | null = 1, fret = 12, types: Partial<Technique>[] = [], dur = 0.1): NoteEvent => ({
  id: `n${id++}`, t, dur, midi: 60, velocity: 1, confidence: 0.9, pitchCurve: [], string, fret: string == null ? null : fret,
  techniques: types.map((x) => ({ confidence: 1, estimated: true, ...x }) as Technique),
  fingeringConfidence: 1, alternatives: [], provenance: "audio", edited: false,
});

/** Solo rápido de 2000 notas con tiempos irregulares, bends y acordes. */
function solo(): NoteEvent[] {
  const out: NoteEvent[] = [];
  let t = 3;
  for (let i = 0; i < 2000; i++) {
    out.push(note(t, 1 + (i % 6), i % 23, i % 9 === 0 ? [{ type: "bend", cents: 200 }] : i % 7 === 0 ? [{ type: "slide_up" }] : []));
    t += i % 11 === 0 ? 0.01 : 0.05 + ((i * 37) % 10) / 100;
  }
  return out;
}

describe("espaciado de la tablatura", () => {
  const notes = solo();
  const bars = Array.from({ length: 300 }, (_, k) => 1 + k * 0.7);

  it("ninguna nota pisa a la siguiente, ni con poco zoom", () => {
    for (const zoom of [0.5, 1, 3]) {
      const { columns } = layoutTab(notes, bars, 170 * zoom, zoom);
      for (let i = 1; i < columns.length; i++) expect(columns[i].left - columns[i - 1].right).toBeGreaterThanOrEqual(10);
    }
  });

  it("el cursor pasa por cada nota en su momento y nunca retrocede", () => {
    const { columns, xAt } = layoutTab(notes, bars, 170);
    for (const c of columns) expect(xAt(c.t)).toBeCloseTo(c.x, 6);
    let last = -Infinity;
    for (let t = 0; t < columns[columns.length - 1].t + 2; t += 0.005) {
      expect(xAt(t)).toBeGreaterThan(last);
      last = xAt(t);
    }
  });

  it("las líneas de compás caen entre notas, no encima", () => {
    const { columns, bars: xs } = layoutTab(notes, bars, 170);
    for (const x of xs) expect(columns.some((c) => x > c.left - 1 && x < c.right + 1)).toBe(false);
  });

  it("un acorde rasgueado comparte columna y las notas lentas conservan su proporción", () => {
    const chord = [note(1, 6), note(1.01, 5), note(1.02, 4)];
    const { columns } = layoutTab([...chord, note(2, 1), note(4, 1)], [], 170);
    expect(columns.map((c) => c.notes.length)).toEqual([3, 1, 1]);
    expect(columns[2].x - columns[1].x).toBeCloseTo(2 * (columns[1].x - columns[0].x), 6);
  });

  it("sin notas no falla", () => {
    expect(layoutTab([], [0, 1], 100).bars).toEqual([0, 100]);
  });
});

describe("bends", () => {
  it("dice cuánto sube en tonos", () => {
    const b = (cents?: number) => bendText(note(0, 1, 5, [{ type: "bend", cents }]));
    expect([b(50), b(100), b(200), b(300), b(400), b()]).toEqual(["¼ tono", "½ tono", "1 tono", "1½ tonos", "2 tonos", "1 tono"]);
  });
  it("solo bend y release cuentan como bend", () => {
    expect(isBend(note(0, 1, 5, [{ type: "release" }]))).toBe(true);
    expect(isBend(note(0, 1, 5, [{ type: "vibrato" }, { type: "slide_up" }]))).toBe(false);
  });
});
