import { describe, expect, it } from "vitest";
import type { NoteEvent, Technique } from "../../types";
import { bendCentsAt, bendLabel, bendPx, dipAt, fretAt, legatoSource, pullAt, slideFrom, stringPulls, techniqueText } from "../techniques";

const note = (techniques: Technique[], pitchCurve: [number, number][] = [], dur = 1) => ({ dur, techniques, pitchCurve }) as unknown as NoteEvent;
const bend = (cents: number): Technique => ({ type: "bend", cents, confidence: 1, estimated: false });

describe("bends en el mástil", () => {
  it("sin bend la cuerda no se mueve aunque la curva oscile", () => {
    expect(bendCentsAt(note([], [[0, 0], [0.1, 80]]), 0.1)).toBe(0);
  });

  it("sigue la curva medida: sube y vuelve a bajar", () => {
    const n = note([bend(200)], [[0, 0], [0.2, 100], [0.4, 200], [0.6, 200], [0.8, 0]]);
    expect([0, 0.2, 0.4, 0.8].map((t) => bendCentsAt(n, t))).toEqual([0, 100, 200, 0]);
  });

  it("un bend añadido a mano (curva plana) sube hasta su valor y con release vuelve", () => {
    const flat: [number, number][] = [[0, 0], [0.5, 0]];
    expect(bendCentsAt(note([bend(200)], flat), 0)).toBe(0);
    expect(bendCentsAt(note([bend(200)], flat), 0.5)).toBe(200);
    expect(bendCentsAt(note([bend(200), { type: "release", confidence: 1, estimated: false }], flat), 1)).toBe(0);
  });

  it("a más semitonos, más baja la cuerda", () => {
    expect(bendPx(100)).toBeGreaterThan(0);
    expect(bendPx(200)).toBeGreaterThan(bendPx(100));
    expect(bendPx(300)).toBeGreaterThan(bendPx(200));
  });

  it("la cuerda estirada empuja a la de abajo y no a la de arriba", () => {
    const p = stringPulls([{ string: 3, x: 50, dy: 30 }], 6, 30);
    expect(p[1]).toBeNull();
    expect(p[2]).toEqual({ x: 50, dy: 30 });
    expect(p[3]!.dy).toBeGreaterThan(0);
    expect(p[4]).toBeNull();
    expect(pullAt(p[2], 25, 0, 100)).toBe(15);
    expect(pullAt(p[2], 0, 0, 100)).toBe(0);
  });

  it("nombra la cantidad en tonos", () => {
    expect([50, 100, 150, 200, 300, 400].map(bendLabel)).toEqual(["¼ tono", "½ tono", "¾ tono", "1 tono", "1½ tonos", "2 tonos"]);
  });
});

const full = (o: Partial<NoteEvent>) => ({ id: "x", t: 0, dur: 1, midi: 64, string: 2, fret: 5, techniques: [], pitchCurve: [], ...o }) as unknown as NoteEvent;
const tech = (type: Technique["type"], o: Partial<Technique> = {}): Technique => ({ type, confidence: 1, estimated: false, ...o });

describe("las demás técnicas en el mástil", () => {
  it("el vibrato mueve la cuerda con el ritmo medido", () => {
    const n = full({ techniques: [tech("vibrato", { rateHz: 5 })] });
    const dips = Array.from({ length: 80 }, (_, i) => dipAt(n, 0.2 + i / 100));
    expect(Math.min(...dips)).toBeLessThan(0.5);
    expect(Math.max(...dips)).toBeGreaterThan(9);
    const peaks = dips.filter((d, i) => i > 0 && i < 79 && d > dips[i - 1] && d >= dips[i + 1]).length;
    expect(peaks).toBe(4); // 5 Hz durante 0,8 s
  });

  it("una cuerda al aire no se estira", () => {
    expect(dipAt(full({ fret: 0, techniques: [tech("vibrato"), tech("bend", { cents: 200 })] }), 0.5)).toBe(0);
  });

  it("el slide sale del traste medido y llega al de la nota", () => {
    const n = full({ techniques: [tech("slide_up", { fromMidi: 61 })], pitchCurve: [[0, -300], [0.2, 0]] });
    expect(slideFrom(n)).toBe(2);
    expect(fretAt(n, 0)).toBe(2);
    expect(fretAt(n, 0.1)).toBeCloseTo(3.5);
    expect(fretAt(n, 0.3)).toBe(5);
    expect(slideFrom(full({ techniques: [tech("slide_down")] }))).toBe(7);
    expect(slideFrom(full({}))).toBeNull();
  });

  it("el ligado encuentra su nota de origen en la misma cuerda", () => {
    const a = full({ id: "a", t: 0, dur: 0.3, fret: 5 });
    const other = full({ id: "b", t: 0.1, dur: 0.2, fret: 5, string: 3 });
    const n = full({ id: "c", t: 0.3, fret: 7, techniques: [tech("hammer")] });
    expect(legatoSource(n, [a, other, n])?.id).toBe("a");
    expect(legatoSource({ ...n, t: 2 }, [a, other, n])).toBeNull();
    expect(legatoSource({ ...n, techniques: [] }, [a, n])).toBeNull();
  });

  it("junta los nombres de las técnicas", () => {
    expect(techniqueText(full({ techniques: [tech("bend", { cents: 200 }), tech("vibrato")] }))).toBe("bend 1 tono · vibrato");
  });
});
