import { describe, expect, it } from "vitest";
import type { Timing } from "../../types";
import { beatGrid, retime } from "../beats";

const timing = (beats: number[], bpm: number, firstBeatSec: number, source: Timing["source"] = "estimated"): Timing => ({
  bpm, beatsPerBar: 4, beatUnit: 4, firstBeatSec, beats, confidence: 0.5, source,
});
/** Tempo de una toma en vivo: 40 pulsos que pasan de 100 a 110 BPM. */
const live: number[] = [];
for (let i = 0, t = 0.5; i < 40; i++, t += 60 / (100 + (10 * i) / 39)) live.push(+t.toFixed(4));

describe("cuadrícula de pulsos", () => {
  it("sigue los pulsos detectados cuando el tempo se mueve", () => {
    const g = beatGrid(timing(live, 105, live[0]));
    live.forEach((t, k) => {
      expect(g.at(k)).toBeCloseTo(t, 6);
      expect(g.pos(t)).toBeCloseTo(k, 6);
    });
    expect(g.at(-2)).toBeCloseTo(live[0] - 120 / 105, 6);
    expect(g.pos(g.at(45.5))).toBeCloseTo(45.5, 6);
  });
  it("la primera nota cae en el compás 1 aunque no esté justo en un pulso", () => {
    expect(beatGrid(timing(live, 105, live[3] + 0.25)).at(0)).toBeCloseTo(live[3], 6);
    expect(beatGrid(timing(live, 105, live[3] - 0.03)).at(0)).toBeCloseTo(live[3], 6);
  });
  it("un primer pulso marcado a mano entre dos pulsos mueve toda la cuadrícula", () => {
    const g = beatGrid(timing(live, 105, live[3] + 0.25, "user"));
    expect(g.at(0)).toBeCloseTo(live[3] + 0.25, 6);
    expect(g.at(10)).toBeCloseTo(live[13] + 0.25, 6);
    const late = beatGrid(timing(live, 105, live[4] - 0.2, "user"));
    expect(late.at(0)).toBeCloseTo(live[4] - 0.2, 6);
  });
  it("sin pulsos, o con un BPM que ya no es el suyo, usa el BPM", () => {
    expect(beatGrid(timing([], 120, 1)).at(3)).toBeCloseTo(2.5, 6);
    expect(beatGrid(timing(live, 160, 1, "user")).at(8)).toBeCloseTo(4, 6);
  });
});

describe("correcciones a mano", () => {
  const tm = timing(live, 105, live[4]);
  it("×2 y ÷2 conservan los pulsos detectados y el primer pulso", () => {
    const x2 = beatGrid(retime(tm, { bpm: 210 }));
    expect(x2.at(0)).toBeCloseTo(live[4], 3);
    expect(x2.at(20)).toBeCloseTo(live[14], 3);
    const half = beatGrid(retime(tm, { bpm: 52.5 }));
    expect(half.at(0)).toBeCloseTo(live[4], 3);
    expect(half.at(10)).toBeCloseTo(live[24], 3);
  });
  it("cambiar el compás no mueve los pulsos y un BPM escrito a mano es un tempo fijo", () => {
    expect(beatGrid(retime(timing(live, 105, live[4] + 0.25), { beatsPerBar: 3 })).at(5)).toBeCloseTo(live[9], 3);
    const fixed = beatGrid(retime(tm, { bpm: 100 }));
    expect(fixed.at(10) - fixed.at(0)).toBeCloseTo(6, 6);
  });
});
