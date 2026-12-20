import { describe, expect, it } from "vitest";
import type { NoteEvent, Project } from "../../types";
import * as ops from "../projectOps";
import { candidates } from "../music";
import { apply, cellX, fromCalibration, homography4, stringY } from "../neck";
import { fretX } from "../fretboard";

function note(id: string, t: number, midi: number, string: number, fret: number): NoteEvent {
  return { id, t, dur: 0.25, midi, velocity: 0.8, confidence: 0.9, pitchCurve: [], techniques: [], string, fret,
    fingeringConfidence: 0.5, alternatives: [], provenance: "audio", edited: false };
}

function project(): Project {
  const notes = [note("a", 1, 69, 1, 5), note("b", 1.3, 72, 1, 8), note("c", 3, 64, 2, 5), note("d", 3.3, 67, 2, 8)];
  return {
    schemaVersion: 1, engineVersion: "t", id: "p_000000000000", title: "t", createdAt: "", updatedAt: "",
    media: { id: "0", fileName: "x", sha256: "0", durationSec: 5, hasAudio: true, hasVideo: false },
    settings: { tuning: [40, 45, 50, 55, 59, 64], capo: 0, frets: 24, mode: "solo", trimStart: 0, trimEnd: null, leftHanded: false, tabOffsetMs: 0 },
    timing: { bpm: 100, beatsPerBar: 4, beatUnit: 4, firstBeatSec: 1, beats: [], confidence: 1, source: "estimated" },
    key: null,
    versions: { v: { id: "v", label: "Audio", source: "audio", createdAt: "", notes, phrases: [
      { id: "f1", start: 1, end: 1.55, noteIds: ["a", "b"], title: "", key: null, scale: null, tonic: null, scaleSteps: null, keyConfidence: 0, techniques: [], hint: "", estimated: true },
      { id: "f2", start: 3, end: 3.55, noteIds: ["c", "d"], title: "", key: null, scale: null, tonic: null, scaleSteps: null, keyConfidence: 0, techniques: [], hint: "", estimated: true },
    ] } },
    activeVersion: "v",
  };
}

describe("edición del proyecto", () => {
  it("cambiar la digitación conserva la altura y guarda el original", () => {
    const p = ops.setPosition(project(), "a", 2, 10);
    const n = ops.activeVersion(p).notes.find((x) => x.id === "a")!;
    expect(n.midi).toBe(69);
    expect(n.edited).toBe(true);
    expect(n.original).toMatchObject({ string: 1, fret: 5 });
  });
  it("cambiar la altura elige una posición cercana en la misma cuerda", () => {
    const p = ops.setPitch(project(), "a", 70);
    const n = ops.activeVersion(p).notes.find((x) => x.id === "a")!;
    expect([n.string, n.fret]).toEqual([1, 6]);
  });
  it("añadir, mover y eliminar notas actualiza las frases", () => {
    const r = ops.addNote(project(), 1.45, 1, 7);
    let v = ops.activeVersion(r.project);
    expect(v.phrases[0].noteIds).toContain(r.id);
    const moved = ops.moveNote(r.project, "a", 0.01);
    expect(ops.activeVersion(moved).notes.find((n) => n.id === "a")!.t).toBeCloseTo(1.01, 4);
    const del = ops.deleteNote(r.project, r.id);
    v = ops.activeVersion(del);
    expect(v.notes.find((n) => n.id === r.id)).toBeUndefined();
    expect(v.phrases[0].noteIds).not.toContain(r.id);
  });
  it("dividir y unir frases", () => {
    const s = ops.splitPhrase(project(), 1.2);
    expect(ops.activeVersion(s).phrases).toHaveLength(3);
    const m = ops.mergeWithNext(s, ops.activeVersion(s).phrases[0].id);
    expect(ops.activeVersion(m).phrases).toHaveLength(2);
    expect(ops.activeVersion(m).phrases[0].noteIds).toEqual(["a", "b"]);
  });
  it("recalcular una frase conserva las notas editadas", () => {
    const edited = ops.setPosition(project(), "c", 3, 9);
    const fresh = [note("x", 3.01, 64, 2, 5), note("y", 3.4, 69, 1, 5)];
    const r = ops.replacePhraseNotes(edited, "f2", fresh);
    const v = ops.activeVersion(r);
    expect(v.notes.find((n) => n.id === "c")!.fret).toBe(9);
    expect(v.notes.find((n) => n.id === "x")).toBeUndefined(); // duplicado de la editada
    expect(v.notes.find((n) => n.id === "y")).toBeDefined();
    expect(v.notes.find((n) => n.id === "d")).toBeUndefined();
  });
  it("compara versiones y detecta diferencias de digitación", () => {
    const p = ops.duplicateVersion(project(), "copia");
    const p2 = ops.setPosition(p, "a", 2, 10);
    const d = ops.diffVersions(ops.activeVersion(p2), p2.versions.v);
    expect(d.fingering).toHaveLength(1);
    expect(d.onlyA).toHaveLength(0);
  });
  it("candidatos respetan la cejilla y el rango", () => {
    const s = { ...project().settings, capo: 2 };
    expect(candidates(s, 40)).toEqual([]);
    expect(candidates(s, 42)).toEqual([{ string: 6, fret: 0 }]);
  });
});

describe("geometría", () => {
  it("la homografía lleva las esquinas a los puntos dados", () => {
    const H = homography4(
      [
        [0, 0],
        [1, 0],
        [0, 1],
        [1, 1],
      ],
      [
        [0.1, 0.2],
        [0.6, 0.25],
        [0.12, 0.5],
        [0.58, 0.45],
      ],
    )!;
    expect(apply(H, 0, 0)[0]).toBeCloseTo(0.1, 6);
    expect(apply(H, 1, 1)[1]).toBeCloseTo(0.45, 6);
  });
  it("la calibración de 4 puntos coloca cejuela y traste 12 en su sitio (mismo modelo que el motor)", () => {
    const cal = { nutHigh: [0.1, 0.6], nutLow: [0.1, 0.4], f12High: [0.7, 0.62], f12Low: [0.7, 0.36] } as const;
    const H = fromCalibration(cal as any, 6)!;
    const p = apply(H, 0.5, stringY(6, 0.5, 6));
    expect(p[0]).toBeCloseTo(0.7, 6);
    expect(p[1]).toBeCloseTo(0.36, 6);
    // La casilla del traste 5 queda entre la cejuela y el traste 12
    const q = apply(H, cellX(5), stringY(3, cellX(5), 6));
    expect(q[0]).toBeGreaterThan(0.1);
    expect(q[0]).toBeLessThan(0.7);
  });
  it("los trastes avanzan de forma monótona", () => {
    let prev = -1;
    for (let f = 0; f <= 24; f++) {
      const x = fretX(f, 24, 0, 1000);
      expect(x).toBeGreaterThan(prev);
      prev = x;
    }
    expect(fretX(24, 24, 0, 1000)).toBeCloseTo(1000, 6);
  });
});

import { guessScale } from "../music";

describe("escala por tramos", () => {
  const mk = (ms: number[]) => ms.map((m, i) => note(`s${i}`, i * 0.3, m, 1, 0));
  it("no inventa escala con menos de 3 alturas", () => {
    expect(guessScale(mk([69, 72]), 9)).toBeNull();
  });
  it("pentatónica menor de La con las notas típicas", () => {
    const g = guessScale(mk([69, 72, 64, 67, 60, 62, 55, 57]), 9)!;
    expect(g.tonic).toBe(9);
    expect(g.scale).toBe("pentatónica menor");
  });
  it("cambia cuando la frase pasa a otra escala", () => {
    const g = guessScale(mk([69, 72, 64, 67, 60, 62, 62, 66, 69, 71, 74, 78, 76, 74]), null, 8)!;
    expect(g.tonic).toBe(2); // Re mayor/pentatónica mayor tras las últimas notas
  });
});

describe("añadir notas sin apilar en la misma cuerda", () => {
  it("usa otra cuerda o rechaza", () => {
    let p = project();
    const ids: string[] = [];
    for (let i = 0; i < 8; i++) {
      const r = ops.addNote(p, 2.0, 1, 5);
      if (r.id) ids.push(r.id);
      p = r.project;
    }
    const at = ops.activeVersion(p).notes.filter((n) => Math.abs(n.t - 2.0) < 0.01);
    expect(new Set(at.map((n) => n.string)).size).toBe(at.length);
    expect(at.length).toBeLessThanOrEqual(6);
  });
  it("la altura se limita al rango MIDI", () => {
    let p = project();
    for (let i = 0; i < 80; i++) p = ops.setPitch(p, "a", ops.activeVersion(p).notes.find((n) => n.id === "a")!.midi + 1);
    expect(ops.activeVersion(p).notes.find((n) => n.id === "a")!.midi).toBe(127);
  });
});
