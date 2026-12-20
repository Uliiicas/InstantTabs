import type { NoteEvent, Settings } from "../types";

export const NOTE_NAMES = ["Do", "Do♯", "Re", "Mi♭", "Mi", "Fa", "Fa♯", "Sol", "La♭", "La", "Si♭", "Si"];
export const NOTE_EN = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
export const STANDARD_TUNING = [40, 45, 50, 55, 59, 64];

export function noteName(midi: number): string {
  return `${NOTE_EN[((midi % 12) + 12) % 12]}${Math.floor(midi / 12) - 1}`;
}

export function parseNote(s: string): number | null {
  const m = s.trim().match(/^([A-Ga-g])([#b♯♭]?)(-?\d)$/);
  if (!m) return null;
  const base: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
  let pc = base[m[1].toUpperCase()];
  if (m[2] === "#" || m[2] === "♯") pc += 1;
  if (m[2] === "b" || m[2] === "♭") pc -= 1;
  return pc + (parseInt(m[3], 10) + 1) * 12;
}

export const nStrings = (s: Settings) => s.tuning.length;

/** MIDI de la cuerda al aire (1 = más aguda), con cejilla. */
export function openMidi(s: Settings, string: number): number {
  return s.tuning[s.tuning.length - string] + s.capo;
}

export function candidates(s: Settings, midi: number): { string: number; fret: number }[] {
  const out = [];
  for (let st = 1; st <= s.tuning.length; st++) {
    const fret = midi - openMidi(s, st);
    if (fret >= 0 && fret <= s.frets - s.capo) out.push({ string: st, fret });
  }
  return out;
}

export function midiAt(s: Settings, string: number, fret: number): number {
  return openMidi(s, string) + fret;
}

export const TECH_LABEL: Record<string, string> = {
  bend: "bend",
  release: "release",
  vibrato: "vibrato",
  slide_up: "slide ↗",
  slide_down: "slide ↘",
  hammer: "hammer-on",
  pull: "pull-off",
};

export const TECH_SYMBOL: Record<string, string> = {
  bend: "b",
  release: "r",
  vibrato: "~",
  slide_up: "/",
  slide_down: "\\",
  hammer: "h",
  pull: "p",
};

export function formatTime(t: number): string {
  if (!isFinite(t) || t < 0) t = 0;
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}

export function activeAt(notes: NoteEvent[], t: number, offset: number): NoteEvent[] {
  return notes.filter((n) => n.t + offset <= t && t < n.t + offset + Math.max(n.dur, 0.08));
}

export function tuningLabel(tuning: number[]): string {
  return tuning.map(noteName).join(" ");
}
