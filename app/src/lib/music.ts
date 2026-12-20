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

/** ¿Hay otra nota atacada a la vez (±35 ms) en esa cuerda? Dos notas simultáneas no caben en una cuerda. */
export function stringBusy(notes: NoteEvent[], t: number, string: number, exceptId?: string): boolean {
  return notes.some((n) => n.id !== exceptId && n.string === string && Math.abs(n.t - t) < 0.035);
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

export const SCALES: Record<string, number[]> = {
  "pentatónica menor": [0, 3, 5, 7, 10],
  "pentatónica mayor": [0, 2, 4, 7, 9],
  blues: [0, 3, 5, 6, 7, 10],
  "menor natural": [0, 2, 3, 5, 7, 8, 10],
  mayor: [0, 2, 4, 5, 7, 9, 11],
  dórica: [0, 2, 3, 5, 7, 9, 10],
  mixolidia: [0, 2, 4, 5, 7, 9, 10],
  "menor armónica": [0, 2, 3, 5, 7, 8, 11],
};

export interface ScaleGuess {
  tonic: number;
  scale: string;
  steps: number[];
  coverage: number; // fracción (ponderada por duración) de lo escuchado que cae en la escala
  heard: number; // notas usadas
  confidence: number;
}

/** Escala más probable para las notas ya escuchadas de la frase (ventana de las últimas `window`).
 * Puntúa cobertura ponderada por duración, penaliza escalas con más notas (prefiere la explicación
 * más simple) y favorece la tónica estimada para la frase y la nota más larga/última.
 * Devuelve null si aún no hay al menos 3 alturas distintas: no se inventa una escala. */
export function guessScale(heard: NoteEvent[], priorTonic: number | null, window = 10): ScaleGuess | null {
  const recent = heard.slice(-window);
  const pcs = new Set(recent.map((n) => ((n.midi % 12) + 12) % 12));
  if (pcs.size < 3) return null;
  const w = new Array(12).fill(0);
  for (const n of recent) w[((n.midi % 12) + 12) % 12] += Math.min(1.5, n.dur) + 0.15;
  const total = w.reduce((a, b) => a + b, 0);
  const longest = recent.reduce((a, b) => (b.dur > a.dur ? b : a));
  const last = recent[recent.length - 1];
  let best: ScaleGuess | null = null;
  let bestScore = -Infinity;
  let second = -Infinity;
  for (let tonic = 0; tonic < 12; tonic++) {
    for (const [name, steps] of Object.entries(SCALES)) {
      const set = new Set(steps.map((s) => (tonic + s) % 12));
      let cov = 0;
      for (let pc = 0; pc < 12; pc++) if (set.has(pc)) cov += w[pc];
      cov /= total;
      let score = cov - 0.025 * steps.length;
      if (priorTonic != null && tonic === priorTonic) score += 0.08;
      if (longest.midi % 12 === tonic) score += 0.04;
      if (last.midi % 12 === tonic) score += 0.02;
      if (!pcs.has(tonic)) score -= 0.06;
      if (score > bestScore) {
        second = bestScore;
        bestScore = score;
        best = { tonic, scale: name, steps, coverage: cov, heard: recent.length, confidence: 0 };
      } else if (score > second) second = score;
    }
  }
  if (best) best.confidence = Math.max(0, Math.min(1, (bestScore - second) * 6 + (best.coverage - 0.7)));
  return best;
}
