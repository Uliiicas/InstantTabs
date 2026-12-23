// Contrato de eventos y proyecto. Fuente de verdad: docs/CONTRATO.md.
// Todos los tiempos están en segundos del medio ORIGINAL (no del recorte).

export type TechniqueType = "bend" | "release" | "vibrato" | "slide_up" | "slide_down" | "hammer" | "pull";

export interface Technique {
  type: TechniqueType;
  confidence: number;
  estimated: boolean;
  cents?: number;
  at?: number;
  rateHz?: number;
  fromMidi?: number;
  into?: boolean;
}

export interface NoteEvent {
  id: string;
  t: number; // inicio expresivo (s, reloj del medio)
  dur: number;
  midi: number;
  velocity: number;
  confidence: number; // confianza de la transcripción (0–1)
  pitchCurve: [number, number][]; // (s desde el inicio, cents)
  techniques: Technique[];
  string: number | null; // 1 = cuerda más aguda
  fret: number | null; // relativo a la cejilla
  fingeringConfidence: number;
  alternatives: { string: number; fret: number }[];
  outOfRange?: boolean;
  stringScores?: { midi: number; log: (number | null)[] }; // lo escuchado: cuánto encaja cada cuerda (1 a 6)
  provenance: "audio" | "audiovisual" | "user";
  edited: boolean;
  original?: Partial<Pick<NoteEvent, "t" | "dur" | "midi" | "string" | "fret">>;
  quant?: { beat: number; beats: number; errorMs: number };
  legatoFrom?: string;
  visual?: VisualEvidence;
}

/** Evidencia visual de una nota (modo audiovisual). */
export interface VisualEvidence {
  status: "seen" | "hidden" | "no_neck";
  t?: number;
  tips?: [number, number][]; // yemas: [traste continuo, cuerda continua]
  best?: { string: number; fret: number };
  agrees?: boolean;
  neckConfidence?: number;
}

export interface VisualTrack {
  fps: number;
  width: number;
  height: number;
  source: "auto" | "manual";
  // H: plano del mástil (ver engine/instanttabs/neck_model.py) → imagen normalizada 0–1
  necks: { t: number; H: number[][]; confidence: number; frets: number; nut: boolean; source: string }[];
  hands: { t: number; tips: [number, number][]; neck: ([number, number] | null)[]; onNeck: boolean }[];
}

export interface Phrase {
  id: string;
  start: number;
  end: number;
  noteIds: string[];
  title: string;
  key: string | null;
  scale: string | null;
  tonic: number | null;
  scaleSteps: number[] | null;
  keyConfidence: number;
  techniques: string[];
  hint: string;
  estimated: boolean;
}

export interface Timing {
  bpm: number;
  beatsPerBar: number;
  beatUnit: number;
  firstBeatSec: number;
  beats: number[];
  confidence: number;
  source: "estimated" | "user";
}

export interface KeyInfo {
  tonic: number;
  tonicName: string;
  mode: string;
  key: string;
  scale: string;
  scaleSteps: number[];
  confidence: number;
}

export interface Version {
  id: string;
  label: string;
  source: "audio" | "audiovisual" | "user";
  createdAt: string;
  engine?: { version: string; model: Record<string, unknown>; seconds: number };
  params?: Record<string, unknown>;
  notes: NoteEvent[];
  phrases: Phrase[];
  warnings?: string[];
  strings?: { thirdString: "lisa" | "entorchada"; stiffness: number[] } | null; // encordado medido en el audio
  timing?: Timing;
  key?: KeyInfo | null;
  basedOn?: string;
  visualSummary?: { notes: number; seen: number; hidden: number; changedVsAudio: number; neck: string; neckConfidence: number };
  visualTrack?: VisualTrack;
}

export interface Settings {
  tuning: number[]; // grave → aguda
  capo: number;
  frets: number;
  mode: "solo" | "band";
  trimStart: number;
  trimEnd: number | null;
  leftHanded: boolean;
  tabOffsetMs: number;
  mirrorVideo?: boolean;
}

export interface MediaRef {
  id: string;
  fileName: string;
  sha256: string;
  durationSec: number;
  hasAudio: boolean;
  hasVideo: boolean;
  width?: number | null;
  height?: number | null;
  fps?: number | null;
  sourceUrl?: string | null;
  missing?: boolean;
}

export interface Calibration {
  // Puntos normalizados (0–1) sobre el video ORIGINAL (sin voltear): cejuela y traste 12, cuerda grave y aguda.
  nutLow: [number, number];
  nutHigh: [number, number];
  f12Low: [number, number];
  f12High: [number, number];
  mirrored: boolean;
}

export interface Project {
  schemaVersion: number;
  engineVersion: string;
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  media: MediaRef;
  settings: Settings;
  timing: Timing;
  key: KeyInfo | null;
  versions: Record<string, Version>;
  activeVersion: string;
  stems?: Record<string, { url: string; offsetSec: number; model: string; label: string }>;
  calibration?: Calibration | null;
}

export interface Job {
  id: string;
  kind: string;
  state: "queued" | "running" | "done" | "error" | "cancelled";
  stage: string;
  progress: number;
  message: string;
  error: { code: string; message: string; detail?: string } | null;
  result: any;
}

export interface Health {
  engineVersion: string;
  home: string;
  checks: Record<string, { ok: boolean; message?: string | null; [k: string]: unknown }>;
}
