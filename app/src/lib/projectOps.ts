// Operaciones puras de edición sobre el proyecto. Cada una devuelve un proyecto nuevo
// (inmutable) para que deshacer/rehacer sea un simple cambio de referencia.
import type { NoteEvent, Phrase, Project, Technique, TechniqueType, Version } from "../types";
import { candidates, midiAt, stringBusy } from "./music";

export function activeVersion(p: Project): Version {
  return p.versions[p.activeVersion];
}

function withVersion(p: Project, fn: (v: Version) => Version): Project {
  const v = activeVersion(p);
  return { ...p, versions: { ...p.versions, [v.id]: fn(v) } };
}

let counter = 0;
export function newId(prefix: string): string {
  counter += 1;
  return `${prefix}_u${Date.now().toString(36)}${counter.toString(36)}${Math.random().toString(36).slice(2, 5)}`;
}

function markEdited(n: NoteEvent): NoteEvent {
  if (n.edited && n.original) return { ...n, provenance: "user" };
  return {
    ...n,
    edited: true,
    provenance: "user",
    original: n.original ?? { t: n.t, dur: n.dur, midi: n.midi, string: n.string, fret: n.fret },
  };
}

function sortNotes(notes: NoteEvent[]): NoteEvent[] {
  return [...notes].sort((a, b) => a.t - b.t || a.midi - b.midi);
}

/** Recalcula inicio y fin de cada frase a partir de sus notas. */
function refreshPhrases(phrases: Phrase[], notes: NoteEvent[]): Phrase[] {
  const byId = new Map(notes.map((n) => [n.id, n]));
  return phrases
    .map((ph) => {
      const ns = ph.noteIds.map((id) => byId.get(id)).filter(Boolean) as NoteEvent[];
      if (!ns.length) return { ...ph, noteIds: [] };
      ns.sort((a, b) => a.t - b.t);
      return {
        ...ph,
        noteIds: ns.map((n) => n.id),
        start: Math.min(...ns.map((n) => n.t)),
        end: Math.max(...ns.map((n) => n.t + n.dur)),
      };
    })
    .filter((ph) => ph.noteIds.length > 0)
    .sort((a, b) => a.start - b.start);
}

export function updateNote(p: Project, id: string, patch: Partial<NoteEvent>): Project {
  return withVersion(p, (v) => {
    const notes = sortNotes(v.notes.map((n) => (n.id === id ? { ...markEdited(n), ...patch } : n)));
    return { ...v, notes, phrases: refreshPhrases(v.phrases, notes) };
  });
}

/** Cambia la digitación manteniendo la altura. */
export function setPosition(p: Project, id: string, string: number, fret: number): Project {
  const midi = midiAt(p.settings, string, fret);
  return updateNote(p, id, { string, fret, midi, fingeringConfidence: 1, outOfRange: false });
}

/** Cambia la altura y elige la posición más cercana a la actual. */
export function setPitch(p: Project, id: string, midi: number): Project {
  const n = activeVersion(p).notes.find((x) => x.id === id);
  if (!n) return p;
  midi = Math.max(0, Math.min(127, Math.round(midi)));
  if (midi === n.midi) return p;
  const others = activeVersion(p).notes;
  const cands = candidates(p.settings, midi).filter((c) => !stringBusy(others, n.t, c.string, n.id));
  if (!cands.length) return updateNote(p, id, { midi, string: null, fret: null, outOfRange: true, alternatives: [] });
  const curFret = n.fret ?? 5;
  const best = [...cands].sort(
    (a, b) => (a.string === n.string ? -1 : 0) - (b.string === n.string ? -1 : 0) || Math.abs(a.fret - curFret) - Math.abs(b.fret - curFret),
  )[0];
  return updateNote(p, id, {
    midi,
    string: best.string,
    fret: best.fret,
    outOfRange: false,
    alternatives: cands.filter((c) => c.string !== best.string),
  });
}

export function toggleTechnique(p: Project, id: string, type: TechniqueType): Project {
  const n = activeVersion(p).notes.find((x) => x.id === id);
  if (!n) return p;
  const has = n.techniques.some((t) => t.type === type);
  const techniques: Technique[] = has
    ? n.techniques.filter((t) => t.type !== type)
    : [...n.techniques, { type, confidence: 1, estimated: false, ...(type === "bend" ? { cents: 200 } : {}) }];
  return updateNote(p, id, { techniques });
}

export function deleteNote(p: Project, id: string): Project {
  return withVersion(p, (v) => {
    const notes = v.notes.filter((n) => n.id !== id);
    return {
      ...v,
      notes,
      phrases: refreshPhrases(
        v.phrases.map((ph) => ({ ...ph, noteIds: ph.noteIds.filter((x) => x !== id) })),
        notes,
      ),
    };
  });
}

/** Añade una nota. Si la cuerda pedida ya tiene una nota atacada a la vez, usa otra cuerda libre
 * con la misma altura; si no hay ninguna, no añade nada (id vacío). */
export function addNote(p: Project, t: number, string: number, fret: number, dur = 0.25): { project: Project; id: string } {
  const midi = midiAt(p.settings, string, fret);
  const existing = activeVersion(p).notes;
  if (stringBusy(existing, t, string)) {
    const alt = candidates(p.settings, midi).find((c) => !stringBusy(existing, t, c.string));
    if (!alt) return { project: p, id: "" };
    string = alt.string;
    fret = alt.fret;
  }
  const id = newId("n");
  const note: NoteEvent = {
    id,
    t,
    dur,
    midi,
    velocity: 0.8,
    confidence: 1,
    pitchCurve: [],
    techniques: [],
    string,
    fret,
    fingeringConfidence: 1,
    alternatives: [],
    provenance: "user",
    edited: true,
  };
  const project = withVersion(p, (v) => {
    const notes = sortNotes([...v.notes, note]);
    let phrases = v.phrases.map((ph) => ({ ...ph }));
    let target = phrases.find((ph) => t >= ph.start - 0.3 && t <= ph.end + 0.3);
    if (!target) {
      target = {
        id: newId("f"),
        start: t,
        end: t + dur,
        noteIds: [],
        title: "Frase añadida a mano",
        key: null,
        scale: null,
        tonic: null,
        scaleSteps: null,
        keyConfidence: 0,
        techniques: [],
        hint: "Frase creada manualmente.",
        estimated: false,
      };
      phrases.push(target);
    }
    target.noteIds = [...target.noteIds, id];
    phrases = refreshPhrases(phrases, notes);
    return { ...v, notes, phrases };
  });
  return { project, id };
}

/** Mueve una nota en el tiempo (segundos). */
export function moveNote(p: Project, id: string, dt: number): Project {
  const n = activeVersion(p).notes.find((x) => x.id === id);
  if (!n) return p;
  return updateNote(p, id, { t: Math.max(0, +(n.t + dt).toFixed(4)) });
}

export function restoreNote(p: Project, id: string): Project {
  const n = activeVersion(p).notes.find((x) => x.id === id);
  if (!n?.original) return p;
  return withVersion(p, (v) => {
    const notes = sortNotes(
      v.notes.map((x) =>
        x.id === id ? { ...x, ...(n.original as object), edited: false, provenance: "audio" as const, original: undefined } : x,
      ),
    );
    return { ...v, notes, phrases: refreshPhrases(v.phrases, notes) };
  });
}

/** Divide la frase que contiene t en dos (antes y después de t). */
export function splitPhrase(p: Project, t: number): Project {
  return withVersion(p, (v) => {
    const byId = new Map(v.notes.map((n) => [n.id, n]));
    const idx = v.phrases.findIndex((ph) => t > ph.start && t < ph.end);
    if (idx < 0) return v;
    const ph = v.phrases[idx];
    const a = ph.noteIds.filter((id) => (byId.get(id)?.t ?? 0) < t);
    const b = ph.noteIds.filter((id) => (byId.get(id)?.t ?? 0) >= t);
    if (!a.length || !b.length) return v;
    const phrases = [...v.phrases];
    phrases.splice(idx, 1, { ...ph, noteIds: a }, { ...ph, id: newId("f"), noteIds: b, title: ph.title + " (2.ª parte)" });
    return { ...v, phrases: refreshPhrases(phrases, v.notes) };
  });
}

export function mergeWithNext(p: Project, phraseId: string): Project {
  return withVersion(p, (v) => {
    const idx = v.phrases.findIndex((ph) => ph.id === phraseId);
    if (idx < 0 || idx >= v.phrases.length - 1) return v;
    const a = v.phrases[idx];
    const b = v.phrases[idx + 1];
    const merged: Phrase = {
      ...a,
      noteIds: [...a.noteIds, ...b.noteIds],
      techniques: Array.from(new Set([...a.techniques, ...b.techniques])),
    };
    const phrases = [...v.phrases];
    phrases.splice(idx, 2, merged);
    return { ...v, phrases: refreshPhrases(phrases, v.notes) };
  });
}

/** Sustituye las notas NO editadas de una frase por un nuevo análisis, conservando las ediciones. */
export function replacePhraseNotes(p: Project, phraseId: string, fresh: NoteEvent[]): Project {
  return withVersion(p, (v) => {
    const ph = v.phrases.find((x) => x.id === phraseId);
    if (!ph) return v;
    const inPhrase = new Set(ph.noteIds);
    const kept = v.notes.filter((n) => !inPhrase.has(n.id) || n.edited);
    const keptEdited = v.notes.filter((n) => inPhrase.has(n.id) && n.edited);
    const existing = new Set(kept.map((n) => n.id));
    const added = fresh
      .filter((n) => !keptEdited.some((e) => Math.abs(e.t - n.t) < 0.05 && e.midi === n.midi))
      .map((n) => (existing.has(n.id) ? { ...n, id: newId("n") } : n));
    const notes = sortNotes([...kept, ...added]);
    const phrases = v.phrases.map((x) =>
      x.id === phraseId ? { ...x, noteIds: [...keptEdited.map((n) => n.id), ...added.map((n) => n.id)] } : x,
    );
    return { ...v, notes, phrases: refreshPhrases(phrases, notes) };
  });
}

export function duplicateVersion(p: Project, label: string): Project {
  const v = activeVersion(p);
  const id = newId("v");
  return {
    ...p,
    versions: { ...p.versions, [id]: { ...structuredClone(v), id, label, source: "user", createdAt: new Date().toISOString() } },
    activeVersion: id,
  };
}

export interface VersionDiff {
  onlyA: NoteEvent[];
  onlyB: NoteEvent[];
  fingering: { a: NoteEvent; b: NoteEvent }[];
}

/** Compara dos versiones: notas nuevas/eliminadas (±50 ms y misma altura) y cambios de digitación. */
export function diffVersions(a: Version, b: Version): VersionDiff {
  const usedB = new Set<string>();
  const onlyA: NoteEvent[] = [];
  const fingering: { a: NoteEvent; b: NoteEvent }[] = [];
  for (const na of a.notes) {
    const nb = b.notes.find((x) => !usedB.has(x.id) && x.midi === na.midi && Math.abs(x.t - na.t) <= 0.05);
    if (!nb) {
      onlyA.push(na);
      continue;
    }
    usedB.add(nb.id);
    if (nb.string !== na.string || nb.fret !== na.fret) fingering.push({ a: na, b: nb });
  }
  return { onlyA, onlyB: b.notes.filter((x) => !usedB.has(x.id)), fingering };
}
