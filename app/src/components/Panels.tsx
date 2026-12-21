import { useState } from "react";
import { api, ApiError, pollJob } from "../api";
import type { Job, NoteEvent, Phrase, Project, TechniqueType } from "../types";
import * as ops from "../lib/projectOps";
import { candidates, formatTime, noteName, parseNote, stringBusy, TECH_LABEL } from "../lib/music";
import type { Player } from "../lib/player";

type Commit = (fn: (p: Project) => Project) => void;

// ---------------------------------------------------------------- nota seleccionada

export function Inspector({
  project,
  note,
  phrase,
  commit,
  player,
  onSelect,
}: {
  project: Project;
  note: NoteEvent | null;
  phrase: Phrase | null;
  commit: Commit;
  player: Player;
  onSelect: (id: string | null) => void;
}) {
  const s = project.settings;
  const [pitchText, setPitchText] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [thr, setThr] = useState<number>(() => Number(ops.activeVersion(project).params?.onsetThreshold ?? 0.5));
  const offset = s.tabOffsetMs / 1000;

  async function reanalyze() {
    if (!phrase) return;
    setErr(null);
    setBusy("Recalculando frase…");
    try {
      const j = await api.reanalyze(project.id, phrase.id, thr);
      const done: Job = await pollJob(j.id, (u) => setBusy(u.message));
      if (done.state !== "done") throw new ApiError(done.error?.code ?? "x", done.error?.message ?? "No se pudo recalcular.");
      commit((p) => ops.replacePhraseNotes(p, phrase.id, done.result.notes));
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="panel col inspector" data-testid="inspector">
      <h3>Edición</h3>
      {note ? (
        <>
          <div className="row">
            <span className={`badge ${note.edited ? "amber" : "est"}`}>{note.edited ? "Corregida por ti" : "Estimada por el audio"}</span>
            <span className="badge">Confianza {(note.confidence * 100).toFixed(0)} %</span>
            <span className="badge est" title="La cuerda inferida solo por audio no es certeza">
              Cuerda {note.edited ? "confirmada" : `estimada ${(note.fingeringConfidence * 100).toFixed(0)} %`}
            </span>
          </div>
          <div className="grid2">
            <label>Inicio (s)</label>
            <div className="row">
              <input
                type="number"
                step={0.01}
                value={+note.t.toFixed(3)}
                aria-label="Inicio de la nota"
                onChange={(e) => commit((p) => ops.updateNote(p, note.id, { t: Math.max(0, +e.target.value) }))}
              />
              <button onClick={() => commit((p) => ops.moveNote(p, note.id, -0.01))} title="−10 ms (Alt+←)">
                −10 ms
              </button>
              <button onClick={() => commit((p) => ops.moveNote(p, note.id, 0.01))} title="+10 ms (Alt+→)">
                +10 ms
              </button>
              <button onClick={() => commit((p) => ops.updateNote(p, note.id, { t: +(player.time - offset).toFixed(3) }))}>Al cursor</button>
            </div>
            <label>Duración (s)</label>
            <input
              type="number"
              step={0.01}
              min={0.02}
              value={+note.dur.toFixed(3)}
              aria-label="Duración de la nota"
              onChange={(e) => commit((p) => ops.updateNote(p, note.id, { dur: Math.max(0.02, +e.target.value) }))}
            />
            <label>Altura</label>
            <div className="row">
              <strong>{noteName(note.midi)}</strong>
              <button onClick={() => commit((p) => ops.setPitch(p, note.id, note.midi - 1))} aria-label="Bajar semitono" disabled={note.midi <= 0}>
                −1
              </button>
              <button onClick={() => commit((p) => ops.setPitch(p, note.id, note.midi + 1))} aria-label="Subir semitono" disabled={note.midi >= 127}>
                +1
              </button>
              <input
                type="text"
                placeholder="p. ej. A4"
                style={{ width: 80 }}
                value={pitchText}
                onChange={(e) => setPitchText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    const m = parseNote(pitchText);
                    if (m != null) commit((p) => ops.setPitch(p, note.id, m));
                    setPitchText("");
                  }
                }}
              />
            </div>
            <label>Cuerda / traste</label>
            <div className="row">
              <select
                aria-label="Cuerda"
                value={note.string ?? ""}
                onChange={(e) => {
                  const st = +e.target.value;
                  const c = candidates(s, note.midi).find((x) => x.string === st);
                  commit((p) => (c ? ops.setPosition(p, note.id, st, c.fret) : ops.setPosition(p, note.id, st, Math.max(0, note.fret ?? 0))));
                }}
              >
                {!note.string && <option value="">—</option>}
                {s.tuning.map((_, i) => (
                  <option key={i} value={i + 1}>
                    Cuerda {i + 1}
                  </option>
                ))}
              </select>
              <input
                type="number"
                min={0}
                max={s.frets - s.capo}
                aria-label="Traste"
                value={note.fret ?? ""}
                onChange={(e) => note.string && commit((p) => ops.setPosition(p, note.id, note.string!, Math.max(0, Math.min(s.frets - s.capo, +e.target.value))))}
              />
            </div>
          </div>
          {note.string != null && (
            <div className="small muted" data-testid="fingering-source">
              {note.provenance === "user"
                ? "Digitación elegida por ti."
                : note.provenance === "audiovisual"
                  ? `Digitación según el video: mano vista sobre el mástil (confianza ${Math.round(note.fingeringConfidence * 100)} %).`
                  : note.visual && note.visual.status !== "seen"
                    ? `Mano no visible en esta nota: digitación solo por audio (confianza ${Math.round(note.fingeringConfidence * 100)} %).`
                    : `Digitación estimada solo por el audio (confianza ${Math.round(note.fingeringConfidence * 100)} %).`}
            </div>
          )}
          {note.outOfRange && <div className="warn small">Nota fuera del rango con esta afinación y cejilla.</div>}
          {!note.outOfRange && note.string == null && (
            <div className="warn small">Sin cuerda asignada: otra nota simultánea ocupa sus cuerdas posibles. Elige una cuerda o elimínala.</div>
          )}
          {note.string != null && stringBusy(ops.activeVersion(project).notes, note.t, note.string, note.id) && (
            <div className="error small">Otra nota suena a la vez en esta cuerda: dos notas simultáneas no caben en una cuerda.</div>
          )}
          {candidates(s, note.midi).length > 1 && (
            <div className="row small">
              <span className="muted">Otras digitaciones:</span>
              {candidates(s, note.midi)
                .filter((c) => c.string !== note.string)
                .map((c) => (
                  <button key={c.string} disabled={stringBusy(ops.activeVersion(project).notes, note.t, c.string, note.id)} onClick={() => commit((p) => ops.setPosition(p, note.id, c.string, c.fret))}>
                    {c.string}ª cuerda, traste {c.fret}
                    {note.alternatives?.[0]?.string === c.string ? " (alternativa plausible)" : ""}
                  </button>
                ))}
            </div>
          )}
          <div className="row small">
            <span className="muted">Técnicas:</span>
            {(["bend", "release", "vibrato", "slide_up", "slide_down", "hammer", "pull"] as TechniqueType[]).map((t) => {
              const tech = note.techniques.find((x) => x.type === t);
              return (
                <button key={t} className={tech ? "on" : ""} onClick={() => commit((p) => ops.toggleTechnique(p, note.id, t))} title={tech?.estimated ? `Estimada (confianza ${(tech.confidence * 100).toFixed(0)} %)` : undefined}>
                  {TECH_LABEL[t]}
                  {tech?.estimated ? " ?" : ""}
                </button>
              );
            })}
          </div>
          <div className="row">
            {note.edited && note.original && <button onClick={() => commit((p) => ops.restoreNote(p, note.id))}>Restaurar estimación</button>}
            <button
              className="danger"
              onClick={() => {
                commit((p) => ops.deleteNote(p, note.id));
                onSelect(null);
              }}
            >
              Eliminar nota (Supr)
            </button>
          </div>
        </>
      ) : (
        <div className="muted small">Pulsa una nota de la tablatura para editarla. Con <kbd>N</kbd> añades una nota en el cursor.</div>
      )}
      <hr style={{ border: 0, borderTop: "1px solid var(--line)", width: "100%" }} />
      <div className="row">
        <button
          onClick={() => {
            const st = note?.string ?? 1;
            const fr = note?.fret ?? 5;
            const r = ops.addNote(project, +(player.time - offset).toFixed(3), st, fr);
            if (!r.id) {
              setErr("No hay cuerda libre para otra nota en este instante.");
              return;
            }
            commit(() => r.project);
            onSelect(r.id);
          }}
        >
          + Nota en el cursor
        </button>
        <button onClick={() => commit((p) => ops.splitPhrase(p, player.time - offset))} disabled={!phrase}>
          Dividir frase en el cursor
        </button>
        <button onClick={() => phrase && commit((p) => ops.mergeWithNext(p, phrase.id))} disabled={!phrase}>
          Unir con la siguiente
        </button>
      </div>
      <div className="row small">
        <label className="row">
          Sensibilidad de ataques
          <input type="range" min={0.3} max={0.8} step={0.05} value={thr} onChange={(e) => setThr(+e.target.value)} />
          {thr.toFixed(2)}
        </label>
        <button onClick={reanalyze} disabled={!phrase || !!busy} title="Vuelve a transcribir la frase; tus notas editadas se conservan">
          Recalcular frase
        </button>
        {busy && <span className="muted">{busy}</span>}
        {err && <span className="error">{err}</span>}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- tempo y cuadrícula

export function TimingPanel({ project, commit, player }: { project: Project; commit: Commit; player: Player }) {
  const tm = project.timing;
  const period = 60 / tm.bpm;
  const setTiming = (patch: Partial<Project["timing"]>) => commit((p) => ({ ...p, timing: { ...p.timing, ...patch, source: "user" } }));
  return (
    <div className="panel col" data-testid="timing">
      <h3>Tempo y cuadrícula</h3>
      <div className="row small">
        <span className={`badge ${tm.source === "user" ? "amber" : "est"}`}>{tm.source === "user" ? "Corregido por ti" : `Estimado (confianza ${(tm.confidence * 100).toFixed(0)} %)`}</span>
      </div>
      <div className="row">
        <label className="row">
          BPM
          <input type="number" min={30} max={300} step={0.5} value={tm.bpm} onChange={(e) => +e.target.value >= 30 && setTiming({ bpm: +e.target.value })} />
        </label>
        <button onClick={() => setTiming({ bpm: +(tm.bpm / 2).toFixed(2) })}>÷2</button>
        <button onClick={() => setTiming({ bpm: +(tm.bpm * 2).toFixed(2) })}>×2</button>
        <label className="row">
          Compás
          <select value={`${tm.beatsPerBar}/${tm.beatUnit}`} onChange={(e) => {
            const [a, b] = e.target.value.split("/").map(Number);
            setTiming({ beatsPerBar: a, beatUnit: b });
          }}>
            {["2/4", "3/4", "4/4", "5/4", "6/8", "7/8", "12/8"].map((x) => (
              <option key={x}>{x}</option>
            ))}
          </select>
        </label>
      </div>
      <div className="row">
        <button onClick={() => setTiming({ firstBeatSec: +player.time.toFixed(3) })} title="Marca el primer pulso del compás en la posición actual">
          Primer pulso aquí
        </button>
        <button onClick={() => setTiming({ firstBeatSec: +(tm.firstBeatSec - period).toFixed(4) })}>◀ Desplazar un pulso</button>
        <button onClick={() => setTiming({ firstBeatSec: +(tm.firstBeatSec + period).toFixed(4) })}>Desplazar un pulso ▶</button>
      </div>
      <label className="row">
        Desfase de la tablatura
        <input
          type="range"
          min={-500}
          max={500}
          step={5}
          value={project.settings.tabOffsetMs}
          onChange={(e) => commit((p) => ({ ...p, settings: { ...p.settings, tabOffsetMs: +e.target.value } }))}
        />
        <input
          type="number"
          step={5}
          aria-label="Desfase en milisegundos"
          value={project.settings.tabOffsetMs}
          onChange={(e) => commit((p) => ({ ...p, settings: { ...p.settings, tabOffsetMs: +e.target.value } }))}
        />
        ms
      </label>
      <div className="muted small">Estos ajustes cambian solo el proyecto; el archivo original no se modifica.</div>
      <label className="row small">
        <input type="checkbox" checked={project.settings.leftHanded} onChange={(e) => commit((p) => ({ ...p, settings: { ...p.settings, leftHanded: e.target.checked } }))} />
        Mástil para zurdos
      </label>
    </div>
  );
}

// ---------------------------------------------------------------- versiones

export function VersionsPanel({
  project,
  commit,
  compareWith,
  setCompareWith,
  diffSummary,
}: {
  project: Project;
  commit: Commit;
  compareWith: string | null;
  setCompareWith: (id: string | null) => void;
  diffSummary: { added: number; removed: number; fingering: number } | null;
}) {
  const versions = Object.values(project.versions);
  return (
    <div className="panel col" data-testid="versions">
      <h3>Versiones</h3>
      <div className="row">
        <label className="row">
          Activa
          <select value={project.activeVersion} onChange={(e) => commit((p) => ({ ...p, activeVersion: e.target.value }))}>
            {versions.map((v) => (
              <option key={v.id} value={v.id}>
                {v.label} · {v.notes.length} notas
              </option>
            ))}
          </select>
        </label>
        <button onClick={() => commit((p) => ops.duplicateVersion(p, `Copia de ${ops.activeVersion(p).label}`))}>Duplicar para experimentar</button>
      </div>
      <div className="row">
        <label className="row">
          Comparar con
          <select value={compareWith ?? ""} onChange={(e) => setCompareWith(e.target.value || null)}>
            <option value="">—</option>
            {versions
              .filter((v) => v.id !== project.activeVersion)
              .map((v) => (
                <option key={v.id} value={v.id}>
                  {v.label}
                </option>
              ))}
          </select>
        </label>
        {diffSummary && (
          <span className="small">
            <span className="badge" style={{ color: "var(--violet)" }}>+{diffSummary.added} nuevas</span>{" "}
            <span className="badge">−{diffSummary.removed} ausentes</span>{" "}
            <span className="badge amber">{diffSummary.fingering} digitación distinta</span>
          </span>
        )}
      </div>
      <div className="muted small">
        {versions.some((v) => v.source === "audiovisual")
          ? "La versión «Audiovisual» usa el video para elegir cuerda y traste; la de «Audio» conserva la estimación solo por sonido. Compáralas para ver las digitaciones distintas."
          : "Sin versión audiovisual: la digitación procede solo del audio. Créala en «Modo audiovisual» si el proyecto tiene video."}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- exportar

export function ExportPanel({ project, player, phrase }: { project: Project; player: Player; phrase: Phrase | null }) {
  const [links, setLinks] = useState<{ fmt: string; url: string; file: string; bytes: number }[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [err, setErr] = useState<string | null>(null);
  async function run(fmt: string, extra: Record<string, unknown> = {}) {
    setErr(null);
    setBusy(fmt);
    try {
      const r = await api.export(project, fmt, extra);
      if (fmt === "video") {
        const done = await pollJob(r.id, setJob);
        if (done.state !== "done") throw new Error(done.error?.message ?? "Exportación cancelada.");
        setLinks((l) => [{ fmt, ...done.result }, ...l]);
      } else setLinks((l) => [{ fmt, ...r }, ...l]);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(null);
      setJob(null);
    }
  }
  void player;
  return (
    <div className="panel col" data-testid="export">
      <h3>Exportar</h3>
      <div className="row">
        {[
          ["json", "Proyecto editable"],
          ["pdf", "Tablatura PDF"],
          ["midi", "MIDI"],
          ["musicxml", "MusicXML"],
        ].map(([f, l]) => (
          <button key={f} onClick={() => run(f)} disabled={!!busy}>
            {l}
          </button>
        ))}
      </div>
      <div className="row">
        <button onClick={() => run("video", { phraseId: phrase?.id })} disabled={!!busy || !phrase}>
          Video de práctica (frase actual)
        </button>
        <button onClick={() => run("video")} disabled={!!busy}>
          Video de práctica (completo)
        </button>
        <span className="muted small">1920×1080 · 30 fps · audio sincronizado</span>
      </div>
      {job && (
        <div className="col">
          <div className="row">
            <span className="grow small">{job.message}</span>
            <button className="danger" onClick={() => api.cancelJob(job.id)}>
              Cancelar
            </button>
          </div>
          <div className="progress">
            <div style={{ width: `${job.progress * 100}%` }} />
          </div>
        </div>
      )}
      {err && <div className="error small">{err}</div>}
      <div className="list">
        {links.map((l) => (
          <a key={l.url} href={l.url} download className="small">
            ⬇ {l.file} ({(l.bytes / 1024).toFixed(0)} KB)
          </a>
        ))}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- atajos

export function Shortcuts() {
  const rows: [string, string][] = [
    ["Espacio", "Reproducir / pausar"],
    ["← / →", "Frase anterior / siguiente"],
    ["Mayús + ← / →", "Retroceder / avanzar 2 s"],
    ["L", "Bucle de la frase"],
    ["[ / ]", "Marcar A / B"],
    ["- / +", "Velocidad −/+ 0,05×"],
    ["M", "Metrónomo"],
    ["1 / 2 / 3", "Original / guitarra separada / síntesis"],
    ["N", "Añadir nota en el cursor"],
    ["↑ / ↓", "Cambiar de cuerda la nota seleccionada"],
    ["Alt + ← / →", "Mover la nota 10 ms"],
    ["Supr", "Eliminar la nota seleccionada"],
    ["⌘/Ctrl + Z", "Deshacer (Mayús para rehacer)"],
    ["Esc", "Deseleccionar"],
  ];
  return (
    <div className="panel col">
      <h3>Atajos de teclado</h3>
      <div className="shortcuts">
        {rows.map(([k, v]) => (
          <span key={k} style={{ display: "contents" }}>
            <kbd>{k}</kbd>
            <span className="muted">{v}</span>
          </span>
        ))}
      </div>
    </div>
  );
}

export { formatTime };
