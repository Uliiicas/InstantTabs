// Modo audiovisual: superposición del mástil (detectado o calibrado a mano) y de las yemas
// vistas sobre el video, y panel para crear la versión audiovisual y comparar con la de audio.
import { useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, pollJob } from "../api";
import type { Calibration, Health, Job, NoteEvent, Project, Version } from "../types";
import type { Player } from "../lib/player";
import { apply, cellX, fretX, fromCalibration, stringY, type Mat3, type Pt } from "../lib/neck";

const ORDER: { key: keyof Omit<Calibration, "mirrored">; label: string }[] = [
  { key: "nutHigh", label: "cejuela, 1ª cuerda (aguda)" },
  { key: "nutLow", label: "cejuela, cuerda más grave" },
  { key: "f12High", label: "traste 12, 1ª cuerda" },
  { key: "f12Low", label: "traste 12, cuerda más grave" },
];

/** Índice del elemento con ``t`` más cercano (lista ordenada por tiempo). */
function nearest<T extends { t: number }>(list: T[], t: number): number {
  let lo = 0;
  let hi = list.length - 1;
  if (hi < 0) return -1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (list[mid].t < t) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(list[lo - 1].t - t) < Math.abs(list[lo].t - t)) return lo - 1;
  return lo;
}

export function NeckOverlay({
  project,
  version,
  notes,
  player,
  calibrating,
  onPoint,
  pending,
  showVision,
  mirrored,
}: {
  mirrored: boolean;
  project: Project;
  version: Version;
  notes: NoteEvent[];
  player: Player;
  calibrating: boolean;
  onPoint: (p: Pt) => void;
  pending: Partial<Calibration>;
  showVision: boolean;
}) {
  const cal = project.calibration;
  const nStr = project.settings.tuning.length;
  const offset = project.settings.tabOffsetMs / 1000;
  const track = version.visualTrack;
  const svg = useRef<SVGSVGElement>(null);
  const dots = useRef(new Map<string, SVGCircleElement>());
  const tips = useRef<(SVGCircleElement | null)[]>([]);
  const manualH = useMemo(() => (cal ? fromCalibration(cal, nStr) : null), [cal, nStr]);
  // Sin calibración manual se usa el mástil detectado del cuadro clave más cercano.
  const [neckIdx, setNeckIdx] = useState(0);
  const H: Mat3 | null = manualH ?? (showVision && track?.necks.length ? track.necks[Math.min(neckIdx, track.necks.length - 1)].H : null);

  useEffect(() => {
    return player.on((t) => {
      if (!manualH && track?.necks.length) {
        const i = nearest(track.necks, t);
        if (i !== neckIdx) setNeckIdx(i);
      }
      for (const n of notes) {
        const el = dots.current.get(n.id);
        if (!el) continue;
        const on = n.t + offset <= t && t < n.t + offset + Math.max(0.08, n.dur);
        el.setAttribute("visibility", on ? "visible" : "hidden");
      }
      if (showVision && track?.hands.length) {
        const h = track.hands[nearest(track.hands, t)];
        const fresh = h && Math.abs(h.t - t) < 0.2 && h.onNeck;
        tips.current.forEach((el, k) => {
          if (!el) return;
          const p = fresh ? h.tips[k] : null;
          if (p) {
            el.setAttribute("cx", String(p[0]));
            el.setAttribute("cy", String(p[1]));
          }
          el.setAttribute("visibility", p ? "visible" : "hidden");
        });
      }
    });
  }, [notes, player, offset, manualH, track, neckIdx, showVision]);

  const lastFret = Math.min(17, project.settings.frets);
  return (
    <svg
      ref={svg}
      className={`overlay ${calibrating ? "calibrating" : ""}`}
      viewBox="0 0 1 1"
      preserveAspectRatio="none"
      data-testid="neck-overlay"
      onClick={(e) => {
        if (!calibrating || !svg.current) return;
        const r = svg.current.getBoundingClientRect();
        // Los puntos se guardan en coordenadas del video original: con la imagen volteada, x se invierte.
        const x = (e.clientX - r.left) / r.width;
        onPoint([mirrored ? 1 - x : x, (e.clientY - r.top) / r.height]);
      }}
    >
      {Object.values(pending).map((p, i) =>
        Array.isArray(p) ? <circle key={i} cx={p[0]} cy={p[1]} r={0.008} fill="#fbbf24" /> : null,
      )}
      {H && !calibrating && (
        <g data-testid="neck-grid">
          {Array.from({ length: lastFret + 1 }, (_, f) => {
            const x = fretX(f);
            const a = apply(H, x, stringY(1, x, nStr) - 0.1);
            const b = apply(H, x, stringY(nStr, x, nStr) + 0.1);
            return <line key={f} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="rgba(110,231,183,0.55)" strokeWidth={f === 0 ? 0.004 : 0.002} />;
          })}
          {Array.from({ length: nStr }, (_, i) => {
            const s = i + 1;
            const x1 = fretX(lastFret);
            const a = apply(H, 0, stringY(s, 0, nStr));
            const b = apply(H, x1, stringY(s, x1, nStr));
            return <line key={s} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="rgba(226,232,240,0.45)" strokeWidth={0.0015} />;
          })}
          {notes.map((n) => {
            if (n.string == null || n.fret == null) return null;
            const x = cellX(n.fret);
            const p = apply(H, x, stringY(n.string, x, nStr));
            return (
              <circle
                key={n.id}
                ref={(el) => {
                  if (el) dots.current.set(n.id, el);
                  else dots.current.delete(n.id);
                }}
                cx={p[0]}
                cy={p[1]}
                r={0.012}
                fill="rgba(34,211,238,0.85)"
                visibility="hidden"
              />
            );
          })}
        </g>
      )}
      {showVision && track && !calibrating && (
        <g data-testid="hand-tips">
          {[0, 1, 2, 3].map((k) => (
            <circle
              key={k}
              ref={(el) => {
                tips.current[k] = el;
              }}
              r={0.007}
              fill="none"
              stroke="#fb7185"
              strokeWidth={0.003}
              visibility="hidden"
            />
          ))}
        </g>
      )}
    </svg>
  );
}

function pct(a: number, b: number) {
  return b ? `${Math.round((100 * a) / b)} %` : "—";
}

export function AudiovisualPanel({
  project,
  commit,
  calibrating,
  setCalibrating,
  pending,
  setPending,
  mirrorVideo,
  setMirrorVideo,
  showVision,
  setShowVision,
  onCompare,
}: {
  project: Project;
  commit: (fn: (p: Project) => Project) => void;
  calibrating: boolean;
  setCalibrating: (b: boolean) => void;
  pending: Partial<Calibration>;
  setPending: (p: Partial<Calibration>) => void;
  mirrorVideo: boolean;
  setMirrorVideo: (b: boolean) => void;
  showVision: boolean;
  setShowVision: (b: boolean) => void;
  onCompare: (versionId: string) => void;
}) {
  const [health, setHealth] = useState<Health | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const stop = useRef({ stop: false });
  useEffect(() => {
    api.health().then(setHealth).catch(() => undefined);
    const s = stop.current;
    return () => {
      s.stop = true;
    };
  }, []);
  const step = ORDER.findIndex((o) => !pending[o.key]);
  const active = project.versions[project.activeVersion];
  const isAv = active?.source === "audiovisual";
  const vision = health?.checks.vision;
  const running = job && (job.state === "running" || job.state === "queued");
  // Se parte de la versión de audio en la que se basa la audiovisual activa (si sigue existiendo).
  const baseId = isAv && active.basedOn && project.versions[active.basedOn] ? active.basedOn : project.activeVersion;

  async function analyze() {
    setErr(null);
    try {
      const j = await api.vision(project.id, baseId);
      setJob(j);
      const done = await pollJob(j.id, setJob, stop.current);
      if (done.state === "done") {
        const v = done.result.version as Version;
        commit((p) => ({ ...p, versions: { ...p.versions, [v.id]: v }, activeVersion: v.id }));
        onCompare(baseId);
        setShowVision(true);
      } else if (done.state === "error") setErr(done.error?.message ?? "Error en el análisis visual.");
    } catch (e) {
      setErr((e as ApiError).message);
    }
  }

  const s = active?.visualSummary;
  return (
    <div className="panel col" data-testid="audiovisual">
      <h3>
        Modo audiovisual{" "}
        {isAv ? (
          <span className="badge mint">versión activa con video</span>
        ) : vision?.ok ? (
          <span className="badge">disponible</span>
        ) : (
          <span className="badge amber">no instalado</span>
        )}
      </h3>
      {!project.media.hasVideo ? (
        <div className="muted small">Este proyecto no tiene video: la digitación procede solo del audio.</div>
      ) : (
        <>
          <div className="muted small">
            Una misma nota puede tocarse en varios lugares del mástil. Este modo localiza el mástil en el video, sigue la mano que pisa y elige
            entre las posiciones posibles de cada nota. Si la mano no se ve, esa parte vuelve al audio y se avisa. La versión de audio se conserva
            para comparar.
          </div>
          {isAv && s && (
            <div className="small col" data-testid="av-summary">
              <div>
                Mano visible en <strong>{s.seen}</strong> de {s.notes} notas ({pct(s.seen, s.notes)}) · <strong>{s.changedVsAudio}</strong>{" "}
                digitaciones distintas de la versión de audio
              </div>
              <div className="muted">
                Mástil: {s.neck} (confianza {s.neckConfidence.toFixed(2).replace(".", ",")})
                {s.neck !== "calibración manual" && " · si la cuadrícula no coincide con los trastes, calibra a mano y vuelve a analizar"}
              </div>
              {(active.warnings ?? []).filter((w) => /mano|mástil/i.test(w)).map((w) => (
                <div key={w} className="warn">
                  {w}
                </div>
              ))}
            </div>
          )}
          {!vision?.ok && vision?.message && <div className="small warn">{vision.message}</div>}
          {running ? (
            <div className="col" aria-live="polite">
              <div className="row">
                <span className="grow small">{job!.message}</span>
                <button className="danger" onClick={() => api.cancelJob(job!.id)}>
                  Cancelar
                </button>
              </div>
              <div className="progress" role="progressbar" aria-valuenow={Math.round(job!.progress * 100)}>
                <div style={{ width: `${job!.progress * 100}%` }} />
              </div>
            </div>
          ) : calibrating ? (
            <div className="col">
              <div>
                Pulsa en el video: <strong>{ORDER[Math.max(0, step)]?.label}</strong> ({Math.max(0, step) + 1}/4)
              </div>
              <div className="row">
                <button onClick={() => setPending({})}>Empezar de nuevo</button>
                <button onClick={() => setCalibrating(false)}>Cancelar</button>
              </div>
            </div>
          ) : (
            <div className="row" style={{ flexWrap: "wrap" }}>
              <button className="primary" disabled={!vision?.ok} onClick={analyze} data-testid="av-analyze">
                {isAv ? "Volver a analizar el video" : "Analizar el video (mástil y mano)"}
              </button>
              <button
                onClick={() => {
                  setPending({});
                  setCalibrating(true);
                }}
              >
                {project.calibration ? "Recalibrar mástil" : "Calibrar mástil a mano (4 puntos)"}
              </button>
              {project.calibration && <button onClick={() => commit((p) => ({ ...p, calibration: null }))}>Quitar calibración</button>}
            </div>
          )}
          <div className="row" style={{ flexWrap: "wrap" }}>
            <label className="row small">
              <input type="checkbox" checked={showVision} onChange={(e) => setShowVision(e.target.checked)} /> Mostrar mástil detectado y yemas
            </label>
            <label className="row small">
              <input type="checkbox" checked={mirrorVideo} onChange={(e) => setMirrorVideo(e.target.checked)} /> Video en espejo (voltear imagen)
            </label>
          </div>
          {err && <div className="small error">{err}</div>}
        </>
      )}
    </div>
  );
}

export { ORDER as CALIBRATION_ORDER };
