// Modo audiovisual. Implementado: calibración manual del mástil (4 puntos), perspectiva por
// homografía, cuadrícula de cuerdas/trastes proyectada sobre el video, video en espejo y la
// nota activa dibujada en su casilla. PENDIENTE: detección automática del mástil y seguimiento
// de la mano; sin esa evidencia no se crea una «versión audiovisual».
import { useEffect, useMemo, useRef, useState } from "react";
import type { Calibration, NoteEvent, Project } from "../types";
import type { Player } from "../lib/player";

type Pt = [number, number];
const ORDER: { key: keyof Omit<Calibration, "mirrored">; label: string }[] = [
  { key: "nutHigh", label: "cejuela, 1ª cuerda (aguda)" },
  { key: "nutLow", label: "cejuela, cuerda más grave" },
  { key: "f12High", label: "traste 12, 1ª cuerda" },
  { key: "f12Low", label: "traste 12, cuerda más grave" },
];

/** Homografía que lleva el cuadrado unidad (u,v) a los 4 puntos dados. */
export function homography(p00: Pt, p10: Pt, p01: Pt, p11: Pt) {
  // u: cejuela(0) → traste 12(1); v: cuerda aguda(0) → grave(1)
  const src: Pt[] = [
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1],
  ];
  const dst = [p00, p10, p01, p11];
  const A: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i];
    const [X, Y] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -X * x, -X * y]);
    b.push(X);
    A.push([0, 0, 0, x, y, 1, -Y * x, -Y * y]);
    b.push(Y);
  }
  const h = solve(A, b);
  if (!h) return null;
  return (u: number, v: number): Pt => {
    const w = h[6] * u + h[7] * v + 1;
    return [(h[0] * u + h[1] * v + h[2]) / w, (h[3] * u + h[4] * v + h[5]) / w];
  };
}

function solve(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-12) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((r, i) => r[n] / M[i][i]);
}

/** Fracción nut→traste12 de un traste: escala real (traste 12 = mitad de la cuerda). */
const fretU = (f: number) => 2 * (1 - 2 ** (-f / 12));

export function NeckOverlay({
  project,
  notes,
  player,
  calibrating,
  onPoint,
  pending,
}: {
  project: Project;
  notes: NoteEvent[];
  player: Player;
  calibrating: boolean;
  onPoint: (p: Pt) => void;
  pending: Partial<Calibration>;
}) {
  const cal = project.calibration;
  const nStr = project.settings.tuning.length;
  const offset = project.settings.tabOffsetMs / 1000;
  const svg = useRef<SVGSVGElement>(null);
  const dots = useRef(new Map<string, SVGCircleElement>());
  const H = useMemo(() => (cal ? homography(cal.nutHigh, cal.f12High, cal.nutLow, cal.f12Low) : null), [cal]);
  // Si la imagen se muestra volteada, el contenedor voltea video y capa a la vez,
  // así que la calibración sigue coincidiendo sin transformar los puntos.
  const map = (u: number, v: number): Pt => H!(u, v);

  useEffect(() => {
    if (!H) return;
    return player.on((t) => {
      for (const n of notes) {
        const el = dots.current.get(n.id);
        if (!el) continue;
        const on = n.t + offset <= t && t < n.t + offset + Math.max(0.08, n.dur);
        el.setAttribute("visibility", on ? "visible" : "hidden");
      }
    });
  }, [H, notes, player, offset]);

  return (
    <svg
      ref={svg}
      className={`overlay ${calibrating ? "calibrating" : ""}`}
      viewBox="0 0 1 1"
      preserveAspectRatio="none"
      onClick={(e) => {
        if (!calibrating || !svg.current) return;
        const r = svg.current.getBoundingClientRect();
        onPoint([(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]);
      }}
    >
      {Object.values(pending).map((p, i) =>
        Array.isArray(p) ? <circle key={i} cx={p[0]} cy={p[1]} r={0.008} fill="#fbbf24" /> : null,
      )}
      {H && !calibrating && (
        <g>
          {Array.from({ length: Math.min(17, project.settings.frets) + 1 }, (_, f) => {
            const a = map(fretU(f), 0);
            const b = map(fretU(f), 1);
            return <line key={f} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="rgba(110,231,183,0.55)" strokeWidth={0.002} />;
          })}
          {Array.from({ length: nStr }, (_, s) => {
            const v = s / (nStr - 1);
            const a = map(0, v);
            const b = map(fretU(17), v);
            return <line key={s} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="rgba(226,232,240,0.45)" strokeWidth={0.0015} />;
          })}
          {notes.map((n) => {
            if (n.string == null || n.fret == null) return null;
            const u = n.fret === 0 ? -0.03 : (fretU(n.fret) + fretU(n.fret - 1)) / 2;
            const p = map(u, (n.string - 1) / (nStr - 1));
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
    </svg>
  );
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
}: {
  project: Project;
  commit: (fn: (p: Project) => Project) => void;
  calibrating: boolean;
  setCalibrating: (b: boolean) => void;
  pending: Partial<Calibration>;
  setPending: (p: Partial<Calibration>) => void;
  mirrorVideo: boolean;
  setMirrorVideo: (b: boolean) => void;
}) {
  const [msg] = useState<string | null>(null);
  const step = ORDER.findIndex((o) => !pending[o.key]);
  return (
    <div className="panel col" data-testid="audiovisual">
      <h3>
        Modo audiovisual <span className="badge amber">detección automática pendiente</span>
      </h3>
      <div className="muted small">
        La transcripción actual procede solo del audio. La localización automática del mástil y el seguimiento de la mano aún no están
        implementados; puedes calibrar el mástil a mano para ver las casillas proyectadas sobre el video y comprobar la digitación.
      </div>
      {!project.media.hasVideo ? (
        <div className="muted small">Este proyecto no tiene video.</div>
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
        <div className="row">
          <button onClick={() => {
            setPending({});
            setCalibrating(true);
          }}>
            {project.calibration ? "Recalibrar mástil" : "Calibrar mástil (4 puntos)"}
          </button>
          {project.calibration && <button onClick={() => commit((p) => ({ ...p, calibration: null }))}>Quitar calibración</button>}
          <label className="row small">
            <input type="checkbox" checked={mirrorVideo} onChange={(e) => setMirrorVideo(e.target.checked)} /> Video en espejo (voltear imagen)
          </label>
        </div>
      )}
      {msg && <div className="small">{msg}</div>}
    </div>
  );
}

export { ORDER as CALIBRATION_ORDER };
