import { memo, useEffect, useMemo, useRef, useState } from "react";
import type { NoteEvent, Phrase, Settings, Timing } from "../types";
import type { Player } from "../lib/player";
import { noteName, TECH_SYMBOL } from "../lib/music";

interface Props {
  notes: NoteEvent[];
  phrases: Phrase[];
  currentPhrase: number;
  timing: Timing;
  settings: Settings;
  player: Player;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  zoom: number;
  diff?: { added: Set<string>; fingering: Set<string> };
}

const H_TOP = 34;
const GAP = 30;
const CURSOR_FRAC = 0.3;

/** Tablatura desplazable bajo un cursor fijo. El desplazamiento y el resaltado se aplican
 * directamente al DOM en cada fotograma a partir del reloj del medio (sin re-render de React). */
export const TabView = memo(function TabView(props: Props) {
  const { notes, phrases, currentPhrase, timing, settings, player, selectedId, onSelect, zoom, diff } = props;
  const nStr = settings.tuning.length;
  const hasUnassigned = notes.some((n) => n.string == null);
  const height = H_TOP + (nStr - 1) * GAP + (hasUnassigned ? 50 : 30);
  const pxs = 170 * zoom; // píxeles por segundo
  const offset = settings.tabOffsetMs / 1000;
  const content = useRef<SVGGElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const [VIEW_W, setViewW] = useState(800);
  useEffect(() => {
    if (!wrap.current) return;
    const ro = new ResizeObserver((es) => setViewW(Math.max(300, Math.round(es[0].contentRect.width))));
    ro.observe(wrap.current);
    return () => ro.disconnect();
  }, []);
  const noteEls = useRef(new Map<string, SVGGElement>());
  const susEls = useRef(new Map<string, SVGLineElement>());
  const lastActive = useRef(new Set<string>());
  const phrase = phrases[currentPhrase];
  const phraseIds = useMemo(() => new Set(phrase?.noteIds ?? []), [phrase]);

  const sy = (s: number) => H_TOP + (s - 1) * GAP;
  const tx = (t: number) => t * pxs;

  // Compases y pulsos en el intervalo de las notas
  const grid = useMemo(() => {
    if (!notes.length) return { bars: [] as number[], beats: [] as number[] };
    const period = 60 / timing.bpm;
    const t0 = Math.min(...notes.map((n) => n.t)) - 4 * period;
    const t1 = Math.max(...notes.map((n) => n.t + n.dur)) + 4 * period;
    const bars: number[] = [];
    const beats: number[] = [];
    const k0 = Math.floor((t0 - timing.firstBeatSec) / period);
    const k1 = Math.ceil((t1 - timing.firstBeatSec) / period);
    if (k1 - k0 > 20000) return { bars, beats };
    for (let k = k0; k <= k1; k++) {
      const t = timing.firstBeatSec + k * period - offset;
      if (((k % timing.beatsPerBar) + timing.beatsPerBar) % timing.beatsPerBar === 0) bars.push(t);
      else beats.push(t);
    }
    return { bars, beats };
  }, [notes, timing, offset]);

  // Silencios: huecos de al menos un pulso dentro de una frase
  const rests = useMemo(() => {
    const out: { t: number; dur: number }[] = [];
    const period = 60 / timing.bpm;
    const byId = new Map(notes.map((n) => [n.id, n]));
    for (const ph of phrases) {
      const ns = ph.noteIds.map((i) => byId.get(i)).filter(Boolean) as NoteEvent[];
      ns.sort((a, b) => a.t - b.t);
      let end = ns.length ? ns[0].t + ns[0].dur : 0;
      for (let i = 1; i < ns.length; i++) {
        const gap = ns[i].t - end;
        if (gap >= period * 0.95) out.push({ t: end, dur: gap });
        end = Math.max(end, ns[i].t + ns[i].dur);
      }
    }
    return out;
  }, [notes, phrases, timing.bpm]);

  useEffect(() => {
    const apply = (t: number) => {
      if (content.current) {
        const x = VIEW_W * CURSOR_FRAC - tx(t);
        content.current.setAttribute("transform", `translate(${x.toFixed(2)},0)`);
      }
      const now = new Set<string>();
      for (const n of notes) {
        const s = n.t + offset;
        if (s <= t && t < s + Math.max(n.dur, 0.08)) now.add(n.id);
      }
      for (const id of lastActive.current) {
        if (!now.has(id)) {
          noteEls.current.get(id)?.classList.remove("on");
          susEls.current.get(id)?.classList.remove("on");
        }
      }
      for (const id of now) {
        noteEls.current.get(id)?.classList.add("on");
        susEls.current.get(id)?.classList.add("on");
      }
      lastActive.current = now;
    };
    apply(player.time);
    return player.on(apply);
  }, [notes, offset, player, pxs, VIEW_W]);

  return (
    <div className="tabwrap" data-testid="tab" ref={wrap}>
      <svg viewBox={`0 0 ${VIEW_W} ${height}`} width={VIEW_W} height={height} role="img" aria-label="Tablatura">
        {Array.from({ length: nStr }, (_, i) => (
          <line key={i} x1={0} x2={VIEW_W} y1={sy(i + 1)} y2={sy(i + 1)} stroke="#33415f" strokeWidth={1.2} />
        ))}
        <text x={6} y={sy(1) + ((nStr - 1) * GAP) / 2} fill="#5d6b88" fontSize={11} fontWeight={700} dominantBaseline="central">
          TAB
        </text>
        <g ref={content}>
          {grid.beats.map((t) => (
            <line key={`b${t}`} x1={tx(t)} x2={tx(t)} y1={sy(1)} y2={sy(nStr)} stroke="#1f2a44" strokeWidth={1} />
          ))}
          {grid.bars.map((t) => (
            <line key={`B${t}`} x1={tx(t)} x2={tx(t)} y1={sy(1)} y2={sy(nStr)} stroke="#6c7a98" strokeWidth={1.6} />
          ))}
          {rests.map((r) => {
            const x = tx(r.t + r.dur / 2 + offset);
            const y = sy(1) + ((nStr - 1) * GAP) / 2;
            return (
              <g key={`r${r.t}`} aria-label="Silencio">
                <path
                  d={`M${x - 4},${y - 12} l7,7 l-6,6 l7,7 m-7,-1 q-6,0 -2,6`}
                  stroke="#8c98ac"
                  strokeWidth={2}
                  fill="none"
                />
              </g>
            );
          })}
          {notes.map((n) => {
            const unassigned = n.string == null || n.fret == null;
            const x = tx(n.t + offset);
            // Notas sin cuerda (fuera de rango o sin cuerda libre): fila aparte bajo la tab, editables.
            const y = unassigned ? sy(nStr) + 22 : sy(n.string!);
            const label = unassigned ? `?${noteName(n.midi)}` : String(n.fret);
            const w = 14 + 8 * label.length;
            const est = !n.edited && n.confidence < 0.6;
            const sym = n.techniques.map((t) => TECH_SYMBOL[t.type] ?? "").join("");
            const cls = [
              "tab-note",
              est || unassigned ? "est" : "",
              phrase && !phraseIds.has(n.id) ? "dim" : "",
              selectedId === n.id ? "sel" : "",
              diff?.added.has(n.id) ? "diff-add" : "",
              diff?.fingering.has(n.id) ? "diff-fing" : "",
            ].join(" ");
            return (
              <g key={n.id}>
                <line
                  ref={(el) => {
                    if (el) susEls.current.set(n.id, el);
                    else susEls.current.delete(n.id);
                  }}
                  className="tab-sustain"
                  x1={x + w / 2}
                  x2={Math.max(x + w / 2, x + tx(n.dur) - 2)}
                  y1={y}
                  y2={y}
                />
                <g
                  ref={(el) => {
                    if (el) noteEls.current.set(n.id, el);
                    else noteEls.current.delete(n.id);
                  }}
                  className={cls}
                  data-note={n.id}
                  data-string={n.string ?? ""}
                  data-fret={n.fret ?? ""}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelect(n.id);
                    player.seek(n.t + offset);
                  }}
                >
                  <title>
                    {`${unassigned ? `${noteName(n.midi)} sin cuerda asignada (${n.outOfRange ? "fuera de rango" : "no cabe en una cuerda libre"})` : `Cuerda ${n.string}, traste ${n.fret}`} · confianza ${(n.confidence * 100).toFixed(0)} % · digitación ${(n.fingeringConfidence * 100).toFixed(0)} %${n.edited ? " · editada" : " · estimada"}`}
                  </title>
                  <rect x={x - w / 2} y={y - 11} width={w} height={22} rx={6} />
                  <text x={x} y={y}>
                    {label}
                  </text>
                  {sym && (
                    <text className="tech" x={x + w / 2 + 2} y={y - 14} textAnchor="start">
                      {sym}
                      {n.techniques.find((t) => t.type === "bend")?.cents ? ` ${(n.techniques.find((t) => t.type === "bend")!.cents! / 100).toString()}` : ""}
                    </text>
                  )}
                  {n.edited && <circle className="edited" cx={x - w / 2} cy={y - 11} r={3} />}
                </g>
              </g>
            );
          })}
        </g>
        <line x1={VIEW_W * CURSOR_FRAC} x2={VIEW_W * CURSOR_FRAC} y1={8} y2={height - 8} stroke="#22d3ee" strokeWidth={2.5} pointerEvents="none" />
      </svg>
    </div>
  );
});
