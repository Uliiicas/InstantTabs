import { memo, useEffect, useMemo, useRef, useState } from "react";
import type { NoteEvent, Phrase, Settings, Timing } from "../types";
import type { Player } from "../lib/player";
import { beatGrid } from "../lib/beats";
import { noteName } from "../lib/music";
import {
  BEND_ARROW_PX,
  bendText,
  hasTech,
  isBend,
  isUnassigned,
  labelWidth,
  layoutTab,
  noteLabel,
  tapeSpeed,
  wavePath,
  type TabColumn,
  type TabLayout,
} from "../lib/tabLayout";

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

/** Altura de las puntas de flecha de los bends: por encima de la 1ª cuerda y fuera de las demás notas. */
const BEND_Y = 27;
const H_TOP = 60;
const GAP = 30;
const GUTTER = 38;
/** Las notas más cortas no llevan línea de duración: en un pasaje rápido serían solo ruido entre los números. */
const SUSTAIN_MIN_S = 0.25;
/** El cursor va cerca de la izquierda para que se vea más de lo que viene. */
const CURSOR_FRAC = 0.22;

/** Tablatura desplazable bajo un cursor fijo. El desplazamiento y el resaltado se aplican
 * directamente al DOM en cada fotograma a partir del reloj del medio (sin re-render de React). */
export const TabView = memo(function TabView(props: Props) {
  const { notes, phrases, currentPhrase, timing, settings, player, selectedId, onSelect, zoom, diff } = props;
  const nStr = settings.tuning.length;
  const hasUnassigned = notes.some((n) => n.string == null);
  const height = H_TOP + (nStr - 1) * GAP + (hasUnassigned ? 58 : 34);
  const speed = useMemo(() => tapeSpeed(notes), [notes]);
  const pxs = speed * zoom; // píxeles por segundo, los mismos en toda la canción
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

  // Compases y pulsos en el intervalo de las notas
  const grid = useMemo(() => {
    if (!notes.length) return { bars: [] as { t: number; num: number }[], beats: [] as number[] };
    const period = 60 / timing.bpm;
    const t0 = Math.min(...notes.map((n) => n.t)) + offset - 4 * period;
    const t1 = Math.max(...notes.map((n) => n.t + n.dur)) + offset + 4 * period;
    const bars: { t: number; num: number }[] = [];
    const beats: number[] = [];
    const g = beatGrid(timing);
    const k0 = Math.floor(g.pos(t0));
    const k1 = Math.ceil(g.pos(t1));
    if (k1 - k0 > 20000) return { bars, beats };
    for (let k = k0; k <= k1; k++) {
      const t = g.at(k);
      if (((k % timing.beatsPerBar) + timing.beatsPerBar) % timing.beatsPerBar === 0) bars.push({ t, num: k / timing.beatsPerBar + 1 });
      else beats.push(t);
    }
    return { bars, beats };
  }, [notes, timing, offset]);

  // La posición se calcula en el reloj de las notas; el desfase de la tab solo cambia a qué hora se lee.
  const layout = useMemo(
    () => layoutTab(notes, grid.bars.map((b) => b.t - offset), pxs),
    [notes, grid, offset, pxs],
  );
  const tx = (t: number) => layout.xAt(t - offset);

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
        const x = VIEW_W * CURSOR_FRAC - layout.xAt(t - offset);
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
  }, [notes, offset, player, layout, VIEW_W]);

  return (
    <div className="tabwrap" data-testid="tab" ref={wrap}>
      <svg viewBox={`0 0 ${VIEW_W} ${height}`} width={VIEW_W} height={height} role="img" aria-label="Tablatura">
        {Array.from({ length: nStr }, (_, i) => (
          <line key={i} x1={0} x2={VIEW_W} y1={sy(i + 1)} y2={sy(i + 1)} stroke="#33415f" strokeWidth={1.2} />
        ))}
        {/* Debajo de los números, para no taparlos justo cuando suenan */}
        <line x1={VIEW_W * CURSOR_FRAC} x2={VIEW_W * CURSOR_FRAC} y1={8} y2={height - 8} stroke="#22d3ee" strokeWidth={2.5} pointerEvents="none" />
        <g ref={content}>
          {grid.beats.map((t) => (
            <line key={`b${t}`} x1={tx(t)} x2={tx(t)} y1={sy(nStr) + 8} y2={sy(nStr) + 13} stroke="#4a5876" strokeWidth={1.4} />
          ))}
          {grid.bars.map((b, i) => (
            <g key={`B${b.t}`} data-kind="bar">
              <line x1={layout.bars[i]} x2={layout.bars[i]} y1={sy(1)} y2={sy(nStr)} stroke="#6c7a98" strokeWidth={1.4} />
              {b.num > 0 && (
                <text className="tab-barnum" x={layout.bars[i]} y={sy(nStr) + 16}>
                  {b.num}
                </text>
              )}
            </g>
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
            const unassigned = isUnassigned(n);
            const ci = layout.columnOf.get(n.id)!;
            const x = layout.columns[ci].x;
            // Notas sin cuerda (fuera de rango o sin cuerda libre): fila aparte bajo la tab, editables.
            const y = unassigned ? sy(nStr) + 38 : sy(n.string!);
            const w = labelWidth(n);
            const est = !n.edited && n.confidence < 0.6;
            const bend = isBend(n);
            const end = sustainEnd(n, ci, layout);
            const cls = [
              "tab-note",
              bend ? "bend" : "",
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
                  x2={bend || n.dur < SUSTAIN_MIN_S ? x + w / 2 : Math.max(x + w / 2, end)}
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
                  <Techniques n={n} x={x} y={y} w={w} end={end} ci={ci} layout={layout} />
                  <rect x={x - w / 2} y={y - 11} width={w} height={22} rx={6} />
                  <text x={x} y={y}>
                    {noteLabel(n)}
                  </text>
                  {n.edited && <circle className="edited" cx={x - w / 2} cy={y - 11} r={3} />}
                </g>
              </g>
            );
          })}
        </g>
        <rect x={0} y={0} width={GUTTER} height={height} fill="#0b1222" />
        <line x1={GUTTER} x2={GUTTER} y1={sy(1)} y2={sy(nStr)} stroke="#6c7a98" strokeWidth={1.4} />
        <text x={GUTTER / 2} y={sy(1) + ((nStr - 1) * GAP) / 2} fill="#8c98ac" fontSize={11} fontWeight={700} textAnchor="middle" dominantBaseline="central">
          TAB
        </text>
      </svg>
    </div>
  );
});

/** Hasta dónde se dibuja que la nota sigue sonando: su final, o la siguiente nota que usaría ese lugar. */
function sustainEnd(n: NoteEvent, ci: number, { columns, xAt }: TabLayout): number {
  const bend = isBend(n);
  let end = xAt(n.t + n.dur) - 2;
  for (let i = ci + 1; i < columns.length && columns[i].left < end + 6; i++) {
    // El bend se sostiene arriba, donde también van las flechas de las demás cuerdas.
    if (bend || columns[i].notes.some((m) => m.string === n.string)) end = columns[i].left - 6;
  }
  return end;
}

/** Nota de la que sale un ligado: la que indicó el motor o la anterior en esa cuerda. */
function legatoColumn(n: NoteEvent, ci: number, layout: TabLayout): { col: TabColumn; from: NoteEvent } | null {
  const marked = n.legatoFrom ? layout.columnOf.get(n.legatoFrom) : undefined;
  for (let i = marked ?? ci - 1; i >= 0 && i < ci && n.t - layout.columns[i].t < 1.5; i--) {
    const from = layout.columns[i].notes.find((m) => m.string === n.string);
    if (from) return { col: layout.columns[i], from };
  }
  return null;
}

/** Signos de las técnicas. Solo el bend sube con una flecha hasta lo alto de la tablatura y va en ámbar;
 * los demás se quedan junto a su nota. */
function Techniques({ n, x, y, w, end, ci, layout }: { n: NoteEvent; x: number; y: number; w: number; end: number; ci: number; layout: TabLayout }) {
  if (!n.techniques.length) return null;
  const r = x + w / 2;
  const bend = isBend(n);
  const tip = r + BEND_ARROW_PX;
  const release = hasTech(n, "release");
  const text = bend ? bendText(n) : "";
  const holdFrom = tip + Math.max(text.length * 3.4, release ? 20 : 0) + 4;
  const slide = hasTech(n, "slide_up") ? 1 : hasTech(n, "slide_down") ? -1 : 0;
  const legato = hasTech(n, "hammer") ? "h" : hasTech(n, "pull") ? "p" : "";
  const src = legato ? legatoColumn(n, ci, layout) : null;
  const l = x - w / 2;
  const x0 = src ? src.col.x + labelWidth(src.from) / 2 - 3 : l - 14;
  return (
    <>
      {bend && (
        <g className="tab-bend" data-kind="bend">
          {hasTech(n, "bend") ? (
            <path d={`M${r + 1} ${y}Q${tip} ${y} ${tip} ${BEND_Y + 7}`} />
          ) : (
            <path d={`M${x} ${y - 11}V${BEND_Y}H${tip}`} strokeDasharray="3 3" />
          )}
          {hasTech(n, "bend") && <path className="head" d={`M${tip} ${BEND_Y}l-5 9h10z`} />}
          {release && (
            <>
              <path d={`M${tip} ${BEND_Y + 1}Q${tip + 16} ${BEND_Y + 1} ${tip + 16} ${y - 9}`} />
              <path className="head" d={`M${tip + 16} ${y - 2}l-5 -9h10z`} />
            </>
          )}
          <text x={tip} y={BEND_Y - 12}>
            {text}
          </text>
          {!release && !hasTech(n, "vibrato") && end > holdFrom + 24 && (
            <path d={`M${holdFrom} ${BEND_Y - 12}H${end}`} strokeDasharray="4 4" opacity={0.7} />
          )}
        </g>
      )}
      {hasTech(n, "vibrato") && (
        <path
          className="tab-tech"
          data-kind="vibrato"
          d={bend ? wavePath(holdFrom, Math.max(end, holdFrom + 18), BEND_Y - 12) : wavePath(r + 1, Math.max(end, r + 20), y - 13)}
        />
      )}
      {slide !== 0 && <path className="tab-tech" data-kind="slide" d={`M${l - 15} ${y + 7 * slide}L${l - 3} ${y - 7 * slide}`} />}
      {legato && (
        <g data-kind="legato">
          <path className="tab-tech" d={`M${x0} ${y - 11}Q${(x0 + l + 3) / 2} ${y - 20} ${l + 3} ${y - 11}`} />
          <text className="tech" x={(x0 + l + 3) / 2} y={y - 22}>
            {legato}
          </text>
        </g>
      )}
    </>
  );
}
