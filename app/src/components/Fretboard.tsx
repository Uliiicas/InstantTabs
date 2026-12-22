import { memo, useEffect, useMemo, useRef, useState } from "react";
import type { NoteEvent, Phrase, Settings, TechniqueType } from "../types";
import type { Player } from "../lib/player";
import { DOUBLE_INLAYS, fretCenter, fretX, INLAYS } from "../lib/fretboard";
import { guessScale, NOTE_NAMES, openMidi } from "../lib/music";
import { dipAt, fretAt, legatoSource, pullAt, slideFrom, stringPulls, tapFade, techniqueText } from "../lib/techniques";

interface Props {
  settings: Settings;
  phrase: Phrase | null;
  notes: NoteEvent[]; // notas de la frase actual
  player: Player;
}

const W = 1400;
const H = 250;
const X0 = 70;
const WIDTH = W - X0 - 30;
const Y0 = 34;
const FH = 150;

/** Dedo que pisa la cuerda en (x, y); llega desde arriba. */
function Finger({ x, y }: { x: number; y: number }) {
  return (
    <g data-kind="finger">
      <rect x={x - 17} y={y - 58} width={34} height={76} rx={17} fill="#e0a582" stroke="#8a5a41" strokeWidth={1.5} />
      <path d={`M${x - 9} ${y - 34}q9 5 18 0M${x - 8} ${y - 29}q8 4 16 0`} fill="none" stroke="#8a5a41" strokeWidth={1.3} />
    </g>
  );
}

/** Diapasón horizontal: cuerdas, trastes, marcadores, zona de mano, escala, tónicas y notas activas.
 * Formas distintas por categoría: escala = círculo menta hueco, tónica = rombo coral,
 * nota activa = círculo cian relleno con el traste, zona de la mano = banda translúcida.
 * Las técnicas se mueven con el reloj: en un bend el dedo tira de la cuerda hacia abajo (a más semitonos,
 * más baja), en un vibrato la hace oscilar, en un slide se desliza y en los ligados cae o se retira. */
export const Fretboard = memo(function Fretboard({ settings, phrase, notes, player }: Props) {
  const nStr = settings.tuning.length;
  const frets = settings.frets - settings.capo;
  const left = settings.leftHanded;
  const offset = settings.tabOffsetMs / 1000;
  const activeEls = useRef(new Map<string, SVGGElement>());
  const last = useRef(new Set<string>());
  const stringEls = useRef<(SVGPathElement | null)[]>([]);

  const fx = (f: number) => {
    const x = fretX(f, frets, X0, WIDTH);
    return left ? X0 + WIDTH - (x - X0) : x;
  };
  const cx = (f: number) => {
    const x = fretCenter(f, frets, X0, WIDTH);
    return left ? X0 + WIDTH - (x - X0) : x;
  };
  const spacing = FH / (nStr - 1);
  const sy = (s: number) => Y0 + (s - 1) * spacing;
  const xa = Math.min(fx(0), fx(frets));
  const xb = Math.max(fx(0), fx(frets));
  const stringPath = (s: number, x = xa, dy = 0) =>
    dy > 0.1 ? `M${xa} ${sy(s)}L${x} ${sy(s) + dy}L${xb} ${sy(s)}` : `M${xa} ${sy(s)}H${xb}`;

  // Cuántas notas de la frase ya empezaron: solo cambia en cada ataque (no en cada fotograma).
  const sorted = useMemo(() => [...notes].sort((a, b) => a.t - b.t), [notes]);
  const [heardCount, setHeardCount] = useState(0);
  useEffect(() => {
    const upd = (t: number) => {
      let k = 0;
      while (k < sorted.length && sorted[k].t + offset <= t + 0.01) k++;
      setHeardCount((c) => (c === k ? c : k));
    };
    upd(player.time);
    return player.on(upd);
  }, [sorted, offset, player]);

  const heard = useMemo(() => sorted.slice(0, heardCount), [sorted, heardCount]);
  // Escala estimada con lo que ya sonó en la frase; se actualiza a medida que avanza.
  const guess = useMemo(() => guessScale(heard, phrase?.tonic ?? null), [heard, phrase?.tonic]);

  // Zona de la mano: últimas notas tocadas y las próximas que vienen.
  const hand = useMemo(() => {
    const around = [...heard.slice(-6), ...sorted.slice(heardCount, heardCount + 3)];
    const fr = around.filter((n) => n.fret != null && n.fret > 0).map((n) => n.fret as number);
    if (!fr.length) return null;
    return { lo: Math.min(...fr), hi: Math.max(...fr) };
  }, [heard, sorted, heardCount]);

  // Solo se marca la escala alrededor de la mano, no en todo el diapasón.
  const scaleDots = useMemo(() => {
    if (!guess || !hand) return [];
    const set = new Set(guess.steps.map((s) => (guess.tonic + s) % 12));
    const lo = Math.max(0, hand.lo - 2);
    const hi = Math.min(frets, hand.hi + 2);
    const out: { s: number; f: number; tonic: boolean }[] = [];
    for (let s = 1; s <= nStr; s++) {
      const om = openMidi(settings, s);
      for (let f = lo; f <= hi; f++) {
        const pc = (om + f) % 12;
        if (set.has(pc)) out.push({ s, f, tonic: pc === guess.tonic });
      }
    }
    return out;
  }, [guess, hand, settings, nStr, frets]);

  useEffect(() => {
    const apply = (t: number) => {
      const now = new Set<string>();
      for (const n of notes) {
        const s = n.t + offset;
        if (s <= t && t < s + Math.max(n.dur, 0.08)) now.add(n.id);
      }
      for (const id of last.current) if (!now.has(id)) activeEls.current.get(id)?.setAttribute("visibility", "hidden");
      for (const id of now) activeEls.current.get(id)?.setAttribute("visibility", "visible");
      last.current = now;

      // Técnicas: posición del dedo y de la cuerda en este instante.
      const act = notes
        .filter((n) => now.has(n.id) && n.string != null && n.fret != null)
        .map((n) => {
          const dt = t - n.t - offset;
          return { n, dt, fret: fretAt(n, dt), string: n.string!, x: cx(fretAt(n, dt)), dy: dipAt(n, dt) };
        });
      const pulls = stringPulls(act, nStr, spacing);
      pulls.forEach((p, i) => {
        const d = stringPath(i + 1, p?.x, p?.dy);
        const el = stringEls.current[i];
        if (el && el.getAttribute("d") !== d) el.setAttribute("d", d);
      });
      for (const { n, dt, fret, string, x } of act) {
        const el = activeEls.current.get(n.id);
        const part = (name: string) => el?.querySelector(`[data-part=${name}]`);
        const drop = n.techniques.some((k) => k.type === "hammer") ? -24 * tapFade(dt, 0.09) : 0;
        const dy = pullAt(pulls[string - 1], x, xa, xb) + drop;
        part("finger")?.setAttribute("transform", `translate(${(x - cx(n.fret!)).toFixed(1)} ${dy.toFixed(1)})`);
        const label = part("fret");
        const num = String(Math.round(fret));
        if (label && label.textContent !== num) label.textContent = num;
        const fade = tapFade(dt);
        const ring = part("ring");
        ring?.setAttribute("r", (32 - 17 * fade).toFixed(1));
        ring?.setAttribute("opacity", fade.toFixed(2));
        const ghost = part("ghost");
        ghost?.setAttribute("transform", `translate(0 ${(26 * (1 - fade)).toFixed(1)})`);
        ghost?.setAttribute("opacity", fade.toFixed(2));
      }
    };
    apply(player.time);
    return player.on(apply);
  }, [notes, offset, player, nStr, frets, left]);

  return (
    <div className="col" style={{ gap: 4 }}>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Diapasón" data-testid="fretboard">
        <rect x={Math.min(fx(0), fx(frets))} y={Y0 - 14} width={Math.abs(fx(frets) - fx(0))} height={FH + 28} rx={6} fill="#141d33" />
        {hand && (
          <rect
            data-testid="hand-zone"
            x={Math.min(fx(Math.max(0, hand.lo - 1)), fx(Math.min(frets, hand.hi)))}
            y={Y0 - 14}
            width={Math.abs(fx(Math.min(frets, hand.hi)) - fx(Math.max(0, hand.lo - 1)))}
            height={FH + 28}
            fill="rgba(34,211,238,0.08)"
            stroke="rgba(34,211,238,0.35)"
            strokeDasharray="5 4"
          />
        )}
        {INLAYS.filter((f) => f <= frets).map((f) => (
          <circle key={f} cx={cx(f)} cy={Y0 + FH / 2} r={6} fill="#2a3756" />
        ))}
        {DOUBLE_INLAYS.filter((f) => f <= frets).map((f) => (
          <g key={f}>
            <circle cx={cx(f)} cy={Y0 + FH * 0.3} r={6} fill="#2a3756" />
            <circle cx={cx(f)} cy={Y0 + FH * 0.7} r={6} fill="#2a3756" />
          </g>
        ))}
        {Array.from({ length: frets + 1 }, (_, f) => (
          <g key={f}>
            <line x1={fx(f)} x2={fx(f)} y1={Y0 - 14} y2={Y0 + FH + 14} stroke={f === 0 ? "#e2e8f0" : "#55627f"} strokeWidth={f === 0 ? 6 : 2} />
            {f > 0 && (
              <text x={cx(f)} y={Y0 + FH + 36} fill={hand && f >= hand.lo && f <= hand.hi ? "#e2e8f0" : "#8c98ac"} fontSize={15} fontWeight={600} textAnchor="middle">
                {f + settings.capo}
              </text>
            )}
          </g>
        ))}
        {Array.from({ length: nStr }, (_, i) => (
          <path
            key={i}
            data-string-line={i + 1}
            ref={(el) => {
              stringEls.current[i] = el;
            }}
            d={stringPath(i + 1)}
            fill="none"
            stroke="#a7b1c6"
            strokeWidth={1 + (i * 1.4) / (nStr - 1)}
            strokeLinejoin="round"
          />
        ))}
        {scaleDots.map(({ s, f, tonic }) => {
          const x = cx(f);
          const y = sy(s);
          const op = 1;
          return tonic ? (
            <rect
              key={`${s}-${f}`}
              data-kind="tonic"
              x={x - 8}
              y={y - 8}
              width={16}
              height={16}
              transform={`rotate(45 ${x} ${y})`}
              fill="none"
              stroke="#fb7185"
              strokeWidth={2.6}
              opacity={op}
            />
          ) : (
            <circle key={`${s}-${f}`} data-kind="scale" cx={x} cy={y} r={8} fill="none" stroke="#6ee7b7" strokeWidth={2.4} opacity={op} />
          );
        })}
        {notes.map((n) => {
          if (n.string == null || n.fret == null) return null;
          const x = cx(n.fret);
          const y = sy(n.string);
          const text = techniqueText(n);
          const from = slideFrom(n);
          const src = legatoSource(n, notes);
          const srcX = src ? cx(src.fret!) : 0;
          // El texto va al lado contrario del que viene el slide y nunca se sale del dibujo.
          const textLeft = x > W - 260 || (from != null && cx(from) > x);
          const has = (type: TechniqueType) => n.techniques.some((t) => t.type === type);
          return (
            <g
              key={n.id}
              data-active-note={n.id}
              data-string={n.string}
              data-fret={n.fret}
              visibility="hidden"
              ref={(el) => {
                if (el) activeEls.current.set(n.id, el);
                else activeEls.current.delete(n.id);
              }}
            >
              {from != null && (
                <line data-kind="slide" x1={cx(from)} x2={x} y1={y} y2={y} stroke="#fbbf24" strokeWidth={5} strokeLinecap="round" opacity={0.6} />
              )}
              {src && (
                <path data-kind="legato" d={`M${srcX} ${y - 16}Q${(srcX + x) / 2} ${y - 44} ${x} ${y - 16}`} fill="none" stroke="#fbbf24" strokeWidth={2.5} strokeDasharray="5 4" />
              )}
              {src && src.fret! > 0 && has("pull") && (
                <g data-part="ghost">
                  <Finger x={srcX} y={y} />
                </g>
              )}
              {has("hammer") && <circle data-part="ring" cx={x} cy={y} r={15} fill="none" stroke="#22d3ee" strokeWidth={3} />}
              <g data-part="finger">
                {text && n.fret > 0 && <Finger x={x} y={y} />}
                {text && (
                  <text
                    data-kind="technique"
                    x={textLeft ? x - 24 : x + 24}
                    y={y + 1}
                    textAnchor={textLeft ? "end" : "start"}
                    fill="#fbbf24"
                    stroke="#0b1222"
                    strokeWidth={5}
                    paintOrder="stroke"
                    fontSize={16}
                    fontWeight={800}
                    dominantBaseline="central"
                  >
                    {text}
                  </text>
                )}
                <circle cx={x} cy={y} r={15} fill="#22d3ee" />
                <text data-part="fret" x={x} y={y} fill="#04121a" fontSize={15} fontWeight={800} textAnchor="middle" dominantBaseline="central">
                  {n.fret}
                </text>
              </g>
            </g>
          );
        })}
        {Array.from({ length: nStr }, (_, i) => (
          <text key={i} x={left ? W - 16 : 16} y={sy(i + 1)} fill="#8c98ac" fontSize={13} dominantBaseline="central" textAnchor="middle">
            {i + 1}
          </text>
        ))}
      </svg>
      <div className="legend">
        <span>
          <svg width="18" height="18"><circle cx="9" cy="9" r="7" fill="#22d3ee" /></svg> nota activa
        </span>
        <span>
          <svg width="18" height="18"><circle cx="9" cy="9" r="6" fill="none" stroke="#6ee7b7" strokeWidth="2.2" /></svg>{" "}
          <span data-testid="scale-now">
            {guess
              ? `Escala ahora: ${NOTE_NAMES[guess.tonic]} ${guess.scale} (probable, ${guess.heard} notas)`
              : "Escala: se mostrará cuando suenen al menos 3 alturas distintas de la frase"}
          </span>
        </span>
        <span>
          <svg width="18" height="18"><rect x="4" y="4" width="10" height="10" transform="rotate(45 9 9)" fill="none" stroke="#fb7185" strokeWidth="2.2" /></svg> tónica
        </span>
        <span>
          <svg width="22" height="14"><rect x="1" y="1" width="20" height="12" fill="rgba(34,211,238,0.12)" stroke="rgba(34,211,238,0.5)" strokeDasharray="3 2" /></svg> zona de la mano
        </span>
        <span>
          <svg width="26" height="16"><path d="M1 3L13 12L25 3" fill="none" stroke="#a7b1c6" strokeWidth="1.8" /><circle cx="13" cy="11" r="4" fill="#e0a582" /></svg> dedo = técnica; en un bend, cuanto más baja la cuerda, más sube la nota
        </span>
        {settings.capo > 0 && <span>Cejilla en el traste {settings.capo}: números del mástil reales; la tablatura cuenta desde la cejilla.</span>}
      </div>
    </div>
  );
});
