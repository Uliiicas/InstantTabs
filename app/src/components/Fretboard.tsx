import { memo, useEffect, useMemo, useRef, useState } from "react";
import type { NoteEvent, Phrase, Settings } from "../types";
import type { Player } from "../lib/player";
import { DOUBLE_INLAYS, fretCenter, fretX, INLAYS } from "../lib/fretboard";
import { guessScale, NOTE_NAMES, openMidi } from "../lib/music";

interface Props {
  settings: Settings;
  phrase: Phrase | null;
  notes: NoteEvent[]; // notas de la frase actual
  player: Player;
}

const W = 1400;
const H = 230;
const X0 = 70;
const WIDTH = W - X0 - 30;
const Y0 = 34;
const FH = 150;

/** Diapasón horizontal: cuerdas, trastes, marcadores, zona de mano, escala, tónicas y notas activas.
 * Formas distintas por categoría: escala = círculo menta hueco, tónica = rombo coral,
 * nota activa = círculo cian relleno con el traste, zona de la mano = banda translúcida. */
export const Fretboard = memo(function Fretboard({ settings, phrase, notes, player }: Props) {
  const nStr = settings.tuning.length;
  const frets = settings.frets - settings.capo;
  const left = settings.leftHanded;
  const offset = settings.tabOffsetMs / 1000;
  const activeEls = useRef(new Map<string, SVGGElement>());
  const last = useRef(new Set<string>());

  const fx = (f: number) => {
    const x = fretX(f, frets, X0, WIDTH);
    return left ? X0 + WIDTH - (x - X0) : x;
  };
  const cx = (f: number) => {
    const x = fretCenter(f, frets, X0, WIDTH);
    return left ? X0 + WIDTH - (x - X0) : x;
  };
  const sy = (s: number) => Y0 + ((s - 1) * FH) / (nStr - 1);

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
    };
    apply(player.time);
    return player.on(apply);
  }, [notes, offset, player]);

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
          <line key={i} x1={Math.min(fx(0), fx(frets))} x2={Math.max(fx(0), fx(frets))} y1={sy(i + 1)} y2={sy(i + 1)} stroke="#a7b1c6" strokeWidth={1 + (i * 1.4) / (nStr - 1)} />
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
              <circle cx={x} cy={y} r={15} fill="#22d3ee" />
              <text x={x} y={y} fill="#04121a" fontSize={15} fontWeight={800} textAnchor="middle" dominantBaseline="central">
                {n.fret}
              </text>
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
        {settings.capo > 0 && <span>Cejilla en el traste {settings.capo}: números del mástil reales; la tablatura cuenta desde la cejilla.</span>}
      </div>
    </div>
  );
});
