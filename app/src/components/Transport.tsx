import { useEffect, useRef, useState } from "react";
import type { Player, Source } from "../lib/player";
import { formatTime } from "../lib/music";

export interface TransportState {
  rate: number;
  source: Source;
  loopMode: "off" | "phrase" | "ab";
  a: number | null;
  b: number | null;
  metronome: boolean;
  countIn: boolean;
  volMedia: number;
  volMetro: number;
  volSynth: number;
}

interface Props {
  player: Player;
  st: TransportState;
  set: (patch: Partial<TransportState>) => void;
  hasStem: boolean;
  stemLabel?: string;
  phraseLabel: string;
  onPrev: () => void;
  onNext: () => void;
}

const SOURCE_LABEL: Record<Source, string> = {
  original: "Audio original",
  stem: "Guitarra separada",
  synth: "Síntesis de la tab",
};

export function Transport({ player, st, set, hasStem, stemLabel, phraseLabel, onPrev, onNext }: Props) {
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [dur, setDur] = useState(0);
  const scrubbing = useRef(false);
  useEffect(() => {
    let last = 0;
    return player.on((time, pl) => {
      const now = performance.now();
      if (now - last > 100 || pl !== playing) {
        last = now;
        if (!scrubbing.current) setT(time);
        setPlaying(pl);
        setDur(player.duration || 0);
      }
    });
  }, [player, playing]);

  return (
    <div className="panel transport ws-transport" data-testid="transport">
      <div className="row">
        <button className="icon" onClick={onPrev} title="Frase anterior (←)" aria-label="Frase anterior">
          ⏮
        </button>
        <button className="primary icon" onClick={() => player.toggle()} title="Reproducir/pausar (Espacio)" aria-label={playing ? "Pausar" : "Reproducir"} data-testid="play">
          {playing ? "❚❚" : "▶"}
        </button>
        <button className="icon" onClick={onNext} title="Frase siguiente (→)" aria-label="Frase siguiente">
          ⏭
        </button>
        <span className="time" data-testid="time">
          {formatTime(t)} / {formatTime(dur)}
        </span>
        <input
          className="scrub grow"
          type="range"
          min={0}
          max={dur || 1}
          step={0.01}
          value={t}
          aria-label="Posición"
          onPointerDown={() => (scrubbing.current = true)}
          onPointerUp={() => (scrubbing.current = false)}
          onChange={(e) => {
            setT(+e.target.value);
            player.seek(+e.target.value);
          }}
        />
        <span className="badge srcbadge cyan" title="Fuente de audio activa">
          ♪ {st.source === "stem" && stemLabel ? stemLabel : SOURCE_LABEL[st.source]}
        </span>
      </div>
      <div className="row">
        <div className="seg" role="group" aria-label="Bucle">
          <button className={st.loopMode === "phrase" ? "on" : ""} onClick={() => set({ loopMode: st.loopMode === "phrase" ? "off" : "phrase" })} title="Bucle de frase (L)">
            🔁 Frase
          </button>
          <button className={st.loopMode === "ab" ? "on" : ""} onClick={() => set({ loopMode: st.loopMode === "ab" ? "off" : "ab" })} disabled={st.a == null || st.b == null} title="Bucle A–B">
            A–B
          </button>
        </div>
        <button onClick={() => set({ a: +t.toFixed(3), loopMode: st.b != null && st.b > t ? "ab" : st.loopMode })} title="Marcar A ([)">
          A {st.a != null ? formatTime(st.a) : "—"}
        </button>
        <button onClick={() => set({ b: +t.toFixed(3), loopMode: st.a != null && st.a < t ? "ab" : st.loopMode })} title="Marcar B (])">
          B {st.b != null ? formatTime(st.b) : "—"}
        </button>
        {st.a != null && (
          <input type="number" step={0.05} aria-label="Punto A (s)" value={st.a} onChange={(e) => set({ a: +e.target.value })} />
        )}
        {st.b != null && (
          <input type="number" step={0.05} aria-label="Punto B (s)" value={st.b} onChange={(e) => set({ b: +e.target.value })} />
        )}
        <span className="muted small">{phraseLabel}</span>
        <span className="grow" />
        <label className="row">
          Velocidad
          <input
            type="range"
            min={0.25}
            max={1.5}
            step={0.05}
            value={st.rate}
            aria-label="Velocidad"
            onChange={(e) => set({ rate: +e.target.value })}
          />
          <strong style={{ minWidth: 48, color: "var(--text)" }} data-testid="rate">
            {st.rate.toFixed(2)}×
          </strong>
        </label>
        {[0.5, 0.75, 1].map((r) => (
          <button key={r} className={Math.abs(st.rate - r) < 0.001 ? "on" : ""} onClick={() => set({ rate: r })}>
            {r}×
          </button>
        ))}
      </div>
      <div className="row">
        <div className="seg" role="group" aria-label="Fuente de audio">
          <button className={st.source === "original" ? "on" : ""} onClick={() => set({ source: "original" })} title="1">
            Original
          </button>
          <button
            className={st.source === "stem" ? "on" : ""}
            onClick={() => set({ source: "stem" })}
            disabled={!hasStem}
            title={hasStem ? "2 · pista separada por Demucs (estimación, puede tener sangrado)" : "No hay guitarra separada para este proyecto"}
          >
            Guitarra separada
          </button>
          <button className={st.source === "synth" ? "on" : ""} onClick={() => set({ source: "synth" })} title="3 · comprueba lo transcrito">
            Síntesis de la tab
          </button>
        </div>
        <label className="row">
          Vol. {st.source === "synth" ? "síntesis" : "medio"}
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={st.source === "synth" ? st.volSynth : st.volMedia}
            onChange={(e) => set(st.source === "synth" ? { volSynth: +e.target.value } : { volMedia: +e.target.value })}
          />
        </label>
        <span className="grow" />
        <button className={st.metronome ? "on" : ""} onClick={() => set({ metronome: !st.metronome })} title="Metrónomo (M)">
          𝅘𝅥 Metrónomo
        </button>
        <label className="row small">
          <input type="checkbox" checked={st.countIn} onChange={(e) => set({ countIn: e.target.checked })} /> Cuenta previa
        </label>
        <label className="row">
          Vol. clic
          <input type="range" min={0} max={1} step={0.05} value={st.volMetro} onChange={(e) => set({ volMetro: +e.target.value })} />
        </label>
      </div>
    </div>
  );
}
