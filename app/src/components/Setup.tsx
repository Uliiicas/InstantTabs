import { useEffect, useRef, useState } from "react";
import { api, ApiError, pollJob } from "../api";
import type { Health, Job } from "../types";
import { formatTime, noteName, parseNote, STANDARD_TUNING } from "../lib/music";

const PRESETS: Record<string, number[]> = {
  "Estándar (E A D G B E)": STANDARD_TUNING,
  "Drop D (D A D G B E)": [38, 45, 50, 55, 59, 64],
  "Medio tono abajo (Eb)": [39, 44, 49, 54, 58, 63],
  "Un tono abajo (D)": [38, 43, 48, 53, 57, 62],
  "Open G (D G D G B D)": [38, 43, 50, 55, 59, 62],
  "7 cuerdas (B E A D G B E)": [35, 40, 45, 50, 55, 59, 64],
};

interface Props {
  media: any;
  onDone: (projectId: string) => void;
  onBack: () => void;
}

export function Setup({ media, onDone, onBack }: Props) {
  // null = sin tocar: se mira el video siempre que esté el detector de mástil aprendido. Con el
  // detector OpenCV (respaldo) queda apagado: falla con tomas reales (ver docs/PRUEBAS.md).
  const [videoChoice, setVideoChoice] = useState<boolean | null>(null);
  // Un enlace de YouTube o Instagram casi siempre es una grabación con banda: se propone
  // «Con banda» y separar la guitarra, que evita transcribir el bajo y los teclados.
  const [mode, setMode] = useState<"solo" | "band">(media.sourceKind ? "band" : "solo");
  const [useStem, setUseStem] = useState(true);
  const [trimStart, setTrimStart] = useState(0);
  const [trimEnd, setTrimEnd] = useState<number>(media.durationSec || 0);
  const [tuning, setTuning] = useState<number[]>(STANDARD_TUNING);
  const [tuningText, setTuningText] = useState(STANDARD_TUNING.map(noteName).join(" "));
  const [capo, setCapo] = useState(0);
  const [frets, setFrets] = useState(24);
  const [title, setTitle] = useState((media.title || media.fileName || "Proyecto").replace(/\.[^.]+$/, ""));
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const el = useRef<HTMLVideoElement & HTMLAudioElement>(null);
  const stop = useRef({ stop: false });

  useEffect(() => {
    api.health().then(setHealth).catch(() => undefined);
    return () => {
      stop.current.stop = true;
    };
  }, []);

  function applyTuningText(txt: string) {
    setTuningText(txt);
    const parts = txt.split(/[\s,]+/).filter(Boolean).map(parseNote);
    if (parts.length >= 4 && parts.length <= 8 && parts.every((x) => x !== null)) setTuning(parts as number[]);
  }

  function wantsVideo(h: Health | null) {
    const v = h?.checks.vision;
    return !!v?.ok && (videoChoice ?? !!v.learnedNeck);
  }

  async function start() {
    setError(null);
    // El estado puede no haber llegado todavía (la primera vez tarda): se espera para no perder
    // en silencio la separación ni el video.
    const h = health ?? (await api.health().catch(() => null));
    if (h && !health) setHealth(h);
    const params = {
      mode,
      useStem: mode === "band" && useStem && !!h?.checks.separator?.ok,
      trimStart,
      trimEnd: trimEnd >= (media.durationSec || 0) - 0.01 ? null : trimEnd,
      tuning,
      capo,
      frets,
    };
    try {
      const j = await api.startAnalysis(media.id, params, title, media.hasVideo && wantsVideo(h));
      setJob(j);
      const done = await pollJob(j.id, setJob, stop.current);
      if (done.state === "done") onDone(done.result.projectId);
      else if (done.state === "error") setError(new ApiError(done.error!.code, done.error!.message, done.error!.detail));
    } catch (e) {
      setError(e as ApiError);
    }
  }

  const running = job && (job.state === "running" || job.state === "queued");
  const sepOk = !!health?.checks.separator?.ok;
  const visionOk = !!health?.checks.vision?.ok;
  const learnedNeck = !!health?.checks.vision?.learnedNeck;
  const useVideo = wantsVideo(health);
  const parsed = tuningText.split(/[\s,]+/).filter(Boolean).map(parseNote);
  const tuningValid = parsed.length >= 4 && parsed.length <= 8 && parsed.every((x) => x !== null);

  return (
    <div className="home">
      <div className="row">
        <button onClick={onBack} disabled={!!running}>
          ← Volver
        </button>
        <h2 className="grow">Preparar análisis</h2>
      </div>
      <div className="setup">
        <div className="panel col">
          {media.hasVideo ? (
            <video ref={el} src={media.url} controls playsInline preload="metadata" />
          ) : (
            <audio ref={el} src={media.url} controls preload="metadata" />
          )}
          <div className="muted small">
            {media.fileName} · {formatTime(media.durationSec)} {media.hasVideo ? `· ${media.width}×${media.height}` : "· solo audio"}
            {!media.hasAudio && <span className="error"> · sin pista de audio</span>}
          </div>
          <div className="row">
            <div className="field">
              <label>Inicio del fragmento (s)</label>
              <div className="row">
                <input
                  type="number"
                  step={0.1}
                  min={0}
                  value={+trimStart.toFixed(2)}
                  onChange={(e) => setTrimStart(Math.max(0, +e.target.value))}
                />
                <button onClick={() => el.current && setTrimStart(+el.current.currentTime.toFixed(2))}>Usar posición</button>
              </div>
            </div>
            <div className="field">
              <label>Fin del fragmento (s)</label>
              <div className="row">
                <input
                  type="number"
                  step={0.1}
                  min={0}
                  value={+trimEnd.toFixed(2)}
                  onChange={(e) => setTrimEnd(Math.max(0, +e.target.value))}
                />
                <button onClick={() => el.current && setTrimEnd(+el.current.currentTime.toFixed(2))}>Usar posición</button>
              </div>
            </div>
          </div>
          <div className="muted small">El recorte no modifica el archivo: los tiempos siguen referidos al medio original.</div>
        </div>

        <div className="panel col" style={{ gap: 14 }}>
          <div className="field">
            <label>Título</label>
            <input type="text" value={title} onChange={(e) => setTitle(e.target.value)} />
          </div>
          <div className="field">
            <label>¿Qué suena?</label>
            <div className="seg">
              <button className={mode === "solo" ? "on" : ""} onClick={() => setMode("solo")}>
                Guitarra sola
              </button>
              <button className={mode === "band" ? "on" : ""} onClick={() => setMode("band")}>
                Con banda
              </button>
            </div>
            {mode === "band" && (
              <label className="row small" style={{ color: "var(--text)" }}>
                <input type="checkbox" checked={useStem && sepOk} disabled={!sepOk} onChange={(e) => setUseStem(e.target.checked)} />
                Separar la guitarra antes de transcribir (Demucs)
                {!sepOk && <span className="warn"> · no instalado: se analizará la mezcla</span>}
              </label>
            )}
          </div>
          {media.hasVideo && (
            <div className="field">
              <label>Posición en el mástil</label>
              <label className="row small" style={{ color: "var(--text)" }}>
                <input type="checkbox" data-testid="use-video" checked={useVideo} disabled={!visionOk} onChange={(e) => setVideoChoice(e.target.checked)} />
                Mirar el video para saber dónde pisa la mano (modo audiovisual)
              </label>
              <span className="muted small">
                {visionOk && !learnedNeck
                  ? "Apagado porque falta el detector de mástil aprendido, que se descarga al abrir la app con conexión. El de respaldo se equivoca con videos reales."
                  : visionOk
                  ? "Localiza el mástil y la mano y elige entre las posiciones posibles de cada nota. Se guarda también la versión solo de audio para comparar."
                  : `No disponible: ${health?.checks.vision?.message ?? "falta el módulo de visión"}`}
              </span>
            </div>
          )}
          <div className="field">
            <label>Afinación (grave → aguda)</label>
            <select
              value={Object.keys(PRESETS).find((k) => PRESETS[k].join() === tuning.join()) ?? ""}
              onChange={(e) => {
                const t = PRESETS[e.target.value];
                 if (t) {
                  setTuning(t);
                  setTuningText(t.map(noteName).join(" "));
                }
              }}
            >
              {Object.keys(PRESETS).map((k) => (
                <option key={k}>{k}</option>
              ))}
              <option value="">Personalizada</option>
            </select>
            <input type="text" aria-label="Afinación personalizada" value={tuningText} onChange={(e) => applyTuningText(e.target.value)} />
            {!tuningValid && <span className="error small">Usa notas como E2 A2 D3 G3 B3 E4</span>}
          </div>
          <div className="row">
            <div className="field">
              <label>Cejilla</label>
              <input type="number" min={0} max={12} value={capo} onChange={(e) => setCapo(Math.max(0, Math.min(12, +e.target.value)))} />
            </div>
            <div className="field">
              <label>Trastes</label>
              <input type="number" min={12} max={27} value={frets} onChange={(e) => setFrets(Math.max(12, Math.min(27, +e.target.value)))} />
            </div>
          </div>
          {!running && (
            <button className="primary" onClick={start} disabled={!media.hasAudio || trimEnd <= trimStart + 0.2 || !tuningValid}>
              Analizar {formatTime(Math.max(0, trimEnd - trimStart))} de audio
            </button>
          )}
          {job && (running || job.state === "cancelled") && (
            <div className="col" aria-live="polite">
              <div className="row">
                <span className="grow">{job.message}</span>
                {running && (
                  <button className="danger" onClick={() => api.cancelJob(job.id)}>
                    Cancelar
                  </button>
                )}
              </div>
              <div className="progress" role="progressbar" aria-valuenow={Math.round(job.progress * 100)}>
                <div style={{ width: `${job.progress * 100}%` }} />
              </div>
              {job.state === "cancelled" && (
                <button onClick={start} className="primary">
                  Reintentar
                </button>
              )}
            </div>
          )}
          {error && (
            <div className="col">
              <div className="error" role="alert">
                {error.message}
              </div>
              <button onClick={start}>Reintentar</button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
