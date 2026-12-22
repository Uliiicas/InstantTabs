import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, mediaUrl } from "../api";
import type { Calibration, NoteEvent, Project } from "../types";
import { useHistory } from "../lib/history";
import { Player } from "../lib/player";
import * as ops from "../lib/projectOps";
import { candidates, stringBusy, TECH_LABEL } from "../lib/music";
import { TabView } from "./TabView";
import { Fretboard } from "./Fretboard";
import { Transport, type TransportState } from "./Transport";
import { ExportPanel, Inspector, Shortcuts, TimingPanel, VersionsPanel } from "./Panels";
import { AudiovisualPanel, CALIBRATION_ORDER, NeckOverlay } from "./Audiovisual";

interface Props {
  initial: Project;
  onClose: () => void;
}

export function Workspace({ initial, onClose }: Props) {
  const hist = useHistory<Project>(initial);
  const project = hist.value;
  const version = ops.activeVersion(project);
  const notes = version.notes;
  const phrases = version.phrases;
  const offset = project.settings.tabOffsetMs / 1000;
  const player = useRef(new Player()).current;
  const mediaEl = useRef<HTMLVideoElement & HTMLAudioElement>(null);
  const stemEl = useRef<HTMLAudioElement>(null);
  const [phraseIdx, setPhraseIdx] = useState(0);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [zoom, setZoom] = useState(1);
  const [saveState, setSaveState] = useState<"guardado" | "guardando" | "pendiente" | "error">("guardado");
  const [toast, setToast] = useState<string | null>(null);
  const [compareWith, setCompareWith] = useState<string | null>(null);
  const [calibrating, setCalibrating] = useState(false);
  const [pending, setPending] = useState<Partial<Calibration>>({});
  const [showVision, setShowVision] = useState(true);
  const [missing, setMissing] = useState(!!initial.media.missing);
  const [mediaErr, setMediaErr] = useState<string | null>(null);
  const [st, setSt] = useState<TransportState>({
    rate: 1,
    source: "original",
    loopMode: "off",
    a: null,
    b: null,
    metronome: false,
    countIn: false,
    volMedia: 1,
    volMetro: 0.6,
    volSynth: 0.7,
  });
  const setTransport = useCallback((patch: Partial<TransportState>) => setSt((s) => ({ ...s, ...patch })), []);
  const commit = useCallback((fn: (p: Project) => Project) => hist.commit(fn), [hist]);

  const phrase = phrases[Math.min(phraseIdx, phrases.length - 1)] ?? null;
  const phraseNotes = useMemo(() => {
    if (!phrase) return [] as NoteEvent[];
    const ids = new Set(phrase.noteIds);
    return notes.filter((n) => ids.has(n.id));
  }, [phrase, notes]);
  const selected = notes.find((n) => n.id === selectedId) ?? null;

  // ---------------------------------------------------------------- reloj y reproductor
  useEffect(() => {
    if (mediaEl.current) player.attach(mediaEl.current);
    (window as any).__instanttabs = { player, project: () => projectRef.current };
    return () => player.detach();
  }, [player]);
  const projectRef = useRef(project);
  projectRef.current = project;

  useEffect(() => {
    player.notes = notes;
    player.timing = project.timing;
    player.tabOffset = offset;
  }, [player, notes, project.timing, offset]);

  useEffect(() => {
    player.setRate(st.rate);
    player.setSource(st.source);
    player.metronomeOn = st.metronome;
    player.countIn = st.countIn;
    player.volumes = { media: st.volMedia, metronome: st.volMetro, synth: st.volSynth };
    player.applyVolumes();
  }, [player, st.rate, st.source, st.metronome, st.countIn, st.volMedia, st.volMetro, st.volSynth]);

  useEffect(() => {
    if (st.loopMode === "phrase" && phrase) player.loop = { a: Math.max(0, phrase.start + offset - 0.15), b: phrase.end + offset + 0.1 };
    else if (st.loopMode === "ab" && st.a != null && st.b != null && st.b > st.a) player.loop = { a: st.a, b: st.b };
    else player.loop = null;
  }, [player, st.loopMode, st.a, st.b, phrase, offset]);

  // Frase actual a partir del reloj (solo provoca render cuando cambia)
  const loopRef = useRef(st.loopMode);
  loopRef.current = st.loopMode;
  useEffect(() => {
    return player.on((t) => {
      if (loopRef.current === "phrase") return;
      let idx = phrases.findIndex((p) => t >= p.start + offset - 0.25 && t <= p.end + offset + 0.25);
      if (idx < 0) {
        idx = phrases.findIndex((p) => p.start + offset > t);
        if (idx < 0) idx = phrases.length - 1;
      }
      setPhraseIdx((cur) => (cur === idx ? cur : Math.max(0, idx)));
    });
  }, [player, phrases, offset]);

  useEffect(() => {
    const g = project.stems?.guitar;
    player.setStem(g && stemEl.current ? stemEl.current : null, g?.offsetSec ?? 0);
  }, [player, project.stems]);

  // ---------------------------------------------------------------- autoguardado
  const first = useRef(true);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    setSaveState("pendiente");
    const h = setTimeout(async () => {
      setSaveState("guardando");
      try {
        await api.saveProject(project);
        setSaveState("guardado");
      } catch (e) {
        setSaveState("error");
        setToast((e as Error).message);
      }
    }, 600);
    return () => clearTimeout(h);
  }, [project]);
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => {
      if (saveState === "pendiente" || saveState === "guardando") e.preventDefault();
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [saveState]);
  useEffect(() => {
    if (!toast) return;
    const h = setTimeout(() => setToast(null), 4000);
    return () => clearTimeout(h);
  }, [toast]);

  // ---------------------------------------------------------------- navegación
  const goPhrase = useCallback(
    (i: number) => {
      if (!phrases.length) return;
      const k = Math.max(0, Math.min(phrases.length - 1, i));
      setPhraseIdx(k);
      player.seek(Math.max(0, phrases[k].start + offset - 0.15));
    },
    [phrases, player, offset],
  );

  // ---------------------------------------------------------------- teclado
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tgt = e.target as HTMLElement;
      if (tgt && (tgt.tagName === "INPUT" || tgt.tagName === "SELECT" || tgt.tagName === "TEXTAREA") && e.key !== "Escape") {
        if (!(tgt as HTMLInputElement).type || !["range", "checkbox"].includes((tgt as HTMLInputElement).type)) return;
      }
      const mod = e.metaKey || e.ctrlKey;
      if (mod && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) hist.redo();
        else hist.undo();
        return;
      }
      if (mod && e.key.toLowerCase() === "y") {
        e.preventDefault();
        hist.redo();
        return;
      }
      if (mod) return;
      switch (e.key) {
        case " ":
          e.preventDefault();
          player.toggle();
          break;
        case "ArrowLeft":
          e.preventDefault();
          if (e.altKey && selected) commit((p) => ops.moveNote(p, selected.id, -0.01));
          else if (e.shiftKey) player.seek(player.time - 2);
          else goPhrase(phraseIdx - (player.time > (phrase?.start ?? 0) + offset + 0.6 ? 0 : 1));
          break;
        case "ArrowRight":
          e.preventDefault();
          if (e.altKey && selected) commit((p) => ops.moveNote(p, selected.id, 0.01));
          else if (e.shiftKey) player.seek(player.time + 2);
          else goPhrase(phraseIdx + 1);
          break;
        case "ArrowUp":
        case "ArrowDown":
          if (selected?.string) {
            e.preventDefault();
            const dir = e.key === "ArrowUp" ? -1 : 1;
            const c = candidates(project.settings, selected.midi)
              .filter((x) => (dir < 0 ? x.string < selected.string! : x.string > selected.string!) && !stringBusy(notes, selected.t, x.string, selected.id))
              .sort((a, b) => Math.abs(a.string - selected.string!) - Math.abs(b.string - selected.string!))[0];
            if (c) commit((p) => ops.setPosition(p, selected.id, c.string, c.fret));
          }
          break;
        case "l":
        case "L":
          setTransport({ loopMode: st.loopMode === "phrase" ? "off" : "phrase" });
          break;
        case "[":
          setTransport({ a: +player.time.toFixed(3) });
          break;
        case "]":
          setTransport({ b: +player.time.toFixed(3), loopMode: st.a != null && st.a < player.time ? "ab" : st.loopMode });
          break;
        case "-":
          setTransport({ rate: Math.max(0.25, +(st.rate - 0.05).toFixed(2)) });
          break;
        case "+":
        case "=":
          setTransport({ rate: Math.min(1.5, +(st.rate + 0.05).toFixed(2)) });
          break;
        case "m":
        case "M":
          setTransport({ metronome: !st.metronome });
          break;
        case "1":
          setTransport({ source: "original" });
          break;
        case "2":
          if (project.stems?.guitar) setTransport({ source: "stem" });
          break;
        case "3":
          setTransport({ source: "synth" });
          break;
        case "n":
        case "N": {
          const r = ops.addNote(project, +(player.time - offset).toFixed(3), selected?.string ?? 1, selected?.fret ?? 5);
          if (!r.id) setToast("No hay cuerda libre para otra nota en este instante.");
          else {
            hist.commit(r.project);
            setSelectedId(r.id);
          }
          break;
        }
        case "Delete":
        case "Backspace":
          if (selected) {
            e.preventDefault();
            commit((p) => ops.deleteNote(p, selected.id));
            setSelectedId(null);
          }
          break;
        case "Escape":
          setSelectedId(null);
          setCalibrating(false);
          break;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [player, hist, commit, selected, phraseIdx, phrase, goPhrase, st, setTransport, project, offset, notes]);

  // ---------------------------------------------------------------- comparación de versiones
  const diff = useMemo(() => {
    if (!compareWith || !project.versions[compareWith]) return null;
    const d = ops.diffVersions(version, project.versions[compareWith]);
    return {
      sets: { added: new Set(d.onlyA.map((n) => n.id)), fingering: new Set(d.fingering.map((x) => x.a.id)) },
      summary: { added: d.onlyA.length, removed: d.onlyB.length, fingering: d.fingering.length },
    };
  }, [compareWith, version, project.versions]);

  // ---------------------------------------------------------------- calibración
  function addCalPoint(p: [number, number]) {
    const next = { ...pending };
    const step = CALIBRATION_ORDER.find((o) => !next[o.key]);
    if (!step) return;
    (next as any)[step.key] = p;
    setPending(next);
    if (CALIBRATION_ORDER.every((o) => next[o.key])) {
      commit((pr) => ({ ...pr, calibration: { ...(next as Calibration), mirrored: false } }));
      setCalibrating(false);
      setPending({});
      setToast("Mástil calibrado: las casillas se proyectan sobre el video.");
    }
  }

  const mirror = !!project.settings.mirrorVideo;
  // El marco tiene la proporción del video: la capa del mástil coincide con la imagen sin franjas.
  const ar = project.media.width && project.media.height ? project.media.width / project.media.height : 16 / 9;
  const frameStyle = {
    width: `min(100%, calc(56vh * ${ar.toFixed(4)}))`,
    transform: mirror ? "scaleX(-1)" : undefined,
  };
  const keyBadge = phrase?.key ? `${phrase.key}` : project.key?.key;

  return (
    <div className="ws">
      <div className="ws-top">
        <button onClick={onClose} title="Volver al inicio">
          ← Inicio
        </button>
        <h1 className="grow">{project.title}</h1>
        <span className={`badge ${saveState === "error" ? "coral" : saveState === "guardado" ? "mint" : ""}`} data-testid="save-state">
          {saveState === "guardado" ? "✓ Guardado" : saveState === "guardando" ? "Guardando…" : saveState === "pendiente" ? "Cambios sin guardar" : "Error al guardar"}
        </span>
        <button onClick={hist.undo} disabled={!hist.canUndo} title="Deshacer (⌘Z)">
          ↶ Deshacer
        </button>
        <button onClick={hist.redo} disabled={!hist.canRedo} title="Rehacer (⇧⌘Z)">
          ↷ Rehacer
        </button>
        <label className="row small">
          Zoom
          <input type="range" min={0.5} max={3} step={0.1} value={zoom} onChange={(e) => setZoom(+e.target.value)} />
        </label>
      </div>

      {version.warnings?.length ? (
        <div className="panel warn small" style={{ gridColumn: "1 / -1" }}>
          {version.warnings.join(" ")}
        </div>
      ) : null}
      {missing && (
        <div className="panel col" style={{ gridColumn: "1 / -1" }}>
          <strong className="warn">El archivo del medio no está disponible.</strong>
          <span className="small muted">Vuelve a vincular el mismo archivo ({project.media.fileName}); se comprueba que el contenido coincida.</span>
          <input
            type="file"
            accept="video/*,audio/*"
            onChange={async (e) => {
              const f = e.target.files?.[0];
              if (!f) return;
              try {
                await api.relink(project.id, f);
                setMissing(false);
                setMediaErr(null);
                if (mediaEl.current) mediaEl.current.load();
              } catch (err) {
                setToast((err as Error).message);
              }
            }}
          />
        </div>
      )}

      <div className="ws-video">
        {project.media.hasVideo ? (
          <div className="ws-frame" style={frameStyle}>
          <video
            ref={mediaEl}
            src={mediaUrl(project.media.id)}
            playsInline
            preload="auto"
            onClick={() => !calibrating && player.toggle()}
            onError={() => setMediaErr("No se pudo cargar el video en el navegador.")}
          />
          <NeckOverlay
            project={project}
            version={version}
            notes={phraseNotes}
            player={player}
            calibrating={calibrating}
            onPoint={addCalPoint}
            pending={pending}
            showVision={showVision}
            mirrored={mirror}
          />
          </div>
        ) : (
          <div className="audio-only">
            <audio ref={mediaEl} src={mediaUrl(project.media.id)} preload="auto" onError={() => setMediaErr("No se pudo cargar el audio.")} />
            <div style={{ fontSize: 40 }}>♪</div>
            <div>Proyecto de solo audio</div>
          </div>
        )}
        {mediaErr && !missing && <div className="error" style={{ position: "absolute", bottom: 8, left: 8 }}>{mediaErr}</div>}
      </div>
      {project.stems?.guitar && <audio ref={stemEl} src={project.stems.guitar.url} preload="auto" hidden />}

      <div className="ws-phrase panel">
        <div className="phrase-head" data-testid="phrase-head">
          <div className="row">
            <span className="count" data-testid="phrase-count">
              {phrases.length ? `Frase ${Math.min(phraseIdx, phrases.length - 1) + 1} de ${phrases.length}` : "Sin frases detectadas"}
            </span>
            <span className="grow" />
            {phrase && (
              <button className={st.loopMode === "phrase" ? "on" : ""} onClick={() => setTransport({ loopMode: st.loopMode === "phrase" ? "off" : "phrase" })}>
                🔁 Repetir frase
              </button>
            )}
          </div>
          <h2>{phrase?.title ?? "No hay notas en este fragmento"}</h2>
          <div className="row small">
            {keyBadge && (
              <span className="badge mint est" title="Estimación a partir de las notas">
                {keyBadge} {phrase?.scale ? `· ${phrase.scale}` : ""} (probable)
              </span>
            )}
            <span className="badge est" title={`Tempo ${project.timing.source === "user" ? "corregido" : "estimado"}`}>
              ♩ ≈ {project.timing.bpm.toFixed(0)} · {project.timing.beatsPerBar}/{project.timing.beatUnit}
            </span>
            {phrase?.techniques.map((t) => (
              <span key={t} className="badge cyan">
                {t}
              </span>
            ))}
          </div>
          {phrase?.hint && <div className="hint">💡 {phrase.hint}</div>}
        </div>
        <TabView
          notes={notes}
          phrases={phrases}
          currentPhrase={Math.min(phraseIdx, Math.max(0, phrases.length - 1))}
          timing={project.timing}
          settings={project.settings}
          player={player}
          selectedId={selectedId}
          onSelect={setSelectedId}
          zoom={zoom}
          diff={diff?.sets}
        />
        <div className="legend">
          <span>
            {version.source === "audiovisual"
              ? "Cuerda y traste según el video (mano vista) y el audio donde la mano no se ve"
              : "Cuerda y traste estimados por el audio"}{" "}
            · borde discontinuo = nota dudosa{diff ? " · ámbar discontinuo = digitación distinta en la otra versión" : ""}
          </span>
          <span style={{ color: "var(--amber)" }}>● editada</span>
          <span style={{ color: "var(--amber)" }}>
            <strong>↑</strong> bend: flecha y cuánto sube la nota
          </span>
          {Object.entries({ "∿": "vibrato", "/": "slide", h: "hammer-on", p: "pull-off" }).map(([k, v]) => (
            <span key={k}>
              <strong style={{ color: "var(--mint)" }}>{k}</strong> {v}
            </span>
          ))}
        </div>
        {selected && (
          <div className="small muted">
            Seleccionada: cuerda {selected.string ?? "—"}, traste {selected.fret ?? "—"} · {selected.techniques.map((t) => TECH_LABEL[t.type]).join(", ") || "sin técnicas"}
          </div>
        )}
      </div>

      <div className="ws-fret panel">
        <Fretboard settings={project.settings} phrase={phrase} notes={phraseNotes} player={player} />
      </div>

      <Transport
        player={player}
        st={st}
        set={setTransport}
        hasStem={!!project.stems?.guitar}
        stemLabel={project.stems?.guitar?.label}
        phraseLabel={phrase ? `Frase ${phraseIdx + 1}: ${phrase.title}` : ""}
        onPrev={() => goPhrase(phraseIdx - 1)}
        onNext={() => goPhrase(phraseIdx + 1)}
      />

      <div className="ws-tools">
        <Inspector project={project} note={selected} phrase={phrase} commit={commit} player={player} onSelect={setSelectedId} />
        <TimingPanel project={project} commit={commit} player={player} />
        <VersionsPanel project={project} commit={commit} compareWith={compareWith} setCompareWith={setCompareWith} diffSummary={diff?.summary ?? null} />
        <AudiovisualPanel
          project={project}
          commit={commit}
          calibrating={calibrating}
          setCalibrating={setCalibrating}
          pending={pending}
          setPending={setPending}
          mirrorVideo={mirror}
          setMirrorVideo={(b) => commit((p) => ({ ...p, settings: { ...p.settings, mirrorVideo: b } }))}
          showVision={showVision}
          setShowVision={setShowVision}
          onCompare={setCompareWith}
        />
        <ExportPanel project={project} player={player} phrase={phrase} />
        <Shortcuts />
      </div>
      {toast && <div className="toast" role="status">{toast}</div>}
    </div>
  );
}
