import { useEffect, useRef, useState } from "react";
import { api, ApiError, DEMO, DEMO_MESSAGE, localAppUrl, pollJob, probeLocalApp, takeLinkFromQuery } from "../api";
import type { Health, Job } from "../types";
import { formatTime } from "../lib/music";

interface Props {
  onMedia: (media: any) => void;
  onOpenProject: (id: string) => void;
}

export function Home({ onMedia, onOpenProject }: Props) {
  const [url, setUrl] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<ApiError | null>(null);
  const [over, setOver] = useState(false);
  const [recent, setRecent] = useState<any[]>([]);
  /** Últimas canciones borradas, para poder deshacer. */
  const [deleted, setDeleted] = useState<any[]>([]);
  const [confirmAll, setConfirmAll] = useState(false);
  const [listBusy, setListBusy] = useState(false);
  const [listError, setListError] = useState<string | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthErr, setHealthErr] = useState<string | null>(null);
  /** Demo de Pages: enlace que no pudimos pasar solos a la app de la Mac. */
  const [handoff, setHandoff] = useState<string | null>(null);
  const fromQuery = useRef(false);
  const job = useRef<Job | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const projInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api.health().then(setHealth).catch((e) => setHealthErr(e.message));
    api.projects().then(setRecent).catch(() => undefined);
    // Enlace que llega desde la demo de Pages («Abrir en la app de tu Mac»).
    if (!DEMO && !fromQuery.current) {
      fromQuery.current = true;
      const link = takeLinkFromQuery();
      if (link) {
        setUrl(link);
        void importUrl(link);
      }
    }
  }, []);

  /** En la demo no hay motor: el enlace se pasa a la app local de la Mac. */
  async function sendToLocalApp(link: string) {
    setError(null);
    setHandoff(null);
    setBusy("Buscando la app InstantTabs en tu Mac…");
    const open = await probeLocalApp();
    setBusy(null);
    if (open) location.href = localAppUrl(link);
    else setHandoff(link);
  }

  async function importUrl(link = url) {
    if (DEMO) return sendToLocalApp(link.trim());
    setError(null);
    setBusy("Preparando descarga…");
    setProgress(0);
    try {
      const j = await api.importUrl(link.trim());
      job.current = j;
      const done = await pollJob(j.id, (u) => {
        setBusy(u.message);
        setProgress(u.progress);
      });
      if (done.state === "done") onMedia(done.result.media);
      else if (done.state === "cancelled") setBusy(null);
      else throw new ApiError(done.error?.code ?? "link", done.error?.message ?? "No se pudo importar el enlace.");
    } catch (e) {
      setError(e as ApiError);
    } finally {
      setBusy(null);
      job.current = null;
    }
  }

  async function importFile(f: File) {
    setError(null);
    const ok = /\.(mp4|mov|m4v|wav|mp3|m4a|aac|flac|ogg|webm|mkv)$/i.test(f.name);
    if (!ok) {
      setError(new ApiError("bad_format", "Formato no compatible. Usa MP4, MOV, WAV o MP3."));
      return;
    }
    setBusy(`Importando ${f.name}…`);
    try {
      const m = await api.uploadMedia(f, setProgress);
      onMedia(m);
    } catch (e) {
      setError(e as ApiError);
    } finally {
      setBusy(null);
    }
  }

  async function importProject(f: File) {
    try {
      const p = await api.importProject(f);
      onOpenProject(p.id);
    } catch (e) {
      setError(e as ApiError);
    }
  }

  /** Aplica `action` a cada canción y vuelve a leer la lista, aunque alguna falle a mitad. */
  async function changeList(items: any[], action: (id: string) => Promise<unknown>): Promise<any[]> {
    setListBusy(true);
    setListError(null);
    setConfirmAll(false);
    const done: any[] = [];
    try {
      for (const p of items) {
        await action(p.id);
        done.push(p);
      }
    } catch (e) {
      setListError((e as Error).message);
    }
    await api.projects().then(setRecent).catch((e) => setListError(e.message));
    setListBusy(false);
    return done;
  }

  async function remove(items: any[]) {
    setDeleted(await changeList(items, api.deleteProject));
  }

  async function undoRemove() {
    const back = await changeList(deleted, api.restoreProject);
    setDeleted((d) => d.filter((p) => !back.includes(p)));
  }

  const bad = health ? Object.entries(health.checks).filter(([k, c]) => !c.ok && ["ffmpeg", "model"].includes(k)) : [];

  return (
    <div className="home">
      <div className="brand">
        <img src={`${import.meta.env.BASE_URL}icono.svg`} alt="" />
        <div>
          <h1>InstantTabs</h1>
          <div className="muted small">Aprende solos y riffs desde una grabación. Todo se procesa en tu equipo.</div>
        </div>
      </div>

      {DEMO && (
        <div className="panel demo" data-testid="demo-banner">
          <strong>Demo en línea.</strong> {DEMO_MESSAGE}{" "}
          <a href="https://github.com/Uliiicas/InstantTabs#arranque" target="_blank" rel="noreferrer">
            Cómo instalarla
          </a>
          . También puedes abrir uno de los ejemplos de abajo para probar la práctica frase a frase.
        </div>
      )}
      {healthErr && <div className="panel error">{healthErr}</div>}
      {bad.map(([k, c]) => (
        <div key={k} className="panel error">
          {c.message}
        </div>
      ))}

      <div className="panel hero">
        <h2>Pega el enlace de YouTube del solo que quieres aprender</h2>
        <form
          className="urlrow"
          onSubmit={(e) => {
            e.preventDefault();
            if (url.trim()) void importUrl();
          }}
        >
          <input
            type="url"
            aria-label="Enlace de YouTube"
            placeholder="https://www.youtube.com/watch?v=…"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            disabled={!!busy}
            autoFocus
          />
          <button className="primary" disabled={!url.trim() || !!busy}>
            Importar enlace
          </button>
        </form>
        <div className="muted small">
          También acepta reels públicos de Instagram. Solo se descargan medios accesibles sin iniciar sesión; si un enlace únicamente
          permite reproducción, te lo diremos y podrás importar el archivo. Usa material que tengas permiso para analizar.
        </div>
        {health && !health.checks.links?.ok && <div className="warn small">Falta yt-dlp: los enlaces no funcionarán hasta instalarlo.</div>}

        <div
          className={`drop ${over ? "over" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setOver(false);
            const f = e.dataTransfer.files[0];
            if (f) void importFile(f);
          }}
        >
          <div>o arrastra aquí un archivo MP4, MOV, WAV o MP3</div>
          <div className="row" style={{ justifyContent: "center", marginTop: 10 }}>
            <button onClick={() => fileInput.current?.click()} disabled={!!busy}>
              Elegir archivo…
            </button>
            <button onClick={() => projInput.current?.click()} disabled={!!busy}>
              Abrir proyecto exportado…
            </button>
          </div>
          <input
            ref={fileInput}
            type="file"
            hidden
            accept=".mp4,.mov,.m4v,.wav,.mp3,.m4a,video/*,audio/*"
            onChange={(e) => e.target.files?.[0] && importFile(e.target.files[0])}
          />
          <input
            ref={projInput}
            type="file"
            hidden
            accept=".json"
            onChange={(e) => e.target.files?.[0] && importProject(e.target.files[0])}
          />
        </div>

        {handoff && (
          <div className="panel demo col" data-testid="handoff">
            <div>
              <strong>Este enlace se analiza en la app de tu Mac.</strong> No pude comprobar si está abierta: Safari no deja que
              una página web hable con la app, y en Chrome hay que permitir el «acceso a la red local» cuando lo pregunta.
            </div>
            <ol className="small">
              <li>
                Abre InstantTabs en tu Mac (doble clic en <strong>InstantTabs</strong> en Aplicaciones, o <code>./iniciar.sh</code>) y
                espera a que diga que está lista.
              </li>
              <li>Pulsa el botón de abajo: se abrirá la app con este enlace y empezará a descargarlo.</li>
            </ol>
            <div className="row">
              <a className="button primary" href={localAppUrl(handoff)} data-testid="open-local">
                Abrir en la app de mi Mac
              </a>
            </div>
            <div className="muted small">
              Si sale «No se puede conectar con el servidor», la app no está abierta todavía. Solo funciona en la Mac donde instalaste
              InstantTabs.
            </div>
          </div>
        )}
        {busy && (
          <div className="col">
            <div className="row">
              <span className="grow">{busy}</span>
              {job.current && (
                <button className="danger" onClick={() => job.current && api.cancelJob(job.current.id)}>
                  Cancelar
                </button>
              )}
            </div>
            <div className="progress" role="progressbar" aria-valuenow={Math.round(progress * 100)}>
              <div style={{ width: `${progress * 100}%` }} />
            </div>
          </div>
        )}
        {error && (
          <div className="col">
            <div className="error" role="alert">
              {error.message}
            </div>
            <div className="row">
              {url && error.code !== "demo" && (
                <button onClick={() => importUrl()} disabled={!!busy}>
                  Reintentar
                </button>
              )}
              {["link_playback_only", "network", "link_failed", "ytdlp_missing"].includes(error.code) && (
                <button onClick={() => fileInput.current?.click()}>Importar el archivo en su lugar</button>
              )}
            </div>
          </div>
        )}
      </div>

      {(recent.length > 0 || deleted.length > 0 || listError) && (
        <div className="col">
          <div className="row">
            <h3 className="grow">{DEMO ? "Ejemplos para practicar" : "Proyectos recientes"}</h3>
            {!DEMO && recent.length > 1 && !confirmAll && (
              <button className="danger" onClick={() => setConfirmAll(true)} disabled={listBusy}>
                Borrar todas…
              </button>
            )}
          </div>
          {confirmAll && recent.length > 0 && (
            <div className="panel row" role="group" aria-label="Confirmar borrado">
              <span className="grow">¿Borrar las {recent.length} canciones de la lista?</span>
              <button className="danger" onClick={() => remove(recent)} disabled={listBusy}>
                Sí, borrar todas
              </button>
              <button onClick={() => setConfirmAll(false)}>Cancelar</button>
            </div>
          )}
          {deleted.length > 0 && (
            <div className="panel row" role="status" data-testid="deleted">
              <span className="grow">
                {deleted.length === 1 ? `Se borró «${deleted[0].title}».` : `Se borraron ${deleted.length} canciones.`}
              </span>
              <button onClick={undoRemove} disabled={listBusy}>
                Deshacer
              </button>
            </div>
          )}
          {listError && (
            <div className="error" role="alert">
              {listError}
            </div>
          )}
          <div className="recent">
            {recent.map((p) => (
              <div key={p.id} className="song">
                <button className="open" onClick={() => onOpenProject(p.id)}>
                  <strong>{p.title}</strong>
                  <span className="muted small">
                    {p.phrases} frases · {p.notes} notas · {formatTime(p.durationSec ?? 0)}
                  </span>
                  <span className="muted small">{p.updatedAt?.replace("T", " ")}</span>
                </button>
                {!DEMO && (
                  <button
                    className="remove"
                    aria-label={`Borrar «${p.title}»`}
                    title="Borrar de la lista"
                    onClick={() => remove([p])}
                    disabled={listBusy}
                  >
                    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                      <path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v5M14 11v5" />
                    </svg>
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
