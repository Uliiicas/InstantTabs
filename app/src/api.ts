import type { Health, Job, Project } from "./types";

export class ApiError extends Error {
  constructor(public code: string, message: string, public detail?: string) {
    super(message);
  }
}

async function handle<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let body: any = null;
    try {
      body = await r.json();
    } catch {
      /* respuesta sin JSON */
    }
    const e = body?.error;
    throw new ApiError(e?.code ?? `http_${r.status}`, e?.message ?? `Error del servicio local (${r.status}).`, e?.detail);
  }
  return r.json() as Promise<T>;
}

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  let r: Response;
  try {
    r = await fetch(url, init);
  } catch {
    throw new ApiError("offline", "No se puede contactar con el motor local. ¿Está en marcha «./iniciar.sh»?");
  }
  return handle<T>(r);
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

/** Demo web (GitHub Pages): sin motor, con proyectos ya analizados en demo/. */
export const DEMO = import.meta.env.VITE_DEMO === "1";
const BASE = import.meta.env.BASE_URL;

export const DEMO_MESSAGE =
  "Esta es la demo en línea: aquí puedes practicar con los ejemplos ya analizados. Si pegas un enlace de YouTube, lo abriremos en la app InstantTabs de tu Mac (tiene que estar abierta).";

/** La app local (motor + interfaz) siempre escucha aquí; ver iniciar.sh. */
export const LOCAL_APP = "http://127.0.0.1:8765/";

/** Dirección que abre la app local con un enlace listo para importar. */
export function localAppUrl(link: string): string {
  return `${LOCAL_APP}?url=${encodeURIComponent(link)}`;
}

/**
 * ¿Está abierta la app en este equipo? Solo Chrome/Edge (tras permitir el acceso a la red local)
 * y Firefox dejan que una página https consulte http://127.0.0.1; Safari lo bloquea siempre, así
 * que «false» significa «no lo sé», no «está cerrada».
 */
export async function probeLocalApp(timeoutMs = 4000): Promise<boolean> {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const init: RequestInit & { targetAddressSpace?: string } = { signal: ctrl.signal, targetAddressSpace: "loopback" };
    const r = await fetch(`${LOCAL_APP}api/health`, init);
    return r.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(t);
  }
}

/** Enlace recibido desde la demo de Pages (?url=…), solo si parece un enlace web. */
export function takeLinkFromQuery(): string | null {
  const q = new URLSearchParams(location.search);
  const link = q.get("url");
  if (!link) return null;
  q.delete("url");
  const rest = q.toString();
  history.replaceState(null, "", `${location.pathname}${rest ? `?${rest}` : ""}${location.hash}`);
  return /^https?:\/\/\S+$/i.test(link.trim()) ? link.trim() : null;
}

export function mediaUrl(id: string): string {
  return DEMO ? `${BASE}demo/media/${encodeURIComponent(id)}` : `/api/media/${id}/file`;
}

const serverApi = {
  health: () => call<Health>("/api/health"),
  uploadMedia: (file: File, onProgress?: (f: number) => void) =>
    new Promise<any>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/media");
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
      xhr.onload = () => {
        let body: any = null;
        try {
          body = JSON.parse(xhr.responseText);
        } catch {
          /* vacío */
        }
        if (xhr.status >= 200 && xhr.status < 300) resolve(body);
        else reject(new ApiError(body?.error?.code ?? "upload", body?.error?.message ?? "No se pudo importar el archivo."));
      };
      xhr.onerror = () => reject(new ApiError("offline", "No se puede contactar con el motor local."));
      const fd = new FormData();
      fd.append("file", file);
      xhr.send(fd);
    }),
  importUrl: (url: string) => call<Job>("/api/media/url", json({ url })),
  getMedia: (id: string) => call<any>(`/api/media/${id}`),
  startAnalysis: (mediaId: string, params: Record<string, unknown>, title?: string, audiovisual = false) =>
    call<Job>("/api/jobs", json({ mediaId, params, title, audiovisual })),
  job: (id: string) => call<Job>(`/api/jobs/${id}`),
  cancelJob: (id: string) => call<Job>(`/api/jobs/${id}`, { method: "DELETE" }),
  projects: () => call<any[]>("/api/projects"),
  project: (id: string) => call<Project>(`/api/projects/${id}`),
  saveProject: (p: Project) =>
    call<{ ok: boolean; updatedAt: string }>(`/api/projects/${p.id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(p),
    }),
  /** Lo mueve a la papelera del motor; `restoreProject` lo deshace. */
  deleteProject: (id: string) => call<{ ok: boolean }>(`/api/projects/${id}`, { method: "DELETE" }),
  restoreProject: (id: string) => call<{ ok: boolean }>(`/api/projects/${id}/restore`, { method: "POST" }),
  importProject: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return call<Project>("/api/projects/import", { method: "POST", body: fd });
  },
  relink: (id: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return call<{ ok: boolean }>(`/api/projects/${id}/relink`, { method: "POST", body: fd });
  },
  /** Crea una versión audiovisual (mástil + mano) a partir de una versión del proyecto. */
  vision: (id: string, baseVersion: string) => call<Job>(`/api/projects/${id}/vision`, json({ baseVersion })),
  reanalyze: (id: string, phraseId: string, onsetThreshold: number) =>
    call<Job>(`/api/projects/${id}/reanalyze`, json({ phraseId, onsetThreshold })),
  export: (p: Project, fmt: string, extra: Record<string, unknown> = {}) =>
    call<any>(`/api/projects/${p.id}/export/${fmt}`, json({ project: p, ...extra })),
};

const notInDemo = () => Promise.reject(new ApiError("demo", DEMO_MESSAGE));
const demoKey = (id: string) => `instanttabs-demo:${id}`;

async function demoFetch<T>(path: string): Promise<T> {
  const r = await fetch(`${BASE}demo/${path}`);
  if (!r.ok) throw new ApiError("not_found", "No se encontró ese ejemplo de la demo.");
  return r.json() as Promise<T>;
}

const demoApi: typeof serverApi = {
  health: async () => ({ engineVersion: "demo", home: "", checks: { demo: { ok: true }, links: { ok: true } } }),
  uploadMedia: notInDemo,
  importUrl: notInDemo,
  getMedia: notInDemo,
  startAnalysis: notInDemo,
  job: notInDemo,
  cancelJob: notInDemo,
  projects: () => demoFetch<any[]>("index.json"),
  project: async (id: string) => {
    if (!/^[a-z0-9_]+$/i.test(id)) throw new ApiError("not_found", "No se encontró ese ejemplo de la demo.");
    const saved = localStorage.getItem(demoKey(id));
    if (saved) {
      try {
        return JSON.parse(saved) as Project;
      } catch {
        localStorage.removeItem(demoKey(id));
      }
    }
    return demoFetch<Project>(`projects/${id}.json`);
  },
  saveProject: async (p: Project) => {
    const updatedAt = new Date().toISOString().slice(0, 19);
    localStorage.setItem(demoKey(p.id), JSON.stringify({ ...p, updatedAt }));
    return { ok: true, updatedAt };
  },
  deleteProject: notInDemo,
  restoreProject: notInDemo,
  importProject: notInDemo,
  relink: notInDemo,
  reanalyze: notInDemo,
  vision: notInDemo,
  export: async (p: Project, fmt: string) => {
    if (fmt !== "json") return notInDemo();
    const blob = new Blob([JSON.stringify(p, null, 1)], { type: "application/json" });
    const file = `${p.title.replace(/[^\p{L}\p{N} _-]+/gu, "").trim() || "proyecto"}.instanttabs.json`;
    return { url: URL.createObjectURL(blob), file, bytes: blob.size };
  },
};

export const api = DEMO ? demoApi : serverApi;

export async function pollJob(id: string, onUpdate: (j: Job) => void, signal?: { stop: boolean }): Promise<Job> {
  for (;;) {
    const j = await api.job(id);
    onUpdate(j);
    if (j.state === "done" || j.state === "error" || j.state === "cancelled") return j;
    if (signal?.stop) return j;
    await new Promise((r) => setTimeout(r, 250));
  }
}
