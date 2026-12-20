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

export const api = {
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
  startAnalysis: (mediaId: string, params: Record<string, unknown>, title?: string) =>
    call<Job>("/api/jobs", json({ mediaId, params, title })),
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
  reanalyze: (id: string, phraseId: string, onsetThreshold: number) =>
    call<Job>(`/api/projects/${id}/reanalyze`, json({ phraseId, onsetThreshold })),
  export: (p: Project, fmt: string, extra: Record<string, unknown> = {}) =>
    call<any>(`/api/projects/${p.id}/export/${fmt}`, json({ project: p, ...extra })),
};

export async function pollJob(id: string, onUpdate: (j: Job) => void, signal?: { stop: boolean }): Promise<Job> {
  for (;;) {
    const j = await api.job(id);
    onUpdate(j);
    if (j.state === "done" || j.state === "error" || j.state === "cancelled") return j;
    if (signal?.stop) return j;
    await new Promise((r) => setTimeout(r, 250));
  }
}
