import { useEffect, useState } from "react";
import { api } from "./api";
import type { Project } from "./types";
import { Home } from "./components/Home";
import { Setup } from "./components/Setup";
import { Workspace } from "./components/Workspace";

type View = { kind: "home" } | { kind: "setup"; media: any } | { kind: "project"; project: Project } | { kind: "loading" };

function projectIdFromHash(): string | null {
  const m = location.hash.match(/^#\/p\/(p_[0-9a-f]{12})$/);
  return m ? m[1] : null;
}

export function App() {
  const [view, setView] = useState<View>({ kind: projectIdFromHash() ? "loading" : "home" });
  const [error, setError] = useState<string | null>(null);

  async function open(id: string) {
    setError(null);
    setView({ kind: "loading" });
    try {
      const p = await api.project(id);
      if (location.hash !== `#/p/${id}`) history.pushState(null, "", `#/p/${id}`);
      setView({ kind: "project", project: p });
    } catch (e) {
      setError((e as Error).message);
      setView({ kind: "home" });
    }
  }

  useEffect(() => {
    const id = projectIdFromHash();
    if (id) void open(id);
    const onPop = () => {
      const pid = projectIdFromHash();
      if (pid) void open(pid);
      else setView({ kind: "home" });
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const goHome = () => {
    history.pushState(null, "", "#/");
    setView({ kind: "home" });
  };

  return (
    <>
      {error && (
        <div className="panel error" style={{ margin: 12 }} role="alert">
          {error}
        </div>
      )}
      {view.kind === "loading" && <div className="home muted">Cargando proyecto…</div>}
      {view.kind === "home" && <Home onMedia={(m) => setView({ kind: "setup", media: m })} onOpenProject={open} />}
      {view.kind === "setup" && <Setup media={view.media} onBack={goHome} onDone={open} />}
      {view.kind === "project" && <Workspace key={view.project.id} initial={view.project} onClose={goHome} />}
    </>
  );
}
