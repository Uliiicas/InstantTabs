// Deshacer/rehacer con instantáneas inmutables del proyecto.
import { useCallback, useRef, useState } from "react";

export function useHistory<T>(initial: T, limit = 200) {
  const [state, setState] = useState<{ past: T[]; present: T; future: T[] }>({ past: [], present: initial, future: [] });
  const ref = useRef(state);
  ref.current = state;

  const commit = useCallback(
    (next: T | ((cur: T) => T)) => {
      setState((s) => {
        const value = typeof next === "function" ? (next as (c: T) => T)(s.present) : next;
        if (value === s.present) return s;
        return { past: [...s.past, s.present].slice(-limit), present: value, future: [] };
      });
    },
    [limit],
  );
  /** Reemplaza sin crear entrada de historial (p. ej. al recargar del servidor). */
  const replace = useCallback((value: T) => setState((s) => ({ ...s, present: value })), []);
  const reset = useCallback((value: T) => setState({ past: [], present: value, future: [] }), []);
  const undo = useCallback(
    () =>
      setState((s) =>
        s.past.length ? { past: s.past.slice(0, -1), present: s.past[s.past.length - 1], future: [s.present, ...s.future] } : s,
      ),
    [],
  );
  const redo = useCallback(
    () => setState((s) => (s.future.length ? { past: [...s.past, s.present], present: s.future[0], future: s.future.slice(1) } : s)),
    [],
  );
  return {
    value: state.present,
    commit,
    replace,
    reset,
    undo,
    redo,
    canUndo: state.past.length > 0,
    canRedo: state.future.length > 0,
  };
}
