/** Posición horizontal de un traste: mezcla de escala real y lineal.
 * Debe coincidir con engine/instanttabs/video_export.py::fret_x. */
export function fretX(f: number, frets: number, x0: number, width: number): number {
  const real = (1 - 2 ** (-f / 12)) / (1 - 2 ** (-frets / 12));
  const lin = f / frets;
  return x0 + width * (0.55 * real + 0.45 * lin);
}

/** Centro de la casilla donde se pisa el traste f (f = 0 → a la izquierda de la cejuela). */
export function fretCenter(f: number, frets: number, x0: number, width: number, openGap = 22): number {
  if (f === 0) return x0 - openGap;
  return (fretX(f, frets, x0, width) + fretX(f - 1, frets, x0, width)) / 2;
}

export const INLAYS = [3, 5, 7, 9, 15, 17, 19, 21];
export const DOUBLE_INLAYS = [12, 24];
