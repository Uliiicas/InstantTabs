// Modelo geométrico del mástil: el mismo que engine/instanttabs/neck_model.py.
// Plano del mástil: X = distancia desde la cejuela / largo de escala (traste f en 1 − 2^(−f/12));
// Y = posición transversal en separaciones entre cuerdas extremas en la cejuela, con las cuerdas
// abriéndose hacia el puente (1 + TAPER·X). La cuerda 1 (aguda) está en Y < 0.
export type Pt = [number, number];
export type Mat3 = number[][];

export const TAPER = 0.48;
const PRESS = 0.65;

export const fretX = (f: number) => 1 - 2 ** (-f / 12);
export const span = (x: number) => 1 + TAPER * x;
export const stringY = (s: number, x: number, n: number) => ((s - 1) / (n - 1) - 0.5) * span(x);
export const cellX = (f: number) => (f <= 0 ? -0.015 : fretX(f - 1) + PRESS * (fretX(f) - fretX(f - 1)));

export function apply(H: Mat3, x: number, y: number): Pt {
  const w = H[2][0] * x + H[2][1] * y + H[2][2];
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w];
}

/** Homografía exacta con 4 correspondencias (src → dst). */
export function homography4(src: Pt[], dst: Pt[]): Mat3 | null {
  const A: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i];
    const [X, Y] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -X * x, -X * y]);
    b.push(X);
    A.push([0, 0, 0, x, y, 1, -Y * x, -Y * y]);
    b.push(Y);
  }
  const h = solve(A, b);
  if (!h || h.some((v) => !Number.isFinite(v))) return null;
  return [
    [h[0], h[1], h[2]],
    [h[3], h[4], h[5]],
    [h[6], h[7], 1],
  ];
}

function solve(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-12) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((r, i) => r[n] / M[i][i]);
}

/** Homografía plano → imagen normalizada desde la calibración manual de 4 puntos
 *  (cejuela y traste 12, cuerda aguda y grave). */
export function fromCalibration(
  cal: { nutHigh: Pt; nutLow: Pt; f12High: Pt; f12Low: Pt },
  nStrings: number,
): Mat3 | null {
  const src: Pt[] = [
    [0, stringY(1, 0, nStrings)],
    [0, stringY(nStrings, 0, nStrings)],
    [0.5, stringY(1, 0.5, nStrings)],
    [0.5, stringY(nStrings, 0.5, nStrings)],
  ];
  return homography4(src, [cal.nutHigh, cal.nutLow, cal.f12High, cal.f12Low]);
}
