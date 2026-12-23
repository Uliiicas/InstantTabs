// Pruebas de aceptación en navegador real contra el motor local.
import { expect, test, type Page } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";

const FIX = "e2e/.fixtures";
const results: Record<string, unknown> = {};

/** ``video``: dejar «Mirar el video» como viene; por defecto se desmarca, porque la mayoría no lo necesita y tarda. */
async function importAndAnalyze(page: Page, { video = false } = {}) {
  const file = `${FIX}/riff_am.webm`;
  await page.goto("/");
  const [fc] = await Promise.all([page.waitForEvent("filechooser"), page.click("text=Elegir archivo…")]);
  await fc.setFiles(file);
  await page.waitForSelector("text=Preparar análisis");
  const health = await (await page.request.get("/api/health")).json();
  if (!video && health.checks.vision?.ok) await page.getByTestId("use-video").uncheck();
  await page.click('button.primary:has-text("Analizar")');
  await page.waitForSelector("[data-testid=phrase-count]", { timeout: 150_000 });
  await page.waitForFunction(() => (window as any).__instanttabs?.player?.media?.readyState >= 2);
}

function watchConsole(page: Page) {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(e.message));
  return errors;
}

test.afterAll(() => {
  mkdirSync("e2e/.results", { recursive: true });
  writeFileSync("e2e/.results/aceptacion.json", JSON.stringify(results, null, 2));
});

test("importa un video desconocido y muestra frase, tablatura y mástil", async ({ page }) => {
  const errors = watchConsole(page);
  await importAndAnalyze(page, { video: true });
  await expect(page.getByTestId("phrase-count")).toHaveText("Frase 1 de 2");
  await expect(page.locator(".tab-note")).toHaveCount(16);
  await expect(page.getByTestId("fretboard")).toBeVisible();
  expect(errors).toEqual([]);
});

test("el mismo evento activa la misma cuerda y traste en tablatura y mástil", async ({ page }) => {
  await importAndAnalyze(page);
  const project = await page.evaluate(() => (window as any).__instanttabs.project());
  const notes = project.versions[project.activeVersion].notes.filter((n: any) => n.string);
  let checked = 0;
  for (const n of notes.slice(0, 12)) {
    await page.evaluate((t) => (window as any).__instanttabs.player.seek(t), n.t + Math.min(0.05, n.dur / 2));
    await page.waitForTimeout(120);
    const tab = await page.$$eval(".tab-note.on", (els) => els.map((e) => `${e.getAttribute("data-string")}-${e.getAttribute("data-fret")}`).sort());
    const fb = await page.$$eval('[data-active-note][visibility="visible"]', (els) =>
      els.map((e) => `${e.getAttribute("data-string")}-${e.getAttribute("data-fret")}`).sort(),
    );
    expect(tab).toContain(`${n.string}-${n.fret}`);
    expect(fb).toEqual(tab);
    checked++;
  }
  results.coincidenciaTabMastil = { notasComprobadas: checked };
});

test("un bend estira la cuerda hacia abajo en el mástil y al terminar vuelve a su sitio", async ({ page }) => {
  await importAndAnalyze(page);
  const n = await page.evaluate(() => {
    const p = (window as any).__instanttabs.project();
    return p.versions[p.activeVersion].notes.find((x: any) => x.techniques.some((t: any) => t.type === "bend"));
  });
  expect(n).toBeTruthy();
  const line = page.locator(`[data-string-line="${n.string}"]`);
  const dip = async (t: number) => {
    await page.evaluate((x) => (window as any).__instanttabs.player.seek(x), t);
    await page.waitForTimeout(150);
    const m = ((await line.getAttribute("d")) ?? "").match(/^M\S+ (\S+)L\S+ ([\d.]+)L/);
    return m ? +m[2] - +m[1] : 0;
  };
  expect(await dip(n.t + 0.03)).toBeLessThan(5);
  await expect(page.locator(`[data-active-note="${n.id}"] [data-kind=finger]`)).toBeVisible();
  expect(await dip(n.t + n.dur * 0.8)).toBeCloseTo(30, 0); // un tono = 2 semitonos × 15 px
  expect(await dip(n.t - 0.1)).toBe(0);
});

test("vibrato y slide se mueven en el mástil mientras suena la nota", async ({ page }) => {
  await importAndAnalyze(page);
  const find = (type: string) =>
    page.evaluate((k) => {
      const p = (window as any).__instanttabs.project();
      return p.versions[p.activeVersion].notes.find((x: any) => x.techniques.some((t: any) => t.type === k));
    }, type);
  const at = async (n: any, dt: number) => {
    await page.evaluate((x) => (window as any).__instanttabs.player.seek(x), n.t + dt);
    await page.waitForTimeout(150);
    const tr = (await page.locator(`[data-active-note="${n.id}"] [data-part=finger]`).getAttribute("transform")) ?? "";
    return tr.match(/-?[\d.]+/g)!.map(Number);
  };
  const vib = await find("vibrato");
  const ys = [];
  for (let i = 0; i < 6; i++) ys.push((await at(vib, 0.3 + i * 0.04))[1]);
  expect(Math.max(...ys) - Math.min(...ys)).toBeGreaterThan(4);
  const slide = await find("slide_up");
  expect((await at(slide, 0.02))[0]).toBeLessThan(-20); // llega desde un traste más grave
  expect((await at(slide, 0.4))[0]).toBeCloseTo(0, 5);
});

for (const rate of [1, 0.5]) {
  test(`desfase de la interfaz respecto al reloj del medio a ${rate}×`, async ({ page }) => {
    await importAndAnalyze(page);
    await page.evaluate((r) => {
      const pl = (window as any).__instanttabs.player;
      pl.setRate(r);
      pl.seek(0);
      pl.stats.samples = [];
    }, rate);
    await page.getByTestId("play").click();
    await page.waitForTimeout(6000);
    const s = await page.evaluate(() => {
      const pl = (window as any).__instanttabs.player;
      pl.pause();
      return { samples: pl.stats.samples as number[], t: pl.time, rate: pl.media.playbackRate };
    });
    const sorted = [...s.samples].sort((a, b) => a - b);
    const p = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
    const res = { muestras: sorted.length, medianaMs: p(0.5), p95Ms: p(0.95), maxMs: sorted[sorted.length - 1], rate: s.rate };
    results[`desfase_${rate}x`] = res;
    expect(s.rate).toBe(rate);
    expect(sorted.length).toBeGreaterThan(100);
    expect(res.p95Ms).toBeLessThan(80);
    // El reloj avanzó a la velocidad pedida (±15 %)
    expect(s.t).toBeGreaterThan(6 * rate * 0.85);
    expect(s.t).toBeLessThan(6 * rate * 1.15 + 0.3);
  });
}

test("búsqueda y pausa recalculan frase y notas activas", async ({ page }) => {
  await importAndAnalyze(page);
  await page.evaluate(() => (window as any).__instanttabs.player.seek(6.6));
  await expect(page.getByTestId("phrase-count")).toHaveText("Frase 2 de 2");
  await page.getByTestId("play").click();
  await page.waitForTimeout(400);
  await page.getByTestId("play").click(); // pausa
  const t1 = await page.evaluate(() => (window as any).__instanttabs.player.time);
  await page.waitForTimeout(500);
  const t2 = await page.evaluate(() => (window as any).__instanttabs.player.time);
  expect(t2).toBeCloseTo(t1, 3);
  await page.keyboard.press("ArrowLeft");
  await page.keyboard.press("ArrowLeft");
  await expect(page.getByTestId("phrase-count")).toHaveText("Frase 1 de 2");
});

test("bucle de frase: diez repeticiones sin salirse del intervalo", async ({ page }) => {
  await importAndAnalyze(page);
  await page.keyboard.press("ArrowRight"); // frase 2
  await expect(page.getByTestId("phrase-count")).toHaveText("Frase 2 de 2");
  await page.click('button:has-text("Repetir frase")');
  await page.evaluate(() => {
    const pl = (window as any).__instanttabs.player;
    pl.setRate(1.5);
    pl.stats.loops = 0;
    (window as any).__loopT = [];
    pl.on((t: number) => (window as any).__loopT.push(t));
  });
  await page.getByTestId("play").click();
  await page.waitForFunction(() => (window as any).__instanttabs.player.stats.loops >= 10, null, { timeout: 90_000 });
  const r = await page.evaluate(() => {
    const pl = (window as any).__instanttabs.player;
    pl.pause();
    const ts: number[] = (window as any).__loopT;
    return { loop: pl.loop, min: Math.min(...ts), max: Math.max(...ts), loops: pl.stats.loops };
  });
  results.bucle = r;
  expect(r.loops).toBeGreaterThanOrEqual(10);
  expect(r.min).toBeGreaterThanOrEqual(r.loop.a - 0.05);
  expect(r.max).toBeLessThanOrEqual(r.loop.b + 0.1);
});

test("editar, guardar, cerrar, reabrir y exportar conserva la edición", async ({ page, request }) => {
  const errors = watchConsole(page);
  await importAndAnalyze(page);
  const first = page.locator(".tab-note").first();
  const id = await first.getAttribute("data-note");
  await first.click();
  const fret = page.getByLabel("Traste");
  await fret.fill("10");
  await fret.press("Tab");
  await expect(page.locator(`[data-note="${id}"]`)).toHaveAttribute("data-fret", "10");
  await expect(page.getByTestId("save-state")).toHaveText("✓ Guardado", { timeout: 5000 });
  // Deshacer / rehacer
  await page.locator("body").click({ position: { x: 5, y: 5 } });
  await page.keyboard.press("Control+z");
  await expect(page.locator(`[data-note="${id}"]`)).not.toHaveAttribute("data-fret", "10");
  await page.keyboard.press("Control+Shift+z");
  await expect(page.locator(`[data-note="${id}"]`)).toHaveAttribute("data-fret", "10");
  await expect(page.getByTestId("save-state")).toHaveText("✓ Guardado", { timeout: 5000 });
  const url = page.url();
  await page.close();
  const page2 = await page.context().newPage();
  await page2.goto(url);
  await page2.waitForSelector("[data-testid=phrase-count]");
  await expect(page2.locator(`[data-note="${id}"]`)).toHaveAttribute("data-fret", "10");
  const pid = url.split("/p/")[1];
  const ex = await (await request.post(`/api/projects/${pid}/export/musicxml`, { data: {} })).json();
  const xml = await (await request.get(ex.url)).text();
  expect(xml).toContain("<fret>10</fret>");
  results.edicion = { nota: id, traste: 10, musicxml: true };
  expect(errors).toEqual([]);
});

test("enlace no compatible y archivo con formato erróneo muestran errores claros", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Enlace de YouTube").fill("https://example.com/video");
  await page.click('button:has-text("Importar enlace")');
  await expect(page.getByRole("alert")).toContainText("Enlace no compatible");
  const [fc] = await Promise.all([page.waitForEvent("filechooser"), page.click("text=Elegir archivo…")]);
  await fc.setFiles({ name: "notas.txt", mimeType: "text/plain", buffer: Buffer.from("hola") });
  await expect(page.getByRole("alert")).toContainText("Formato no compatible");
});

test("pantalla pequeña: vistas apiladas y transporte al alcance", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await importAndAnalyze(page);
  const tr = await page.getByTestId("transport").boundingBox();
  expect(tr!.y + tr!.height).toBeLessThanOrEqual(845);
  await page.screenshot({ path: "e2e/.results/movil.png" });
});

test("el mástil revela la escala estimada a medida que avanza la frase, solo cerca de la mano", async ({ page }) => {
  await importAndAnalyze(page);
  await page.evaluate(() => (window as any).__instanttabs.player.seek(0.1));
  await expect(page.getByTestId("scale-now")).toContainText("se mostrará");
  expect(await page.locator('[data-kind="scale"], [data-kind="tonic"]').count()).toBe(0);
  await page.evaluate(() => (window as any).__instanttabs.player.seek(2.5));
  await expect(page.getByTestId("scale-now")).toContainText("La pentatónica menor");
  const frets = await page.$$eval('[data-kind="scale"], [data-kind="tonic"]', (els) => els.length);
  expect(frets).toBeGreaterThan(0);
  expect(frets).toBeLessThan(30); // no todo el diapasón (serían >60 casillas)
  results.escalaProgresiva = { casillasMarcadas: frets };
});

test("modo audiovisual: la mano decide la posición en el mástil y se compara con la versión de audio", async ({ page }) => {
  const errors = watchConsole(page);
  const health = await (await page.request.get("/api/health")).json();
  test.skip(!health.checks.vision?.ok, "visión no instalada");
  await page.goto("/");
  const [fc] = await Promise.all([page.waitForEvent("filechooser"), page.click("text=Elegir archivo…")]);
  await fc.setFiles(`${FIX}/mastil_sintetico.webm`);
  await page.waitForSelector("text=Preparar análisis");
  // Prendido por defecto si está el detector de mástil aprendido; sin él se activa a mano.
  await expect(page.getByTestId("use-video")).toBeChecked({ checked: !!health.checks.vision.learnedNeck });
  await page.getByTestId("use-video").check();
  await page.click('button.primary:has-text("Analizar")');
  await page.waitForSelector("[data-testid=phrase-count]", { timeout: 150_000 });
  await page.waitForFunction(() => (window as any).__instanttabs?.player?.media?.readyState >= 2);
  const project = await page.evaluate(() => (window as any).__instanttabs.project());
  const active = project.versions[project.activeVersion];
  expect(active.source).toBe("audiovisual");
  const audio: any = Object.values(project.versions).find((v: any) => v.source === "audio");
  expect(audio).toBeTruthy();
  // Verdad: la frase 1 se toca en la posición 12 (Do5 en la 2.ª cuerda, traste 13)
  const first = active.notes[0];
  expect([first.string, first.fret]).toEqual([2, 13]);
  expect(first.provenance).toBe("audiovisual");
  await expect(page.getByTestId("av-summary")).toContainText("Mano visible en");
  await expect(page.getByTestId("av-summary")).toContainText("Mano no visible");
  // Cuadrícula del mástil y yemas sobre el video
  await page.evaluate(() => (window as any).__instanttabs.player.seek(1.25));
  await page.waitForTimeout(200);
  await expect(page.getByTestId("neck-grid")).toBeVisible();
  expect(await page.locator('[data-testid=hand-tips] circle[visibility="visible"]').count()).toBeGreaterThan(0);
  // Comparar con la versión de audio resalta digitaciones distintas
  await page.getByTestId("versions").locator("select").nth(1).selectOption(audio.id);
  await expect(page.getByTestId("versions")).toContainText("digitación distinta");
  await page.screenshot({ path: "e2e/.results/audiovisual.png" });
  results.audiovisual = { resumen: active.visualSummary };
  expect(errors).toEqual([]);
});

test("borrar una canción o todas desde el inicio, con deshacer", async ({ page }) => {
  await importAndAnalyze(page);
  await importAndAnalyze(page);
  await page.goto("/");
  const songs = page.locator(".song");
  await expect(songs.nth(1)).toBeVisible();
  const total = await songs.count();

  await songs.first().getByRole("button", { name: /^Borrar/ }).click();
  await expect(songs).toHaveCount(total - 1);
  await expect(page.getByTestId("deleted")).toContainText("Se borró «");
  await page.reload();
  await expect(songs).toHaveCount(total - 1);

  await importAndAnalyze(page);
  await page.goto("/");
  await expect(songs).toHaveCount(total);
  await page.click("text=Borrar todas…");
  await page.click("text=Cancelar");
  await expect(songs).toHaveCount(total);
  await page.click("text=Borrar todas…");
  await page.click("text=Sí, borrar todas");
  await expect(songs).toHaveCount(0);
  await page.click("text=Deshacer");
  await expect(songs).toHaveCount(total);
  await expect(page.getByTestId("deleted")).toHaveCount(0);
});
