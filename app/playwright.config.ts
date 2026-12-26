import { defineConfig } from "@playwright/test";

// Las pruebas arrancan el motor local con un directorio de datos temporal.
// PLAYWRIGHT_CHROMIUM permite usar un Chromium ya instalado (p. ej. /opt/pw-browsers/chromium).
const home = process.env.INSTANTTABS_E2E_HOME ?? "/tmp/instanttabs-e2e";
const python = process.env.INSTANTTABS_PYTHON ?? "../engine/.venv/bin/python";

export default defineConfig({
  testDir: "./e2e",
  timeout: 180_000,
  workers: 1,
  reporter: [["list"]],
  globalSetup: "./e2e/global-setup.ts",
  use: {
    baseURL: "http://127.0.0.1:8799",
    viewport: { width: 1440, height: 1000 },
    trace: "off",
    launchOptions: process.env.PLAYWRIGHT_CHROMIUM
      ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM, args: ["--autoplay-policy=no-user-gesture-required"] }
      : { args: ["--autoplay-policy=no-user-gesture-required"] },
  },
  webServer: {
    // La mano del video sintético es un dibujo: la red de la mano aprendió manos reales y no la reconoce;
    // MediaPipe sí (igual que en engine/tests/test_vision.py).
    command: `rm -rf ${home} && INSTANTTABS_FRETHAND_MODEL=none INSTANTTABS_HOME=${home} PYTHONPATH=../engine ${python} -m instanttabs.server --port 8799`,
    url: "http://127.0.0.1:8799/api/health",
    reuseExistingServer: false,
    timeout: 60_000,
  },
});
