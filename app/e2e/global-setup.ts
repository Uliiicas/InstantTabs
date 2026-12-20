import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync } from "node:fs";

export default function globalSetup() {
  const dir = "e2e/.fixtures";
  mkdirSync(dir, { recursive: true });
  const python = process.env.INSTANTTABS_PYTHON ?? "../engine/.venv/bin/python";
  if (!existsSync(`${dir}/riff_am.wav`)) {
    execFileSync(python, ["-m", "instanttabs.fixtures", dir], { env: { ...process.env, PYTHONPATH: "../engine" } });
  }
  // Video VP9/Opus: reproducible en cualquier Chromium (sin códecs propietarios).
  if (!existsSync(`${dir}/riff_am.webm`)) {
    execFileSync("ffmpeg", ["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30", "-i", `${dir}/riff_am.wav`,
      "-shortest", "-c:v", "libvpx-vp9", "-b:v", "300k", "-deadline", "realtime", "-c:a", "libopus", `${dir}/riff_am.webm`]);
  }
  // Modo audiovisual: mástil dibujado + mano real (verdad conocida), en VP9 para Chromium.
  if (!existsSync(`${dir}/mastil_sintetico.webm`)) {
    execFileSync(python, ["-m", "instanttabs.vision_fixtures", dir], { env: { ...process.env, PYTHONPATH: "../engine" } });
    execFileSync("ffmpeg", ["-v", "error", "-y", "-i", `${dir}/mastil_sintetico.mp4`, "-c:v", "libvpx-vp9", "-b:v", "1500k",
      "-deadline", "realtime", "-c:a", "libopus", `${dir}/mastil_sintetico.webm`]);
  }
}
