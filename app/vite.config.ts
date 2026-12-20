import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// VITE_DEMO=1 construye la demo web para GitHub Pages (rutas relativas, sin motor).
const demo = process.env.VITE_DEMO === "1";

export default defineConfig({
  base: demo ? "./" : "/",
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:8765" },
  },
  build: { outDir: demo ? "dist-pages" : "dist", sourcemap: !demo },
});
