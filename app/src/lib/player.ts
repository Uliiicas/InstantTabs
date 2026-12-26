// Reproductor con reloj maestro único: el elemento <video>/<audio> del medio original.
// Cursor, frase, tablatura, mástil, síntesis y metrónomo se calculan en cada fotograma
// a partir de media.currentTime. No hay temporizadores independientes que acumulen deriva.
import type { NoteEvent, Timing } from "../types";
import { beatGrid, type BeatGrid } from "./beats";

export type Source = "original" | "stem" | "synth";
export type FrameListener = (t: number, playing: boolean) => void;

export interface DriftStats {
  samples: number[]; // ms, |reloj usado por la interfaz − reloj del fotograma presentado|
  loops: number;
  seeks: number;
}

const midiHz = (m: number) => 440 * 2 ** ((m - 69) / 12);

export class Player {
  media: HTMLMediaElement | null = null;
  stem: HTMLAudioElement | null = null;
  stemOffset = 0;
  source: Source = "original";
  rate = 1;
  loop: { a: number; b: number } | null = null;
  notes: NoteEvent[] = [];
  timing: Timing | null = null;
  tabOffset = 0; // s
  metronomeOn = false;
  countIn = false;
  volumes = { media: 1, metronome: 0.6, synth: 0.7 };
  stats: DriftStats = { samples: [], loops: 0, seeks: 0 };

  private listeners = new Set<FrameListener>();
  private raf = 0;
  private ctx: AudioContext | null = null;
  private gainSynth: GainNode | null = null;
  private gainClick: GainNode | null = null;
  private scheduledUntil = -1;
  private lastT = 0;
  private lastWall = 0;
  private live: AudioScheduledSourceNode[] = [];
  private vfc: { mediaTime: number; display: number } | null = null;
  private countingIn = false;
  private grid: ({ timing: Timing } & BeatGrid) | null = null;

  attach(media: HTMLMediaElement) {
    this.media = media;
    (media as any).preservesPitch = true;
    (media as any).webkitPreservesPitch = true;
    media.playbackRate = this.rate;
    media.addEventListener("seeking", () => {
      this.stats.seeks += 1;
      this.resetSchedule();
    });
    media.addEventListener("pause", () => this.resetSchedule());
    media.addEventListener("ratechange", () => this.resetSchedule());
    const v = media as HTMLVideoElement;
    if (typeof v.requestVideoFrameCallback === "function") {
      const cb = (_now: number, meta: VideoFrameCallbackMetadata) => {
        this.vfc = { mediaTime: meta.mediaTime, display: meta.expectedDisplayTime };
        v.requestVideoFrameCallback(cb);
      };
      v.requestVideoFrameCallback(cb);
    }
    this.applyVolumes();
    if (!this.raf) this.tick(performance.now());
  }

  detach() {
    cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.resetSchedule();
    this.media = null;
  }

  setStem(el: HTMLAudioElement | null, offset: number) {
    this.stem = el;
    this.stemOffset = offset;
    if (el) {
      (el as any).preservesPitch = true;
      el.playbackRate = this.rate;
    }
    this.applyVolumes();
  }

  on(fn: FrameListener): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  get time() {
    return this.media?.currentTime ?? 0;
  }
  get playing() {
    return !!this.media && !this.media.paused && !this.media.ended;
  }
  get duration() {
    return this.media?.duration ?? 0;
  }

  private audio(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext({ latencyHint: "interactive" });
      this.gainSynth = this.ctx.createGain();
      this.gainClick = this.ctx.createGain();
      this.gainSynth.connect(this.ctx.destination);
      this.gainClick.connect(this.ctx.destination);
      this.applyVolumes();
    }
    if (this.ctx.state === "suspended") void this.ctx.resume();
    return this.ctx;
  }

  applyVolumes() {
    if (this.media) {
      this.media.muted = this.source !== "original";
      this.media.volume = Math.min(1, this.volumes.media);
    }
    if (this.stem) {
      this.stem.muted = this.source !== "stem";
      this.stem.volume = Math.min(1, this.volumes.media);
    }
    if (this.gainSynth) this.gainSynth.gain.value = this.source === "synth" ? this.volumes.synth : 0;
    if (this.gainClick) this.gainClick.gain.value = this.volumes.metronome;
  }

  setSource(s: Source) {
    this.source = s;
    this.applyVolumes();
    this.resetSchedule();
  }

  setRate(r: number) {
    this.rate = Math.min(1.5, Math.max(0.25, r));
    if (this.media) this.media.playbackRate = this.rate;
    if (this.stem) this.stem.playbackRate = this.rate;
  }

  async play() {
    if (!this.media || this.countingIn) return;
    this.audio();
    if (this.loop && (this.time < this.loop.a - 0.05 || this.time >= this.loop.b)) this.seek(this.loop.a);
    if (this.countIn && this.timing) {
      this.countingIn = true;
      const ctx = this.audio();
      const period = 60 / this.timing.bpm / this.rate;
      const n = this.timing.beatsPerBar;
      for (let i = 0; i < n; i++) this.click(ctx.currentTime + 0.05 + i * period, i === 0, true);
      await new Promise((r) => setTimeout(r, (0.05 + n * period) * 1000));
      this.countingIn = false;
    }
    try {
      await this.media.play();
    } catch {
      /* el navegador puede bloquear la reproducción sin gesto del usuario */
    }
    if (this.stem) {
      this.syncStem(true);
      void this.stem.play().catch(() => undefined);
    }
  }

  pause() {
    this.media?.pause();
    this.stem?.pause();
  }

  toggle() {
    if (this.playing) this.pause();
    else void this.play();
  }

  seek(t: number) {
    if (!this.media) return;
    const d = isFinite(this.media.duration) ? this.media.duration : t;
    this.media.currentTime = Math.max(0, Math.min(d, t));
    this.syncStem(true);
    this.emit(this.media.currentTime);
  }

  private syncStem(force = false) {
    if (!this.stem || !this.media) return;
    const target = this.media.currentTime - this.stemOffset;
    if (target < 0 || (isFinite(this.stem.duration) && target > this.stem.duration)) {
      if (!this.stem.paused) this.stem.pause();
      return;
    }
    if (force || Math.abs(this.stem.currentTime - target) > 0.06) this.stem.currentTime = target;
    if (this.playing && this.stem.paused) void this.stem.play().catch(() => undefined);
    if (!this.playing && !this.stem.paused) this.stem.pause();
  }

  private resetSchedule() {
    for (const n of this.live) {
      try {
        n.stop();
      } catch {
        /* ya detenido */
      }
    }
    this.live = [];
    this.scheduledUntil = -1;
  }

  private click(at: number, accent: boolean, countIn = false) {
    const ctx = this.audio();
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.frequency.value = accent ? 1760 : 1175;
    g.gain.setValueAtTime(0.0001, at);
    g.gain.exponentialRampToValueAtTime(countIn ? 0.9 : 0.7, at + 0.002);
    g.gain.exponentialRampToValueAtTime(0.0001, at + 0.06);
    osc.connect(g).connect(this.gainClick!);
    osc.start(at);
    osc.stop(at + 0.08);
    this.live.push(osc);
  }

  private pluck(at: number, n: NoteEvent) {
    const ctx = this.audio();
    const dur = Math.max(0.08, n.dur / this.rate);
    const g = ctx.createGain();
    const peak = 0.25 * (0.4 + 0.6 * (n.velocity ?? 0.7));
    g.gain.setValueAtTime(0.0001, at);
    g.gain.exponentialRampToValueAtTime(peak, at + 0.005);
    g.gain.exponentialRampToValueAtTime(peak * 0.35, at + Math.min(dur, 0.25));
    g.gain.exponentialRampToValueAtTime(0.0001, at + dur + 0.08);
    const filt = ctx.createBiquadFilter();
    filt.type = "lowpass";
    filt.frequency.setValueAtTime(4200, at);
    filt.frequency.exponentialRampToValueAtTime(900, at + dur);
    g.connect(filt).connect(this.gainSynth!);
    for (const [mult, amp, type] of [
      [1, 1, "sawtooth"],
      [2, 0.35, "triangle"],
    ] as const) {
      const osc = ctx.createOscillator();
      osc.type = type;
      const og = ctx.createGain();
      og.gain.value = amp;
      const f0 = midiHz(n.midi) * mult;
      osc.frequency.setValueAtTime(f0, at);
      // Curva de afinación (bends/vibrato) aplicada en tiempo de reproducción
      const curve = n.pitchCurve ?? [];
      if (curve.length > 2 && curve.some(([, c]) => Math.abs(c) > 20)) {
        const step = Math.max(1, Math.floor(curve.length / 60));
        for (let i = 0; i < curve.length; i += step) {
          const [dt, c] = curve[i];
          osc.frequency.linearRampToValueAtTime(f0 * 2 ** (c / 1200), at + dt / this.rate);
        }
      }
      osc.connect(og).connect(g);
      osc.start(at);
      osc.stop(at + dur + 0.1);
      this.live.push(osc);
    }
  }

  private schedule(t: number) {
    const wantSynth = this.source === "synth";
    if ((!wantSynth && !this.metronomeOn) || !this.playing) return;
    const ctx = this.audio();
    const look = 0.25 * this.rate;
    const from = this.scheduledUntil < 0 ? t : this.scheduledUntil;
    const to = t + look;
    if (to <= from) return;
    const at = (mt: number) => ctx.currentTime + (mt - t) / this.rate;
    if (wantSynth) {
      for (const n of this.notes) {
        const s = n.t + this.tabOffset;
        if (s >= from && s < to && (!this.loop || (s >= this.loop.a && s < this.loop.b))) this.pluck(Math.max(ctx.currentTime, at(s)), n);
      }
    }
    if (this.metronomeOn && this.timing) {
      if (this.grid?.timing !== this.timing) this.grid = { timing: this.timing, ...beatGrid(this.timing) };
      for (let k = Math.floor(this.grid.pos(from)); ; k++) {
        const bt = this.grid.at(k);
        if (bt >= to) break;
        if (bt < from) continue;
        if (this.loop && (bt < this.loop.a || bt >= this.loop.b)) continue;
        const bar = this.timing.beatsPerBar;
        this.click(Math.max(ctx.currentTime, at(bt)), ((k % bar) + bar) % bar === 0);
      }
    }
    this.scheduledUntil = to;
  }

  private emit(t: number) {
    for (const fn of this.listeners) fn(t, this.playing);
  }

  private tick = (now: number) => {
    this.raf = requestAnimationFrame(this.tick);
    if (!this.media) return;
    let t = this.media.currentTime;
    const playing = this.playing;
    // Bucle A–B / frase: el salto se decide en el reloj del medio
    if (playing && this.loop && t >= this.loop.b) {
      this.stats.loops += 1;
      this.media.currentTime = this.loop.a;
      this.syncStem(true);
      t = this.loop.a;
      this.resetSchedule();
    }
    // Discontinuidad (búsqueda externa o salto) → reprogramar audio sintético
    const expected = this.lastT + ((now - this.lastWall) / 1000) * this.rate;
    if (playing && Math.abs(t - expected) > 0.25) this.resetSchedule();
    this.lastT = t;
    this.lastWall = now;
    if (playing && this.vfc) {
      const presented = this.vfc.mediaTime + ((now - this.vfc.display) / 1000) * this.rate;
      const d = Math.abs(t - presented) * 1000;
      if (d < 1000) {
        this.stats.samples.push(d);
        if (this.stats.samples.length > 5000) this.stats.samples.shift();
      }
    }
    if (this.stem && playing) this.syncStem();
    this.schedule(t);
    this.emit(t);
  };
}
