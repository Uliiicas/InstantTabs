# Contrato de eventos y proyecto (schemaVersion 1)

Fuente de verdad compartida por el motor (`engine/instanttabs`) y la interfaz (`app/src/types.ts`). Tiempos en **segundos del medio original**. Cuerdas numeradas desde **1 = la más aguda** (línea superior de la tablatura). `tuning` va de grave a aguda en MIDI. `fret` es relativo a la cejilla (altura sonora = `tuning[n − string] + capo + fret`).

## Evento de nota

| Campo | Tipo | Notas |
|---|---|---|
| `id` | string | Estable: `n_` + sha1(ms de inicio, altura). Las notas añadidas a mano usan `n_u…` |
| `t`, `dur` | número | Inicio expresivo y duración (s) |
| `quant` | `{beat, beats, errorMs}` | Posición en la cuadrícula (semicorcheas) sin perder el tiempo expresivo |
| `midi` | entero 0–127 | |
| `velocity`, `confidence` | 0–1 | Confianza de la transcripción |
| `pitchCurve` | `[[dt, cents], …]` | Relativa a la altura nominal |
| `techniques` | `[{type, confidence, estimated, cents?, rateHz?}]` | `bend, release, vibrato, slide_up, slide_down, hammer, pull` |
| `string`, `fret` | entero o null | null si `outOfRange` (fuera del instrumento) o `unplayable` (no cabe en una cuerda libre del acorde) |
| `fingeringConfidence` | 0–0,85 (1 si la confirma el usuario) | |
| `alternatives` | `[{string, fret}]` | Otras digitaciones plausibles |
| `stringScores` | `{midi, log: [6]}` o ausente | Evidencia del sonido por cuerda (1 a 6), en logaritmo y con 0 en la mejor; `null` si la altura no cabe en esa cuerda. Se ignora si `midi` ya no es el de la nota |
| `provenance` | `audio` \| `audiovisual` \| `user` | |
| `edited`, `original` | bool, objeto | `original` guarda la estimación para poder restaurarla |
| `legatoFrom` | id | Nota de origen de un hammer-on o pull-off |
| `visual` | objeto o ausente | Solo en versiones audiovisuales: `{status: seen\|hidden\|no_neck, t, tips: [[traste, cuerda], …], best, agrees, neckConfidence}`. `tips` son las yemas en coordenadas continuas del mástil |

## Frase

`{id, start, end, noteIds, title, key, scale, tonic, scaleSteps, keyConfidence, techniques, hint, estimated}`

## Proyecto

```
{ schemaVersion, engineVersion, id: "p_<12 hex>", title, createdAt, updatedAt,
  media: {id, fileName, sha256, durationSec, hasAudio, hasVideo, width, height, fps, sourceUrl},
  settings: {tuning, capo, frets, mode, trimStart, trimEnd, leftHanded, tabOffsetMs, mirrorVideo},
  timing: {bpm, beatsPerBar, beatUnit, firstBeatSec, beats, confidence, source: estimated|user},
  key, versions: {<id>: {id, label, source, createdAt, engine, params, notes, phrases, warnings}},
  activeVersion, stems: {guitar: {url, offsetSec, model, label}}, calibration }
```

Una versión hecha con el modelo de posición puede llevar `strings {thirdString: lisa|entorchada, stiffness: [6]}`: el encordado que se midió en la grabación (`null` sin el modelo).

Una versión audiovisual (`source: "audiovisual"`) añade `basedOn` (versión de audio de partida), `visualSummary {notes, seen, hidden, changedVsAudio, neck, neckConfidence}` y `visualTrack {fps, width, height, source, necks: [{t, H, confidence, frets, nut}], hands: [{t, tips, neck, onNeck}]}`. `H` es la homografía 3×3 del plano del mástil (ver `engine/instanttabs/neck_model.py`) a la imagen normalizada 0–1. `calibration` guarda puntos normalizados del video original, sin voltear.

El servidor valida tipos y rangos en cada PUT, importación y exportación, y rechaza un `schemaVersion` más nuevo que el suyo.

## API local (127.0.0.1)

| Método | Ruta | Uso |
|---|---|---|
| GET | `/api/health` | FFmpeg, modelo (versión y huella), yt-dlp, separador, visión |
| POST | `/api/media` | Subida de archivo (multipart) |
| POST | `/api/media/url` | `{url}` → trabajo de descarga |
| GET | `/api/media/{id}/file` | Medio con soporte de `Range` |
| POST | `/api/jobs` | `{mediaId, params, title, audiovisual}` → trabajo de análisis (con `audiovisual: true` y video, el proyecto nace con la versión de audio y la audiovisual activa) |
| GET/DELETE | `/api/jobs/{id}` | Estado / cancelar |
| GET/PUT | `/api/projects/{id}` | Leer / guardar |
| DELETE | `/api/projects/{id}` | Mover el proyecto a la papelera (`projects/papelera/`); el medio no se borra |
| POST | `/api/projects/{id}/restore` | Sacarlo de la papelera |
| POST | `/api/projects/import` · `/{id}/relink` · `/{id}/reanalyze` | Importar, revincular, recalcular una frase (en una versión audiovisual reutiliza la pista visual) |
| POST | `/api/projects/{id}/vision` | `{baseVersion}` → trabajo que devuelve `{version}` audiovisual; la interfaz la añade al proyecto |
| POST | `/api/projects/{id}/export/{json\|pdf\|midi\|musicxml\|video}` | Exportar (video = trabajo) |

Errores: `{"error": {"code", "message" (en español), "detail"}}`.
