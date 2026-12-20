# Modelo de notas de InstantTabs

`instanttabs_notes.onnx` (422 KB) es el modelo de notas predeterminado. Es Basic Pitch 0.4.0 (`nmp.onnx`, Spotify, Apache-2.0) con un refinador residual pequeño entrenado solo con audio sintético propio (módulo `training/`). Tiene la misma interfaz que `nmp.onnx`. `instanttabs_notes.json` guarda los umbrales calibrados (`onsetThreshold`, `frameThreshold`, `minNoteMs`, `gateMinConfidence`).

Licencia: al derivar de los pesos de Basic Pitch, este archivo se distribuye bajo Apache-2.0 (ver `NOTICE`). El resto del código de InstantTabs es MIT.

Para volver a Basic Pitch original, borra o renombra estos dos archivos. Para usar otro modelo, indica su ruta con `INSTANTTABS_NOTES_MODEL`.

## Modelo de mano (modo audiovisual)

`hand_landmarker.task` (7,8 MB, sha256 `fbc2a300…cde1`) es el Hand Landmarker de MediaPipe (Google, Apache-2.0). No está en el repositorio: `./iniciar.sh` lo descarga de `storage.googleapis.com/mediapipe-models/…/float16/1/` y comprueba su huella. Otra ruta: `INSTANTTABS_HAND_MODEL`. Sin él, la app funciona solo con audio y la calibración manual del mástil sigue disponible.
