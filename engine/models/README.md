# Modelo de notas de InstantTabs

`instanttabs_notes.onnx` (587 KB) es el modelo de notas predeterminado. Es Basic Pitch 0.4.0 (`nmp.onnx`, Spotify, Apache-2.0) con un refinador residual pequeño (versión e3, desde el 2026-12-21; antes gs1) entrenado con el módulo `training/`: audio sintético propio, GuitarSet (intérpretes 00–03) limpio y pasado por un amplificador simulado, y guitarra eléctrica real de Guitar-TECHS (intérpretes P1 y P2). Con distorsión acierta bastante más que gs1 (F1 0,66 → 0,80 en GuitarSet distorsionado) e inventa menos notas; con guitarra limpia queda igual. Detalle en `training/README.md`. Usa los mismos umbrales que gs1 (0,6/0,3/35 ms/0,35), que en una toma real en vivo con distorsión pierden menos notas tocadas. Tiene la misma interfaz que `nmp.onnx`. `instanttabs_notes.json` guarda los umbrales calibrados (`onsetThreshold`, `frameThreshold`, `minNoteMs`, `gateMinConfidence`).

Licencia: al derivar de los pesos de Basic Pitch, este archivo se distribuye bajo Apache-2.0 (ver `NOTICE`). El resto del código de InstantTabs es MIT.

Datos de entrenamiento: Guitar-TECHS, H. E. Pedroza, W. Abreu, R. M. Corey e I. R. Roman, «Guitar-TECHS: An Electric Guitar Dataset Covering Techniques, Musical Excerpts, Chords and Scales Using a Diverse Array of Hardware», 2025, licencia CC BY 4.0 (https://guitar-techs.github.io/, https://doi.org/10.5281/zenodo.14963133). GuitarSet, Q. Xi, R. Bittner, J. Pauwels, X. Ye y J. P. Bello, «GuitarSet: A Dataset for Guitar Transcription», ISMIR 2018, licencia CC BY 4.0 (https://guitarset.weebly.com/, https://doi.org/10.5281/zenodo.3371780). El repositorio no incluye audio de GuitarSet ni de Guitar-TECHS, solo los pesos entrenados. EGSet12 (CC BY 4.0) se usó solo para medir, no para entrenar.

Para volver a Basic Pitch original, borra o renombra estos dos archivos. Para usar otro modelo, indica su ruta con `INSTANTTABS_NOTES_MODEL`.

## Modelo de mano (modo audiovisual)

`hand_landmarker.task` (7,8 MB, sha256 `fbc2a300…cde1`) es el Hand Landmarker de MediaPipe (Google, Apache-2.0). No está en el repositorio: `./iniciar.sh` lo descarga de `storage.googleapis.com/mediapipe-models/…/float16/1/` y comprueba su huella. Otra ruta: `INSTANTTABS_HAND_MODEL`. Sin él, la app funciona solo con audio y la calibración manual del mástil sigue disponible.
