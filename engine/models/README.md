# Modelo de notas de InstantTabs

`instanttabs_notes.onnx` (587 KB) es el modelo de notas predeterminado. Es Basic Pitch 0.4.0 (`nmp.onnx`, Spotify, Apache-2.0) con un refinador residual pequeño (versión e3, desde el 2026-12-21; antes gs1) entrenado con el módulo `training/`: audio sintético propio, GuitarSet (intérpretes 00–03) limpio y pasado por un amplificador simulado, y guitarra eléctrica real de Guitar-TECHS (intérpretes P1 y P2). Con distorsión acierta bastante más que gs1 (F1 0,66 → 0,80 en GuitarSet distorsionado) e inventa menos notas; con guitarra limpia queda igual. Detalle en `training/README.md`. Usa los mismos umbrales que gs1 (0,6/0,3/35 ms/0,35), que en una toma real en vivo con distorsión pierden menos notas tocadas. Tiene la misma interfaz que `nmp.onnx`. `instanttabs_notes.json` guarda los umbrales calibrados (`onsetThreshold`, `frameThreshold`, `minNoteMs`, `gateMinConfidence`).

Licencia: al derivar de los pesos de Basic Pitch, este archivo se distribuye bajo Apache-2.0 (ver `NOTICE`). El resto del código de InstantTabs es MIT.

Datos de entrenamiento: Guitar-TECHS, H. E. Pedroza, W. Abreu, R. M. Corey e I. R. Roman, «Guitar-TECHS: An Electric Guitar Dataset Covering Techniques, Musical Excerpts, Chords and Scales Using a Diverse Array of Hardware», 2025, licencia CC BY 4.0 (https://guitar-techs.github.io/, https://doi.org/10.5281/zenodo.14963133). GuitarSet, Q. Xi, R. Bittner, J. Pauwels, X. Ye y J. P. Bello, «GuitarSet: A Dataset for Guitar Transcription», ISMIR 2018, licencia CC BY 4.0 (https://guitarset.weebly.com/, https://doi.org/10.5281/zenodo.3371780). El repositorio no incluye audio de GuitarSet ni de Guitar-TECHS, solo los pesos entrenados. EGSet12 (CC BY 4.0) se usó solo para medir, no para entrenar.

Para volver a Basic Pitch original, borra o renombra estos dos archivos. Para usar otro modelo, indica su ruta con `INSTANTTABS_NOTES_MODEL`.

## Modelo compañero de notas (xl1)

Si existe `instanttabs_notes_companion.onnx` (o la variable `INSTANTTABS_NOTES_COMPANION`), el motor
corre los dos modelos y se queda con la activación más alta de cada nota; su salida también permite
apartar la guitarra de acompañamiento (parámetro `ignoreAccompaniment`, apagado por defecto). Con
`"auto"` solo se aparta donde el compañero deja sin marcar más del 20 % de las notas cercanas; `true`
aparta siempre. Va apagado porque el compañero también toma por acompañamiento los acordes de la
propia guitarra (en «Gravity», que alterna acordes y solo, se perdían 9 de cada 100 notas). Si trae un `.json` al lado, sus umbrales son los
de la combinación.

Desde el 2026-12-26 viene en el repositorio `instanttabs_notes_companion.onnx` (1,2 MB, sha256
`ea629c0f…2d0d`): el modelo xl1, Basic Pitch 0.4.0 con un refinador residual más grande (64 canales)
entrenado en la Mac de Ulises con el mismo audio que e3 (sintético propio, GuitarSet y Guitar-TECHS)
más mezclas de una guitarra principal con otra de acompañamiento armadas con esas mismas tomas. Solo, xl1
calla notas de guitarra sola; junto a e3
encuentra más de las notas tocadas en los cuatro temas del examen real (Mr. Tabs 0,703 → 0,762, Guthrie
0,621 → 0,639, Gravity 0,923 → 0,940, Cliffs en vivo 0,775 → 0,830) y escribe algunas de más (precisión
0,612 → 0,603, 0,724 → 0,671, 0,751 → 0,722, 0,684 → 0,633). El análisis de notas tarda de 30 a 60 % más.
Desde el 2026-12-26 trae `instanttabs_notes_companion.json` con los umbrales de la combinación (ataque 0,5,
nota 0,3, 35 ms, confianza mínima 0,5), elegidos en validación con la regla «la mayor precisión sin perder
notas tocadas, ni rápidas ni con banda» sobre las notas finales del motor. En prueba (26.108 notas), frente a
la combinación con los umbrales de e3: guitarra sola precisión 0,811 → 0,827 y acierto 0,812 → 0,821; con
banda precisión 0,375 → 0,418 con el mismo acierto (ese cambio incluye el arreglo de slides del mismo día).
Una confianza de 0,55 recortaba más notas de más, pero en el examen real perdía de 1,4 a 5 puntos de notas
tocadas. Para no usarlo: `INSTANTTABS_NOTES_COMPANION=` (vacío); sin él vuelven los umbrales de e3. Misma
licencia que el modelo principal (ver `NOTICE`).

## Modelo de mano (modo audiovisual)

`hand_landmarker.task` (7,8 MB, sha256 `fbc2a300…cde1`) es el Hand Landmarker de MediaPipe (Google, Apache-2.0). No está en el repositorio: `./iniciar.sh` lo descarga de `storage.googleapis.com/mediapipe-models/…/float16/1/` y comprueba su huella. Otra ruta: `INSTANTTABS_HAND_MODEL`. Sin él, la app funciona solo con audio y la calibración manual del mástil sigue disponible.

## Modelo de mástil (modo audiovisual)

`instanttabs_neck.onnx` (28 MB, float16) segmenta en cada cuadro el diapasón, los trastes y la cejuela. Es una U-Net con codificador ResNet-18 (pesos ImageNet de torchvision, BSD-3) entrenada con el módulo `training/neck` sobre el dataset «guitar» v3 de b101 en Roboflow Universe (2.130 fotos, CC BY 4.0, https://universe.roboflow.com/b101/guitar-g65u6), con aumentos que imitan luz de escenario, video SD y planos lejanos. En validación coincide con las máscaras marcadas en un 94 % (diapasón), 79 % (trastes) y 85 % (cejuela). Una segunda etapa (`training/neck/tune.py`, desde el 2026-12-23) la afina con 5.664 fotos de guitarras y 4.649 sin guitarra de Open Images V7 (fotos CC BY 2.0 de sus autores en Flickr; anotaciones CC BY 4.0, Google), para que encuentre también mástiles cortados por el borde y primeros planos. `engine/instanttabs/neck_learned.py` saca de esas máscaras el eje del mástil, numera los trastes con el temperamento igual y arma la cuadrícula que usa el resto del modo audiovisual. La primera etapa sola sigue en el Release `modelo-mastil-v1` de GitHub (`neck_seg.onnx`); es el punto de partida para repetir la segunda. Si falta el archivo, se usa el detector anterior (OpenCV). Otra ruta: `INSTANTTABS_NECK_MODEL`.

## Modelo de posición (cuerda y traste)

`instanttabs_position.onnx` (631 KB) y `instanttabs_position.npz` (52 KB) eligen en qué cuerda y traste se tocó cada nota (`engine/instanttabs/position.py`). Hacen falta los dos; si faltan, se usan las reglas de `fingering.py`. Otra ruta: `INSTANTTABS_POSITION_MODEL=/ruta/instanttabs_position.npz` (el `.onnx` va al lado); `none` lo apaga.

Entrenado desde cero con `training/itrain/position.py`: 2.400 tomas simuladas propias, GuitarSet (intérpretes 00–03) y Guitar-TECHS (P1 y P2), ambos CC BY 4.0 con los créditos de arriba. EGSet12 (CC BY 4.0) solo se usó para medir. No incluye audio.

## Modelo que numera los trastes (modo audiovisual)

`fret_num.onnx` (2,4 MB) mira el mástil enderezado, con todos los huecos del mismo ancho, y dice qué traste es cada hueco y de qué lado está el cuerpo. Lo usa `engine/instanttabs/fret_number.py` para numerar los trastes aunque la cejuela esté fuera de cuadro. Es una red convolucional propia de 607 mil parámetros, entrenada desde cero con 5.111 mástiles de fotos de Open Images V7 (fotos con licencia CC BY 2.0 de sus autores en Flickr; anotaciones CC BY 4.0, Google). El número de cada traste en esas fotos salió de la cejuela, los puntos y varias rondas de revisión. Si falta el archivo, el mástil se numera solo cuando se ve la cejuela, como antes. Otra ruta: `INSTANTTABS_FRET_MODEL`.

## Modelo de la mano que pisa (modo audiovisual)

`hand_neck.onnx` (7 MB) ubica los 21 puntos de la mano que pisa sobre el mástil enderezado: una vista de 432×128 píxeles que siempre está en la misma escala (1,25 mm por píxel), con la cejuela a la izquierda y las cuerdas graves arriba. Lo usa `engine/instanttabs/hand_net.py` en una segunda pasada sobre el video, cuando ya se sabe dónde está cada traste. Es una red convolucional propia de 1,8 millones de parámetros, entrenada desde cero con el módulo `training/hand` sobre 5.240 guitarras de fotos de Open Images V7 (fotos CC BY 2.0 de sus autores en Flickr; anotaciones CC BY 4.0, Google). Si falta el archivo, las yemas salen de MediaPipe, como antes. Otra ruta: `INSTANTTABS_FRETHAND_MODEL`.
