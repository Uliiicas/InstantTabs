# Pruebas y resultados medidos

Todo lo de esta página se ejecutó de verdad el 2026-12-20 en Linux x86-64 con 4 núcleos y sin GPU, con Python 3.11, onnxruntime 1.32 en CPU y Chromium sin interfaz (headless). Para repetirlo: `./scripts/probar.sh`.

| Conjunto | Pruebas | Resultado |
|---|---|---|
| Motor, aceptación con audio (`engine/tests/test_acceptance_audio.py`) | 10 | pasan |
| API y flujo completo (`engine/tests/test_server.py`) | 11 | pasan |
| Regresiones de la prueba adversarial (`engine/tests/test_robustez.py`) | 23 | pasan |
| Lógica de edición, escala por tramos y geometría (vitest) | 14 | pasan |
| Navegador real (Playwright, `app/e2e/practica.spec.ts`) | 10 | pasan |

## 1. Resultados sintéticos

El material es original y lo genera `python -m instanttabs.fixtures`: guitarra sintetizada con armónicos, ataque de púa e inarmonicidad, con cuerda y traste conocidos. Incluye una melodía de 8 notas, un acorde de 3 notas, 2 s de silencio y una frase con bend de un tono, vibrato y slide. Las métricas se calculan con mir_eval, con tolerancia de inicio de 50 ms y de altura de 50 cents, sin exigir el final de la nota. Datos completos en `docs/evaluacion_sintetica.json`.

| Caso | Precisión | Cobertura | Error medio de inicio | Digitación (cuerda conocida) | Frases | Tempo | Tonalidad |
|---|---|---|---|---|---|---|---|
| riff_am (100 BPM) | 0,94 | 0,94 | 5,3 ms | 100 % | 2 | 99,4 | La menor |
| riff_am_nota_cambiada | 0,94 | 0,94 | 5,3 ms | 93 % | 2 | 99,4 | La menor |
| riff_am_desplazado_500ms | 0,94 | 0,94 | 5,4 ms | 100 % | 2 | 99,4 | La menor |
| frase_em_graves (84 BPM, segunda grabación distinta) | 1,00 | 1,00 | 6,7 ms | 100 % | 1 | 83,4 | Mi menor |
| silencio (ruido a −66 dBFS) | — | — | — | — | **0** | — | — |

**Modelo de notas reentrenado (v4; predeterminado hasta que lo reemplazó gs1, ver abajo)** con las mismas muestras y el mismo decodificador:

| Caso | F1 Basic Pitch | F1 v4 | Inicio medio v4 |
|---|---|---|---|
| riff_am y sus dos variantes | 0,94 | **1,00** | 4,4–4,9 ms |
| frase_em_graves | 1,00 | 1,00 | 6,0 ms |
| silencio | sin notas | sin notas | — |

Con v4 el slide se reconstruye desde sus notas de paso y su inicio cae en 8,295 s (5 ms de error). La digitación cambia en el slide: lo pone en la 2.ª cuerda (5) en vez de la 3.ª (9), las dos válidas. Ulises autorizó subir los pesos (422 KB) y usarlos por defecto el 2026-12-20.

**Modelo gs1 (predeterminado desde el 2026-12-20, `engine/models/`).** Entrenado con audio sintético propio y GuitarSet (intérpretes 00–03). En GuitarSet, con un intérprete que no vio, da F1 0,864 frente a 0,789 de v4 (medido por el hilo de entrenamiento). En las muestras sintéticas, con el decodificador de la app:

| Caso | F1 gs1 | Digitación | Técnicas detectadas |
|---|---|---|---|
| riff_am y sus dos variantes | 1,00 | 0,875–0,938 | bend, vibrato y slide (3 de 3) |
| frase_em_graves | 1,00 | 1,00 | vibrato del Mi grave (1 de 1, ni Basic Pitch ni v4 lo detectaban) |
| silencio | sin notas | — | — |

Al principio gs1 perdía 2 notas por muestra: el contorno de la nota siguiente aparecía en el último cuadro de la anterior (+233 cents) y el motor lo tomaba como bend y fusionaba las dos notas. Ahora un bend exige que la subida sea gradual: al menos 2 cuadros del final por encima de +30 cents. Con este cambio, Basic Pitch, v4 y gs1 pasan las 44 pruebas del motor.

**Errores concretos (Basic Pitch):**

- El slide de riff_am (E4 en t = 8,30 s) se detecta en 8,353 s, 53 ms tarde, porque el modelo marca el ataque al llegar a la altura. Por eso cuenta como fallo y como nota de más con la tolerancia de 50 ms. La técnica sí se detecta.
- El vibrato de 35 cents en el Mi grave (frase_em_graves) no se detecta: la curva del modelo apenas oscila en ese registro.
- En la variante con la nota cambiada, el La4 se tocó en la 2.ª cuerda, traste 10. El motor eligió la 1.ª cuerda, traste 5, que es igual de válida. Esto muestra que sin visión la cuerda es una estimación.

**Técnicas en riff_am:** bend ✓ (fusionado en una sola nota de +200 cents), vibrato ✓, slide ✓.

**Coherencia:** al cambiar una nota solo cambia esa altura (`test_nota_cambiada_altera_solo_esa_altura`). Con el inicio desplazado 500 ms, todas las notas y frases se desplazan 0,5 s ± 30 ms (`test_desplazamiento_500ms_se_refleja_en_el_tiempo`). Recortar desde 5,5 s conserva el reloj original: la primera nota sigue en 5,90 s.

## 2. Resultados reales

**No hay todavía ninguna toma real autorizada evaluada.** El entorno de desarrollo no tiene acceso a YouTube, y no se ha subido ninguna grabación privada. Para la primera prueba real en el Mac, conviene anotar a mano una frase corta y compararla con `python -m instanttabs.evaluate` (formato `*.ref.json` de `samples/`).

## 3. Sincronización de la interfaz

**Qué se mide:** en cada fotograma de `requestAnimationFrame` se compara el tiempo que usa la interfaz (`media.currentTime`, del que salen el cursor, la tab y el mástil) con el tiempo del fotograma de video presentado. Este se extrapola de `requestVideoFrameCallback` como `mediaTime + (ahora − expectedDisplayTime) × velocidad`. Es el **desfase de la interfaz**. No incluye el error de transcripción, que se mide aparte en la sección 1.

| Velocidad | Muestras | Mediana | p95 | Máximo |
|---|---|---|---|---|
| 1× | 360 | 5,2 ms | 5,8 ms | 95 ms (primer fotograma al arrancar) |
| 0,5× | 360 | 10,1 ms | 12,5 ms | 75 ms |

El objetivo era menos de 80 ms y se cumple en p95. El máximo de 95 ms ocurre solo en el primer fotograma tras pulsar reproducir.

**Otras pruebas de navegador:**

- Bucle de frase a 1,5×: 10 repeticiones. Todos los tiempos observados quedan dentro de [5,750; 9,056] s, que es el intervalo del bucle.
- Búsqueda: tras buscar, la frase y las notas activas se recalculan. En pausa, el reloj queda fijo durante 500 ms.
- Tablatura y mástil coinciden en cuerda y traste en las 12 notas comprobadas.
- Escala progresiva: no se marca nada antes de 3 alturas distintas. Después se ve «La pentatónica menor» con 22 casillas alrededor de la mano, frente a más de 60 en todo el diapasón.
- Edición: editar, guardar, cerrar y reabrir conserva el traste 10, que también aparece en el MusicXML exportado. Deshacer y rehacer funcionan.
- Móvil (390×844): las vistas se apilan y el transporte queda fijo abajo.
- Sin errores de consola en los flujos comprobados.

## 4. Errores y casos límite

Probados con pytest:

- Archivo corrupto, formato no admitido, bytes aleatorios con extensión .mp3, video sin audio (`no_audio`).
- Modelo ausente (`model_missing`) y red ausente al importar un enlace (`network`).
- Cancelación y reintento.
- Revincular con otro archivo (`relink_mismatch`) y con el mismo archivo.

## 5. Prueba adversarial independiente

Un agente independiente intentó romper el flujo con más de 40 archivos y entradas hostiles. Su informe completo está resumido en `DECISIONES.md`. Esto es lo que se corrigió:

| Problema encontrado | Corrección |
|---|---|
| `onsetThreshold: 5` o `frets: 100000` bloqueaban el único trabajador; la cancelación no surtía efecto | Validación de rangos y tipos (los umbrales deben estar entre 0,05 y 0,95, y los trastes entre 12 y 30). Se comprueba la cancelación dentro de la digitación. Las combinaciones de acordes se construyen con poda en haz: 1 200 notas en acordes de 8 tardan menos de 10 s |
| Acordes imposibles (E2 + F2) descartados enteros sin aviso | Se deja sin cuerda solo la nota de menor confianza, marcada `unplayable` y con aviso |
| Notas sin cuerda invisibles en la tab | Fila «?Nota» bajo la tablatura, seleccionable y editable |
| MIDI con altura mayor que 127 daba error 500 | La altura se limita entre 0 y 127 en la interfaz y el servidor la valida |
| Un PUT con `schemaVersion: 99` dejaba el proyecto inabrible | Validación completa en PUT, importación y exportación |
| Más de 20 entradas malformadas devolvían error 500 | 400 con mensaje claro, y un manejador final en JSON |
| Nombre de 300 caracteres rechazado | `safe_name` conserva la extensión |
| `N` repetido apilaba notas en la misma cuerda | Se usa otra cuerda libre o no se añade la nota; ↑/↓ saltan las cuerdas ocupadas |
| Exportaciones en el mismo segundo se sobrescribían | Sufijo aleatorio en el nombre |
| El cursor tapaba clics | `pointer-events: none` |

**Sin corregir (impacto bajo):**

- El error React #185 aparece al disparar más de 20 «deshacer» en menos de 30 ms; la app sigue funcionando.
- `detail` muestra rutas temporales locales.
- Un tono puro da confianza de tempo 1,0.

## Modo audiovisual (2026-12-20)

Material: `python -m instanttabs.vision_fixtures DIR [--espejo] [--escena=inclinado]` genera un video de 12,6 s (1280×720, 30 fps) con un mástil dibujado en perspectiva y una mano real fotografiada cuya yema del índice cae en la casilla de cada nota; la verdad (cuerda, traste, mano visible, homografía) queda en `.ref.json`. La frase se toca en las posiciones 12, 7 y 5, donde el audio solo prefiere posiciones bajas; 5 de las 26 notas se tocan con la mano fuera de cuadro. Copia en `samples/mastil_sintetico.mp4`.

| Medida | Frontal | Espejo | Inclinado, sin cejuela |
|---|---|---|---|
| Error del mástil detectado (casillas 2–15, cuerdas 1–6) | < 0,05 traste, < 0,2 cuerda | igual | < 0,05 traste, < 0,2 cuerda |
| Notas con altura y tiempo correctos (50 ms) | 26/26 | 26/26 | 26/26 |
| Digitación correcta, mano visible, solo audio | 5/21 | 5/21 | 5/21 |
| Digitación correcta, mano visible, audiovisual | **21/21** | **21/21** | **21/21** |
| Notas con mano oculta marcadas como audio + aviso | 5/5 | 5/5 | 5/5 |

Tiempo en la nube (CPU, 4 núcleos): unos 10 s de visión para 12,6 s de video a 15 cuadros/s. También se probó: calibración manual con la homografía real (≥ 90 % correcto), digitación fijada por el usuario respetada, sin mano ni mástil no se inventa evidencia, API (`/api/jobs` con `audiovisual`, `/vision`, `/reanalyze`), medio sin video rechazado con `no_video`. Navegador (Playwright): la casilla «Mirar el video» viene marcada, el proyecto nace con dos versiones, la primera nota queda en 2.ª cuerda traste 13, la cuadrícula y las yemas se dibujan sobre el video (captura `app/e2e/.results/audiovisual.png`) y la comparación con la versión de audio marca las digitaciones distintas.

**Sin medir:** video real. Es lo siguiente: una toma de Ulises analizada en su Mac, sin subirla a ningún sitio.

**Primera toma real (2026-12-20, en el Mac de Ulises, sin subirla):** con un video de «Cliffs of Dover» el detector ubicó mal el mástil y siguió la mano equivocada. Por eso la casilla «Mirar el video» queda desmarcada por defecto; se puede activar a mano o calibrar el mástil con 4 puntos.
## Grabación real en vivo con banda (2026-12-20)

Prueba con un video de YouTube de 6 min 12 s: solo de guitarra eléctrica con distorsión, en vivo, con bajo y batería. El video, el audio y la tablatura resultante no se suben al repositorio. No hay tablatura de referencia, así que la altura se mide contra una referencia automática: f0 monofónica (pYIN) sobre la guitarra separada, solo en los cuadros donde pYIN está seguro (20 % de los cuadros). «Acierto» = fracción de esos cuadros con una nota transcrita a menos de 0,6 semitonos; «precisión» = fracción de las notas que suenan en esos cuadros que coinciden.

| Versión | Notas | Acierto | Precisión |
|---|---|---|---|
| Antes (0.1.0, mezcla, modo «Guitarra sola») | 410 | no medible: casi todo el audio quedó sin notas | |
| Cuadros corregidos, mezcla | 2 473 | 0,81 | 0,41 |
| Cuadros corregidos + guitarra separada (Demucs) | 1 967 | 0,83 | 0,61 |

- **Causa principal**: `time_to_frame` buscaba el cuadro en ±12 cuadros alrededor de t·86, pero los tiempos de Basic Pitch se desvían unos 6 cuadros cada 10 s (208 a los 6 min). Desde los ~20 s la confianza de cada nota se leía en cuadros equivocados y el filtro de confianza descartaba el 85 % de las notas. También afectaba a la detección de ligados. Prueba: `tests/test_transcribe_frames.py`.
- **Separación**: con banda, el bajo y los acordes de fondo aportaban notas falsas; separar la guitarra sube la precisión de 0,41 a 0,61. En un Mac con Apple Silicon, Demucs corre en la GPU (`mps`): 1 min para 6 min de audio. Con torchaudio 2.9 o posterior Demucs 4.0.1 no puede guardar la pista (exige TorchCodec), así que el instalador fija torch y torchaudio 2.8.
- **Modo visual (PR 5, sin fusionar)**: probado sobre 40 s de este video. La rejilla del mástil cae sobre el cuerpo o con la orientación equivocada en casi todos los cuadros revisados y la mano seguida suele ser la que pulsa las cuerdas, no la que pisa los trastes. Con tomas reales empeoraría la digitación: hace falta un detector entrenado con tomas reales.
- **Digitación solo con audio**: en unos pocos cuadros revisados a mano (t = 97 a 129 s), la zona del mástil elegida (trastes bajos, medios o junto al cuerpo) coincide a grandes rasgos con la mano visible. Es una revisión visual de pocos cuadros, no una medición.
- **Ritmo en las exportaciones**: el tempo en vivo se mueve (los pulsos detectados se separan hasta 2 pulsos de una cuadrícula fija al BPM medio a los ~2 min), así que MusicXML, PDF y la cuantización ahora siguen los pulsos detectados (`analysis.beat_position`) en lugar de una cuadrícula fija. Los compases exportados ya no se corren; el error medio de cuantización a semicorcheas apenas cambia (37 → 34 ms) porque buena parte de los pasajes son tresillos y seisillos. En la pantalla de práctica las notas siempre usan su tiempo real, no el cuantizado.
- **Mano que pisa (2026-12-20)**: en 75 cuadros del mismo video con la guitarra a la vista (uno cada 4 s, sin planos generales), MediaPipe con el cuadro completo encuentra las dos manos en 11. Si falta una, se vuelve a buscar en seis recortes ampliados ×2 (`vision.HAND_CROPS`): 42 de 75. En una revisión visual de 12 de esos cuadros, la segunda mano encontrada es la que pisa en 10; en los otros 2 es un falso positivo (hombro) o una detección parcial sobre el diapasón.

## Detector de mástil aprendido (2026-12-21)

Modelo `engine/models/neck_seg.onnx` (U-Net ResNet-18, dataset «guitar» v3 de b101, CC BY 4.0; ver `training/neck`). Validación: IoU 0,94 diapasón, 0,79 trastes, 0,85 cejuela. Ninguna de las tomas de abajo se usó para entrenar; los videos quedan solo en la máquina de prueba.

| Toma | Notas (guitarra separada) | Con mano sobre el mástil: detector OpenCV | Con el modelo aprendido |
|---|---|---|---|
| Estudio, cámara fija, diapasón de palisandro (81 s) | 376 | 255 | 370 |
| En vivo con banda, cambios de plano, diapasón de arce (6 min) | 1552 | 929, con cuadrícula equivocada en casi todos los cuadros | 150 (solo donde se ve la cejuela) |

- En la toma de estudio la cuadrícula coincide a ojo con los trastes en los cuadros revisados (8, 16, 32, 56, 64 y 72 s) y la digitación pasa a la zona donde está la mano: con solo audio, el 23 % de las notas quedaba a menos de un traste y medio de la mano vista; con la vista, el modo audiovisual las lleva a los trastes 8 a 20, donde se ve tocar.
- En la toma en vivo, sin la cejuela a la vista, la numeración de trastes se corría 2 o 3 trastes en los primeros planos con perspectiva y llevaba notas a los trastes 22 a 24, que la Strat no tiene. Ahora esas tomas no dan evidencia visual (quedan con la digitación del audio). Tampoco se cuenta como cejuela algo pegado al borde del cuadro.
- Arreglos en `vision.py`: un mástil detectado vale como mucho 1 s (antes, tras un cambio de plano se usaba el de la toma anterior) y, con las dos manos sobre la guitarra, se elige la más cercana a la cejuela (antes a veces ganaba la mano que pulsa, proyectada más allá del traste 24).
- Pendiente: numerar los trastes por las marcas del diapasón (puntos de los trastes 3, 5, 7, 9 y 12) para cubrir los primeros planos sin cejuela, y más aumentos de color para diapasones de arce en planos generales, donde el modelo todavía no encuentra el mástil.

## Notas que la mano vista no alcanza (2026-12-22)

Ulises vio notas que suenan en la canción pero que la mano, en el video, está demasiado lejos para tocar. Cambios en el modo audiovisual:

- **Mano que pulsa vs. mano que pisa, por la muñeca.** La muñeca de la mano que pisa queda debajo del mástil, cerca de las yemas; la de la mano que pulsa queda sobre el cuerpo. En 10 cuadros revisados de tres videos, la que pisa tenía la muñeca hasta el traste 18 y la que pulsa desde el 25; el corte quedó en el 22. Antes, cuando solo se veía la mano que pulsa, se la tomaba como la que pisa (yemas «en el traste 24»).
- **Alcance** (`vision.reach`): con el mástil fiable y la mano que pisa vista en al menos dos cuadros en ±0,25 s del ataque, una nota es alcanzable si alguna de sus posiciones cae entre 2 trastes por detrás de la yema más baja y 4,5 por delante de la más alta. Una cuerda al aire posible siempre es alcanzable; una yema de la mano que pulsa sobre el diapasón alcanza ±1,5 trastes (tapping). Sin evidencia fiable no se decide nada.
- Las notas a las que les faltan 2 trastes o más se apartan (`ignoredNotes`, motivo `hand`, con un aviso), salvo las editadas por el usuario.

| Video (guitarra separada) | Notas | Con evidencia fiable | Apartadas |
|---|---|---|---|
| The «Stratocaster» Tone (84 s) | 383 | 379 | 11 |
| Guthrie Govan, estudio (82 s) | 371 | 362 | 3 |
| Cliffs of Dover en vivo | 1499 | 436 | 0 |

En Cliffs of Dover, una primera versión iba a apartar 8 notas agudas (Mi5, Sol5) cerca de 2:10 que sí se tocan: el detector tomó el final del diapasón contra el cuerpo como cejuela y dio la cuadrícula al revés. Ahora un mástil se descarta en el cuadro en que una muñeca queda más allá de la cejuela, sobre el clavijero (x < −0,25 en el plano del mástil): con la numeración correcta las muñecas quedaron siempre en x ≥ 0,03, y con la invertida en −0,45 a −0,96.

En The «Stratocaster» Tone todas las apartadas son Fa#2 o Sol#2 (solo se tocan en los trastes 2 y 4 de la 6.ª cuerda) con la mano entre los trastes 8 y 11; en Guthrie, notas graves (Sol#2 a Fa3) con la mano en los trastes 15 a 18. No hay referencia de lo que se tocó: es posible que algunas sean la octava baja de una nota que sí se toca, y por eso quedan en la lista de apartadas en vez de borrarse.

Probé numerar los trastes por los puntos del diapasón en las tomas sin cejuela (contraste en el centro de cada hueco contra el patrón 3, 5, 7, 9, 12 doble…). Funciona cuando el mástil se ve casi de frente, pero en un primer plano muy inclinado de Cliffs of Dover aceptó una numeración equivocada, porque las líneas de los trastes no son perpendiculares al eje del mástil en esa perspectiva. No se incluye hasta ajustar cada traste con su propia inclinación.

## Cuadrícula del mástil corrida y mástil recalculado más seguido (2026-12-22)

En un cover grabado de cerca (cámara junto al cuerpo, perspectiva fuerte) la cuadrícula quedaba corrida 1 o 2 trastes en la primera mitad del mástil: el ajuste solo probaba unos pocos valores de perspectiva y reasignaba cada traste detectado al más cercano, y así numeraba el 1.º traste como 2.º y se saltaba el 5. Ahora también se prueba una numeración secuencial (cada traste detectado es el siguiente, con hasta dos sin detectar) con la escala y la perspectiva calculadas por mínimos cuadrados, y se queda el ajuste de menor error. Los puntos del diapasón caen ahora en los huecos 3, 5 y 7.

Error mediano entre la cuadrícula y los trastes detectados (trastes 1 a 15, 40 cuadros por video):

| Video | Antes | Después |
|---|---|---|
| Cover de Cliffs of Dover (cámara cerca) | 0,167 | 0,020 |
| The «Stratocaster» Tone | 0,063 | 0,030 |
| Guthrie Govan | 0,226 | 0,226 |
| Cliffs of Dover en vivo | 0,196 | 0,196 |

Además, el mástil se calcula cada 0,25 s (antes 0,5), se suaviza con la mediana de 0,6 s, se interpola al instante de cada cuadro antes de ubicar los dedos, y una detección aislada (sin otra a menos de 0,6 s) se descarta: en una toma abierta de Cliffs of Dover las rayas de una chaqueta salieron como mástil en un solo cuadro. El movimiento de la cuadrícula entre cuadros clave bajó de 0,69 a 0,52 trastes por segundo (mediana) en The «Stratocaster» Tone y de 0,78 a 0,41 en Guthrie; el análisis de video tarda un 40 % más.

## Mirar el video por defecto (2026-12-23)

Cuerda y traste exactos entre las notas acertadas, contra la tablatura en pantalla de tres videos (medido en la Mac de Ulises con el modelo e3 y el detector de mástil aprendido; los videos no se suben):

| Video | Solo audio | Con el video |
|---|---|---|
| «Gravity» (cover) | 42 % | **88 %** |
| Guthrie Govan, «Larry Carlton Style» (cover) | 45 % | **81 %** |
| «Cliffs of Dover» (Mr. Tabs) | 36 % | **41 %** |

En «Cliffs of Dover» la cejuela queda fuera de cuadro desde los 45 s y el detector deja de dar evidencia; ahí la posición es la del audio. Por eso la casilla «Mirar el video» viene marcada cuando está el detector aprendido (`checks.vision.learnedNeck`). Sin él queda desmarcada: el detector OpenCV es el que falló con tomas reales y motivó apagarla en el PR 10. Sin evidencia visual la digitación es idéntica a la del audio (`test_sin_mano_ni_mastil_no_inventa_evidencia`) y, si el análisis del video se rompe, el proyecto conserva la versión de audio con un aviso (`test_api_fallo_de_vision_conserva_el_audio`).

## Cuerda y traste aprendidos (2026-12-23)

Se compara `position.py` con las reglas de `fingering.py` sobre las mismas notas detectadas por la app, solo con audio. Se cuentan las notas acertadas (altura y tiempo).

| Notas detectadas por la app, cuerda y traste exactos | Reglas | Modelo de posición |
|---|---|---|
| EGSet12, eléctrica limpia (1.064 notas) | 60 % | **84 %** |
| EGSet12, separada de una banda simulada (762) | 45 % | **70 %** |
| Guitar-TECHS P3, eléctrica limpia (1.272) | 57 % | **84 %** |
| Guitar-TECHS P3, amplificador simulado (889) | 38 % | **75 %** |
| Guitar-TECHS P3, separada de una banda simulada (988) | 44 % | **81 %** |
| GuitarSet 05, limpia (688; misma guitarra que el entrenamiento) | 38 % | **100 %** |
| GuitarSet 05, amplificador simulado (670) | 39 % | **92 %** |
| GuitarSet 05, separada de una banda simulada (669) | 35 % | **88 %** |

Cómo leerlo:

- Ninguno de esos intérpretes entrenó el modelo. La guitarra de GuitarSet 05 es la misma que la de los intérpretes 00–03, así que esas filas son optimistas; las que muestran cómo le va con otra guitarra son EGSet12 y Guitar-TECHS P3.
- EGSet12 y Guitar-TECHS P3 se miraron durante el desarrollo (el peso de la secuencia se eligió viéndolos), así que no son un examen ciego. Ese es el de los tres videos con tablatura, que no se usaron para ajustar nada y todavía están por medirse.
- El amplificador y la banda son simulados (`training/itrain/electric.py`).
- El audio sintético del motor (`fixtures.py`) usaba la misma rigidez en todas las cuerdas, algo que no pasa en una guitarra real, y con el modelo el riff bajaba a 75 %. Ahora cada cuerda tiene la suya y da 100 %. Como esas rigideces son las típicas que supone el modelo, sirve para probar que todo está conectado, no para medir precisión.
- El video sintético tampoco era ya un caso imposible para el audio. Las pruebas de fusión parten de una versión digitada con las reglas para seguir midiendo lo que aporta el video.
- Tarda unos 5 s en 2.000 notas (4 núcleos).

### Al juntarlo con la mano

En 178 notas de 28 videos caseros ajenos (guitarras acústicas y clásicas, sonido de teléfono; cuerda y traste leídos a ojo), el modelo acertaba más que las reglas solo con audio (116 contra 105), pero con la mano a la vista empeoraba (147 contra 169): lo escuchado podía restar hasta 30 puntos y la mano, unos 4. Mezclando lo escuchado con «no sé» en las notas donde se ve la mano:

| Peso de lo escuchado | 1 | 0,75 | **0,6** | 0,5 | 0,4 | 0,2 |
|---|---|---|---|---|---|---|
| Aciertos de 178 (red de la mano del PR 28) | 147 | 166 | **168** | 168 | 169 | 166 |

En eléctrica (EGSet12 y Guitar-TECHS P3, audio real y mano *simulada* que se ve el 75 % del tiempo), bajar el peso cuesta poco si la mano acierta y más si falla:

| Mano simulada | Sonido | Reglas + mano | Peso 1 | Peso 0,6 | Peso 0,4 |
|---|---|---|---|---|---|
| Acierta el 95 % | limpio | 87 % | 88 % | **90 %** | 91 % |
| | amplificador simulado | 82 % | 92 % | **92 %** | 91 % |
| | separado | 84 % | 92 % | **91 %** | 90 % |
| Acierta el 85 % | limpio | 81 % | 87 % | **88 %** | 88 % |
| | amplificador simulado | 76 % | 84 % | **83 %** | 82 % |
| | separado | 79 % | 89 % | **87 %** | 86 % |
| Acierta el 70 % | limpio | 71 % | 85 % | **82 %** | 79 % |
| | amplificador simulado | 54 % | 77 % | **73 %** | 70 % |
| | separado | 70 % | 82 % | **79 %** | 78 % |

Se eligió 0,6. En los videos caseros quedan casi igualados el modelo con mano (168) y las reglas con mano (169): ahí la ganancia es solo donde la mano no se ve.
