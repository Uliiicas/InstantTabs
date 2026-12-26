# InstantTabs

Aplicación local para aprender solos y riffs de guitarra a partir de una grabación. Pegas un enlace de YouTube (o arrastras un archivo), InstantTabs estima la tablatura y practicas frase a frase viendo a la vez el video, la tablatura que se desplaza bajo un cursor y el mástil con las notas activas.

Todo se procesa en tu equipo: sin cuentas, sin suscripción y sin servicios externos (salvo la descarga del enlace que tú pegues).

> La transcripción es una **estimación**. La cuerda y el traste salen solo del audio y nunca se presentan como certeza: todo lo estimado se marca y se puede corregir.

## Demo en línea

Hay una demo en GitHub Pages: https://uliiicas.github.io/InstantTabs/ . Muestra la interfaz de práctica (video, tablatura, mástil, bucles, velocidad, metrónomo, edición) con dos ejemplos de `samples/` ya analizados por el motor. Las ediciones se guardan en tu navegador. Analizar enlaces de YouTube o archivos propios, y exportar PDF, MIDI, MusicXML o video, necesita la app local, porque el motor corre en Python en tu equipo.

Si pegas un enlace de YouTube en la demo, se abre en la app de tu Mac (tiene que estar abierta, con el lanzador o `./iniciar.sh`) y empieza a descargarse ahí. En Chrome y Firefox la demo comprueba antes si la app está abierta (Chrome pide permiso de «acceso a la red local» la primera vez). Safari no deja que una página https consulte `http://127.0.0.1`, así que ahí la demo muestra el botón «Abrir en la app de mi Mac» sin poder comprobarlo. El motor solo responde a la demo la pregunta «¿estás abierto?» (`GET /api/health`, origen `https://uliiicas.github.io`); el resto de la API no queda expuesto.

La demo se publica sola con `.github/workflows/pages.yml` en cada cambio de `main`. Para regenerar los ejemplos: `PYTHONPATH=engine python scripts/generar_demo.py`; para construirla a mano: `scripts/construir_pages.sh`.

## Requisitos (macOS)

```bash
brew install ffmpeg node uv     # uv instala Python 3.11 aislado; vale también python@3.11
```

## Arranque

```bash
git clone https://github.com/Uliiicas/InstantTabs && cd InstantTabs
./iniciar.sh
```

La primera vez crea `engine/.venv`, instala las dependencias fijadas (`engine/requirements.lock`), compila la interfaz y abre `http://127.0.0.1:8765`. Después arranca en segundos. El servicio solo escucha en `127.0.0.1`. Los proyectos y medios se guardan en `~/InstantTabs` (se puede cambiar, ver `config.ejemplo.env`).

### Abrir con doble clic (macOS)

Después de la primera vez no hace falta usar la Terminal:

- **Doble clic en `InstantTabs.command`** (en la carpeta del repo). Se abre una ventana de Terminal que trae la última versión de GitHub, arranca el motor y abre el navegador. Si la app ya estaba abierta, solo abre el navegador.
- **Para tenerla en Launchpad, Spotlight o el Dock**, ejecuta una vez `./scripts/crear_app_macos.sh`. Crea `~/Applications/InstantTabs.app` con su icono; arrástrala al Dock y ábrela con un clic. Si mueves la carpeta del repo, vuelve a ejecutar el script.
- **Para cerrarla**, pulsa `Ctrl+C` en la ventana de Terminal o ciérrala.

La actualización automática solo avanza (`git pull --ff-only`) y no toca nada si tienes cambios locales. Si cambiaron las dependencias o la interfaz, las reinstala o recompila sola. Para desactivarla: `INSTANTTABS_SIN_ACTUALIZAR=1`.

`./iniciar.sh --reinstalar` rehace el entorno. El arranque también instala el modo audiovisual (MediaPipe + OpenCV, unos 120 MB, y el modelo de mano de 7,8 MB). Si no hay red o falla, la app funciona solo con audio; `./iniciar.sh --vision` lo reintenta y `INSTANTTABS_SIN_VISION=1` lo omite. `./scripts/instalar_separador.sh` añade el separador de guitarra opcional (Demucs, unos 800 MB con PyTorch).

## Cómo probar tu primer solo

1. Abre la app y pega el enlace de YouTube del solo. Pulsa **Importar enlace**. Si el enlace solo permite reproducción (privado, con cuenta, protegido), la app te lo dice y te deja importar el archivo.
2. Si es un video donde se ve bien el mástil, deja marcada **Mirar el video para saber dónde pisa la mano** (viene marcada; tarda unos minutos más y acierta mucho mejor la cuerda y el traste). En **Preparar análisis** recorta el fragmento del solo («Usar posición» marca el inicio y el fin mientras lo escuchas). Elige **Guitarra sola** o **Con banda** y revisa la afinación (por defecto E2 A2 D3 G3 B3 E4, 24 trastes) y la cejilla. Pulsa **Analizar**: ves el progreso real y puedes cancelar.
3. En la pantalla de práctica, el video está a la izquierda y la frase actual a la derecha («Frase 3 de 15», título, tonalidad y escala probables, técnicas y una indicación). Debajo está el mástil. Mientras suena la frase, el mástil va mostrando la escala estimada con las notas ya tocadas, solo alrededor de la mano.
4. Pulsa **Repetir frase** (o `L`), baja la velocidad a 0,5× y activa el metrónomo con cuenta previa. Cambia a **Síntesis de la tab** (`3`) para oír lo transcrito y compararlo con el original (`1`).
5. Con video, el panel **Modo audiovisual** dice en cuántas notas se vio la mano y cuántas digitaciones cambian respecto a la versión solo de audio. La cuadrícula verde y los círculos rosas sobre el video muestran el mástil y las yemas detectadas: si la cuadrícula no cae sobre los trastes, pulsa **Calibrar mástil a mano (4 puntos)** y luego **Volver a analizar el video**. En **Versiones** puedes comparar con la versión de audio (las digitaciones distintas se marcan en ámbar) y elegir la activa.
6. Si una nota está mal, púlsala y corrige traste, cuerda, altura, tiempo o técnica. Todo se guarda solo y se puede deshacer (`⌘Z`).
7. Exporta el PDF, MIDI, MusicXML (con cuerda y traste) o un video de práctica 1080p.

Para probar sin enlace, usa las muestras originales de `samples/` (por ejemplo `samples/riff_am_video.mp4`).

## Estado de cada función

**Verificada** = probada con una ejecución real (pruebas automáticas o inspección), con su evidencia en `docs/PRUEBAS.md`. **Implementada sin verificar** = el código existe pero no se pudo ejecutar aquí. **Pendiente** = no está hecha.

| Función | Estado | Evidencia o límite |
|---|---|---|
| Importar MP4/MOV/WAV/MP3 (arrastrar o elegir) | Verificada | pytest + Playwright |
| Enlace de YouTube / Instagram (yt-dlp) | Implementada sin verificar | La red del entorno de desarrollo bloquea YouTube. Los errores de red, enlace no válido y «solo reproducción» sí están probados |
| Recorte con reloj original, afinación, cejilla, trastes | Verificada | `test_recorte_conserva_reloj_original`, `test_cejilla_y_fuera_de_rango` |
| Progreso real, cancelación y reintento | Verificada | `test_cancelacion` |
| Transcripción local Basic Pitch (ONNX, CPU) | Verificada | Inferencia real sobre audio nuevo: F1 0,94–1,0 con tolerancias de 50 ms y 50 cents |
| Notas simultáneas, bends, vibrato, slides | Verificada en sintético | El vibrato en la cuerda grave no se detectó (ver limitaciones) |
| Hammer-on / pull-off | Implementada sin verificar | Heurística de ataque débil; sin caso sintético de referencia |
| Tempo, compás, tonalidad, escala, frases | Verificada en sintético | El silencio no inventa frases |
| Cuerda y traste (sonido de cada cuerda + movimiento de la mano) | Verificada con guitarra real limpia y con amplificador y banda simulados | 70–84 % exactos en guitarras que el modelo no conocía (reglas: 38–60 %); ofrece alternativas |
| Caché por contenido, parámetros y versión del modelo | Verificada | `test_cache_por_contenido_y_parametros` |
| Separación de guitarra (Demucs htdemucs_6s) | Implementada sin verificar | Opcional; no se instaló PyTorch aquí |
| Video + frase + tab con cursor + mástil sincronizados | Verificada | Desfase de la interfaz p95 6 ms a 1× y 12 ms a 0,5× |
| Bucle de frase, A–B, velocidad 0,25–1,5× sin cambiar la afinación | Verificada | 10 repeticiones sin salirse del intervalo |
| Metrónomo, cuenta previa, volúmenes, síntesis de la tab | Implementada sin verificar | Se programa con el reloj del medio; no se puede escuchar en un navegador sin cabeza |
| Primer pulso, desplazar un pulso, BPM, compás, desfase en ms | Implementada sin verificar | Funciones puras de edición; sin prueba de navegador dedicada |
| Edición, deshacer/rehacer, autoguardado, reabrir, revincular | Verificada | Playwright + pytest |
| Dividir y unir frases, recalcular una frase conservando las ediciones | Verificada | vitest + pytest |
| Versiones: duplicar, elegir la activa, comparar | Verificada (lógica) | vitest |
| Exportar JSON, PDF, MIDI, MusicXML | Verificada | Archivos generados y releídos |
| Video de práctica 1920×1080, 30 fps, con audio | Verificada | ffprobe sobre la salida |
| Zurdos, pantallas pequeñas, atajos de teclado | Verificada | Playwright |
| Modo audiovisual: detección del mástil, seguimiento de la mano y digitación combinada | Verificada con video sintético | `engine/tests/test_vision.py` y prueba de navegador: mástil dibujado con una mano real fotografiada; 21 de 21 notas visibles en su sitio (solo audio: 5 de 21), también en espejo y sin cejuela visible. Con videos reales, prendido por defecto si está el detector de mástil aprendido (ver «Mirar el video por defecto» en `docs/PRUEBAS.md`) |
| Modo audiovisual: vuelta al audio con la mano oculta, versiones comparables, recalcular frase | Verificada con video sintético | Aviso «Mano no visible entre … s», notas marcadas `audio`, digitaciones del usuario respetadas |
| Modo audiovisual: calibración manual (4 puntos) y video en espejo | Verificada en motor y geometría; clic de calibración sin prueba de navegador | Misma geometría en motor e interfaz (`neck_model.py`, `lib/neck.ts`); prueba con la homografía real |
| Abrir con doble clic (`InstantTabs.command`, `InstantTabs.app` creada con `scripts/crear_app_macos.sh`) | Implementada sin verificar en Mac | La lógica de actualización se probó en Linux con un repo de prueba; la .app abre Terminal y no es un paquete firmado autónomo |

## Modelos y licencias

| Componente | Licencia | Tamaño |
|---|---|---|
| Basic Pitch (Spotify), modelo ICASSP 2022 en ONNX, incluido en el paquete `basic-pitch==0.4.0` | Apache-2.0 | 230 KB de pesos |
| Modelo de notas de InstantTabs (`engine/models/instanttabs_notes.onnx`, predeterminado): Basic Pitch + refinador e3 entrenado con audio sintético propio, GuitarSet (Xi et al. 2018, CC BY 4.0) y Guitar-TECHS (Pedroza et al. 2025, CC BY 4.0) | Apache-2.0 (deriva de Basic Pitch, ver `engine/models/NOTICE`); datos de entrenamiento con crédito CC BY a GuitarSet y Guitar-TECHS | 587 KB |
| Modelo compañero de notas xl1 (`engine/models/instanttabs_notes_companion.onnx`): Basic Pitch + refinador más grande, mismo audio que e3 más mezclas de guitarra principal y acompañamiento armadas con GuitarSet y Guitar-TECHS; corre junto a e3 y suma las notas que encuentra | Apache-2.0 (deriva de Basic Pitch, ver `engine/models/NOTICE`); crédito CC BY a GuitarSet y Guitar-TECHS | 1,2 MB |
| Modelo de posición (`engine/models/instanttabs_position.{onnx,npz}`): cuerda y traste, entrenado con tomas simuladas propias, GuitarSet y Guitar-TECHS | Crédito CC BY 4.0 a GuitarSet y Guitar-TECHS (`engine/models/NOTICE`) | 683 KB |
| Redes que leen el video (`engine/models/{instanttabs_neck,fret_num,hand_neck}.onnx`): mástil, número de cada traste y mano que pisa. Entrenadas con el dataset «guitar» de b101 (Roboflow Universe) y fotos de Open Images V7 | Crédito CC BY a los autores de las fotos, a b101 y a Google; codificador de torchvision, BSD-3 (`engine/models/NOTICE`) | 37 MB |
| onnxruntime (CPU) | MIT | unos 15 MB |
| Demucs `htdemucs_6s` (opcional) | MIT | unos 80 MB de pesos más PyTorch |
| yt-dlp | Unlicense | 3 MB |
| MediaPipe Hand Landmarker (`hand_landmarker.task`, se descarga al instalar) | Apache-2.0 | 7,8 MB |
| MediaPipe + OpenCV contrib (modo audiovisual) | Apache-2.0 | unos 120 MB |
| FFmpeg (del sistema) | LGPL/GPL | — |

El código de InstantTabs se publica bajo licencia MIT (`LICENSE`). Si quieres usar Basic Pitch original, borra o renombra `engine/models/instanttabs_notes.onnx` y su `.json`. La marca, el icono y las muestras son originales.

## Desarrollo y pruebas

```bash
./scripts/probar.sh      # motor (pytest), interfaz (vitest + tsc) y navegador (Playwright)
cd app && npm run dev    # interfaz con recarga en caliente (en :5173, con el motor en :8765)
```

Documentación: [`docs/DECISIONES.md`](docs/DECISIONES.md) (decisiones y registro de sesión), [`docs/CONTRATO.md`](docs/CONTRATO.md) (contrato de eventos y proyecto) y [`docs/PRUEBAS.md`](docs/PRUEBAS.md) (resultados medidos).

## Limitaciones conocidas

- La transcripción se ha medido con audio sintético. En grabaciones reales con distorsión, reverberación o banda, la precisión bajará; todavía no hay una toma real autorizada evaluada.
- El ataque de un slide se detecta cuando la nota llega a su altura, unos 50 ms tarde.
- El vibrato poco profundo en las cuerdas graves puede no detectarse.
- Sin video, la cuerda se infiere del sonido y del movimiento habitual de la mano. Con distorsión o banda acierta menos, y se ofrecen las demás posiciones posibles.
- Modo audiovisual: con el mástil muy de perfil, muy lejos, borroso o con poca luz, los trastes pueden quedar sin número, y ahí se usa solo el audio; si la cámara está fija se puede calibrar a mano. La mano se ve en 2D, así que la cuerda exacta es menos segura que la zona de trastes. En tres videos reales con la tablatura en pantalla acierta la cuerda y el traste exactos en el 99, 95 y 91 % de las notas (`docs/PRUEBAS.md`).
