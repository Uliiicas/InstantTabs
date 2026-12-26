# Entrenamiento del modelo de notas

Este módulo mejora la detección de notas del motor (Basic Pitch 0.4.0, ONNX)
con un **refinador residual** entrenado por currículo de fácil a difícil. Vive
aparte de `engine/` y produce un archivo ONNX con la misma interfaz que
`nmp.onnx`, más un JSON con los umbrales del decodificador calibrados.

## Cómo funciona

1. `itrain/model.py` parte `nmp.onnx` en dos: el frontal fijo (CQT + apilado
   armónico) y la cabeza (≈16 700 parámetros), que se convierte a PyTorch.
2. `itrain/refiner.py` agrega encima una red chica (≈25 000 parámetros) que
   corrige los logits de *inicio* y *nota*. Su última capa arranca en cero:
   antes de entrenar es exactamente Basic Pitch. Ve ±12 semitonos (para
   separar fundamental, octava y armónicos) y ≈100 ms de contexto.
3. `itrain/synth.py` + `itrain/curriculum.py` generan audio de guitarra con
   referencia exacta (cuerda, traste, inicio, final audible, curva de cents).
   Dos motores de síntesis (Karplus-Strong afinado y aditivo inarmónico),
   cuerpo, amplificador con saturación, reverberación, percusión y ruido.

| Nivel | Contenido |
|---|---|
| 1 | Notas sueltas separadas por silencios |
| 2 | Melodías (escalas, corcheas/semicorcheas) con bends, vibrato, slides, ligados |
| 3 | Dobles cuerdas (quintas, octavas, terceras, sextas) mezcladas con notas sueltas |
| 4 | Acordes de 3 a 6 notas rasgueados (0–45 ms entre cuerdas) o arpegiados |
| 5 | Frases rápidas, melodía sobre notas que siguen sonando |
| 6 | Lo del nivel 5 con distorsión fuerte, reverberación, percusión y ruido |

4. `itrain/train.py` entrena por etapas: en la etapa *k* la mitad del lote
   sale del nivel *k* y la otra mitad de los anteriores; al final, una etapa
   de consolidación con todos los niveles.
5. `itrain/calibrate.py` elige umbral de inicio, umbral de cuadro y duración
   mínima de nota **en validación**; `itrain/evaluate.py` mide **en prueba**.
   Las semillas de entrenamiento, validación y prueba no se solapan.

Métrica: `mir_eval` con inicio ±50 ms y altura ±50 cents (sin exigir final),
igual que `engine/instanttabs/evaluate.py`. Además:

- `recall_notas_simultaneas`: notas que empiezan junto a otra (acordes).
- `cantidad_correcta_grupos`: para cada grupo de notas que empiezan juntas,
  ¿el modelo detectó exactamente esa cantidad? Es la pregunta «¿una nota o
  varias?».

## Datos reales

`itrain/guitarset.py` convierte GuitarSet (CC BY 4.0, 6 intérpretes) con
separación por intérprete: 00–03 entrenamiento, 04 validación, 05 prueba.
No se usan videos de YouTube/Instagram de terceros ni grabaciones privadas.
La guitarra eléctrica (niveles 8 a 11) está más abajo; los solos rápidos con notas
agudas y bends (niveles 13 y 14, CC BY 4.0), en `itrain/solos/README.md`.

## Uso

```bash
python -m itrain.dataset datos --split train --per-level 350
python -m itrain.dataset datos --split val --per-level 25
python -m itrain.dataset datos --split test --per-level 40
python -m itrain.features datos/train datos/feat_train --work datos/work
python -m itrain.features datos/val datos/feat_val --work datos/work
python -m itrain.train datos/feat_train datos/feat_val --work datos/work --out modelos/r1 \
    --arch refiner --steps 400 --final-steps 800 --lr 1e-3
python -m itrain.calibrate datos/val --model modelos/r1/instanttabs_notes.onnx
python -m itrain.evaluate datos/test --model modelos/r1/instanttabs_notes.onnx \
    --onset 0.5 --frame 0.5 --min-note-ms 23
```

Requisitos: `requirements.txt` (CPU alcanza: ≈25 min por entrenamiento en 4 núcleos).

## Resultados (2026-12-20, datos de prueba nunca vistos)

Decodificación igual a la del motor (`notes_from_output` + `gate_notes`).
«Cantidad correcta» = en cada grupo de notas que empiezan juntas, el modelo
detectó exactamente esa cantidad (¿una nota o varias?).

| Configuración | F1 | Precisión | Recall | Cantidad correcta | …en notas simultáneas | Notas inventadas en silencio |
|---|---|---|---|---|---|---|
| App hoy (Basic Pitch, umbrales 0,5/0,3, 58 ms) | 0,833 | 0,816 | 0,851 | 69 % | 48 % | 0,5 / min |
| Basic Pitch con umbrales calibrados | 0,873 | 0,891 | 0,855 | 82 % | 55 % | 0,75 / min |
| **Refinador v4 (currículo 0–6)** | **0,901** | **0,925** | **0,878** | **85 %** | **60 %** | **0 / min** |

Por nivel (F1, app hoy → v4): notas sueltas 0,88 → 1,00 · melodías 0,87 → 0,96 ·
dobles cuerdas 0,88 → 0,96 · acordes 0,83 → 0,92 · frases rápidas 0,81 → 0,87 ·
condiciones difíciles 0,80 → 0,84. Con el sintetizador distinto de los
fixtures del motor: 0,918 → 0,926 (59 notas, muestra chica).

Detalle completo: `resultados/prueba_2026-12-20.json`.

### Qué se aprendió

- Ajustar directamente la cabeza de Basic Pitch (v1, v2) eliminaba los
  fantasmas de octava pero empeoraba las frases rápidas: descartado. El
  refinador residual que arranca en cero funciona mejor.
- El decodificador del motor descartaba toda nota de menos de 58 ms
  (semicorcheas rápidas): calibrar `minNoteMs` da gran parte de la mejora.
- Entrenar con currículo (fácil → difícil) o con todo mezclado dio
  prácticamente lo mismo (F1 0,872 vs 0,874 en validación con v3). Se deja el
  currículo porque no empeora y deja ver qué aprende en cada etapa.
- Sin un nivel de «silencio/ruido» el refinador inventaba notas en silencio:
  el frontal normaliza cada ventana y amplifica el ruido muy bajo.

### Límites (honestos)

- Las cifras de arriba son con audio sintético. La medición con guitarra real
  está en la sección siguiente: v4 casi no mejoraba ahí, y por eso se entrenó gs1.
- La precisión perfecta no existe: con acordes rasgueados, armónicos fuertes,
  distorsión o mezcla con banda, siempre quedan notas dudosas. El 40 % de los
  grupos simultáneos todavía sale con una nota de más o de menos.
- Las notas de menos de ~35 ms, los slides (empiezan en otra altura) y los
  bends sostenidos siguen siendo los errores más comunes.

## Guitarra real: GuitarSet (2026-12-20)

GuitarSet (guitarra acústica, CC BY 4.0) separado por intérprete: 00–03
entrenamiento, 04 validación (umbrales), 05 prueba (nunca visto, 60
grabaciones, 8 715 notas). El audio no se sube al repo.

| Modelo (umbrales) | F1 real | Precisión | Recall | Recall en notas simultáneas | Cantidad correcta |
|---|---|---|---|---|---|
| App hoy: Basic Pitch (0,5/0,3, 58 ms) | 0,782 | 0,771 | 0,792 | 0,748 | 57 % |
| Basic Pitch recalibrado en val. real | 0,819 | 0,819 | 0,819 | 0,752 | 68 % |
| v4, solo sintético (0,6/0,3, 35 ms) | 0,789 | 0,864 | 0,726 | 0,643 | 66 % |
| **gs1: sintético + GuitarSet (0,6/0,3, 35 ms)** | **0,864** | **0,846** | **0,883** | **0,875** | **71 %** |

- v4 aprendido solo con síntesis era conservador con audio real: perdía notas,
  sobre todo dentro de acordes.
- gs1 = mismo refinador y currículo, pero la mitad de cada lote sale de
  GuitarSet de entrenamiento (`--real-frac 0.5`; carpeta `guitarset` = nivel 7).
- En la prueba sintética gs1 queda ≈1 punto debajo de v4 en cada nivel
  (frases rápidas 0,915 → 0,903; condiciones difíciles 0,875 → 0,868).
- Umbrales: en validación real gs1 da casi lo mismo con 0,6/0,5/58 ms (0,789)
  que con 0,6/0,3/35 ms (0,785); se dejan los de 35 ms porque las notas cortas
  de los solos rápidos los necesitan.
- Límites: GuitarSet es acústica limpia, sin distorsión ni banda; las
  grabaciones son de 6 personas en un mismo estudio. Con guitarra eléctrica
  con efectos y mezcla de YouTube el resultado probablemente sea menor.

Uso:

```bash
python -m itrain.guitarset descargas/ datos/
python -m itrain.dataset datos --split train --per-level 250
python -m itrain.dataset datos --split val --per-level 25
python -m itrain.features datos/train datos/feat_train --work datos/work
python -m itrain.features datos/val datos/feat_val --work datos/work
python -m itrain.train datos/feat_train datos/feat_val --work datos/work --out modelos/gs1 \
    --arch refiner --steps 500 --final-steps 1000 --lr 1e-3 --real-frac 0.5
```

Detalle: `resultados/guitarset_2026-12-20.json`.

### Prueba con las muestras del motor (`samples/`, pipeline completo)

Con v4 el motor perdía el E4 que sigue a un bend (t = 6,5 s en `riff_am`). La
causa no era el modelo: su inicio vale 1,00, pero `onset_strength` en
`pipeline.py` busca en ±2 cuadros calculados a 86 fps y el pico angosto de v4
cae 4 cuadros después. Ampliando esa ventana, v4 da en `riff_am` 0,938 (igual
que Basic Pitch hoy) y 1,0 en `frase_em_graves`, sin notas en silencio.

Se agregó al currículo el caso «nota pulsada a la altura a la que llegó un
bend». El modelo entrenado con eso (v5) mejora apenas en validación (F1 0,903
vs 0,891) pero pierde la nota grave del acorde de `riff_am`; por eso el
recomendado sigue siendo v4.

## Guitarra eléctrica y distorsión (2026-12-20, modelo e3)

GuitarSet es solo acústica limpia, y con una toma real en vivo con distorsión
la app fallaba bastante. Se sumaron dos fuentes de **guitarra eléctrica real**
con licencia CC BY 4.0 y una cadena de amplificador simulado:

- **Guitar-TECHS** (Pedroza et al., 2025, zenodo 14963133): eléctrica con señal
  directa (DI) y micrófono frente al amplificador. P1 y P2 (técnicas y escalas)
  para entrenar/validar, separados por pieza; **P3 (fragmentos musicales) solo
  prueba**. Sus etiquetas MIDI vienen de un conversor de pastilla y traen
  «notas» cromáticas de 5–40 ms en slides y bends que no se tocaron: se
  descartan las de menos de 50 ms (`realdata.GT_MIN_DUR`). Armónicos naturales
  y artificiales se excluyen (la nota anotada no es la que suena).
- **EGSet12** (Pedroza et al., DAFx 2024, zenodo 11406378): 12 solos reales por
  amplificador y micrófono. **Solo prueba.**
- `itrain/electric.py`: amplificador aleatorio sin dependencias GPL (booster,
  1–3 etapas de saturación con sobremuestreo, tone stack, caja, chorus,
  delay, reverberación, compresión) y **banda** (batería, bajo y colchón
  armónico, cuyas notas no están en la referencia) para imitar lo que deja
  pasar Demucs. Se aplica a la pastilla hexafónica sumada de GuitarSet y a la
  DI de Guitar-TECHS. La prueba usa la familia `test` (más ganancia y ajustes
  que el entrenamiento no ve).

Niveles nuevos de `features.py`: 8 `gs_elec`, 9 `gtechs_amp`, 10 `gtechs_elec`.
`train.py` acepta `--real-weights`, `--ch` (canales del refinador) e `--init`
(seguir desde un refinador ya entrenado).

| Modelo (umbrales calibrados en validación) | EGSet12 eléctrica real | Guitar-TECHS P3 por amplificador | Guitar-TECHS P3 con distorsión fuerte | GuitarSet 05 con distorsión | GuitarSet 05 acústica |
|---|---|---|---|---|---|
| App original: Basic Pitch | 0,773 | 0,678 | 0,425 | 0,558 | 0,802 |
| gs1 (modelo actual) | 0,796 | 0,795 | 0,506 | 0,660 | 0,872 |
| e2 (48 canales, 70 % audio real) | 0,790 | 0,806 | 0,547 | 0,787 | 0,869 |
| **e3** (e2 + amplificadores nuevos) | **0,794** | **0,788** | **0,564** | **0,802** | **0,878** |
| e3 con umbrales de gs1 (0,6/0,3/35 ms/0,35), **el que usa la app** | 0,780 | 0,803 | 0,554 | 0,781 | 0,876 |

F1 con inicio ±50 ms y altura ±50 cents, decodificador del motor. e3 se eligió
por validación real (F1 0,797 frente a 0,790 de e2 y 0,748 de gs1
recalibrado), no por la prueba. Umbrales de e3: inicio 0,5, cuadro 0,3,
35 ms, confianza 0,5. Detalle: `resultados/electrica_2026-12-20.json`.

- Con distorsión el error baja de 34 % a 20 % (GuitarSet) y de 49 % a 44 %
  (Guitar-TECHS, que tiene muchos acordes distorsionados). e3 es más preciso
  (inventa menos notas: precisión 0,85–0,91) y pierde algunas más.
- En eléctrica limpia queda igual que gs1 (±1 punto).
- Toma real en vivo (Cliffs of Dover, Eric Johnson; guitarra separada con
  Demucs; referencia automática pYIN, que es monofónica y castiga acordes),
  medido en la Mac de Ulises el 2026-12-21: gs1 encuentra el 83 % de las notas
  con precisión 0,61; e3 con sus umbrales 74 % / 0,71; e3 con los umbrales de
  gs1 80 % / 0,67 (F1 ≈ 0,70 → 0,73). Como la prioridad es que salgan las notas
  tocadas, la app usa e3 con los umbrales de gs1.
- Se probó y **se descartó**: filtro de armónicos posterior (quitar notas a una
  octava/12.ª/dos octavas de otra más fuerte; en validación no cambiaba nada,
  el refinador ya los evita) y promediar gs1 con e2 (0,782 < 0,790).
- Lo que más falla todavía: notas repetidas a la misma altura con mucho
  sustain (se funden), acordes con distorsión fuerte y notas ligadas sin
  ataque.

Reproducir (descargas de zenodo, nada de este audio se sube):

```bash
python -m itrain.realdata gtechs descargas/gtechs datos/      # P1_*, P2_*, P3_music .zip
python -m itrain.realdata egset descargas/egset datos/
python -m itrain.realdata gs-pickup descargas/gs datos/        # audio_mono-pickup_mix.zip
python -m itrain.realdata electrify datos/train/gs_pickup datos/train/gs_elec --copies 2 --seed 101
python -m itrain.realdata electrify datos/train/gtechs_di datos/train/gtechs_elec --copies 2 --seed 102
python -m itrain.realdata electrify datos/test/gs_pickup datos/test/gs_dist --family test --p-clean 0 --seed 901
python -m itrain.realdata electrify datos/test/gtechs_di datos/test/gtechs_dist --family test --p-clean 0 --seed 900
# (lo mismo para val con --copies 1; luego mover las carpetas limpias gs_pickup / gtechs_di fuera de train/val/test)
python -m itrain.train datos/feat_train datos/feat_val --work datos/work --out modelos/e2 --arch refiner \
    --ch 48 --steps 500 --final-steps 2000 --lr 1e-3 --real-frac 0.7 --real-weights 7:1,8:1.5,9:1,10:2
# e3: amplificadores nuevos (--seed 201/202) y 3000 pasos más desde e2
python -m itrain.train datos/feat_train datos/feat_val --work datos/work --out modelos/e3 --arch refiner \
    --ch 48 --init modelos/e2/head_etapa_todos_7.pt --steps 0 --final-steps 3000 --lr 9e-4 \
    --real-frac 0.7 --real-weights 7:1,8:1.5,9:1,10:2 --schedule mezcla
```

## Notas que suenan pero no se tocan: delay, looper y armónicos (2026-12-21)

El motor (`engine/instanttabs/repeats.py` y `harmonics.py`) aparta después de
transcribir, con el parámetro `ignoreRepeats` (activo por defecto):

- **Ecos de delay y vueltas de looper.** Candidatos por las notas (misma altura,
  mismo retardo repetido) y **confirmación con el audio**: un eco o un loop copia
  exacta la forma de onda, ruido de la púa incluido. En la banda 1–8 kHz la ventana
  de 50 ms del ataque original y la del eco correlacionan ≈0,7; dos púas distintas
  de la misma nota, ≈0 aunque vayan al mismo ritmo (por eso no se borran riffs
  repetidos a mano). El retardo exacto sale de la autocorrelación del audio.
- **Armónicos** (una cuerda al aire que sale como «varias notas a la vez»):
  regresión logística sobre las notas que empiezan mientras suena otra más grave a
  octava, 12.ª, doble octava… (`itrain/harmonics_fit.py`, ajustada en validación).
  Umbral bajo (0,2) a propósito, para no perder notas tocadas.

El resultado del análisis trae `ignoredNotes` (cada nota apartada con su motivo) y
un aviso en `warnings`.

Pruebas (`itrain/repeats_data.py`, GuitarSet 05 y Guitar-TECHS P3, nunca vistos;
parámetros elegidos en validación con GuitarSet 04 y Guitar-TECHS P1/P2):

| F1 (precisión / recall) | Sin filtro | Con filtro |
|---|---|---|
| GuitarSet + delay | 0,717 (0,64/0,82) | **0,808** (0,82/0,80) |
| Guitar-TECHS + delay | 0,703 (0,72/0,69) | **0,729** (0,79/0,68) |
| GuitarSet + looper | 0,514 (0,39/0,77) | **0,763** (0,78/0,75) |
| Guitar-TECHS + looper | 0,404 (0,31/0,58) | **0,566** (0,59/0,54) |
| GuitarSet sin efectos (control) | 0,880 (0,89/0,87) | 0,882 (0,90/0,86) |
| Guitar-TECHS sin efectos (control) | 0,773 (0,81/0,74) | 0,769 (0,83/0,72) |

- Delay y looper: casi todas las notas inventadas por los ecos desaparecen y se
  pierde ≈1–2 % de notas tocadas (las que caen justo encima de un eco o de la vuelta).
- Armónicos: el filtro sube 1–2 puntos la precisión en tomas sin efectos y casi no
  cambia el F1. El refinador e3 ya evita la mayoría; los que quedan se parecen
  mucho a octavas tocadas de verdad.
- Límites: un delay analógico (retardo que fluctúa) o modulado copia peor la forma
  de onda y se detecta menos; un looper con la frase muy tapada por lo tocado encima
  deja algunas copias.

Detalle: `resultados/repeticiones_2026-12-21.json`.

## Cuerda y traste (2026-12-23)

`itrain/position.py` entrena el modelo de `engine/instanttabs/position.py` y
`itrain/position_synth.py` genera las tomas simuladas (cuerdas rígidas con B conocido,
amplificadores y mezcla con banda). Todo en CPU; el entrenamiento tarda unos 15 minutos.

```bash
cd training
python -m itrain.position prepare descargas/ datos/posicion
python -m itrain.position synth datos/posicion --count 2400
python -m itrain.position train datos/posicion modelos/posicion --steps 6000 --epochs 8
python -m itrain.position evaluate datos/posicion modelos/posicion
```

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

Límites de estas cifras en `docs/PRUEBAS.md`.

## Modelo grande y guitarra principal (2026-12-22, en curso)

- `realdata.py lead`: mezcla un «solo» de GuitarSet (o una DI de Guitar-TECHS)
  con el «comp» de la misma pieza (−2 a −12 dB, otro amplificador) y a veces la
  banda. La referencia es **solo la guitarra principal**, que puede tocar dobles
  cuerdas o acordes. Nivel 11 (`lead_mix`). Con e3, en la prueba de estas mezclas
  sale F1 0,49 (precisión 0,37): transcribe el acompañamiento.
- `refiner.RefinerXL` (`--arch refiner_xl`): ≈230 000 parámetros (e3: 79 000),
  contexto de ±0,5 s y ±2 octavas.
- `train.py --device auto` usa la GPU de la Mac (MPS) o CUDA si hay, `--batch`
  cambia el lote y cada 2000 pasos guarda `head_parcial.pt`.
- `entrenar_mac.sh`: descarga, arma los datos, entrena, calibra y compara con e3
  en una Mac con Apple Silicon (≈45 GB libres).
