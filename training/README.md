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

- **Todo esto es audio sintético.** La mejora en guitarra real no está medida
  hasta evaluar con GuitarSet (intérprete 05, nunca visto). Puede ser menor.
- La precisión perfecta no existe: con acordes rasgueados, armónicos fuertes,
  distorsión o mezcla con banda, siempre quedan notas dudosas. El 40 % de los
  grupos simultáneos todavía sale con una nota de más o de menos.
- Las notas de menos de ~35 ms, los slides (empiezan en otra altura) y los
  bends sostenidos siguen siendo los errores más comunes.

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
