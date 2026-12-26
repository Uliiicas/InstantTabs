# Solos rápidos de guitarra eléctrica (niveles 13 y 14)

Material para que el modelo de notas aprenda lo que hoy lee peor: frases rápidas, notas repetidas a púa, trastes altos
con distorsión y bends agudos (pedido de Ulises, 2026-12-26). Casi no había de eso: de los 120 solos de GuitarSet para
entrenar, uno llega a 10 notas por segundo, y apenas el 2 % de las notas está en MIDI 73 (traste 9 de la primera) o más.

| Nivel | Carpeta | Qué es | Minutos | Notas | A 9 por segundo o más | MIDI 73 o más | Con bend |
|---|---|---|---|---|---|---|---|
| 13 | `sg_frases` | Frases **armadas** con notas sueltas reales de una Gibson SG y una Stratocaster | 280 | 123.431 | 182 min | 57.193 | 4.098 |
| 14 | `impro_rapida` | Improvisaciones **reales** por amplificador: como se tocaron (89 min) y **aceleradas** ×1,15 a ×1,8 (84 min) | 173 (se entrenan 112) | 27.264 | 83 min | 3.219 | 607 |

Para validar quedan aparte otros 33 minutos: 4 guitarristas que no están en el entrenamiento, 1 de cada 8 notas de
la SG y una pastilla de la Stratocaster.

## Uso

```bash
cd training
python -m itrain.solos.build bajar DESCARGAS                              # 2,8 GB; 10 min; retomable
python -m itrain.solos.build armar DESCARGAS DATOS --horas 4.5 --procesos 4   # 1,3 GB; 5 min en 4 núcleos
python -m itrain.solos.build resumen DATOS
python -m itrain.features DATOS/train DATOS/feat_train --work DATOS/work --hop 2.0 --levels 13,14   # 10 GB
python -m itrain.features DATOS/val DATOS/feat_val --work DATOS/work --hop 2.0 --levels 13,14       # 0,7 GB
python -m itrain.train … --real-weights 7:1,8:1.5,9:1,10:2,13:3,14:1.5 --maestro e3.onnx --destilar 0.5
```

Mismo número de clip, mismo audio: borrar `DATOS` y volver a armarlo da lo mismo. Con más `--horas` salen frases nuevas
del nivel 13; el 14 siempre es el mismo. El audio queda en la máquina: no se sube al repositorio.

## Cómo está hecho

**Nivel 13.** Cada nota es una grabación real de esa cuerda y ese traste. La púa corta la nota anterior de la cuerda,
los ligados y deslizados usan la transición grabada, y los bends y vibratos estiran la nota real. Como la frase se
arma, se sabe exactamente qué suena y cuándo. Qué se toca (`phrases.py`):

- 40 % `replica`: los tiempos, la fuerza, los ligados, los bends y los vibratos de un tramo real de Oslo, más rápido y
  más arriba en el mástil;
- 17 % `picked` (púa alternada con notas repetidas), 16 % `runs` (tres notas por cuerda, ligadas o no), 16 %
  `high_bends` (½, 1 y 1½ tono en los trastes 12 a 22, con y sin soltar) y 11 % `bebop` (semicorcheas de jazz).

El sonido (`amp.py`) es un amplificador simulado con caja, micrófonos y sala medidos en grabaciones reales y las curvas
de 64 sonidos de EGDB-PG: 14 % limpio, 26 % crunch, 42 % solista, 18 % muy saturado. Además, según el clip: tono cerrado,
eco, reverberación, chorus, cuerdas mal apagadas y restos de una banda, como deja Demucs.

**Nivel 14.** 494 tramos de 12 s de 28 guitarristas. Más de la mitad de las guitarras está entre 20 y 45 cents alta, así
que cada toma se reafina antes de anotarla y de usarla. Las grabaciones no traen notas: las escribe un anotador propio
(`pitch.py`: autocorrelación, camino más probable y corte por ataque o cambio de altura) y se contrastan con el modelo de
la app. Donde los dos no coinciden, el tramo va en `ignore` y no se entrena: es el 36 % del tiempo. Se eligen los tramos
con más notas seguras, con premio a las rápidas y agudas (`passages.py`). Al acelerar (`stretch.py`) cada ataque queda
entero y ningún par de notas se junta a menos de 58 ms (17 por segundo); a veces también sube la altura, como una cinta.

## Cómo se comprobó

- Tiempos: el anotador relee los clips terminados y cae a 3–7 ms de las etiquetas (él mismo marca 4 ms tarde).
- Notas del nivel 14: con la misma regla, en 15 solos de GuitarSet con notas anotadas (limpios y por amplificador) el
  93 % de las que quedan son exactas; entre las que faltan, el 8 % cae fuera de los tramos tapados.
- `tests/test_solos.py` arma todo con un banco de mentira, sin red.

Cuánto lee hoy la app (e3 + xl1, 2026-12-26) en una muestra de este material, con el ataque a ±50 ms:

| | Notas | Acierto | Precisión | Notas a menos de 110 ms de otra | Repetidas a púa | MIDI 73–79 | MIDI 80 o más |
|---|---|---|---|---|---|---|---|
| **Armadas** | 11.710 | 0,79 | 0,87 | 0,76 | 0,55 | 0,80 | 0,78 |
| … púa alternada (`picked`) | 2.255 | 0,62 | 0,99 | 0,62 | 0,51 | 0,62 | 0,51 |
| … corridas (`runs`) | 2.781 | 0,74 | 0,87 | 0,73 | – | 0,74 | 0,66 |
| … tramos reales imitados (`replica`) | 3.835 | 0,83 | 0,87 | 0,78 | 0,61 | 0,85 | 0,78 |
| … bends agudos (`high_bends`) | 1.456 | 0,90 | 0,75 | 0,90 | 0,73 | 0,91 | 0,90 |
| … jazz (`bebop`) | 1.383 | 0,93 | 0,89 | 0,92 | – | 0,93 | 0,88 |
| **Reales**, como se tocaron | 1.222 | 0,87 | 0,86 | 0,65 | – | 0,85 | – |
| **Reales**, aceleradas | 1.453 | 0,79 | 0,84 | 0,71 | 0,59 | 0,88 | – |

En las reales solo cuentan las notas seguras, así que ahí el acierto sale más alto de lo que es.

### Ensayo corto: ¿enseña?

e3 afinado apenas 700 pasos de 16 ventanas (15 min en 4 núcleos) con un tercio del nivel 13, la mitad del 14 y GuitarSet,
sin y con maestro (`--maestro` e3 `--destilar 0.5`). Acierto / precisión en validación, con los umbrales de la app y sin
xl1; «rápidas» es el acierto en las notas a menos de 110 ms de otra:

| Validación | Notas | e3, el de hoy | Afinado | Afinado con maestro |
|---|---|---|---|---|
| Armadas | 3.409 | 0,743 / 0,920; rápidas 0,722 | 0,954 / 0,923; rápidas 0,952 | 0,938 / 0,929; rápidas 0,934 |
| Oslo, 4 guitarristas que no escuchó | 2.001 | 0,656 / 0,844; rápidas 0,521 | 0,742 / 0,825; rápidas 0,646 | 0,726 / 0,840; rápidas 0,625 |
| GuitarSet 04, limpia | 1.247 | 0,865 / 0,851; rápidas 0,712 | 0,878 / 0,829; rápidas 0,743 | 0,875 / 0,839; rápidas 0,728 |
| GuitarSet 04, amplificador simulado | 1.247 | 0,800 / 0,777; rápidas 0,610 | 0,844 / 0,749; rápidas 0,666 | 0,836 / 0,761; rápidas 0,650 |

- Enseña lo suyo sin olvidar lo anterior, y **conviene el maestro**: conserva casi toda la mejora y pierde la mitad de
  precisión que sin él. Subiendo el umbral de inicio (a 0,7–0,8 según el material) se vuelve a la precisión de hoy: en
  Oslo las rápidas quedan en 0,608 y en GuitarSet limpia el acierto baja 1 punto.
- Hay que volver a decidir si xl1 acompaña: junto al modelo afinado baja el acierto **y** la precisión en lo rápido (Oslo,
  0,726 / 0,840 solo y 0,714 / 0,806 con xl1).
- En Oslo la referencia es el anotador automático, con lo dudoso incluido: parte de la mejora puede ser aprender sus
  costumbres. Y las repetidas a púa pasan de 0,50 a 0,93 en las armadas, pero en tomas reales apenas de 0,54 a 0,56.
  Lo que vale es el examen con los videos de Ulises.

Todos los números: `training/resultados/solos_rapidos_2026-12-26.json`.

## Límites

- El nivel 13 suena real nota por nota, pero la frase no la tocó nadie: falta el ruido de los dedos al cambiar de
  posición y la relación entre notas de una toma de verdad. Para eso está el nivel 14.
- Son dos guitarras (humbucker y pastilla simple); no hay palm mute, tapping ni armónicos.
- En el nivel 14 se tapa justo lo más difícil (donde la app y el anotador no coinciden), y casi no quedan bends agudos:
  esos los aporta el 13.
- Con un modelo ya afinado se puede recuperar parte de eso: correr `passages.py` de nuevo con él como segunda opinión
  (`INSTANTTABS_NOTES_MODEL`). De las notas dudosas de validación, la app encuentra 10 de cada 100 y el del ensayo, 25.
- Los tres videos de examen de Ulises y Cliffs of Dover en vivo no se usaron para nada acá.

## Fuentes y créditos

Las cuatro son CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Si se publican pesos entrenados con esto, estos
créditos tienen que ir en `engine/models/NOTICE`.

| Fuente | Qué se usa | Qué hay acá derivado de ella |
|---|---|---|
| C. Erdem, Q. Lan, A. R. Jensenius, *Multimodal Electric Guitar Performance Data*, RITMO, Universidad de Oslo, https://doi.org/10.5281/zenodo.25633684 | 54 improvisaciones de 28 guitarristas | `datos/improvisaciones.json.gz`: notas, curvas de altura y tramos dudosos calculados por nosotros |
| M. Fiorini, N. Brochec, J. Borg, R. Pasini, *EG-IPT Dataset* (2025), https://doi.org/10.5281/zenodo.15205644 | 3.536 notas sueltas y ligados de una Gibson SG | `datos/banco.json.gz`: qué archivo es cada nota y dónde empieza; `datos/respuestas.npz`: respuesta de la caja, los micrófonos y la sala |
| H. Pedroza, G. Meza, I. R. Roman, *EGFxSet* (2022), https://doi.org/10.5281/zenodo.7044411 | 688 notas limpias de una Stratocaster | `datos/banco.json.gz` |
| Y.-H. Chen, *EGDB-PG* (2025), https://doi.org/10.5281/zenodo.19789500 | Nada de audio | `datos/respuestas.npz`: curva de frecuencias de 64 sonidos, sacada de comparar la señal directa con la procesada |

Se dejaron afuera por la licencia: IDMT-SMT-Guitar y sus frases de jazz (no permiten obras derivadas), GAPS y H2H (no
comercial) y las transcripciones de François Leduc (solo investigación).
