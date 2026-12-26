# Detector de mástil

Entrena `engine/models/instanttabs_neck.onnx`, que segmenta diapasón, trastes y cejuela.

Datos: dataset «guitar» v3 de b101 en Roboflow Universe (https://universe.roboflow.com/b101/guitar-g65u6), licencia CC BY 4.0, exportado en formato COCO (segmentación). No se incluye en el repositorio: cada uno lo baja con su cuenta de Roboflow.

```bash
cd training/neck
python prep.py <carpeta_coco_descomprimida> <datos_npz>     # 512×512, máscaras de 3 canales
python train.py <datos_npz> <salida> --epochs 25            # ~1 h 40 min en un Mac M (MPS)
python export.py <salida>/best.pt ../../engine/models/instanttabs_neck.onnx   # requiere onnx y onnxconverter-common
```

Resultado de la primera etapa (25 pasadas, validación): IoU 0,94 diapasón, 0,79 trastes, 0,85 cejuela.

Los aumentos (`train.py: augment`) imitan tomas en vivo: oscurecer, tinte de color, baja resolución, desenfoque de movimiento, compresión JPEG, giro y cambio de escala.

## Segunda etapa: mástiles cortados y primeros planos

La red de la primera etapa (la del Release `modelo-mastil-v1`) no encontraba el mástil en los primeros planos, cuando el borde del cuadro lo corta. `train.py` rellena los bordes con la imagen en espejo y marca ese reflejo como fondo, así que aprendía a desconfiar justo de esos casos. `tune.py` parte de esa red y la afina con otras vistas:

- 5.791 guitarras en 5.664 fotos de Open Images V7 con el mástil ya ubicado y numerado (`../hand/fotos.txt` y `mas_fotos.txt`), recortadas como si la cámara estuviera en otro lado (`cuts.py`): mástil entero, ampliado, cortado por el borde o dado vuelta, con reflejos, poca resolución y tablaturas encima. La etiqueta se dibuja con la geometría; donde la primera red no coincide, o hay una mano, no se corrige nada.
- 4.649 fotos sin guitarra (`sin_guitarra.txt`): teclados, persianas, rejas, escenarios, otros instrumentos, gente. Sin ellas la red empieza a ver mástiles donde hay rayas parejas.

```bash
cd training/neck
export PYTHONPATH=../../engine:../hand
python tune.py <primera.onnx> <datos> vuelta1.pt                # <primera.onnx>: la del Release modelo-mastil-v1
python export.py vuelta1.pt vuelta1.onnx
python mistakes.py vuelta1.onnx <datos> errores.json            # en qué vistas inventa un mástil
python tune.py <primera.onnx> <datos> vuelta2.pt --after vuelta1.pt --mistakes errores.json --epochs 3 --lr 1e-4
python export.py vuelta2.pt ../../engine/models/instanttabs_neck.onnx
```

La segunda vuelta no es un detalle. La primera encuentra muchos más mástiles, pero también los inventa, chicos: en 708 fotos sin guitarra que no entraron en el entrenamiento, el motor veía uno con cinco trastes o más en el 21 % (con la red publicada, 3 %). Una marca chica casi no pesa en el error promedio del cuadro, así que ahora se castiga aparte, y `mistakes.py` busca las vistas del motor en las que pasa para volver a mostrarlas. Después de esa vuelta queda en 2,3 %, y en 1,1 % porque el motor descarta los mástiles demasiado chicos para leer una mano (`neck_learned.MIN_NECK`).

Las fotos se bajan solas (unos 2,9 GB; CC BY 2.0, de sus autores en Flickr). Se puede cortar y repetir: sigue desde la última pasada guardada. Para probar que todo funciona con pocas fotos: `--epochs 1 --limit 30 --batch 4`.
