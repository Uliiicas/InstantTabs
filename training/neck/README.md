# Detector de mástil

Entrena `engine/models/neck_seg.onnx`, que segmenta diapasón, trastes y cejuela.

Datos: dataset «guitar» v3 de b101 en Roboflow Universe (https://universe.roboflow.com/b101/guitar-g65u6), licencia CC BY 4.0, exportado en formato COCO (segmentación). No se incluye en el repositorio: cada uno lo baja con su cuenta de Roboflow.

```bash
cd training/neck
python prep.py <carpeta_coco_descomprimida> <datos_npz>     # 512×512, máscaras de 3 canales
python train.py <datos_npz> <salida> --epochs 25            # ~1 h 40 min en un Mac M (MPS)
python export.py <salida>/best.pt ../../engine/models/neck_seg.onnx   # requiere onnx y onnxconverter-common
```

Resultado de la versión publicada (25 pasadas, validación): IoU 0,94 diapasón, 0,79 trastes, 0,85 cejuela.

Los aumentos (`train.py: augment`) imitan tomas en vivo: oscurecer, tinte de color, baja resolución, desenfoque de movimiento, compresión JPEG, giro y cambio de escala.

## Segunda etapa: mástiles cortados y primeros planos

La red de la primera etapa (la del Release `modelo-mastil-v1`) no encontraba el mástil en los primeros planos, cuando el borde del cuadro lo corta. `train.py` rellena los bordes con la imagen en espejo y marca ese reflejo como fondo, así que aprendía a desconfiar justo de esos casos. `tune.py` parte de esa red y la afina con otras vistas:

- 5.791 guitarras en 5.664 fotos de Open Images V7 con el mástil ya ubicado y numerado (`../hand/fotos.txt` y `mas_fotos.txt`), recortadas como si la cámara estuviera en otro lado (`cuts.py`): mástil entero, ampliado, cortado por el borde o dado vuelta, con reflejos, poca resolución y tablaturas encima. La etiqueta se dibuja con la geometría; donde la primera red no coincide, o hay una mano, no se corrige nada.
- 2.445 fotos sin guitarra (`sin_guitarra.txt`): teclados, persianas, rejas, escenarios. Sin ellas la red empieza a ver mástiles donde hay rayas parejas.

```bash
cd training/neck
export PYTHONPATH=../../engine:../hand
python tune.py <primera.onnx> <datos> <salida.pt>       # <primera.onnx>: la del Release modelo-mastil-v1
python export.py <salida.pt> ../../engine/models/neck_seg.onnx
```

Las fotos se bajan solas (unos 2,3 GB; CC BY 2.0, de sus autores en Flickr). Se puede cortar y repetir: sigue desde la última pasada guardada. Para probar que todo funciona con pocas fotos: `--epochs 1 --limit 30 --batch 4`.
