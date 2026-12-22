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
