# Red de la mano que pisa

Entrena `engine/models/hand_neck.onnx`, que ubica los 21 puntos de la mano sobre el mástil ya enderezado (ver `engine/instanttabs/hand_net.py`). Hace falta el modelo de MediaPipe (`engine/models/hand_landmarker.task`).

Datos: `fotos.txt` lista 5.240 guitarras de fotos de Open Images V7 (CC BY 2.0, de sus autores en Flickr) y dónde está el mástil en cada una; 406 no tienen una mano encima, revisadas a ojo. Las fotos no están en el repositorio: `labels.py` las baja (unos 1,6 GB).

```bash
cd training/hand
export PYTHONPATH=../../engine
python labels.py fotos.txt <datos>                          # fotos, mástil y marcas de MediaPipe
python train.py <datos> <datos>/vuelta1.pt --epochs 30
python export.py <datos>/vuelta1.pt <datos>/vuelta1.onnx
python labels.py fotos.txt <datos> --net <datos>/vuelta1.onnx   # la red revisa y completa las marcas
python train.py <datos> <datos>/vuelta2.pt --epochs 26 --start <datos>/vuelta1.pt
python export.py <datos>/vuelta2.pt ../../engine/models/hand_neck.onnx
```

Los dos primeros pasos se pueden cortar y repetir: `labels.py` guarda cada foto apenas la termina y `train.py` guarda cada época en `<salida>.resume`. Para probar que todo funciona con pocas fotos: `labels.py … --limit 60` y `train.py … --epochs 1 --batch 8`.

Los aumentos (`views.py`) imitan cuadros de video: mástil algo corrido, cuadro cortado por cualquiera de los bordes, luz de escenario, desenfoque de movimiento, poca resolución, compresión, soportes delante de la mano y tablaturas en pantalla.

Los exámenes (yemas, y cuerda y traste) y sus resultados están en `docs/PRUEBAS.md`.
