"""Solos rápidos de guitarra eléctrica para entrenar el modelo de notas (niveles 13 y 14).

- **Nivel 13, ``sg_frases``**: frases armadas con notas sueltas reales (Gibson SG de EG-IPT, Stratocaster de
  EGFxSet) y pasadas por amplificador. Las notas son exactas porque la frase se arma. Una parte repite los tiempos,
  la fuerza, los bends y los vibratos de personas que tocan; el resto cubre lo que casi no hay en los otros
  datos: púa alternada con notas repetidas, corridas ligadas y bends en los trastes 12 a 22.
- **Nivel 14, ``impro_rapida``**: improvisaciones reales de guitarristas con amplificador (RITMO, Universidad de
  Oslo), como se tocaron y aceleradas sin cambiar la altura. Las notas salen de un anotador independiente
  (``pitch.py``) contrastado con los modelos de la app; los tramos donde no coinciden van en ``ignore`` y no se
  entrenan.

Fuentes, todas CC BY 4.0 (el audio se baja de Zenodo y no se sube al repo; ver ``training/README.md``):
zenodo 25633684, 15205644, 7044411 y 19789500. Punto de entrada: ``python -m itrain.solos.build --help``.
"""
