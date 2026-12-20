"""Entrenamiento y evaluación del modelo de notas de InstantTabs.

Módulo separado del motor (``engine/``): genera datos con referencia conocida,
ajusta la red de Basic Pitch por currículo y exporta un ONNX con la misma
interfaz que ``nmp.onnx`` para que el motor lo use sin cambios de código.
"""
