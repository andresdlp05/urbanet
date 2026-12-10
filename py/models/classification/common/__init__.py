"""Benchmark de arquitecturas para clasificacion binaria de seguridad (Place Pulse).

Aditivo: NO toca el pipeline DINO/CNN/GNN existente ni sus resultados. Reutiliza el
MISMO split y las MISMAS etiquetas binarias que DINO (via utils.dino_data) para que las
metricas sean comparables entre modelos.

Propuestas (ver docs/BENCHMARK.md):
  A  CLIP (ViT-B/16)         -> features congeladas + cabeza lineal
  B  DINOv2 (ViT-B/14 reg)   -> fine-tuning / cabeza lineal
  C  Swin Transformer v2-B   -> fine-tuning
  D  SSL street view (SimCLR)-> pre-entrena backbone propio + cabeza lineal
  E  VLM zero-shot           -> LLaVA/Qwen-VL sin entrenamiento
"""
