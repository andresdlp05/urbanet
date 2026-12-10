"""Propuesta A (variante kNN): CLIP congelado + k-vecinos, SIN entrenamiento.

Uso (headless/SSH):
  python scripts/run_proposal_A_knn.py                 # CLIP + kNN(k=20)
  python scripts/run_proposal_A_knn.py --k 50
  python scripts/run_proposal_A_knn.py --backbone dinov2 --k 20
Salida: models/pp2/<backbone>_knn/Qscores/*_metrics.json
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from models.classification.knn import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Propuesta A - CLIP + kNN (sin entrenar)")
    ap.add_argument("--backbone", default="clip", help="clip | dinov2 | dino | cnn ...")
    ap.add_argument("--k", type=int, default=20)
    a = ap.parse_args()
    run(backbone_name=a.backbone, k=a.k)
