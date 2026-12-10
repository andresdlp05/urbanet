"""Propuesta B: DINOv2 (ViT-B/14 con registers) fine-tuning / cabeza lineal.

Es tu mejor familia; aqui se sube de ViT-S a ViT-B. Uso:
  python scripts/run_proposal_B_dinov2.py                  # fine-tune (def.)
  python scripts/run_proposal_B_dinov2.py --mode linear    # solo cabeza lineal
Salida: models/pp2/dinov2_bench/Qscores/dinov2_vitb14_reg_*_ALL_V3.pth + *_metrics.json
(se guarda en 'dinov2_bench' para NO mezclarse con tus checkpoints DINO existentes)
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from models.classification.dinov2 import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Propuesta B - DINOv2 ViT-B/14")
    ap.add_argument("--mode", choices=["linear", "finetune"], default="finetune")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    a = ap.parse_args()
    run(mode=a.mode, epochs=a.epochs, lr=a.lr)
