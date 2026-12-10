"""Propuesta A: CLIP (ViT-B/16) congelado + cabeza lineal (clasificacion seguro/inseguro).

Uso (SSH/headless):
  python scripts/run_proposal_A_clip.py                 # cabeza lineal (recomendado)
  python scripts/run_proposal_A_clip.py --mode finetune # fine-tune del backbone
  python scripts/run_proposal_A_clip.py --epochs 30 --lr 1e-3
Salida: models/pp2/clip/Qscores/clip_vitb16_*_ALL_V3.pth + *_metrics.json
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from models.classification.clip import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Propuesta A - CLIP ViT-B/16")
    ap.add_argument("--mode", choices=["linear", "finetune"], default="linear")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    a = ap.parse_args()
    run(mode=a.mode, epochs=a.epochs, lr=a.lr)
