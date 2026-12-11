"""Propuesta G: ConvNeXt (CNN moderna) fine-tuning (contraste con VGG16).

Uso:
  python scripts/run_proposal_G_convnext.py                 # fine-tune (def.)
  python scripts/run_proposal_G_convnext.py --mode linear   # features congeladas + cabeza
Salida: models/pp2/convnext/Qscores/convnext_tiny_*_ALL_V3.pth + *_metrics.json
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from models.classification.convnext import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Propuesta G - ConvNeXt")
    ap.add_argument("--mode", choices=["linear", "finetune"], default="finetune")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    a = ap.parse_args()
    run(mode=a.mode, epochs=a.epochs, lr=a.lr)
