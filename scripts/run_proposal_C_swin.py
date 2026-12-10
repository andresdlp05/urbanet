"""Propuesta C: Swin Transformer v2-B fine-tuning (reemplazo directo de VGG16).

Uso:
  python scripts/run_proposal_C_swin.py                 # fine-tune (def.)
  python scripts/run_proposal_C_swin.py --mode linear   # features congeladas + cabeza
Salida: models/pp2/swin/Qscores/swin_v2_b_*_ALL_V3.pth + *_metrics.json
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from models.classification.swin import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Propuesta C - Swin v2-B")
    ap.add_argument("--mode", choices=["linear", "finetune"], default="finetune")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    a = ap.parse_args()
    run(mode=a.mode, epochs=a.epochs, lr=a.lr)
