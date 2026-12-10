"""Propuesta F: RANKING POR PARES (RankNet) sobre los votos de Place Pulse.

La formulacion nativa del dataset: aprende s(img) desde las comparaciones "A mas seguro
que B" (votes.tsv, estudio safety) en vez de binarizar. Backbone congelado + cabeza de
puntaje. Reporta pair_acc / pair_auc (nativas) y metricas binarias comparables.

Uso (headless/SSH):
  python scripts/run_proposal_F_ranknet.py                      # backbone DINO v1
  python scripts/run_proposal_F_ranknet.py --backbone clip
  python scripts/run_proposal_F_ranknet.py --epochs 30 --lr 1e-3
Salida: models/pp2/<backbone>_rank/Qscores/*_ranknet_*.pth + *_metrics.json
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from models.classification import ranking as R

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Propuesta F - RankNet por pares")
    ap.add_argument("--backbone", default="dino", help="dino | clip | dinov2 | cnn ...")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=2048)
    a = ap.parse_args()
    R.run(backbone_name=a.backbone, epochs=a.epochs, lr=a.lr, batch=a.batch)
