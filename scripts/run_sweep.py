"""Busqueda de hiperparametros (grid) para cualquier modelo del marco homologado.

Prueba combinaciones de mode/lr/epochs/batch y elige la optima por la metrica elegida
(default roc_auc). Cada trial usa el motor comun (historial + early stopping).

Uso (headless/SSH, GPU recomendado):
  python scripts/run_sweep.py --backbone clip --lrs 1e-3 1e-4 --epochs 15 30
  python scripts/run_sweep.py --backbone dinov2 --modes linear finetune --lrs 1e-4 1e-5
  python scripts/run_sweep.py --backbone cnn --batches 32 64 --monitor f1
Salida: outputs/benchmark/sweeps/<backbone>_sweep.csv (trials ordenados por la metrica).
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from models.classification.common import sweep as S

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Grid de hiperparametros (marco homologado)")
    ap.add_argument("--backbone", required=True,
                    help="cnn | dino | clip | dinov2 | swin | ssl")
    ap.add_argument("--modes", nargs="*", default=["linear"], choices=["linear", "finetune"])
    ap.add_argument("--lrs", nargs="*", type=float, default=[1e-3])
    ap.add_argument("--epochs", nargs="*", type=int, default=[None],
                    help="lista de epocas (ej. 15 30); None = default del .env")
    ap.add_argument("--batches", nargs="*", type=int, default=[None])
    ap.add_argument("--monitor", default="roc_auc",
                    help="metrica a optimizar: roc_auc | f1 | accuracy | pr_auc")
    ap.add_argument("--patience", type=int, default=5)
    a = ap.parse_args()

    S.run(a.backbone, modes=tuple(a.modes), lrs=tuple(a.lrs),
          epochs_list=tuple(a.epochs), batches=tuple(a.batches),
          monitor=a.monitor, patience=a.patience)
