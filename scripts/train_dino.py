"""
Entrena las cabezas DINO (CLI). Uso:
  python scripts/train_dino.py A        # Caso A (congelado) v1 y v2
  python scripts/train_dino.py A B      # + Caso B (fine-tuning, GPU)
La logica vive en py/dino_run.py (misma que usan los notebooks).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")   # headless/SSH: sin pantalla, no abre ventanas
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from dino_run import train

casos = [a for a in sys.argv[1:] if a in ("A", "B")] or ["A"]
train(casos)
