"""
Genera mapas DINO + metricas vs mirada (CLI). Uso:
  python scripts/explain_dino.py            # todas las imagenes de Rio
  python scripts/explain_dino.py 0 1 39     # solo esas
La logica vive en py/dino_run.py (misma que usan los notebooks).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")   # headless/SSH: sin pantalla, no abre ventanas
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from dino_run import explain

explain(sys.argv[1:] or None)
