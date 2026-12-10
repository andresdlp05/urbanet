"""Entrena el GNN (CuiLou, 2 clases) por CLI, apto para SSH/headless.

Igual que train_cnn.py: no reescribe la logica (para NO alterar resultados), solo
ejecuta el notebook de principio a fin con nbconvert en modo headless (MPLBACKEND=Agg)
y deja una copia ejecutada en runs/. Los pesos .pth salen donde los ponga el notebook.

Uso:
  python scripts/train_gnn.py
  python scripts/train_gnn.py --notebook notebooks/Models/GNN_CuiLou_ALL_2clases.ipynb
  python scripts/train_gnn.py --timeout 0
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DEFAULT_NB = "notebooks/Models/GNN_CuiLou_ALL_2clases.ipynb"


def ejecutar_notebook(nb_rel: str, timeout: int) -> int:
    nb = (RAIZ / nb_rel).resolve()
    if not nb.exists():
        sys.exit(f"No existe el notebook: {nb}")

    env = dict(os.environ)
    env.setdefault("MPLBACKEND", "Agg")

    runs = RAIZ / "runs"
    runs.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    salida = f"{nb.stem}_{stamp}.ipynb"

    cmd = [
        sys.executable, "-m", "jupyter", "nbconvert",
        "--to", "notebook", "--execute",
        f"--ExecutePreprocessor.timeout={timeout}",
        "--output", salida,
        "--output-dir", str(runs),
        str(nb),
    ]
    print(f"Ejecutando {nb_rel}")
    print(f"  backend grafico : {env['MPLBACKEND']}")
    print(f"  copia ejecutada : runs/{salida}")
    print(f"  (los pesos/CSV se guardan donde los ponga el notebook)\n")
    return subprocess.call(cmd, cwd=str(RAIZ), env=env)


def main() -> int:
    ap = argparse.ArgumentParser(description="Entrena el GNN ejecutando su notebook (headless).")
    ap.add_argument("--notebook", default=DEFAULT_NB, help=f"Ruta del notebook (def: {DEFAULT_NB})")
    ap.add_argument("--timeout", type=int, default=0,
                    help="Segundos por celda (0 = sin limite; def: 0)")
    args = ap.parse_args()
    return ejecutar_notebook(args.notebook, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
