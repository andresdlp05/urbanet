"""Entrena la CNN (VGG16-GAP) por CLI, apto para SSH/headless.

La logica de entrenamiento vive en el notebook (no se reescribe, para NO alterar
resultados): este script simplemente lo ejecuta de principio a fin con nbconvert,
en modo headless (MPLBACKEND=Agg) y guardando una copia ejecutada en runs/.
Los pesos .pth y CSVs se escriben donde los deje el propio notebook (MODEL_PATH/DATA_PATH).

Uso:
  python scripts/train_cnn.py                         # notebook por defecto (ALL_V3)
  python scripts/train_cnn.py --notebook notebooks/Models/Convolutional_Networks_V2.ipynb
  python scripts/train_cnn.py --timeout 0             # sin limite de tiempo por celda
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DEFAULT_NB = "notebooks/Models/Convolutional_Networks_ALL_V3.ipynb"


def ejecutar_notebook(nb_rel: str, timeout: int) -> int:
    nb = (RAIZ / nb_rel).resolve()
    if not nb.exists():
        sys.exit(f"No existe el notebook: {nb}")

    # Headless: sin pantalla, matplotlib no intenta abrir ventanas.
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
    # cwd = raiz del repo para que 'from py.config import Config' resuelva.
    return subprocess.call(cmd, cwd=str(RAIZ), env=env)


def main() -> int:
    ap = argparse.ArgumentParser(description="Entrena la CNN ejecutando su notebook (headless).")
    ap.add_argument("--notebook", default=DEFAULT_NB, help=f"Ruta del notebook (def: {DEFAULT_NB})")
    ap.add_argument("--timeout", type=int, default=0,
                    help="Segundos por celda (0 = sin limite; def: 0)")
    args = ap.parse_args()
    return ejecutar_notebook(args.notebook, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
