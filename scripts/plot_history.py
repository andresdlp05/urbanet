"""Grafica las curvas de entrenamiento por epoca (historial guardado por common.train).

Lee los <modelo>_history.csv bajo models/pp2/**/Qscores y dibuja, por cada metrica,
una curva metrica-vs-epoca (una linea por modelo) para ver convergencia / overfitting
y comparar arquitecturas. Headless (MPLBACKEND=Agg) -> guarda PNG, no abre ventanas.

Uso (headless/SSH):
  python scripts/plot_history.py                                   # todos los history.csv
  python scripts/plot_history.py --metrics roc_auc f1 accuracy
  python scripts/plot_history.py --models clip dinov2 cnn          # filtra por nombre
Salida: outputs/benchmark/plots/<metrica>.png  (+ loss.png)
"""
import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

import config_dino as C   # noqa: E402


def _leer_historiales(filtro):
    raiz = C.MODEL_PATH / "pp2"
    datos = {}            # nombre_modelo -> {col: [valores]}
    for f in sorted(raiz.rglob("*_history.csv")):
        nombre = f.stem.replace("_history", "")
        if filtro and not any(m.lower() in nombre.lower() for m in filtro):
            continue
        with f.open() as fh:
            filas = list(csv.DictReader(fh))
        if not filas:
            continue
        cols = filas[0].keys()
        serie = {c: [] for c in cols}
        for r in filas:
            for c in cols:
                try:
                    serie[c].append(float(r[c]))
                except (ValueError, TypeError):
                    serie[c].append(None)
        datos[nombre] = serie
    return datos


def main():
    ap = argparse.ArgumentParser(description="Curvas de entrenamiento por epoca")
    ap.add_argument("--metrics", nargs="*",
                    default=["train_loss", "accuracy", "f1", "roc_auc", "pr_auc"],
                    help="metricas a graficar (columnas del history.csv)")
    ap.add_argument("--models", nargs="*", default=None, help="filtra por nombre de modelo")
    a = ap.parse_args()

    datos = _leer_historiales(a.models)
    if not datos:
        sys.exit("No encontre ningun *_history.csv (entrena primero con el marco homologado).")

    import matplotlib.pyplot as plt
    out_dir = C._ROOT / "outputs" / "benchmark" / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Modelos con historial: {list(datos)}")

    for met in a.metrics:
        hay = False
        plt.figure(figsize=(8, 5))
        for nombre, serie in datos.items():
            if met not in serie:
                continue
            ys = serie[met]
            xs = [serie.get("epoch", list(range(1, len(ys) + 1)))[i] if "epoch" in serie
                  else i + 1 for i in range(len(ys))]
            xy = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if not xy:
                continue
            hay = True
            plt.plot([p[0] for p in xy], [p[1] for p in xy], marker="o", ms=3, label=nombre)
        if not hay:
            plt.close()
            print(f"[aviso] ninguna serie tiene '{met}', lo salto")
            continue
        plt.xlabel("epoca"); plt.ylabel(met); plt.title(f"{met} por epoca")
        plt.grid(alpha=0.3); plt.legend(fontsize=8)
        png = out_dir / f"{met}.png"
        plt.tight_layout(); plt.savefig(png, dpi=130); plt.close()
        print(f"  guardado: {png}")
    print(f"\nPNGs en: {out_dir}")


if __name__ == "__main__":
    main()
