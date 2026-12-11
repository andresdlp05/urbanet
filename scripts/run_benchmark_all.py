"""Corre el benchmark HOMOLOGADO y arma UNA sola tabla comparativa.

Todos los modelos pasan por el MISMO marco (py/benchmark): mismo split, mismas
etiquetas binarias (seguro/inseguro), MISMO filtro de confianza (DINO_MAX_STD) y
las MISMAS metricas (binary_classification_metrics). Asi los resultados son
directamente comparables entre CNN, DINO y las propuestas A-E.

Uso (headless/SSH):
  python scripts/run_benchmark_all.py                         # todos, cabeza lineal
  python scripts/run_benchmark_all.py --models cnn dino clip  # un subconjunto
  python scripts/run_benchmark_all.py --mode finetune --epochs 15
  python scripts/run_benchmark_all.py --solo-tabla            # NO entrena: solo recolecta jsons

Salida:
  models/pp2/<familia>/Qscores/<nombre>.pth + <nombre>_metrics.json (por modelo)
  outputs/benchmark/comparacion.csv  (tabla unificada de TODOS los *_metrics.json)
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

import config_dino as C                       # noqa: E402
from models.classification.common import train as T   # noqa: E402

# nombre a mostrar -> argumento de get_backbone / familia de salida
TODOS = {
    "cnn":    "cnn",          # VGG16-GAP (ImageNet) linear probe
    "dino":   "dino",         # DINO v1 ViT-S/16 (clasico)
    "clip":   "clip",         # Propuesta A
    "dinov2": "dinov2",       # Propuesta B (ViT-B/14 reg)
    "swin":   "swin",         # Propuesta C
    "ssl":    "ssl",          # Propuesta D
    "convnext": "convnext",   # Propuesta G (CNN moderna, contraste con VGG16)
}


def _recolectar_tabla(out_csv: Path):
    """Junta TODOS los *_metrics.json bajo models/pp2/**/Qscores en una tabla."""
    import csv
    raiz = C.MODEL_PATH / "pp2"
    filas = []
    cols = ["modelo", "familia", "metodo", "n", "accuracy", "balanced_accuracy",
            "precision", "recall", "f1", "roc_auc", "pr_auc", "specificity",
            "f1_best", "best_thr", "pair_acc", "pair_auc"]
    for j in sorted(raiz.rglob("*_metrics.json")):
        try:
            d = json.loads(j.read_text())
        except Exception:
            continue
        met = d.get("metrics", d)
        fila = {c: "" for c in cols}
        fila["modelo"] = j.stem.replace("_metrics", "")
        fila["familia"] = j.parent.parent.name
        fila["metodo"] = d.get("metodo", d.get("modo", ""))
        for k in cols[3:]:
            if k in met and met[k] is not None:
                v = met[k]
                fila[k] = round(v, 4) if isinstance(v, float) else v
        filas.append(fila)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(filas)
    return filas, cols


def _imprimir(filas, cols):
    vis = ["modelo", "familia", "metodo", "n", "accuracy", "f1", "roc_auc", "pair_auc"]
    anchos = {c: max(len(c), *(len(str(f[c])) for f in filas)) if filas else len(c) for c in vis}
    print("\n=== COMPARACION HOMOLOGADA ===")
    print("  ".join(c.ljust(anchos[c]) for c in vis))
    for f in sorted(filas, key=lambda r: (r.get("roc_auc") or 0), reverse=True):
        print("  ".join(str(f[c]).ljust(anchos[c]) for c in vis))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Benchmark homologado + tabla comparativa")
    ap.add_argument("--models", nargs="*", default=list(TODOS),
                    help=f"subconjunto de {list(TODOS)}")
    ap.add_argument("--mode", choices=["linear", "finetune"], default=None,
                    help="fuerza el modo a TODOS; si se omite, cada modelo usa su default "
                         "(VGG16/ConvNeXt/DINOv2/Swin=finetune; CLIP/SSL/DINO=linear)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--csv", default=None, help="CSV de scores (default: config)")
    ap.add_argument("--solo-tabla", action="store_true",
                    help="no entrena; solo recolecta *_metrics.json existentes")
    a = ap.parse_args()

    if not a.solo_tabla:
        for m in a.models:
            key = m.lower()
            if key not in TODOS:
                print(f"[aviso] modelo desconocido '{m}', lo salto (opciones: {list(TODOS)})")
                continue
            print(f"\n########## {key} ##########")
            try:
                T.run(TODOS[key], mode=a.mode, epochs=a.epochs, lr=a.lr,
                      family=key, csv=a.csv)
            except Exception as e:
                print(f"[ERROR] {key} fallo: {e}")

    out_csv = C._ROOT / "outputs" / "benchmark" / "comparacion.csv"
    filas, cols = _recolectar_tabla(out_csv)
    _imprimir(filas, cols)
    print(f"\nTabla guardada en: {out_csv}")
