#!/usr/bin/env python
"""
Barrido del filtro de confianza (TrueSkill std) para medir su efecto en la PRECISION.

Idea (comparacion JUSTA):
  * Se arma UNA sola vez un TEST FIJO de alta confianza (std<=TEST_MAX_STD), igual
    para todos los umbrales -> todos los modelos se evaluan sobre las MISMAS imagenes.
  * Para cada umbral --stds solo cambia el conjunto de ENTRENAMIENTO (mas/menos
    imagenes confiables), nunca el test.
  * Se reportan metricas con PROBABILIDAD real: accuracy/precision/recall/F1 @0.5,
    ROC-AUC, PR-AUC (average precision), matriz de confusion, especificidad, y el
    mejor umbral por F1 (con su precision/recall).

Uso (GPU Azure, recomendado):
    python scripts/sweep_confianza.py --backbone v2 --caso A --stds 4.0 3.0 2.5

Uso (smoke test rapido en CPU):
    python scripts/sweep_confianza.py --stds 3.0 --caso A --max-train 2000 --epochs 1

Salida: tabla por consola + CSV en outputs/Rio/sweeps/sweep_confianza_<ts>.csv
"""
import os, sys, time, json, argparse
os.environ.setdefault("MPLBACKEND", "Agg")                 # headless / SSH
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "py"))

import config_dino as C                                    # noqa: E402
from utils import dino_data as DD                          # noqa: E402
from models.classification.dino.classifier import DinoClassifier  # noqa: E402
from models.metrics.metrics import binary_classification_metrics  # noqa: E402
from torch.utils.data import DataLoader                    # noqa: E402
from sklearn.model_selection import train_test_split       # noqa: E402


# --------------------------------------------------------------------------- datos
def universo():
    """Pool completo delta-filtrado + binarizado, con (num_votes, std) por imagen."""
    df = pd.read_csv(C.SCORES_CSV, sep=C.CSV_SEP)
    col_img = C.IMG_COL if C.IMG_COL in df else df.columns[-1]
    col_y = C.SCORE_COL if C.SCORE_COL in df else "safety"
    if C.TRAIN_CITY and "city" in df:
        df = df[df["city"] == C.TRAIN_CITY].copy()
    df = df[df[col_y] > 0].copy()

    # TEST INDEPENDIENTE: fuera las 150 del experimento HoloLens (+dups)
    if getattr(C, "EXCLUDE_EXPERIMENT", False):
        excl = DD._cargar_holdout_experimento()
        if excl:
            before = len(df)
            df = df[~DD._ids_de(df, col_img).isin(excl)].copy()
            print(f"[test-holdout] sweep: excluidas {before - len(df)} imgs del experimento")

    # confianza del estudio safety (image_id == location_id)
    conf = DD._cargar_confianza_safety()
    if not conf:
        sys.exit("No se pudo cargar qscores.tsv (confianza). Revisa DINO_QSCORES_TSV.")
    ids = (df["image_id"].astype(str) if "image_id" in df.columns
           else df[col_img].astype(str).apply(lambda p: os.path.splitext(os.path.basename(p))[0]))
    df["_votes"] = ids.map(lambda i: conf.get(str(i), (0, np.inf))[0]).astype(float)
    df["_std"]   = ids.map(lambda i: conf.get(str(i), (0, np.inf))[1]).astype(float)

    # delta: extremos por puntaje (clases limpias), UNA sola vez sobre todo el pool
    if C.DELTA < 0.5:
        n = int(len(df) * C.DELTA)
        df = pd.concat([df.nlargest(n, col_y), df.nsmallest(n, col_y)], ignore_index=True)

    df["_path"] = df[col_img].astype(str).apply(lambda p: str(C.TRAIN_IMAGES / p))
    df = df[df["_path"].apply(os.path.exists)].reset_index(drop=True)
    df["target"] = (df[col_y] > C.BIN_THRESH).astype(np.int64)
    return df


def loader(df, shuffle=False):
    return DataLoader(DD._DF(df, DD.TF), batch_size=C.BATCH,
                      shuffle=shuffle, num_workers=C.WORKERS)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stds", type=float, nargs="+", default=[4.0, 3.0, 2.5],
                    help="umbrales de std a barrer (menor = etiquetas mas confiables)")
    ap.add_argument("--backbone", choices=["v1", "v2"], default="v2")
    ap.add_argument("--caso", choices=["A", "B"], default="A",
                    help="A=frozen (rapido), B=finetune (pide GPU)")
    ap.add_argument("--test-max-std", type=float, default=2.5,
                    help="std maximo del TEST FIJO (etiquetas de referencia)")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--max-train", type=int, default=0, help="cap del train (0=sin cap)")
    ap.add_argument("--epochs", type=int, default=0, help="override de epocas (0=config)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    backbone = C.DINO_V1 if args.backbone == "v1" else C.DINO_V2
    if args.epochs > 0:
        C.EPOCHS_A = C.EPOCHS_B = args.epochs

    print(f"[1/3] Construyendo universo (delta={C.DELTA}, thresh={C.BIN_THRESH})...")
    U = universo()
    print(f"      universo: {len(U):,} imgs | seguro={int(U.target.sum()):,}")

    # TEST FIJO de alta confianza (mismo para todos los umbrales)
    pool_test = U[U["_std"] <= args.test_max_std]
    _, test_df = train_test_split(pool_test, test_size=args.test_frac,
                                  stratify=pool_test["target"], random_state=C.SEED)
    test_ids = set(test_df["_path"])
    dl_test = loader(test_df)
    print(f"[2/3] TEST FIJO: {len(test_df):,} imgs (std<={args.test_max_std}), "
          f"seguro={int(test_df.target.sum()):,}")

    filas = []
    for i, s in enumerate(sorted(args.stds, reverse=True), 1):
        print(f"\n[3/3] ({i}/{len(args.stds)}) ===== max_std = {s} =====")
        pool = U[(U["_std"] <= s) & (~U["_path"].isin(test_ids))].copy()
        if args.max_train and len(pool) > args.max_train:
            pool = pool.sample(n=args.max_train, random_state=C.SEED)
        tr_df, va_df = train_test_split(pool, test_size=C.VAL_FRAC,
                                        stratify=pool["target"], random_state=C.SEED)
        print(f"      train={len(tr_df):,}  val={len(va_df):,}  (pool std<={s}: {len(pool):,})")

        clf = DinoClassifier(backbone).train(loader(tr_df, shuffle=True),
                                             loader(va_df), caso=args.caso)
        y_true, prob1 = clf.predict_proba(dl_test)
        m = binary_classification_metrics(y_true, prob1)
        m.update({"max_std": s, "n_train": len(tr_df), "n_test": len(test_df),
                  "backbone": args.backbone, "caso": args.caso})
        filas.append(m)
        print(f"      acc={m['accuracy']:.3f} prec={m['precision']:.3f} "
              f"rec={m['recall']:.3f} f1={m['f1']:.3f} "
              f"roc_auc={m['roc_auc']} pr_auc={m['pr_auc']}")

    res = pd.DataFrame(filas)
    cols = ["max_std", "n_train", "accuracy", "precision", "recall", "f1",
            "roc_auc", "pr_auc", "specificity", "best_thr", "prec_best", "rec_best",
            "tp", "fp", "fn", "tn", "n_test", "backbone", "caso"]
    res = res[[c for c in cols if c in res.columns]]
    print("\n================= RESUMEN (test fijo) =================")
    print(res.to_string(index=False))

    out = args.out or str(C.OUT_DIR / "sweeps" / f"sweep_confianza_{int(time.time())}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    res.to_csv(out, index=False)
    print(f"\nGuardado: {out}")


if __name__ == "__main__":
    main()
