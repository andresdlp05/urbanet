"""Busqueda de hiperparametros (grid) para el marco homologado.

Prueba combinaciones de (mode, lr, epochs, batch) para un backbone, corre cada una por
el MISMO motor (train.run, con historial + early stopping), y elige la OPTIMA por la
metrica `monitor` (default roc_auc). Cada trial deja su .pth / history.csv / metrics.json
(con un tag unico) y se resume todo en una tabla.

Salida: outputs/benchmark/sweeps/<backbone>_sweep.csv  (una fila por trial, ordenada).
"""
from __future__ import annotations

import csv as _csv
import itertools
import json

import config_dino as C
from models.classification.common import train as T


def run(backbone, modes=("linear",), lrs=(1e-3,), epochs_list=(None,),
        batches=(None,), monitor="roc_auc", patience=5, family=None, csv=None):
    family = family or f"{backbone.lower()}_sweep"
    combos = list(itertools.product(modes, lrs, epochs_list, batches))
    print(f"=== SWEEP {backbone} | {len(combos)} trials | monitor={monitor} ===")

    trials = []
    for i, (mode, lr, ep, bs) in enumerate(combos, 1):
        tag = f"{backbone}_m{mode}_lr{lr}_ep{ep}_bs{bs}".replace(".", "p")
        print(f"\n--- trial {i}/{len(combos)}: mode={mode} lr={lr} epochs={ep} batch={bs} ---")
        try:
            meta = T.run(backbone, mode=mode, lr=lr, epochs=ep, batch=bs,
                         family=family, out_name=tag, monitor=monitor,
                         patience=patience, csv=csv)
            met = meta.get("metrics", {})
            fila = {"trial": i, "mode": mode, "lr": lr, "epochs": ep, "batch": bs,
                    "best_epoch": meta.get("best_epoch"),
                    "accuracy": met.get("accuracy"), "f1": met.get("f1"),
                    "roc_auc": met.get("roc_auc"), "pr_auc": met.get("pr_auc"),
                    monitor: met.get(monitor)}
        except Exception as e:
            print(f"[ERROR] trial {i} fallo: {e}")
            fila = {"trial": i, "mode": mode, "lr": lr, "epochs": ep, "batch": bs,
                    "error": str(e)}
        trials.append(fila)

    # ordena por monitor (desc) y escribe tabla
    trials_ok = [t for t in trials if t.get(monitor) is not None]
    trials_ok.sort(key=lambda t: t[monitor], reverse=True)
    out = C._ROOT / "outputs" / "benchmark" / "sweeps" / f"{backbone}_sweep.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["trial", "mode", "lr", "epochs", "batch", "best_epoch",
            "accuracy", "f1", "roc_auc", "pr_auc", "error"]
    with out.open("w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for t in (trials_ok + [t for t in trials if t.get(monitor) is None]):
            w.writerow(t)

    if trials_ok:
        best = trials_ok[0]
        print(f"\n=== MEJOR por {monitor}: {monitor}={best[monitor]:.4f} "
              f"(mode={best['mode']} lr={best['lr']} epochs={best['epochs']} batch={best['batch']}) ===")
    print(f"Tabla de trials: {out}")
    return trials_ok
