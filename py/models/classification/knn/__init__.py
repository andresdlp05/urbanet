"""Metodo CLIP + kNN (clasificacion seguro/inseguro SIN entrenamiento).

Idea (segun arXiv 2407.19719, 2024): las features de un backbone congelado (CLIP por
defecto) + recuperacion por k-vecinos puntuan seguridad y llegan a superar baselines
entrenados. Aqui:
  1. extraemos features de train y val con el backbone (congelado),
  2. kNN (coseno) vota la clase; prob_clase1 = fraccion de vecinos 'seguro',
  3. metricas con la MISMA funcion del proyecto -> comparable con todo lo demas.

Usa el MISMO split/etiquetas/filtro-de-confianza que DINO (via benchmark.data).
"""
from __future__ import annotations

import json
import os

import numpy as np

import config_dino as C
from models.classification.common import data as BD
from models.classification.common import backbones as BB
from models.classification.common import featutil as FU

os.environ.setdefault("MPLBACKEND", "Agg")


def _metrics(y_true, y_prob):
    from models.metrics.metrics import binary_classification_metrics
    return binary_classification_metrics(np.asarray(y_true), np.asarray(y_prob))


def run(backbone_name="clip", k=20, csv=None, out_name=None, family=None):
    spec = BB.get_backbone(backbone_name)
    family = family or f"{backbone_name.lower()}_knn"
    out_name = out_name or f"{spec.name}_knn{k}_{C.SPLIT}"

    tr, va = BD.build_loaders(spec.transform, csv=csv)
    Xtr, ytr = FU.extract_from_loader(spec, tr)
    Xva, yva = FU.extract_from_loader(spec, va)

    from sklearn.neighbors import KNeighborsClassifier
    Xtr = Xtr.numpy(); Xva = Xva.numpy()
    ytr = ytr.numpy(); yva = yva.numpy()
    # 'cosine' va bien con embeddings tipo CLIP/DINO; voto ponderado por distancia
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance")
    knn.fit(Xtr, ytr)
    classes = list(knn.classes_)
    proba = knn.predict_proba(Xva)
    prob1 = proba[:, classes.index(1)] if 1 in classes else np.zeros(len(yva))

    met = _metrics(yva, prob1)
    print(f"=== {spec.name} + kNN(k={k}, coseno) ===")
    print("  val:", json.dumps(met))

    out_dir = C.MODEL_PATH / "pp2" / family / "Qscores"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"backbone": spec.name, "metodo": f"knn_k{k}", "k": k,
            "split": C.SPLIT, "bin_thresh": C.BIN_THRESH, "delta": C.DELTA,
            "max_std": C.MAX_STD, "train_city": C.TRAIN_CITY or "ALL",
            "n_train": int(len(ytr)), "metrics": met}
    (out_dir / f"{out_name}_metrics.json").write_text(json.dumps(meta, indent=2))
    print(f"  metricas: {out_dir / (out_name + '_metrics.json')}")
    return meta
