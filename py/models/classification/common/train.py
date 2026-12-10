"""Bucle de entrenamiento comun del benchmark (clasificacion binaria seguro/inseguro).

Dos modos:
  - "linear"   : backbone congelado, se entrena solo una cabeza lineal sobre las features.
  - "finetune" : se entrena backbone + cabeza de punta a punta.

Guarda  models/pp2/<familia>/Qscores/<nombre>.pth  y  <nombre>_metrics.json  con
accuracy / precision / recall / F1 / AUC sobre el MISMO split de validacion que DINO.
El registry (scripts/build_model_registry.py) recoge el .pth automaticamente.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np
import torch
import torch.nn as nn

import config_dino as C
from models.classification.common import data as BD
from models.classification.common import backbones as BB

os.environ.setdefault("MPLBACKEND", "Agg")   # headless/SSH


class Net(nn.Module):
    """Extractor + cabeza lineal (2 clases)."""

    def __init__(self, spec: "BB.BackboneSpec", frozen: bool):
        super().__init__()
        self.extractor = spec.extractor
        self.head = nn.Linear(spec.feat_dim, C.n_salidas())
        self.frozen = frozen
        if frozen:
            for p in self.extractor.parameters():
                p.requires_grad_(False)

    def forward(self, x):
        if self.frozen:
            with torch.no_grad():
                f = self.extractor(x)
        else:
            f = self.extractor(x)
        return self.head(f)


def _metrics(y_true, y_prob):
    """Delega en la funcion unica del proyecto (misma definicion que DINO/CNN/GNN)."""
    from models.metrics.metrics import binary_classification_metrics
    m = binary_classification_metrics(np.asarray(y_true), np.asarray(y_prob))  # y_prob = prob clase 1
    m["n_val"] = m["n"]                              # compat con el nombre previo
    return m


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device))
        prob1 = torch.softmax(logits, 1)[:, 1]
        ys += y.tolist()
        ps += prob1.detach().cpu().tolist()
    return _metrics(ys, ps), ys, ps


def _guardar_historial(path, history):
    """Escribe el historial por epoca a CSV (union de todas las claves)."""
    cols, vistos = [], set()
    for row in history:
        for k in row:
            if k not in vistos:
                vistos.add(k); cols.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in history:
            w.writerow(row)


def run(backbone_name, mode=None, epochs=None, lr=None, out_name=None,
        family=None, ckpt=None, csv=None, batch=None,
        patience=5, monitor="roc_auc", min_delta=0.0):
    """Entrena una cabeza (o fine-tune) con:
      - HISTORIAL por epoca (val completo cada epoca -> <nombre>_history.csv),
      - EARLY STOPPING por `monitor` (default roc_auc; para si no mejora en `patience`),
      - se guarda el checkpoint de la MEJOR epoca (no la ultima).
    patience=0/None desactiva el early stopping (corre todas las epocas)."""
    spec = BB.get_backbone(backbone_name, ckpt=ckpt)
    mode = (mode or spec.default_kind).lower()
    frozen = (mode == "linear")
    epochs = epochs or (C.EPOCHS_A if frozen else C.EPOCHS_B)
    lr = lr or (C.LR_A if frozen else C.LR_B)
    family = family or backbone_name.lower()
    out_name = out_name or f"{spec.name}_{mode}_{C.SPLIT}"

    device = C.DEVICE
    model = Net(spec, frozen).to(device)
    tr, va = BD.build_loaders(spec.transform, csv=csv, batch=batch)

    params = (model.head.parameters() if frozen else model.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    lossf = nn.CrossEntropyLoss()

    print(f"=== {spec.name} | modo={mode} | epochs={epochs} | lr={lr} | "
          f"device={device} | monitor={monitor} patience={patience} ===")
    history = []
    best_score, best_state, best_epoch, sin_mejora = -1e18, None, -1, 0
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y in tr:
            x, y = x.to(device), torch.as_tensor(y).long().to(device)
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        tr_loss = tot / len(tr.dataset)

        met_ep, _, _ = evaluate(model, va, device)          # val COMPLETO cada epoca
        score = met_ep.get(monitor)
        if score is None:                                    # monitor no disponible -> cae a f1
            score = met_ep.get("f1", 0.0)
        row = {"epoch": ep + 1, "train_loss": round(tr_loss, 5)}
        row.update({k: (round(v, 5) if isinstance(v, float) else v)
                    for k, v in met_ep.items() if v is not None})
        history.append(row)

        if score > best_score + min_delta:                   # guarda la MEJOR epoca
            best_score, best_epoch, sin_mejora = score, ep + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            sin_mejora += 1
        print(f"  epoch {ep+1}/{epochs}  loss={tr_loss:.4f}  "
              f"{monitor}={score:.4f}  (best={best_score:.4f}@{best_epoch})")
        if patience and sin_mejora >= patience:
            print(f"  early stopping: sin mejora en {patience} epocas")
            break

    if best_state is not None:                               # restaura la mejor epoca
        model.load_state_dict(best_state)
    met, _, _ = evaluate(model, va, device)
    print("  val (mejor epoca):", json.dumps(met))

    out_dir = C.MODEL_PATH / "pp2" / family / "Qscores"
    out_dir.mkdir(parents=True, exist_ok=True)
    pth = out_dir / f"{out_name}.pth"
    torch.save(model.state_dict(), pth)
    hist_csv = out_dir / f"{out_name}_history.csv"
    _guardar_historial(hist_csv, history)
    meta = {"backbone": spec.name, "modo": mode, "epochs": epochs, "lr": lr,
            "split": C.SPLIT, "bin_thresh": C.BIN_THRESH, "delta": C.DELTA,
            "train_city": C.TRAIN_CITY or "ALL", "monitor": monitor,
            "best_epoch": best_epoch, "epocas_corridas": len(history),
            "history_csv": str(hist_csv), "metrics": met}
    (out_dir / f"{out_name}_metrics.json").write_text(json.dumps(meta, indent=2))
    print(f"  guardado: {pth}")
    print(f"  historial: {hist_csv}")
    print(f"  metricas: {out_dir / (out_name + '_metrics.json')}")
    return meta
