"""Metodo de RANKING POR PARES (RankNet) sobre los votos de Place Pulse.

Es la formulacion NATIVA del dataset (Dubey et al., ECCV 2016, RSS-CNN): en vez de
binarizar cada imagen, aprende una funcion de puntaje s(img) a partir de las
COMPARACIONES por pares ("A es mas seguro que B"). RankNet:
    P(izq > der) = sigmoid( s(izq) - s(der) ),  target = 1 si gano la izquierda.

Pipeline (backbone CONGELADO -> rapido):
  1. leer votes.tsv del estudio safety, quedarnos con votos DECISIVOS (choice in left/right),
  2. mapear id -> ruta de imagen via scores_all.csv,
  3. split DISJUNTO POR IMAGEN (sin fuga): val = pares con ambas imagenes en el val-set,
  4. extraer features UNA vez por imagen unica (featutil),
  5. entrenar una cabeza de puntaje (MLP->1) con perdida RankNet,
  6. metricas: pair_acc / pair_auc (nativas) + metricas binarias del proyecto
     (score vs etiqueta safety>umbral) para comparar con los demas modelos.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config_dino as C
from models.classification.common import backbones as BB
from models.classification.common import featutil as FU

os.environ.setdefault("MPLBACKEND", "Agg")


class ScoreHead(nn.Module):
    """MLP pequena feature -> puntaje escalar de seguridad."""
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256),
                                 nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _mapa_id_ruta(csv):
    """image_id -> ruta absoluta (solo imagenes que existen)."""
    df = pd.read_csv(csv, sep=C.CSV_SEP)
    col_img = C.IMG_COL if C.IMG_COL in df else df.columns[-1]
    col_y = C.SCORE_COL if C.SCORE_COL in df else "safety"
    df = df[df[col_y] > 0].copy()
    ids = (df["image_id"].astype(str) if "image_id" in df.columns
           else df[col_img].astype(str).apply(lambda p: os.path.splitext(os.path.basename(p))[0]))
    rutas = df[col_img].astype(str).apply(lambda p: str(C.TRAIN_IMAGES / p))
    score = df[col_y].astype(float)
    m, sc = {}, {}
    for i, r, s in zip(ids, rutas, score):
        if os.path.exists(r):
            m[str(i)] = r
            sc[str(i)] = float(s)
    # TEST INDEPENDIENTE: no usar las 150 del experimento HoloLens (+dups) en los pares
    if getattr(C, "EXCLUDE_EXPERIMENT", False):
        from utils.dino_data import _cargar_holdout_experimento
        excl = _cargar_holdout_experimento()
        if excl:
            antes = len(m)
            m = {k: v for k, v in m.items() if k not in excl}
            sc = {k: v for k, v in sc.items() if k not in excl}
            print(f"[test-holdout] ranking: excluidas {antes - len(m)} imgs del experimento")
    return m, sc


def _cargar_pares(id2path):
    """Lee votes.tsv (estudio safety, votos decisivos) -> lista (id_izq, id_der, gana_izq)."""
    p = C.DATA_PATH / "pp2" / "raw_data" / "votes.tsv"
    if not p.exists():
        raise FileNotFoundError(f"No encuentro {p} (necesario para ranking por pares)")
    v = pd.read_csv(p, sep="\t", usecols=["choice", "left", "right", "study_id"])
    v = v[v["study_id"].astype(str) == str(C.SAFETY_STUDY_ID)]
    v = v[v["choice"].isin(["left", "right"])]                 # decisivos (sin 'equal')
    L = v["left"].astype(str); R = v["right"].astype(str)
    ok = L.isin(id2path) & R.isin(id2path)
    v = v[ok.values]
    pares = list(zip(v["left"].astype(str), v["right"].astype(str),
                     (v["choice"] == "left").astype(np.float32)))
    print(f"[ranking] pares safety decisivos con imagen: {len(pares)}")
    return pares


def _split_por_imagen(pares, ids_unicos):
    rng = np.random.RandomState(C.SEED)
    ids = sorted(ids_unicos)
    rng.shuffle(ids)
    n_va = int(len(ids) * C.VAL_FRAC)
    va_set = set(ids[:n_va])
    tr, va = [], []
    for a, b, y in pares:
        in_a, in_b = a in va_set, b in va_set
        if not in_a and not in_b:
            tr.append((a, b, y))
        elif in_a and in_b:
            va.append((a, b, y))                               # val sin fuga: ambas en val
    print(f"[ranking] pares train={len(tr)} val={len(va)} (split disjunto por imagen)")
    return tr, va


def _idx(pares, id2row):
    li = np.array([id2row[a] for a, _, _ in pares], dtype=np.int64)
    ri = np.array([id2row[b] for _, b, _ in pares], dtype=np.int64)
    y = np.array([t for _, _, t in pares], dtype=np.float32)
    return li, ri, y


def _metrics_bin(y_true, score):
    from models.metrics.metrics import binary_classification_metrics
    return binary_classification_metrics(np.asarray(y_true), np.asarray(score))


def _hist_csv(path, history):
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


def run(backbone_name="dino", epochs=20, lr=1e-3, batch=2048, csv=None,
        out_name=None, family=None, patience=5):
    spec = BB.get_backbone(backbone_name)
    family = family or f"{backbone_name.lower()}_rank"
    out_name = out_name or f"{spec.name}_ranknet_{C.SPLIT}"
    device = C.DEVICE

    id2path, id2score = _mapa_id_ruta(csv or C.SCORES_CSV)
    pares = _cargar_pares(id2path)
    if not pares:
        raise RuntimeError("Sin pares utilizables (revisa votes.tsv / imagenes).")
    usados = sorted({a for a, _, _ in pares} | {b for _, b, _ in pares})
    tr_p, va_p = _split_por_imagen(pares, usados)

    # features UNA vez por imagen unica
    id2row = {iid: k for k, iid in enumerate(usados)}
    paths = [id2path[iid] for iid in usados]
    X = FU.extract_from_paths(spec, paths).to(device)          # [N,D]

    li_tr, ri_tr, y_tr = _idx(tr_p, id2row)
    li_va, ri_va, y_va = _idx(va_p, id2row)
    y_tr_t = torch.as_tensor(y_tr, device=device)

    head = ScoreHead(spec.feat_dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()

    def _pair_val(s_all):
        """pair_acc / pair_auc en los pares de validacion."""
        out = {}
        if len(y_va):
            dif = s_all[li_va] - s_all[ri_va]
            out["pair_acc"] = float(((dif > 0).astype(np.float32) == y_va).mean())
            try:
                from sklearn.metrics import roc_auc_score
                out["pair_auc"] = float(roc_auc_score(y_va, 1.0 / (1.0 + np.exp(-dif))))
            except Exception:
                out["pair_auc"] = None
        return out

    li_tr_t = torch.as_tensor(li_tr, device=device)
    ri_tr_t = torch.as_tensor(ri_tr, device=device)
    print(f"=== RankNet | backbone={spec.name} | epochs={epochs} | lr={lr} | "
          f"device={device} | monitor=pair_auc patience={patience} ===")
    N = len(y_tr)
    history = []
    best_score, best_state, best_epoch, sin_mejora = -1e18, None, -1, 0
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(N, device=device)
        tot = 0.0
        for i in range(0, N, batch):
            idx = perm[i:i + batch]
            loss = lossf(head(X[li_tr_t[idx]]) - head(X[ri_tr_t[idx]]), y_tr_t[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        head.eval()
        with torch.no_grad():
            s_ep = head(X).detach().cpu().numpy()
        met_ep = _pair_val(s_ep)
        tr_loss = tot / max(N, 1)
        score = met_ep.get("pair_auc") or met_ep.get("pair_acc") or 0.0
        row = {"epoch": ep + 1, "train_loss": round(tr_loss, 5)}
        row.update({k: (round(v, 5) if isinstance(v, float) else v)
                    for k, v in met_ep.items() if v is not None})
        history.append(row)
        if score > best_score:
            best_score, best_epoch, sin_mejora = score, ep + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        else:
            sin_mejora += 1
        print(f"  epoch {ep+1}/{epochs}  loss={tr_loss:.4f}  "
              f"pair_auc={met_ep.get('pair_auc')}  (best={best_score:.4f}@{best_epoch})")
        if patience and sin_mejora >= patience:
            print(f"  early stopping: sin mejora en {patience} epocas"); break

    if best_state is not None:
        head.load_state_dict(best_state)                       # mejor epoca

    # --- evaluacion final (mejor epoca) ---
    head.eval()
    with torch.no_grad():
        s_all = head(X).detach().cpu().numpy()                 # puntaje por imagen
    met = _pair_val(s_all)

    # puente a metricas binarias: score vs etiqueta safety>umbral (imagenes val)
    va_ids = sorted({a for a, _, _ in va_p} | {b for _, b, _ in va_p}) if va_p else []
    if va_ids:
        sc = s_all[[id2row[i] for i in va_ids]]
        sc = (sc - sc.min()) / (np.ptp(sc) + 1e-12)            # normaliza 0-1 como 'prob'
        ybin = np.array([1 if id2score[i] > C.BIN_THRESH else 0 for i in va_ids])
        if 0 < ybin.sum() < len(ybin):                         # ambas clases presentes
            met.update(_metrics_bin(ybin, sc))

    print("  val (mejor epoca):", json.dumps(met))
    out_dir = C.MODEL_PATH / "pp2" / family / "Qscores"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), out_dir / f"{out_name}.pth")
    hist_csv = out_dir / f"{out_name}_history.csv"
    _hist_csv(hist_csv, history)
    meta = {"backbone": spec.name, "metodo": "ranknet_pairwise", "epochs": epochs,
            "lr": lr, "split": C.SPLIT, "n_pares_train": len(y_tr),
            "n_pares_val": len(y_va), "best_epoch": best_epoch,
            "epocas_corridas": len(history), "history_csv": str(hist_csv),
            "metrics": met}
    (out_dir / f"{out_name}_metrics.json").write_text(json.dumps(meta, indent=2))
    print(f"  guardado: {out_dir / (out_name + '.pth')}")
    print(f"  historial: {hist_csv}")
    print(f"  metricas: {out_dir / (out_name + '_metrics.json')}")
    return meta
