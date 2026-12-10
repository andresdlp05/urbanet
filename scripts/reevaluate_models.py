#!/usr/bin/env python
"""
Autoridad UNICA de metricas: re-evalua los checkpoints entrenados y escribe
metricas correctas y COMPARABLES (misma funcion, mismo split de validacion,
y SIEMPRE desde probabilidad -> ROC-AUC/PR-AUC reales) en:

    models/pp2/eval_metrics.json     (clave = ruta relativa del .pth)

Resuelve los dos problemas del reporte:
  1) Los 18 modelos del registry quedan con metricas recalculadas por el codigo
     NUEVO (ya no las viejas) -> corre esto despues de entrenar.
  2) Todas las familias usan probabilidad (DINO/CNN) -> AUC real, no el colapsado.

Uso (VM, despues de entrenar):
    python scripts/reevaluate_models.py --refresh-registry
    python scripts/reevaluate_models.py --only dino          # solo una familia
    python scripts/reevaluate_models.py --max-eval 1000       # chequeo rapido

Nota: evalua sobre el split comun de utils.dino_data (seed 42, con el filtro de
confianza de .env). Es comparable SI los modelos se entrenaron con ese mismo
split; para pesos antiguos entrenados con otro split, las cifras son solo
indicativas (posible solape train/val). Para GNN ver --help.
"""
import os, sys, json, argparse, glob
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "py"))

import config_dino as C                                            # noqa: E402
from utils import dino_data as DD                                  # noqa: E402
from models.metrics.metrics import binary_classification_metrics   # noqa: E402

MODELS_DIR = os.path.join(ROOT, "models")
OUT_JSON   = os.path.join(ROOT, "models", "pp2", "eval_metrics.json")


# --------------------------------------------------------------- dataset generico
class _ImgDS(Dataset):
    def __init__(self, df, tf):
        self.p = df["_path"].tolist(); self.y = df["target"].tolist(); self.tf = tf
    def __len__(self):
        return len(self.p)
    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert("RGB")), self.y[i]


def _familia(rel):
    low = rel.lower().replace("\\", "/")
    if "/dino/" in low or "dino_" in low: return "dino"
    if "/gnn/" in low: return "gnn"
    if "/cnn/" in low or "vgg" in low or "resnet" in low: return "cnn"
    return "otro"


# ------------------------------------------------------------------- DINO loader
def _eval_dino(path, val_df):
    from models.classification.dino.classifier import DinoClassifier
    ck = torch.load(path, map_location=C.DEVICE, weights_only=False)
    clf = DinoClassifier(ck["name"])
    if ck.get("backbone") is not None:                       # finetune: pesos del backbone
        clf.model.load_state_dict(ck["backbone"])
    clf.head.load_state_dict(ck["head"])
    clf.model.eval(); clf.head.eval()
    dl = DataLoader(DD._DF(val_df, DD.TF), batch_size=C.BATCH, num_workers=C.WORKERS)
    yt, prob1 = clf.predict_proba(dl)
    return binary_classification_metrics(yt, prob1)


# -------------------------------------------------------------------- CNN loader
def _eval_cnn(path, val_df):
    from models.classification.cnn import ConvolutionClassifier
    from models.datasets.transformations import ImageTransforms
    name = "vgg16_gap" if "vgg16" in path.lower() else ("resnet50" if "resnet50" in path.lower() else "vgg16_gap")
    tm = ConvolutionClassifier(model_name=name, num_classes=2)
    tm.to_device(C.DEVICE)
    tm.model.load_state_dict(torch.load(path, map_location=C.DEVICE, weights_only=True))
    tf = ImageTransforms().get(model_name=name)["val"]
    dl = DataLoader(_ImgDS(val_df, tf), batch_size=32, num_workers=C.WORKERS)
    return tm.evaluate(dl)                            # metricas en py/ (CNN), AUC real


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="familias a evaluar: dino,cnn (coma-separado)")
    ap.add_argument("--max-eval", type=int, default=0, help="cap del val (0=todo)")
    ap.add_argument("--refresh-registry", action="store_true",
                    help="corre build_model_registry.py al terminar")
    args = ap.parse_args()
    familias = set(f.strip() for f in args.only.split(",") if f.strip()) or {"dino", "cnn"}

    print("[1/3] Split de validacion comun (utils.dino_data)...")
    _tr, va = DD._preparar_df(C.SCORES_CSV)
    if args.max_eval and len(va) > args.max_eval:
        va = va.sample(n=args.max_eval, random_state=C.SEED).reset_index(drop=True)
    print(f"      val = {len(va):,} imgs")

    handlers = {"dino": _eval_dino, "cnn": _eval_cnn}
    res = json.load(open(OUT_JSON, encoding="utf-8")) if os.path.exists(OUT_JSON) else {}

    print("[2/3] Re-evaluando checkpoints...")
    ckpts = sorted(glob.glob(os.path.join(MODELS_DIR, "**", "*.pth"), recursive=True))
    hechos = skip = 0
    for p in ckpts:
        rel = os.path.relpath(p, ROOT).replace("\\", "/")
        fam = _familia(rel)
        if fam not in familias or fam not in handlers:
            if fam == "gnn":
                print(f"  - GNN (omitido, necesita grafos): {rel}")
            skip += 1
            continue
        try:
            m = handlers[fam](p, va)
            m["familia"] = fam
            res[rel] = m
            hechos += 1
            print(f"  OK {rel}  acc={m['accuracy']:.3f} f1={m['f1']:.3f} "
                  f"roc_auc={m['roc_auc']} pr_auc={m['pr_auc']}")
        except Exception as e:
            print(f"  FALLA {rel}: {type(e).__name__}: {e}")
            skip += 1

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(res, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[3/3] Guardado {hechos} evaluaciones en {OUT_JSON} (omitidos {skip})")

    if args.refresh_registry:
        import subprocess
        print("\nRefrescando registry...")
        subprocess.run([sys.executable, os.path.join(HERE, "build_model_registry.py")], check=False)


if __name__ == "__main__":
    main()
