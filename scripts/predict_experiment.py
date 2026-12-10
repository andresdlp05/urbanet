#!/usr/bin/env python
"""Prediccion + IA explicativa sobre las 150 imagenes del experimento HoloLens (TEST).

Esas 150 (+2 dups) se EXCLUYERON de train/val en todos los modelos (ver
utils.dino_data). Aqui se recuperan como test independiente y, por cada modelo
entrenado, se produce:

  1) PREDICCION  : prob_seguro, clase (seguro/inseguro) y metricas (accuracy, F1,
                   ROC-AUC, PR-AUC) contra la etiqueta real de Place Pulse.
                   -> outputs/experiment/<modelo>_pred.csv  + _metrics.json
  2) SALIENCIA (--saliency, "IA explicativa"): el mapa de donde mira cada modelo:
       - CNN (VGG16)      : Grad-CAM (models.explainers.GradCAM)
       - DINO v1/v2       : atencion cruda + Grad-CAM-ViT (models.explainers.dino_attention)
     Cada mapa se guarda .npy (reescalado a H_MAP x W_MAP, como los mapas de mirada)
     y un overlay .png -> outputs/experiment/saliency/<modelo>/<image_id>.*

Uso (HPC, tras entrenar):
  python scripts/predict_experiment.py                      # prediccion de todos
  python scripts/predict_experiment.py --only dino cnn      # subconjunto
  python scripts/predict_experiment.py --saliency           # + mapas de saliencia
  python scripts/predict_experiment.py --saliency --max-images 10   # prueba rapida
"""
import argparse
import glob
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "py"))

import config_dino as C                                            # noqa: E402
from utils import dino_data as DD                                  # noqa: E402
from models.metrics.metrics import binary_classification_metrics   # noqa: E402

MODELS_DIR = os.path.join(ROOT, "models")
OUT_DIR = os.path.join(ROOT, "outputs", "experiment")


def _familia(rel):
    low = rel.lower().replace("\\", "/")
    if "/dino/" in low or "dino_" in low: return "dino"
    if "/cnn/" in low or "vgg" in low or "resnet" in low: return "cnn"
    if "/gnn/" in low: return "gnn"
    return "otro"


# ------------------------------------------------------- PREDICCION por familia --
def _pred_dino(path, df):
    from models.classification.dino.classifier import DinoClassifier
    ck = torch.load(path, map_location=C.DEVICE, weights_only=False)
    clf = DinoClassifier(ck["name"])
    if ck.get("backbone") is not None:
        clf.model.load_state_dict(ck["backbone"])
    clf.head.load_state_dict(ck["head"]); clf.model.eval(); clf.head.eval()
    dl = DataLoader(DD._DF(df, DD.TF), batch_size=C.BATCH, num_workers=C.WORKERS)
    yt, prob1 = clf.predict_proba(dl)
    return yt, prob1, clf


def _pred_cnn(path, df):
    from models.classification.cnn import ConvolutionClassifier
    from models.datasets.transformations import ImageTransforms
    name = "resnet50" if "resnet50" in path.lower() else "vgg16_gap"
    tm = ConvolutionClassifier(model_name=name, num_classes=2)
    tm.to_device(C.DEVICE)
    tm.model.load_state_dict(torch.load(path, map_location=C.DEVICE, weights_only=True))
    tf = ImageTransforms().get(model_name=name)["val"]

    class _DS(torch.utils.data.Dataset):
        def __init__(s): s.p = df["_path"].tolist(); s.y = df["target"].tolist()
        def __len__(s): return len(s.p)
        def __getitem__(s, i): return tf(Image.open(s.p[i]).convert("RGB")), s.y[i]
    dl = DataLoader(_DS(), batch_size=32, num_workers=C.WORKERS)
    yt, prob1 = tm.predict_proba(dl)
    return yt, prob1, (tm, tf)


PRED = {"dino": _pred_dino, "cnn": _pred_cnn}


# -------------------------------------------------------------- SALIENCIA --------
def _guardar_mapa(mapa, out_base, pil):
    """Guarda <base>.npy (mapa 0-1) y <base>_overlay.png sobre la imagen."""
    import matplotlib.pyplot as plt
    np.save(out_base + ".npy", mapa.astype(np.float32))
    plt.figure(figsize=(4, 3))
    plt.imshow(pil.resize((mapa.shape[1], mapa.shape[0])))
    plt.imshow(mapa, cmap="jet", alpha=0.45)
    plt.axis("off"); plt.tight_layout()
    plt.savefig(out_base + "_overlay.png", dpi=110, bbox_inches="tight"); plt.close()


def _saliencia_dino(clf, df, out_model, max_n):
    from models.explainers import dino_attention as DA
    os.makedirs(out_model, exist_ok=True)
    sub = df.head(max_n) if max_n else df
    for _, row in sub.iterrows():
        iid = str(row.get("image_id", os.path.splitext(os.path.basename(row["_path"]))[0]))
        pil = Image.open(row["_path"]).convert("RGB")
        x = DD.preprocess(pil)                                  # [1,3,H,W] en device
        _guardar_mapa(DA.attention_map(clf, x), os.path.join(out_model, f"{iid}_attention"), pil)
        _guardar_mapa(DA.judgment_map(clf, x), os.path.join(out_model, f"{iid}_judgment"), pil)
    print(f"    saliencia DINO: {len(sub)} imgs -> {out_model}")


def _saliencia_cnn(tm_tf, df, out_model, max_n):
    import cv2
    from models.explainers import GradCAM
    tm, tf = tm_tf
    gc = GradCAM(tm.model)
    os.makedirs(out_model, exist_ok=True)
    sub = df.head(max_n) if max_n else df
    for _, row in sub.iterrows():
        iid = str(row.get("image_id", os.path.splitext(os.path.basename(row["_path"]))[0]))
        pil = Image.open(row["_path"]).convert("RGB")
        cam, _ = gc.generate_cam(pil, tf, target_class=1)      # clase 'seguro'
        cam = cv2.resize(cam, (C.W_MAP, C.H_MAP))              # como los mapas de mirada
        _guardar_mapa(cam, os.path.join(out_model, f"{iid}_gradcam"), pil)
    print(f"    saliencia CNN (Grad-CAM): {len(sub)} imgs -> {out_model}")


SALIENCIA = {"dino": _saliencia_dino, "cnn": _saliencia_cnn}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=["dino", "cnn"],
                    help="familias: dino cnn (saliencia soportada en ambas)")
    ap.add_argument("--saliency", action="store_true", help="ademas, mapas de saliencia (IA explicativa)")
    ap.add_argument("--max-images", type=int, default=0, help="cap de imagenes para saliencia (0=las 150)")
    args = ap.parse_args()
    familias = set(args.only)

    print("[1/3] Cargando las 150 del experimento (test independiente)...")
    exp = DD.cargar_experimento_df()
    if len(exp) == 0:
        sys.exit("No hay imagenes del experimento disponibles (revisa rutas / holdout json).")

    os.makedirs(OUT_DIR, exist_ok=True)
    resumen = []
    ckpts = sorted(glob.glob(os.path.join(MODELS_DIR, "**", "*.pth"), recursive=True))
    print(f"[2/3] {len(ckpts)} checkpoints encontrados; prediciendo sobre {len(exp)} imgs...")
    for p in ckpts:
        rel = os.path.relpath(p, ROOT).replace("\\", "/")
        fam = _familia(rel)
        if fam not in familias or fam not in PRED:
            continue
        nombre = os.path.splitext(os.path.basename(p))[0]
        try:
            yt, prob1, handle = PRED[fam](p, exp)
            pred = (prob1 >= 0.5).astype(int)
            met = binary_classification_metrics(np.asarray(yt), np.asarray(prob1))
            # CSV por imagen
            import csv as _csv
            with open(os.path.join(OUT_DIR, f"{nombre}_pred.csv"), "w", newline="") as f:
                w = _csv.writer(f); w.writerow(["image_id", "y_true", "prob_seguro", "pred"])
                ids = exp["image_id"].astype(str).tolist() if "image_id" in exp else list(range(len(yt)))
                for i in range(len(yt)):
                    w.writerow([ids[i], int(yt[i]), round(float(prob1[i]), 5), int(pred[i])])
            json.dump({"modelo": nombre, "familia": fam, "n": int(len(yt)), "metrics": met},
                      open(os.path.join(OUT_DIR, f"{nombre}_metrics.json"), "w"), indent=2)
            fila = {"modelo": nombre, "familia": fam, "n": len(yt)}
            fila.update({k: met.get(k) for k in ["accuracy", "f1", "roc_auc", "pr_auc"]})
            resumen.append(fila)
            print(f"  OK {rel}  acc={met['accuracy']:.3f} f1={met['f1']:.3f} roc_auc={met['roc_auc']}")

            if args.saliency and fam in SALIENCIA:
                out_model = os.path.join(OUT_DIR, "saliency", nombre)
                SALIENCIA[fam](handle, exp, out_model, args.max_images)
        except Exception as e:
            print(f"  FALLA {rel}: {type(e).__name__}: {e}")

    # tabla comparativa de las 150
    if resumen:
        import csv as _csv
        cols = ["modelo", "familia", "n", "accuracy", "f1", "roc_auc", "pr_auc"]
        with open(os.path.join(OUT_DIR, "comparacion_150.csv"), "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
            for r in sorted(resumen, key=lambda r: (r.get("roc_auc") or 0), reverse=True):
                w.writerow(r)
    print(f"\n[3/3] Listo. Predicciones y tabla en: {OUT_DIR}")
    if args.saliency:
        print(f"        Mapas de saliencia en: {os.path.join(OUT_DIR, 'saliency')}")


if __name__ == "__main__":
    main()
