#!/usr/bin/env python
"""Prediccion + IA explicativa (saliencia) sobre las 150 imagenes del experimento HoloLens.

Esas 150 (+2 dups) se EXCLUYERON de train/val en TODOS los modelos (ver utils.dino_data).
Aqui se recuperan como test independiente y, por cada checkpoint entrenado, se produce:

  1) PREDICCION  -> outputs/experiment/<modelo>_pred.csv + _metrics.json  (+ comparacion_150.csv)
     prob_seguro, clase y metricas (accuracy, F1, ROC-AUC, PR-AUC) contra la etiqueta real.

  2) SALIENCIA (--saliency, "IA explicativa") = donde mira cada modelo. Metodo por arquitectura:
       - CNN / ConvNeXt / SSL-ResNet (conv)   -> Grad-CAM (ultima Conv2d, automatica)
       - CLIP / Swin / DINOv2 (del marco, ViT) -> oclusion (agnostica: siempre funciona)
       - DINO clasico (DinoClassifier)         -> atencion cruda + Grad-CAM-ViT (judgment)
     Cada mapa se guarda .npy (reescalado a H_MAP x W_MAP, como los mapas de mirada) + overlay .png
     en outputs/experiment/saliency/<modelo>/.

El script detecta el tipo de cada checkpoint automaticamente:
  - dict con head/name/backbone      -> DINO clasico
  - state_dict con claves extractor. -> marco comun (clip/dinov2/swin/ssl/convnext/cnn-gap/dino*)
  - cualquier otro                   -> CNN clasico (ConvolutionClassifier)

Uso (HPC, tras entrenar):
  python scripts/predict_experiment.py                      # prediccion de todos
  python scripts/predict_experiment.py --saliency           # + mapas de saliencia
  python scripts/predict_experiment.py --saliency --max-images 10   # prueba rapida
  python scripts/predict_experiment.py --only convnext clip dino    # subconjunto por familia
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
DEVICE = C.DEVICE

# familias del marco comun cuyo extractor es convolucional -> Grad-CAM
CONV_FAMS = {"convnext", "ssl", "cnn", "resnet", "resnet50", "vgg16", "vgg16_gap"}


# ========================================================= DATASET auxiliar =====
class _ImgDS(torch.utils.data.Dataset):
    """Aplica un transform (PIL->tensor) a df['_path'] con etiqueta df['target']."""
    def __init__(self, df, tf):
        self.p = df["_path"].tolist()
        self.y = df["target"].tolist()
        self.tf = tf
    def __len__(self):
        return len(self.p)
    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert("RGB")), self.y[i]


# ===================================================== CARGA + PREDICCION ========
def _sniff(obj):
    """Clasifica un checkpoint: 'dino' | 'common' | 'oldcnn'."""
    if isinstance(obj, dict) and {"head", "name"} <= set(obj) and "backbone" in obj:
        return "dino"
    if isinstance(obj, dict) and any(str(k).startswith("extractor.") for k in obj):
        return "common"
    return "oldcnn"


def _load(path, family):
    """Devuelve (handle, kind). handle depende del kind (ver _predict/_saliency)."""
    obj = torch.load(path, map_location=DEVICE, weights_only=False)
    kind = _sniff(obj)

    if kind == "dino":
        from models.classification.dino.classifier import DinoClassifier
        clf = DinoClassifier(obj["name"])
        if obj.get("backbone") is not None:
            clf.model.load_state_dict(obj["backbone"])
        clf.head.load_state_dict(obj["head"])
        clf.model.eval(); clf.head.eval()
        return clf, kind

    if kind == "common":
        from models.classification.common import backbones as BB
        from models.classification.common.train import Net
        spec = BB.get_backbone(family)               # family = carpeta: convnext/clip/swin/...
        net = Net(spec, frozen=False).to(DEVICE)     # frozen=False -> gradientes vivos (Grad-CAM)
        net.load_state_dict(obj)
        net.eval()
        return (net, spec.transform), kind

    # oldcnn (ConvolutionClassifier)
    from models.classification.cnn import ConvolutionClassifier
    from models.datasets.transformations import ImageTransforms
    name = "resnet50" if "resnet50" in path.lower() else "vgg16_gap"
    tm = ConvolutionClassifier(model_name=name, num_classes=2)
    tm.to_device(DEVICE)
    tm.model.load_state_dict(obj)
    tf = ImageTransforms().get(model_name=name)["val"]
    return (tm, tf), kind


def _predict(handle, kind, df):
    """Devuelve (y_true, prob_clase_seguro) para las imagenes de df."""
    if kind == "dino":
        dl = DataLoader(DD._DF(df, DD.TF), batch_size=C.BATCH, num_workers=C.WORKERS)
        yt, prob1 = handle.predict_proba(dl)
        return np.asarray(yt), np.asarray(prob1)

    if kind == "common":
        net, tf = handle
        dl = DataLoader(_ImgDS(df, tf), batch_size=32, num_workers=C.WORKERS)
        ys, ps = [], []
        with torch.no_grad():
            for x, y in dl:
                prob1 = torch.softmax(net(x.to(DEVICE)), 1)[:, 1]
                ys += list(y); ps += prob1.cpu().tolist()
        return np.asarray(ys), np.asarray(ps)

    # oldcnn
    tm, tf = handle
    dl = DataLoader(_ImgDS(df, tf), batch_size=32, num_workers=C.WORKERS)
    yt, prob1 = tm.predict_proba(dl)
    return np.asarray(yt), np.asarray(prob1)


# ============================================================== SALIENCIA ========
def _norm(a):
    a = a - a.min()
    return a / a.max() if a.max() > 0 else a


class _GradCAM:
    """Grad-CAM generico: engancha la ULTIMA Conv2d del modelo. Sirve para
    VGG, ResNet(SSL) y ConvNeXt (su dwconv 7x7 es la ultima Conv2d espacial)."""
    def __init__(self, model):
        self.model = model.eval()
        self.layer = self._ultima_conv(model)
        self.A = self.G = None
        self.layer.register_forward_hook(lambda m, i, o: setattr(self, "A", o))
        self.layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "G", go[0].detach()))

    @staticmethod
    def _ultima_conv(model):
        last = None
        for m in model.modules():
            if isinstance(m, torch.nn.Conv2d):
                last = m
        if last is None:
            raise ValueError("el modelo no tiene Conv2d (usa oclusion)")
        return last

    def __call__(self, x, cls=1):
        self.model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)           # asegura flujo de gradiente hasta la conv
        logits = self.model(x)
        logits[0, cls].backward()
        A, G = self.A[0], self.G[0]                 # [C,h,w]
        w = G.mean(dim=(1, 2))                       # pesos por canal
        cam = torch.relu((w[:, None, None] * A).sum(0))
        return _norm(cam.detach().cpu().numpy())     # [h,w] 0..1


@torch.no_grad()
def _occlusion(model, x, cls=1, grid=8):
    """Saliencia agnostica: cuanto cae la prob de 'seguro' al tapar cada celda."""
    model.eval()
    base = torch.softmax(model(x), 1)[0, cls].item()
    _, _, H, W = x.shape
    gh, gw = max(1, H // grid), max(1, W // grid)
    heat = np.zeros((grid, grid), dtype=np.float32)
    for i in range(grid):
        for j in range(grid):
            xo = x.clone()
            xo[:, :, i * gh:(i + 1) * gh, j * gw:(j + 1) * gw] = 0.0
            p = torch.softmax(model(xo), 1)[0, cls].item()
            heat[i, j] = max(0.0, base - p)
    return _norm(heat)


def _guardar_mapa(mapa, out_base, pil):
    """Reescala a H_MAP x W_MAP (como los mapas de mirada) y guarda .npy + overlay .png."""
    import cv2
    import matplotlib.pyplot as plt
    mapa = cv2.resize(mapa.astype(np.float32), (C.W_MAP, C.H_MAP))
    np.save(out_base + ".npy", mapa)
    plt.figure(figsize=(4, 3))
    plt.imshow(pil.resize((C.W_MAP, C.H_MAP)))
    plt.imshow(mapa, cmap="jet", alpha=0.45)
    plt.axis("off"); plt.tight_layout()
    plt.savefig(out_base + "_overlay.png", dpi=110, bbox_inches="tight"); plt.close()


def _id_pil(row):
    iid = str(row.get("image_id", os.path.splitext(os.path.basename(row["_path"]))[0]))
    return iid, Image.open(row["_path"]).convert("RGB")


def _saliency(handle, kind, family, df, out_model, max_n):
    os.makedirs(out_model, exist_ok=True)
    sub = df.head(max_n) if max_n else df

    if kind == "dino":
        from models.explainers import dino_attention as DA
        for _, row in sub.iterrows():
            iid, pil = _id_pil(row)
            x = DD.preprocess(pil)
            _guardar_mapa(DA.attention_map(handle, x), os.path.join(out_model, f"{iid}_attention"), pil)
            _guardar_mapa(DA.judgment_map(handle, x), os.path.join(out_model, f"{iid}_judgment"), pil)
        print(f"    saliencia DINO (attention+judgment): {len(sub)} -> {out_model}")
        return

    # marco comun / oldcnn
    net, tf = handle
    es_conv = (kind == "oldcnn") or (family in CONV_FAMS)
    metodo = "gradcam" if es_conv else "occlusion"
    gc = _GradCAM(net) if es_conv else None
    for _, row in sub.iterrows():
        iid, pil = _id_pil(row)
        x = tf(pil).unsqueeze(0).to(DEVICE)
        mapa = gc(x, cls=1) if es_conv else _occlusion(net, x, cls=1)
        _guardar_mapa(mapa, os.path.join(out_model, f"{iid}_{metodo}"), pil)
    print(f"    saliencia {metodo} ({family}): {len(sub)} -> {out_model}")


# =================================================================== MAIN ========
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None,
                    help="familias a incluir (p.ej. convnext clip dino); def: todas")
    ap.add_argument("--saliency", action="store_true", help="ademas, mapas de saliencia (IA explicativa)")
    ap.add_argument("--max-images", type=int, default=0, help="cap de imagenes para saliencia (0=las 150)")
    args = ap.parse_args()
    solo = set(args.only) if args.only else None

    print("[1/3] Cargando las 150 del experimento (test independiente)...")
    exp = DD.cargar_experimento_df()
    if len(exp) == 0:
        sys.exit("No hay imagenes del experimento disponibles (revisa rutas / holdout json).")
    ids = exp["image_id"].astype(str).tolist() if "image_id" in exp else list(range(len(exp)))

    os.makedirs(OUT_DIR, exist_ok=True)
    resumen = []
    ckpts = sorted(glob.glob(os.path.join(MODELS_DIR, "**", "*.pth"), recursive=True))
    print(f"[2/3] {len(ckpts)} checkpoints; prediciendo sobre {len(exp)} imgs...")
    import csv as _csv
    for p in ckpts:
        rel = os.path.relpath(p, ROOT).replace("\\", "/")
        family = os.path.basename(os.path.dirname(os.path.dirname(p))).lower()  # models/pp2/<family>/Qscores
        if solo and family not in solo:
            continue
        nombre = os.path.splitext(os.path.basename(p))[0]
        try:
            handle, kind = _load(p, family)
            yt, prob1 = _predict(handle, kind, exp)
            pred = (prob1 >= 0.5).astype(int)
            met = binary_classification_metrics(np.asarray(yt), np.asarray(prob1))
            with open(os.path.join(OUT_DIR, f"{nombre}_pred.csv"), "w", newline="") as f:
                w = _csv.writer(f); w.writerow(["image_id", "y_true", "prob_seguro", "pred"])
                for i in range(len(yt)):
                    w.writerow([ids[i], int(yt[i]), round(float(prob1[i]), 5), int(pred[i])])
            json.dump({"modelo": nombre, "familia": family, "kind": kind, "n": int(len(yt)), "metrics": met},
                      open(os.path.join(OUT_DIR, f"{nombre}_metrics.json"), "w"), indent=2)
            fila = {"modelo": nombre, "familia": family, "kind": kind, "n": len(yt)}
            fila.update({k: met.get(k) for k in ["accuracy", "f1", "roc_auc", "pr_auc"]})
            resumen.append(fila)
            print(f"  OK [{kind:6}] {rel}  acc={met['accuracy']:.3f} f1={met['f1']:.3f} roc_auc={met['roc_auc']}")

            if args.saliency:
                _saliency(handle, kind, family, exp,
                          os.path.join(OUT_DIR, "saliency", nombre), args.max_images)
        except Exception as e:
            print(f"  FALLA {rel}: {type(e).__name__}: {e}")

    if resumen:
        cols = ["modelo", "familia", "kind", "n", "accuracy", "f1", "roc_auc", "pr_auc"]
        with open(os.path.join(OUT_DIR, "comparacion_150.csv"), "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
            for r in sorted(resumen, key=lambda r: (r.get("roc_auc") or 0), reverse=True):
                w.writerow(r)
    print(f"\n[3/3] Listo. Predicciones y tabla en: {OUT_DIR}")
    if args.saliency:
        print(f"        Mapas de saliencia en: {os.path.join(OUT_DIR, 'saliency')}")


if __name__ == "__main__":
    main()
