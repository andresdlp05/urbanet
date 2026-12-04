# -*- coding: utf-8 -*-
"""
Opcion A (fiel): empaqueta la saliencia DINO como una ENTREGA gradcam* para la app
de analisis de clickexp. Genera, condicionando a CADA clase, el judgment-map
(Grad-CAM para ViT) de las 150 imagenes de Rio y lo escribe en el formato que lee
clickexp/analisis/gradcam.py:

    <clickexp>/data/gradcam_dino_<backbone>_<frozen|finetune>_<SPLIT>/
        gradcam_safe.npz      claves "0".."149" -> mapa 2D (300x400), target = logit "seguro"
        gradcam_unsafe.npz    claves "0".."149" -> mapa 2D (300x400), target = logit "inseguro"
        predictions.csv       image,image_id,pred_class,p_safe
        MANIFEST.json         {method, model, layer, classes, images}

Al recargar la pagina de analisis, el modelo aparece solo en el desplegable
(/api/gradcam/models). No hay que tocar codigo de la app.

Uso (desde la raiz de urbanet, con el venv del proyecto):
    venv/Scripts/python.exe scripts/export_dino_to_clickexp.py
    venv/Scripts/python.exe scripts/export_dino_to_clickexp.py --backbone v1 --caso A
    venv/Scripts/python.exe scripts/export_dino_to_clickexp.py --out "D:/ruta/clickexp/data"

Por defecto: backbone v2 (dinov2_vits14_reg), caso B (finetune), salida a
    C:/Users/vdela/Desktop/eurovis/clickexp/data
(se cambia con --out o la variable de entorno CLICKEXP_DATA).
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # evita el blowup de RAM de OpenBLAS
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))

import config_dino as C                                         # noqa: E402
from models.classification.dino.classifier import DinoClassifier  # noqa: E402
from models.classification.dino import backbone as B           # noqa: E402
from models.explainers import dino_attention as DA             # noqa: E402  (attention_map / judgment_map)
from utils import dino_data as DD                               # noqa: E402

# clase 1 = seguro, clase 0 = inseguro  (dino_data: target = (safety > 5.0))
SAFE_IDX, UNSAFE_IDX = 1, 0


def judgment_map_for_class(clf, x, cls_idx):
    """
    Grad-CAM para ViT condicionado a la clase pedida. Activaciones = ENTRADA del ultimo
    bloque (blocks[-1].norm1): ahi la atencion del bloque aun mezcla [CLS] con los parches,
    asi que el gradiente del logit respecto a las posiciones de parche NO es nulo (en la
    salida del bloque, el LayerNorm por-token lo anularia). Pondera cada parche por el
    gradiente medio del logit. Devuelve un mapa 2D (H_MAP, W_MAP) normalizado 0-1.
    """
    model, version, head = clf.model, clf.version, clf.head
    x = x.clone().to(C.DEVICE)
    gh = gw = x.shape[-1] // (14 if version == "v2" else 16)

    cap = {}

    def hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out          # [1, T, D]
        h.retain_grad()
        cap["h"] = h

    objetivo = model.blocks[-1].norm1 if hasattr(model.blocks[-1], "norm1") else model.blocks[-1]
    handle = objetivo.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            if version == "v2":
                cls = model.forward_features(x)["x_norm_clstoken"]
            else:
                cls = model.get_intermediate_layers(x, n=1)[0][:, 0]
            target = head(cls)[0, cls_idx]
            model.zero_grad(set_to_none=True)
            head.zero_grad(set_to_none=True)
            target.backward()
    finally:
        handle.remove()

    h = cap["h"]                                                # [1, T, D]
    g = h.grad[0]                                               # [T, D]
    patch = slice(h.shape[1] - gh * gw, None)                   # parches = ultimos gh*gw tokens
    A, G = h[0][patch], g[patch]                                # [N, D], [N, D]
    weights = G.mean(0)                                         # Grad-CAM: alpha_k = media espacial del grad
    cam = F.relu((A * weights).sum(-1)).reshape(gh, gw).detach().cpu().numpy()
    cam = cam - cam.min()
    return B.upscale(cam / (cam.max() + 1e-12))                 # (300, 400), 0-1


def pred_and_probs(clf, x):
    """Clase predicha ('safe'|'unsafe') y p_safe (softmax de la clase segura)."""
    with torch.no_grad():
        cls = B.cls_feature(clf.model, clf.version, x.to(C.DEVICE))
        probs = torch.softmax(clf.head(cls), dim=1)[0].float().cpu().numpy()
    p_safe = float(probs[SAFE_IDX])
    pred = "safe" if int(probs.argmax()) == SAFE_IDX else "unsafe"
    return pred, p_safe


def _ids_rio():
    stems = {p.stem for ext in ("*.jpg", "*.JPG", "*.jpeg", "*.png")
             for p in C.IMAGES_RJ.glob(ext)}
    return sorted((s for s in stems if s.isdigit()), key=int)   # solo 0..149 (ignora PNG sueltos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["v1", "v2"], default="v2",
                    help="v2 = dinov2_vits14_reg (por defecto), v1 = dino_vits16")
    ap.add_argument("--caso", choices=["A", "B"], default=None,
                    help="A = frozen (linear probe), B = finetune. Por defecto: B (judgment) o A (--attention)")
    ap.add_argument("--attention", action="store_true",
                    help="mapa = atencion cruda [CLS] del backbone DINO (sin cabeza), no el judgment-map. "
                         "Es el mismo mapa para 'safe' y 'unsafe' (no condicionado a clase). Pensado para DINO v1.")
    ap.add_argument("--out", default=os.environ.get(
        "CLICKEXP_DATA", r"C:\Users\vdela\Desktop\eurovis\clickexp\data"),
        help="carpeta data/ de clickexp donde se crea la entrega")
    args = ap.parse_args()

    backbone = C.DINO_V2 if args.backbone == "v2" else C.DINO_V1
    caso = args.caso or ("A" if args.attention else "B")        # atencion: backbone congelado = DINO puro
    etq = "frozen" if caso == "A" else "finetune"

    clf = DinoClassifier.load(backbone, caso)
    if clf is None:
        f = C.WEIGHTS_DIR / f"dino_{backbone}_{etq}_{C.SPLIT}.pth"
        sys.exit(f"No encontre el checkpoint {f}. Entrena primero o cambia --backbone/--caso.")
    if clf.n_out != 2:
        sys.exit(f"El checkpoint es de {clf.n_out} salida(s); esta exportacion es para clasificacion 2 clases.")
    clf.model.eval(); clf.head.eval()
    if not args.attention:
        # El judgment-map necesita el grafo hasta los tokens: eso exige que el backbone pida
        # gradiente. zero_grad(set_to_none) en cada llamada evita que se acumulen (no agota RAM).
        for p in clf.model.parameters():
            p.requires_grad_(True)

    data_dir = Path(args.out)
    if not data_dir.is_dir():
        sys.exit(f"No existe la carpeta de clickexp: {data_dir} (usa --out o CLICKEXP_DATA).")
    tipo = "attention" if args.attention else etq
    name = f"gradcam_dino_{backbone}_{tipo}_{C.SPLIT}"
    out = data_dir / name
    out.mkdir(parents=True, exist_ok=True)

    # image_id (hash PlacePulse) desde una entrega previa, si la hay (clickexp no lo necesita)
    img2hash = {}
    prev = data_dir / "gradcam_vgg16_gap_best_model_ALL_V3" / "predictions.csv"
    if prev.exists():
        with open(prev, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("image_id"):
                    img2hash[int(r["image"])] = r["image_id"]

    ids = _ids_rio()
    print(f"Modelo: {backbone} ({tipo}, {C.SPLIT}) | {len(ids)} imgs | device={C.DEVICE}")
    safe_maps, unsafe_maps, preds = {}, {}, []
    for img in ids:
        x = DD.preprocess(DD.open_rio_image(img))
        if args.attention:                                     # atencion cruda [CLS]: un solo mapa (no por clase)
            amap = DA.attention_map(clf, x).astype(np.float32)
            safe_maps[str(img)] = unsafe_maps[str(img)] = amap
        else:
            safe_maps[str(img)] = judgment_map_for_class(clf, x, SAFE_IDX).astype(np.float32)
            unsafe_maps[str(img)] = judgment_map_for_class(clf, x, UNSAFE_IDX).astype(np.float32)
        pred, p_safe = pred_and_probs(clf, x)
        preds.append({"image": img, "image_id": img2hash.get(int(img), ""),
                      "pred_class": pred, "p_safe": round(p_safe, 6)})
        if C.DEVICE == "cuda":
            torch.cuda.empty_cache()
        print(f"\r  {len(preds)}/{len(ids)}", end="")
    print()

    np.savez_compressed(out / "gradcam_safe.npz", **safe_maps)
    np.savez_compressed(out / "gradcam_unsafe.npz", **unsafe_maps)
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "image_id", "pred_class", "p_safe"])
        w.writeheader()
        w.writerows(sorted(preds, key=lambda r: int(r["image"])))
    v = "v2" if args.backbone == "v2" else "v1"
    if args.attention:
        manifest = {
            "method": "DINO self-attention ([CLS], cruda)",
            "model": f"DINO{v} {backbone} (atencion {('v1 [CLS]' if v == 'v1' else 'v2 PCA')}, {C.SPLIT})",
            "layer": "atencion [CLS] del ultimo bloque (Caron 2021)" if v == "v1"
                     else "1er componente PCA de los patch tokens (Oquab 2023)",
            "classes": {"safe": "= mapa de atencion (no condicionado a clase)",
                        "unsafe": "= mapa de atencion (no condicionado a clase)"},
            "nota": "La atencion cruda no depende de la clase: 'safe' y 'unsafe' son el MISMO mapa. "
                    "La prediccion del titulo viene de la cabeza; el mapa, del backbone.",
            "images": len(ids),
        }
    else:
        manifest = {
            "method": "Grad-CAM (ViT judgment-map)",
            "model": f"DINO{v} {backbone} ({etq}, {C.SPLIT})",
            "layer": "tokens de parche del ultimo bloque (patch 14)" if v == "v2"
                     else "tokens de parche (get_intermediate_layers, patch 16)",
            "classes": {"safe": "segura (safety > 5)", "unsafe": "insegura"},
            "images": len(ids),
        }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    n_safe = sum(p["pred_class"] == "safe" for p in preds)
    print(f"OK -> {out}")
    print(f"  gradcam_safe.npz / gradcam_unsafe.npz: {len(ids)} mapas 300x400")
    print(f"  predicciones: {n_safe} seguras, {len(preds) - n_safe} inseguras")
    print(f"  Recarga la pagina de analisis: '{name}' aparece en el desplegable de modelos.")


if __name__ == "__main__":
    main()
