"""
Punto unico de ejecucion de DINO: lo usan los notebooks (import) y los scripts (CLI).
    from dino_run import train, explain
    train(["A"])          # entrena Caso A (v1 y v2); ["A","B"] para ambos
    explain()             # genera mapas + metricas (todas las imagenes de Rio)
    explain(["0","39"])   # solo esas imagenes
Asi el notebook no shellea a ../scripts (sin problemas de rutas relativas).
"""
import json
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import config_dino as C
    from models.classification.dino.classifier import DinoClassifier
    from models.explainers import dino_attention as DA
    from utils import dino_data as DD
    from utils import gaze_maps as GM
except Exception:                                       # importado como py.dino_run
    from . import config_dino as C                      # type: ignore
    from .models.classification.dino.classifier import DinoClassifier
    from .models.explainers import dino_attention as DA
    from .utils import dino_data as DD
    from .utils import gaze_maps as GM

FOLDER = {C.DINO_V1: "dino_v1", C.DINO_V2: "dino_v2"}


# ================================================================= TRAIN =======
def train(casos=("A",), csv=None):
    casos = [c for c in casos if c in ("A", "B")] or ["A"]
    if not C.SCORES_CSV.exists() and csv is None:
        raise FileNotFoundError(f"Falta el CSV de puntajes en {C.SCORES_CSV} (DINO_SCORES_CSV).")
    dl_tr, dl_va = DD.build_loaders(csv)
    resumen = {}
    for caso in casos:
        for backbone in (C.DINO_V1, C.DINO_V2):
            print(f"\n===== {backbone} · Caso {caso} =====")
            clf = DinoClassifier(backbone).train(dl_tr, dl_va, caso=caso)
            clf.save(caso)                                   # GUARDA PRIMERO: protege el entrenamiento
            if C.DEVICE == "cuda":
                torch.cuda.empty_cache()
            try:
                resumen[f"{backbone}_caso{caso}"] = clf.evaluate(dl_va)
            except Exception as e:                           # un crash al evaluar NO pierde el checkpoint
                print(f"[aviso] evaluate fallo: {e}\n  El checkpoint YA quedo guardado; sigo.")
                resumen[f"{backbone}_caso{caso}"] = {"error": str(e)}
            if C.DEVICE == "cuda":
                torch.cuda.empty_cache()
            (C.WEIGHTS_DIR / "dino_train_metrics.json").write_text(json.dumps(resumen, indent=2))
    (C.WEIGHTS_DIR / "dino_train_metrics.json").write_text(json.dumps(resumen, indent=2))
    print("\nMetricas de validacion:", json.dumps(resumen, indent=2))
    print("Checkpoints en", C.WEIGHTS_DIR)
    return resumen


# =============================================================== EXPLAIN =======
def _ids_rio():
    stems = {p.stem for ext in ("*.jpg", "*.JPG", "*.jpeg", "*.png") for p in C.IMAGES_RJ.glob(ext)}
    return sorted(stems, key=lambda s: int(s) if s.isdigit() else s)


def _guardar(mapa, modelo, variante, img, etq=""):
    base = C.OUT_DIR / modelo / variante
    (base / "saliency" / "npz").mkdir(parents=True, exist_ok=True)
    (base / "saliency" / "png").mkdir(parents=True, exist_ok=True)
    stem = f"{img}{('_'+etq) if etq else ''}"
    np.savez_compressed(base / "saliency" / "npz" / f"{stem}.npz", map=mapa)
    plt.imsave(base / "saliency" / "png" / f"{stem}.png", mapa, cmap="jet")


def _metricas(filas, modelo, variante):
    base = C.OUT_DIR / modelo / variante / "metrics"
    base.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(filas)
    df.to_csv(base / "metrics_por_imagen.csv", index=False)
    num = df.select_dtypes("number")
    (df.groupby("caso")[num.columns].mean().round(3) if "caso" in df
     else num.mean().round(3).to_frame().T).to_csv(base / "metrics_resumen.csv")


def explain(ids=None):
    imgs = list(ids) if ids else _ids_rio()
    entrenados = {}
    for bb in (C.DINO_V1, C.DINO_V2):
        for caso in ("A", "B"):
            m = DinoClassifier.load(bb, caso)
            if m is not None:
                entrenados[(bb, caso)] = m
    base_bb = {}
    for bb in (C.DINO_V1, C.DINO_V2):
        base_bb[bb] = next((entrenados[(bb, c)] for c in ("A", "B") if (bb, c) in entrenados),
                           DinoClassifier(bb))

    filas = {(FOLDER[bb], v): [] for bb in base_bb
             for v in ("initial", "aligned_all", "aligned_fixations")}

    for img in imgs:
        try:
            x = DD.preprocess(DD.open_rio_image(img))
        except FileNotFoundError as e:
            print(e); continue
        Gall = GM.load_human_map(img, "all")
        Gfix = GM.load_human_map(img, "fixations")

        for bb, clf in base_bb.items():
            S = DA.attention_map(clf, x)
            _guardar(S, FOLDER[bb], "initial", img)
            fila = {"img": img}
            if Gall is not None: fila |= {f"all_{k}": v for k, v in GM.compare(S, Gall).items()}
            if Gfix is not None: fila |= {f"fix_{k}": v for k, v in GM.compare(S, Gfix).items()}
            filas[(FOLDER[bb], "initial")].append(fila)

        for (bb, caso), clf in entrenados.items():
            S = DA.judgment_map(clf, x)
            etq = "frozen" if caso == "A" else "finetune"
            for variante, Gh in (("aligned_all", Gall), ("aligned_fixations", Gfix)):
                _guardar(S, FOLDER[bb], variante, img, etq)
                if Gh is not None:
                    filas[(FOLDER[bb], variante)].append({"img": img, "caso": caso, **GM.compare(S, Gh)})
        print(f"img {img} ok")

    print(f"\nIoU azar = {GM.IOU_CHANCE:.3f}")
    for (modelo, variante), f in filas.items():
        if f:
            _metricas(f, modelo, variante)
            print(f"  {modelo}/{variante}: {len(f)} imgs -> {C.OUT_DIR/modelo/variante/'metrics'}")
