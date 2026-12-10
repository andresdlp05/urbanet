"""
ADAPTADOR DE DATOS para scores_all.csv (Place Pulse, todas las ciudades).
CSV real: separador ';', columna de imagen 'image_path' = 'Ciudad/<id>.JPG',
columna de puntaje 'safety' en escala ~0-10. Las imagenes de entrenamiento viven
en DATA/pp2/images/<Ciudad>/...; las de eye tracking en DATA/pp2/Rio/*.JPG.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
from pathlib import Path

try:
    import config_dino as C
except Exception:
    from .. import config_dino as C   # type: ignore

_NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TF = transforms.Compose([transforms.Resize((C.IMG_SIZE, C.IMG_SIZE)),
                         transforms.ToTensor(), _NORM])
_EXTS = (".jpg", ".JPG", ".jpeg", ".png", ".PNG")


def preprocess(pil):
    return TF(pil.convert("RGB"))[None].to(C.DEVICE)


def open_rio_image(img_id):
    """Imagen de eye tracking: data/pp2/Rio/<id>.JPG (prueba varias extensiones)."""
    for ext in _EXTS:
        f = C.IMAGES_RJ / f"{img_id}{ext}"
        if f.exists():
            return Image.open(f).convert("RGB")
    raise FileNotFoundError(f"No encontre la imagen {img_id} en {C.IMAGES_RJ}")


def _cargar_confianza_safety():
    """Mapa image_id -> (num_votes, trueskill_std) del estudio safety, leido de qscores.tsv."""
    p = Path(C.QSCORES_TSV)
    if not p.exists():
        print(f"[confianza] AVISO: no existe {p}; filtro de confianza desactivado")
        return {}
    q = pd.read_csv(p, sep="\t")
    std_col = next((c for c in q.columns if "std" in c.lower()), None)
    if std_col is None or "num_votes" not in q.columns or "study_id" not in q.columns:
        print("[confianza] AVISO: qscores.tsv sin columnas esperadas; filtro desactivado")
        return {}
    q = q[q["study_id"].astype(str) == str(C.SAFETY_STUDY_ID)]
    return dict(zip(q["location_id"].astype(str),
                    zip(q["num_votes"].astype(int), q[std_col].astype(float))))


def _cargar_holdout_experimento():
    """IDs de las 150 imagenes del experimento HoloLens (+2 duplicados) a excluir."""
    import json
    p = Path(C.EXP_HOLDOUT_JSON)
    if not p.exists():
        print(f"[test-holdout] AVISO: no existe {p}; NO se excluye el experimento")
        return set()
    d = json.loads(p.read_text())
    return set(map(str, d.get("experiment_ids", []))) | set(map(str, d.get("duplicates", [])))


def _ids_de(df, col_img):
    """Serie de image_id: usa la columna 'image_id' o la deriva del basename del path."""
    import os
    if "image_id" in df.columns:
        return df["image_id"].astype(str)
    return df[col_img].astype(str).apply(lambda p: os.path.splitext(os.path.basename(p))[0])


def _preparar_df(csv):
    """Replica la logica de PlacePulse.DataPreparation/TaskPreparation (divide_by='delta')."""
    import os
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(csv, sep=C.CSV_SEP)
    col_img = C.IMG_COL if C.IMG_COL in df else df.columns[-1]
    col_y   = C.SCORE_COL if C.SCORE_COL in df else "safety"

    if C.TRAIN_CITY and "city" in df:                       # "" = todas las ciudades (ALL)
        df = df[df["city"] == C.TRAIN_CITY].copy()
    df = df[df[col_y] > 0].copy()                           # quita safety==0 (igual que PlacePulse)

    # filtro de CONFIANZA de la etiqueta (TrueSkill std / num_votes del estudio safety)
    if C.MAX_STD is not None or C.MIN_VOTES is not None:
        conf = _cargar_confianza_safety()
        if conf:
            if "image_id" in df.columns:
                ids = df["image_id"].astype(str)
            else:                                            # derivar id del image_path (Ciudad/<id>.JPG)
                ids = df[col_img].astype(str).apply(lambda p: os.path.splitext(os.path.basename(p))[0])
            def _ok(iid):
                v = conf.get(str(iid))
                if v is None:
                    return False                             # sin datos de voto -> no confiable
                nv, sd = v
                if C.MIN_VOTES is not None and nv < C.MIN_VOTES:
                    return False
                if C.MAX_STD is not None and sd > C.MAX_STD:
                    return False
                return True
            before = len(df)
            df = df[ids.map(_ok).values].copy()
            print(f"[confianza] max_std={C.MAX_STD} min_votes={C.MIN_VOTES}: "
                  f"{before} -> {len(df)} imgs (excluidas {before - len(df)})")

    # TEST INDEPENDIENTE: excluir las 150 del experimento HoloLens (+2 dups) de train/val
    if C.EXCLUDE_EXPERIMENT:
        excl = _cargar_holdout_experimento()
        if excl:
            ids = _ids_de(df, col_img)
            before = len(df)
            df = df[~ids.isin(excl)].copy()
            print(f"[test-holdout] excluidas {before - len(df)} imgs del experimento "
                  f"(150 HoloLens + duplicados): {before} -> {len(df)}")

    # filter_delta: top DELTA% + bottom DELTA% por puntaje (descarta el medio)
    if C.DELTA < 0.5:
        n = int(len(df) * C.DELTA)
        df = pd.concat([df.nlargest(n, col_y), df.nsmallest(n, col_y)], ignore_index=True)

    df["_path"] = df[col_img].astype(str).apply(lambda p: str(C.TRAIN_IMAGES / p))
    df = df[df["_path"].apply(os.path.exists)].reset_index(drop=True)
    if len(df) == 0:
        raise RuntimeError(f"Ninguna imagen del CSV existe bajo {C.TRAIN_IMAGES}. "
                           f"Revisa DINO_TRAIN_IMAGES o el formato de image_path.")

    if C.MAX_TRAIN and len(df) > C.MAX_TRAIN:                         # prueba rapida: submuestra
        df = df.sample(n=C.MAX_TRAIN, random_state=C.SEED).reset_index(drop=True)
        print(f"[datos] submuestreado a {len(df)} imgs (DINO_MAX_TRAIN)")

    if "class" in C.ML_TASK.lower():
        df["target"] = (df[col_y] > C.BIN_THRESH).astype(np.int64)   # 1=seguro si safety>5.0
        strat = df["target"]
        print(f"[datos] {len(df)} imgs | seguro={int(df.target.sum())} "
              f"inseguro={int((df.target == 0).sum())} (safety>{C.BIN_THRESH}; delta={C.DELTA}; "
              f"ciudad={C.TRAIN_CITY or 'ALL'})")
    else:
        df["target"] = df[col_y].astype(np.float32)                  # regresion: safety crudo
        strat = None
        print(f"[datos] {len(df)} imgs | regresion (safety crudo) | ciudad={C.TRAIN_CITY or 'ALL'}")

    tr, va = train_test_split(df, test_size=C.VAL_FRAC, stratify=strat, random_state=C.SEED)
    return tr.reset_index(drop=True), va.reset_index(drop=True)


class _DF(Dataset):
    def __init__(self, df, transform):
        self.paths = df["_path"].tolist(); self.y = df["target"].tolist(); self.tf = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.y[i]


def build_loaders(csv=None):
    tr_df, va_df = _preparar_df(csv or C.SCORES_CSV)
    return (DataLoader(_DF(tr_df, TF), batch_size=C.BATCH, shuffle=True, num_workers=C.WORKERS),
            DataLoader(_DF(va_df, TF), batch_size=C.BATCH, num_workers=C.WORKERS))


def cargar_experimento_df(csv=None):
    """Las 150 imagenes del experimento HoloLens como TEST independiente (con _path + target).
    Son justamente las excluidas de train/val -> aqui se recuperan para la prediccion final."""
    import os, json
    p = Path(C.EXP_HOLDOUT_JSON)
    exp_ids = set(map(str, json.loads(p.read_text()).get("experiment_ids", []))) if p.exists() else set()
    df = pd.read_csv(csv or C.SCORES_CSV, sep=C.CSV_SEP)
    col_img = C.IMG_COL if C.IMG_COL in df else df.columns[-1]
    col_y   = C.SCORE_COL if C.SCORE_COL in df else "safety"
    df = df[_ids_de(df, col_img).isin(exp_ids)].copy()
    df["_path"] = df[col_img].astype(str).apply(lambda p: str(C.TRAIN_IMAGES / p))
    df = df[df["_path"].apply(os.path.exists)].reset_index(drop=True)
    if "class" in C.ML_TASK.lower():
        df["target"] = (df[col_y] > C.BIN_THRESH).astype(np.int64)
    else:
        df["target"] = df[col_y].astype(np.float32)
    print(f"[test-holdout] experimento: {len(df)} imgs disponibles para prediccion")
    return df
