"""Carga de datos para el benchmark.

Reutiliza utils.dino_data._preparar_df -> MISMO split train/val, MISMO filtro delta y
MISMA binarizacion (safety > BIN_THRESH) que usa DINO. Lo unico que cambia por modelo es
el 'transform' (cada backbone quiere su propia normalizacion / tamano).
"""
from __future__ import annotations

from PIL import Image
from torch.utils.data import Dataset, DataLoader

import config_dino as C
from utils import dino_data as DD


class ImageDF(Dataset):
    """Dataset sobre el DataFrame preparado (_path + target binario)."""

    def __init__(self, df, transform):
        self.paths = df["_path"].tolist()
        self.y = df["target"].tolist()
        self.tf = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), int(self.y[i])


def build_loaders(transform, csv=None, batch=None, workers=None):
    """Devuelve (train_loader, val_loader) con el split identico al de DINO.

    `transform` es el preprocesado propio del backbone (ver backbones.get_backbone).
    """
    tr_df, va_df = DD._preparar_df(csv or C.SCORES_CSV)
    b = batch or C.BATCH
    w = workers if workers is not None else C.WORKERS
    tr = DataLoader(ImageDF(tr_df, transform), batch_size=b, shuffle=True, num_workers=w)
    va = DataLoader(ImageDF(va_df, transform), batch_size=b, shuffle=False, num_workers=w)
    return tr, va


def paths_and_targets(csv=None):
    """(train_df, val_df) crudos, por si un modelo (p.ej. VLM zero-shot) no usa DataLoader."""
    return DD._preparar_df(csv or C.SCORES_CSV)
