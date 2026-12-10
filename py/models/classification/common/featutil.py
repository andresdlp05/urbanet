"""Extraccion de features con un backbone CONGELADO (compartido por kNN y ranking).

Un backbone (ver backbones.get_backbone) convierte imagen -> vector. Aqui pasamos las
imagenes UNA vez por ese extractor (sin gradiente) y devolvemos tensores en CPU.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

import config_dino as C


class _PathDS(Dataset):
    """Dataset minimo sobre una lista de rutas (sin etiqueta)."""
    def __init__(self, paths, transform):
        self.paths = list(paths)
        self.tf = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def extract_from_loader(spec, loader, device=None):
    """Recorre un DataLoader que entrega (img, y) y devuelve (X[N,D], y[N]) en CPU."""
    device = device or C.DEVICE
    ext = spec.extractor.to(device).eval()
    Xs, ys = [], []
    n = 0
    for x, y in loader:
        f = ext(x.to(device)).float().cpu()
        Xs.append(f)
        ys += list(np.asarray(y))
        n += len(y)
        print(f"\r[features {spec.name}] {n}", end="")
    print()
    return torch.cat(Xs), torch.as_tensor(ys)


@torch.no_grad()
def extract_from_paths(spec, paths, device=None, batch=None, workers=None):
    """Features de una lista de rutas (para pares). Devuelve X[N,D] en CPU, orden de `paths`."""
    device = device or C.DEVICE
    b = batch or max(64, C.BATCH)
    w = workers if workers is not None else C.WORKERS
    ext = spec.extractor.to(device).eval()
    dl = DataLoader(_PathDS(paths, spec.transform), batch_size=b, shuffle=False, num_workers=w)
    Xs, n = [], 0
    for x in dl:
        Xs.append(ext(x.to(device)).float().cpu())
        n += len(x)
        print(f"\r[features {spec.name}] {n}/{len(paths)}", end="")
    print()
    return torch.cat(Xs)
