"""
Mapas de mirada del HoloLens y metricas saliencia-vs-mirada.
Primero intenta CARGAR las matrices humanas ya calculadas en outputs/Rio/human/
(que es lo que tu proyecto ya tiene); si no las encuentra, las reconstruye desde
un CSV de fijaciones. Las metricas CC/SIM/KL/NSS/IoU son las mismas que usa
comparacion_mapas.ipynb (no estan en models/metrics/metrics.py, que solo trae
desempeno del modelo y el IoU-vs-segmentacion).
"""
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter

try:
    import config_dino as C
except Exception:
    from .. import config_dino as C   # type: ignore


# ---------------------------------------------- cargar matriz humana existente --
def load_human_map(img_id, variant="fixations"):
    """
    Busca la matriz de mirada ya calculada en HUMAN_DIR/<variant>/matriz_npz|npy.
    variant: 'fixations' o 'all'. Devuelve 2D reescalada a (H_MAP,W_MAP) o None.
    """
    base = C.HUMAN_DIR / variant
    for sub, load in (("matriz_npz", _load_npz), ("matriz_npy", _load_npy),
                      ("heatmaps", _load_npy)):
        d = base / sub
        if not d.exists():
            continue
        for ext in (".npz", ".npy"):
            f = d / f"{img_id}{ext}"
            if f.exists():
                return _resize(load(f))
    return None


def _load_npz(f):
    z = np.load(f)
    return z[z.files[0]]


def _load_npy(f):
    return np.load(f)


def _resize(m):
    import torch, torch.nn.functional as F
    t = torch.tensor(np.asarray(m, dtype=np.float32))[None, None]
    t = F.interpolate(t, size=(C.H_MAP, C.W_MAP), mode="bilinear", align_corners=False)
    return t[0, 0].numpy()


# ------------------------------- reconstruir desde fijaciones (fallback) --------
def gaze_from_fixations(df, img_name):
    """df con ImageName,x_centroid,y_centroid,duration,participante (coords 800x600)."""
    d = df[df.ImageName == img_name]
    m = np.zeros((C.H_MAP, C.W_MAP)); pts_r, pts_c = [], []
    for _, p in d.groupby("participante"):
        y = (C.ET_H - 1 - p.y_centroid) if C.FLIP_Y else p.y_centroid
        r = np.clip((y * C.H_MAP / C.ET_H).astype(int), 0, C.H_MAP - 1)
        c = np.clip((p.x_centroid * C.W_MAP / C.ET_W).astype(int), 0, C.W_MAP - 1)
        w = p.duration.values / p.duration.sum()
        np.add.at(m, (r.values, c.values), w)
        pts_r += r.tolist(); pts_c += c.tolist()
    return gaussian_filter(m, C.SIGMA_MIRADA), (np.array(pts_r), np.array(pts_c))


# --------------------------------------------------------------- metricas --------
def _dist(m):
    m = np.clip(m, 0, None); s = m.sum()
    return m / s if s > 0 else np.full_like(m, 1.0 / m.size)


def CC(S, G):
    a, b = S.ravel() - S.mean(), G.ravel() - G.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def SIM(S, G):
    return float(np.minimum(_dist(S), _dist(G)).sum())


def KL(S, G):
    p, q = _dist(G), _dist(S)
    return float(np.sum(p * np.log(1e-12 + p / (q + 1e-12))))


def NSS(S, rows, cols):
    sd = S.std()
    if sd == 0 or len(rows) == 0:
        return np.nan
    return float(((S - S.mean()) / sd)[rows, cols].mean())


def IOU(S, G, k=0.20, seed=0):
    r = np.random.default_rng(seed)
    a = S.ravel() + r.uniform(0, 1e-12, S.size)
    b = G.ravel() + r.uniform(0, 1e-12, G.size)
    n = int(round(k * S.size))
    ta = np.zeros(a.size, bool); tb = np.zeros(b.size, bool)
    ta[np.argpartition(-a, n - 1)[:n]] = True
    tb[np.argpartition(-b, n - 1)[:n]] = True
    return float((ta & tb).sum() / (ta | tb).sum())


IOU_CHANCE = 0.20 / (2 - 0.20)   # 0.111


def compare(S, G, rows=None, cols=None):
    """S=mapa del modelo, G=mapa de mirada. rows/cols=fijaciones para NSS (opcional)."""
    out = {"CC": CC(S, G), "SIM": SIM(S, G), "KL": KL(S, G), "IoU": IOU(S, G)}
    if rows is not None:
        out["NSS"] = NSS(S, rows, cols)
    return out
