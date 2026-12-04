# Construye notebooks/Explanations/Generar_Heatmaps_EyeTracking.ipynb
# Genera el ESM (mapa de mirada humana Ig) en DOS variantes:
#   - all        : trayectoria completa (sacadas + fijaciones)
#   - fixations  : solo fijaciones (filtro I-VT)
# Salida en outputs/Rio/human/<variante>/{matriz_npz, matriz_npy, heatmaps}
import json, os

CELLS = []
def md(src):  CELLS.append({"cell_type":"markdown","metadata":{},"source":src})
def code(src):CELLS.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":src})

md("""# Mapas de atencion humana (HoloLens) -> `.npz` / `.npy` / `.png` · 2 variantes

Genera el **Mapa Empirico de Saliencia (ESM = Ig)** por imagen, en **dos variantes**:

| Variante | Contenido | I-VT |
|---|---|---|
| **all** | trayectoria completa (**sacadas + fijaciones**) | NO |
| **fixations** | **solo fijaciones** | SI (vel < 1.15 px/ms) |

**Parametros tecnicos (paper UrbanGazeVis):** resolucion **800x600**, **sigma = 10.68 px**, umbral binario **tau = 0.20**.

**Salida:** `outputs/Rio/human/<variante>/{matriz_npz, matriz_npy, heatmaps}`
(`mapas_hololens_img_<i>.npz` con claves `continuo` 0-1 y `binario`; `heatmap_<i>.png`).
""")

code("""import os, sys, json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

repo = Path().resolve().parents[1]      # notebooks/Explanations -> raiz del repo
sys.path.append(str(repo))
from py.config import Config
cfg = Config()

# ===================== PARAMETROS TECNICOS =====================
W, H       = 800, 600     # resolucion del estimulo (pixelX/Y ya estan en este espacio)
SIGMA      = 10.68        # sigma gaussiano (px) - HoloLens 2, precision 0.24 deg
IVT_THRESH = 1.15         # I-VT: velocidad < 1.15 px/ms = fijacion
BIN_THRESH = 0.20         # umbral del mapa binario (tau_et)

# las 2 variantes:  (nombre, aplicar_I-VT)
VARIANTS = [("all", False), ("fixations", True)]

CSV_PATH = str(repo / "df_final1.csv")
OUT_ROOT = repo / "outputs" / "Rio" / "human"
IMAGES_DIR = f"{cfg.DATA_PATH}pp2/images/Rio De Janeiro"
JSON_PATH  = str(repo / "data_hololens.json")
print("Salida:", OUT_ROOT)
""")

code("""# --- 1) Cargar la mirada ---
df = pd.read_csv(CSV_PATH, low_memory=False)[["Time","ImageName","participante","pixelX","pixelY"]].copy()
print("filas:", len(df), "| imagenes:", df.ImageName.nunique(), "| participantes:", df.participante.nunique())
df.head(3)
""")

code("""# --- 2) Utilidades: I-VT, ESM, y mapeo imagen->foto (para el overlay) ---
def filtrar_fijaciones(d, thresh=IVT_THRESH):
    # descarta sacadas: velocidad entre muestras consecutivas por (participante, imagen)
    d = d.sort_values(["participante","ImageName","Time"]).copy()
    same  = d.participante.eq(d.participante.shift()) & d.ImageName.eq(d.ImageName.shift())
    dist  = np.sqrt(d.pixelX.diff()**2 + d.pixelY.diff()**2)      # px
    dt_ms = d.Time.diff() * 1000.0                                # ms
    vel   = dist / dt_ms.replace(0, np.nan)                       # px/ms
    keep  = (~same) | (vel < thresh)
    return d[keep.fillna(True)]

def construir_esm(px, py, W=W, H=H, sigma=SIGMA):
    dens = np.zeros((H, W), dtype=np.float64)
    xi = np.clip(np.round(px).astype(int), 0, W-1)
    yi = np.clip(np.round(py).astype(int), 0, H-1)
    np.add.at(dens, (yi, xi), 1.0)            # densidad de puntos
    cont = gaussian_filter(dens, sigma=sigma) # suavizado gaussiano
    m = cont.max()
    return cont / m if m > 0 else cont         # normaliza a [0,1]

id_map = {}
if os.path.exists(JSON_PATH):
    dh = json.load(open(JSON_PATH, encoding="utf-8"))
    id_map = {int(k): v.get("ID") for k, v in dh.items()}

def foto_de(i):
    pid = id_map.get(i)
    if not pid:
        return None
    # Linux distingue mayus/minus: probamos varias extensiones.
    for ext in (".JPG", ".jpg", ".jpeg", ".png"):
        ruta = f"{IMAGES_DIR}/{pid}{ext}"
        if os.path.exists(ruta):
            return ruta
    return None
""")

code("""# --- 3) GENERAR LAS 2 VARIANTES ---
for vname, apply_ivt in VARIANTS:
    dfx = filtrar_fijaciones(df) if apply_ivt else df
    base    = OUT_ROOT / vname
    npz_dir = base / "matriz_npz"
    npy_dir = base / "matriz_npy"
    hm_dir  = base / "heatmaps"
    for d in (npz_dir, npy_dir, hm_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"\\n[{vname}] muestras: {len(dfx)}  ->  {base}")
    for i in tqdm(sorted(dfx.ImageName.unique()), desc=f"ESM {vname}"):
        sub  = dfx[dfx.ImageName == i]
        cont = construir_esm(sub.pixelX.values, sub.pixelY.values)
        binario = cont >= BIN_THRESH

        np.savez_compressed(npz_dir / f"mapas_hololens_img_{i}.npz",
                            continuo=cont.astype(np.float32), binario=binario)
        np.save(npy_dir / f"mapas_hololens_img_{i}.npy", cont.astype(np.float32))

        fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
        fp = foto_de(i)
        if fp:
            ax.imshow(Image.open(fp).convert("RGB").resize((W, H)), extent=[0, W, H, 0])
            ax.imshow(np.ma.masked_where(cont < 0.05, cont), cmap="jet", alpha=0.5, extent=[0, W, H, 0])
        else:
            ax.imshow(cont, cmap="jet", extent=[0, W, H, 0])
        ax.axis("off")
        fig.savefig(hm_dir / f"heatmap_{i}.png", bbox_inches="tight", pad_inches=0)
        plt.close(fig)

    print(f"[{vname}] OK -> npz: {len(list(npz_dir.glob('*.npz')))} | png: {len(list(hm_dir.glob('*.png')))}")
""")

code("""# --- 4) Verificacion: comparar 'all' vs 'fixations' para la imagen 0 ---
a = np.load(OUT_ROOT / "all"       / "matriz_npz" / "mapas_hololens_img_0.npz")["continuo"]
f = np.load(OUT_ROOT / "fixations" / "matriz_npz" / "mapas_hololens_img_0.npz")["continuo"]
print("all      -> shape", a.shape, "| activos>0.2:", int((a>=0.2).sum()))
print("fixations-> shape", f.shape, "| activos>0.2:", int((f>=0.2).sum()))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].imshow(a, cmap="jet"); ax[0].set_title("all (sacadas + fijaciones) - img 0"); ax[0].axis("off")
ax[1].imshow(f, cmap="jet"); ax[1].set_title("fixations (solo fijaciones) - img 0"); ax[1].axis("off")
plt.show()
""")

nb = {"cells": CELLS,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "notebooks", "Explanations", "Generar_Heatmaps_EyeTracking.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Notebook actualizado:", out, "|", len(CELLS), "celdas")
