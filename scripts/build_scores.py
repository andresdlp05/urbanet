"""
Genera data/pp2/Qscores/scores.csv directamente desde raw_data/qscores.tsv,
sin necesidad de correr Organize_Information.ipynb ni Comparisons_to_Scores.ipynb.

Usa el trueskill.score GLOBAL ya calculado en qscores.tsv (cada imagen puntuada
contra todo Place Pulse), lo pasa a formato ancho (una fila por imagen, una
columna por metrica) y lo escala a 0-10 por metrica (min-max sobre las imagenes
disponibles). El resultado es compatible con Convolutional_Networks.ipynb:
    data_df = pd.read_csv(f"{QSCORE_PATH}scores.csv", sep=";")
Columnas: image_id, image_path (relativo a pp2/images/), city, y las 6 metricas.

Uso:  venv/Scripts/python.exe scripts/build_scores.py
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from py.config import Config
from py.datasets import PlacePulse

cfg = Config()
pp = PlacePulse()

RAW = f"{cfg.DATA_PATH}pp2/raw_data/"
IMAGES_PATH = f"{cfg.DATA_PATH}pp2/images/"
QSCORE_PATH = f"{cfg.DATA_PATH}pp2/{cfg.SCORING_METHOD}/{cfg.PLACE_LEVEL}/"   # data/pp2/Qscores/
METRICS = ["safety", "beautiful", "wealthy", "lively", "boring", "depressing"]

# 1) estudios -> categoria
studies = pd.read_csv(RAW + "studies.tsv", sep="\t").rename(columns={"_id": "study_id"})
studies["category"] = studies["study_question"].apply(pp.map_category)

# 2) qscores (trueskill global) + categoria
q = pd.read_csv(RAW + "qscores.tsv", sep="\t")
q = q.merge(studies[["study_id", "category"]], on="study_id", how="left")
q["location_id"] = q["location_id"].astype(str)

# 3) imagenes disponibles en disco (todas las ciudades presentes)
image_path_dict = {}
base = Path(IMAGES_PATH)
# Linux distingue mayus/minus: probamos varias extensiones (en Windows daba igual).
for ext in ("*.JPG", "*.jpg", "*.jpeg", "*.png"):
    for p in base.glob(f"*/{ext}"):
        image_path_dict.setdefault(p.stem, str(p.relative_to(base)).replace("\\", "/"))
print(f"Imagenes en disco: {len(image_path_dict)}")

q = q[q["location_id"].isin(image_path_dict)].copy()

# 4) formato ancho: una fila por imagen, una columna por metrica
wide = q.pivot_table(index="location_id", columns="category",
                     values="trueskill.score", aggfunc="mean").reset_index()
wide = wide.rename(columns={"location_id": "image_id"})

# 5) escalar cada metrica a 0-10 (min-max sobre las imagenes disponibles)
for m in METRICS:
    if m in wide.columns:
        lo, hi = wide[m].min(), wide[m].max()
        wide[m] = 10 * (wide[m] - lo) / (hi - lo) if hi > lo else 0.0

# 6) columnas finales que espera el entrenamiento
wide["image_id"] = wide["image_id"].astype(str)
wide["image_path"] = wide["image_id"].map(image_path_dict)
wide["city"] = wide["image_path"].apply(lambda x: x.split("/")[0])   # nombre de la carpeta = ciudad
wide = wide[["image_id", "city", "image_path"] + [m for m in METRICS if m in wide.columns]]

# 7) guardar
Path(QSCORE_PATH).mkdir(parents=True, exist_ok=True)
out = f"{QSCORE_PATH}scores.csv"
wide.to_csv(out, sep=";", index=False)
print(f"OK -> {out}")
print(f"filas: {len(wide)} | ciudades: {wide['city'].unique().tolist()}")
print(wide.head(3).to_string())
