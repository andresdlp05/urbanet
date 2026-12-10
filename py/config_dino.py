"""
Configuracion del modulo DINO. Lee TODO del .env del proyecto (el mismo que usa tu
config.py), sin depender de importar tu clase Config ni del sys.path. Asi funciona
igual en VS Code, Jupyter o Colab aunque config.py no este presente.

En tu .env (bloque DINO), todos con fallback razonable:
  DINO_IMAGES_RJ    = imagenes de Rio con eye tracking (0.JPG..)
  DINO_TRAIN_IMAGES = base de image_path del CSV (data/pp2/images/)
  DINO_SCORES_CSV   = CSV de puntajes (data/pp2/Qscores/scores_all.csv)
  DINO_HUMAN_DIR    = outputs/Rio/human        (matrices de mirada ya calculadas)
  DINO_SEG_DIR      = data/pp2/graphs/masks_segformer
  DINO_OUT_DIR      = outputs/Rio/dino
  DINO_WEIGHTS_DIR  = models/pp2/dino/Qscores
"""
import os
from pathlib import Path

# -------- localizar y cargar el .env del proyecto -----------------------------
_ROOT = Path(__file__).resolve().parents[1]          # py/ -> raiz del proyecto (urbanet)
try:
    from dotenv import load_dotenv
    for _cand in (_ROOT / ".env", Path.cwd() / ".env"):
        if _cand.exists():
            load_dotenv(_cand, override=True)         # la lectura correcta gana sobre la de VS Code
            break
    else:
        load_dotenv(override=True)                   # busca .env hacia arriba
except Exception:
    pass                                             # si no esta python-dotenv, usamos os.environ tal cual


import re
def _clean(v):
    """Limpia un valor del .env: quita comentario inline ( valor # comentario ) y comillas."""
    if v is None:
        return None
    v = re.split(r'\s+#', v, 1)[0]                    # corta en el primer ' #'
    return v.strip().strip('"').strip("'").strip()


def _env(key, default=None):
    v = _clean(os.getenv(key))
    return v if v not in (None, "") else default


def _p(env, default):
    v = _env(env)
    return Path(v) if v else Path(default)


# -------- base: del .env (como tu config.py), con fallback a la raiz -----------
DATA_PATH  = Path(_env("DATA_PATH",  str(_ROOT / "data")))
MODEL_PATH = Path(_env("MODEL_PATH", str(_ROOT / "models")))
CITY       = _env("CITY_STUDIED", "Rio De Janeiro")

IMAGES_RJ    = _p("DINO_IMAGES_RJ",    DATA_PATH / "pp2" / "Rio")             # imagenes con eye tracking (0.JPG..)
TRAIN_IMAGES = _p("DINO_TRAIN_IMAGES", DATA_PATH / "pp2" / "images")          # base de image_path del CSV (Ciudad/..)
SCORES_CSV   = _p("DINO_SCORES_CSV",   DATA_PATH / "pp2" / "Qscores" / "scores_all.csv")
IMG_COL      = _env("DINO_IMG_COL",   "image_path")                          # columna de ruta de imagen en el CSV
SCORE_COL    = _env("DINO_SCORE_COL", _env("PERCEPTION_METRIC", "safety"))   # columna de puntaje (0-10)
CSV_SEP      = _env("DINO_CSV_SEP",   ";")                                   # separador del CSV
TRAIN_CITY   = _env("DINO_TRAIN_CITY", "") or ""                            # "" = todas las ciudades (ALL); "Rio De Janeiro" = solo Rio
BIN_THRESH   = float(_env("DINO_BIN_THRESH", "5.0"))                         # umbral de clase (safety>5.0), igual que PlacePulse
HUMAN_DIR    = _p("DINO_HUMAN_DIR",   _ROOT / "outputs" / "Rio" / "human")
SEG_DIR      = _p("DINO_SEG_DIR",     DATA_PATH / "pp2" / "graphs" / "masks_segformer")
OUT_DIR      = _p("DINO_OUT_DIR",     _ROOT / "outputs" / "Rio" / "dino")
WEIGHTS_DIR  = _p("DINO_WEIGHTS_DIR", MODEL_PATH / "pp2" / "dino" / "Qscores")
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -------- filtro de confianza de la etiqueta (votos / TrueSkill) --------------
# Entrena solo con imagenes de etiqueta CONFIABLE del estudio safety:
#   DINO_MAX_STD   = sigma maximo de TrueSkill (p.ej. 3.0 ~ num_votes>=10). None = sin filtro.
#   DINO_MIN_VOTES = piso de nº de votos (opcional).                        None = sin piso.
# Los datos de confianza salen de qscores.tsv (columnas num_votes y trueskill.stds).
QSCORES_TSV     = _p("DINO_QSCORES_TSV", DATA_PATH / "pp2" / "raw_data" / "qscores.tsv")
SAFETY_STUDY_ID = _env("DINO_SAFETY_STUDY_ID", "50a68a51fdc9f05596000002")
_msd = _env("DINO_MAX_STD");   MAX_STD   = float(_msd) if _msd else None
_mnv = _env("DINO_MIN_VOTES"); MIN_VOTES = int(_mnv) if _mnv else None

# -------- test independiente: 150 imagenes del experimento HoloLens (+2 dups) --
# Se EXCLUYEN de train/val en TODOS los modelos para no contaminar la prueba;
# luego sirven como test final (ver utils.dino_data.cargar_experimento_df).
EXP_HOLDOUT_JSON   = _p("DINO_EXP_HOLDOUT_JSON", _ROOT / "py" / "experiment_holdout_rio.json")
EXCLUDE_EXPERIMENT = _env("DINO_EXCLUDE_EXPERIMENT", "1") not in ("0", "false", "False", "no")

# -------- tarea / hiperparametros (del .env, mismos nombres que tu config.py) --
ML_TASK   = _env("ML_TASK", "classifications")   # "classifications" o "regression"
DELTA     = float(_env("DELTA", "0.42"))         # fraccion top/bottom para filter_delta
BATCH     = int(_env("BATCH_SIZE", "32"))
SEED      = int(_env("RANDOM_STATE", "42"))
_NUM_EPOCHS = int(_env("NUM_EPOCHS", "30"))
SPLIT     = _env("DINO_SPLIT", "ALL_V3")         # etiqueta del split, estilo vgg16_*_ALL_V3

# -------- geometria de los mapas (igual que comparacion_mapas.ipynb) ----------
ET_W, ET_H = 800, 600
FLIP_Y     = True
H_MAP, W_MAP = 300, 400
SIGMA_MIRADA = (34.7 / 2) * (H_MAP / ET_H)      # ~1 grado reescalado

# -------- backbones DINO -------------------------------------------------------
DINO_V1  = "dino_vits16"            # atencion [CLS] limpia (patch 16)
DINO_V2  = "dinov2_vits14_reg"      # features fuertes + registers (patch 14)
IMG_SIZE = 224

# -------- entrenamiento de la cabeza ------------------------------------------
EPOCHS_A = int(_env("DINO_EPOCHS_A", str(_NUM_EPOCHS)))      # Caso A (congelado)
EPOCHS_B = int(os.getenv("DINO_EPOCHS_B", "15"))             # Caso B (fine-tuning)
LR_A     = float(os.getenv("DINO_LR_A", "1e-3"))
LR_B     = float(os.getenv("DINO_LR_B", "1e-5"))
VAL_FRAC = 0.2

import torch
_DEV = (_env("DINO_DEVICE", "auto") or "auto").lower()
if _DEV in ("cuda", "gpu"):
    DEVICE = "cuda"
elif _DEV == "cpu":
    DEVICE = "cpu"
else:                                                 # auto
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_mt = _env("DINO_MAX_TRAIN")                          # None = usa todas las imagenes
MAX_TRAIN = int(_mt) if _mt else None                # entrena con solo N (prueba rapida)
WORKERS   = int(_env("DINO_WORKERS", "0"))           # 0 = seguro en Windows/notebook


def n_salidas():
    return 2 if "class" in ML_TASK.lower() else 1
