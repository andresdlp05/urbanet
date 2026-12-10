# UrbaNet

Exploring the PlacePulse 2.0 dataset and analyzing the urban safety perception through visual features. [Paper](https://fmorenovr.github.io/documents/papers/conferences/2021_WIIAT.pdf).

# Requirements

- **Python**>=3.12

# Installation
```
  pip install -r requirements.txt
```

# Data

Obtain the Place Pulse 2.0 dataset [here](https://drive.google.com/drive/folders/1V1EjMaz-qqSLzMS4f8N-XkUhAUIqLKa7?usp=sharing).

### Clonar en otra PC (datos y pesos)

Los archivos pesados (imágenes, `df_final*.csv`, pesos `.pth`) **no están en el repo**
(ver `.gitignore`); se guardan en Google Drive y se descargan con un script idempotente:

```bash
git clone https://github.com/andresdlp05/urbanet.git
cd urbanet
pip install -r requirements.lock
pip install gdown
python scripts/fetch_assets.py --check   # ver qué falta
python scripts/fetch_assets.py           # descargar lo que falte (no re-baja lo ya presente)
```

#### PyTorch (CUDA vs CPU)

`requirements.lock` fija `torch==2.6.0+cu124` (compilación CUDA). Esos wheels **no están en
PyPI**, vienen del índice de PyTorch. Según la máquina:

```bash
# Linux/Windows CON GPU NVIDIA (CUDA 12.4):
pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu124

# SIN GPU (solo CPU): instala primero el torch CPU y luego el resto
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.lock
```

> **Nota de portabilidad**: el código usa rutas con `/` y `pathlib`, y `.gitattributes`
> normaliza los saltos de línea a LF, así que corre igual en Linux y Windows. Solo asegúrate
> de recrear el `.env` con rutas del nuevo SO (ej. `/home/usuario/urbanet/data/`).

El script comprueba si cada asset ya existe; para los `.pth` valida el **SHA-256 contra
`models/registry.json`** y solo descarga lo que falte o esté corrupto. Los IDs de Drive se
rellenan una vez en el diccionario `ASSETS` de `scripts/fetch_assets.py`.

### Correr en un servidor por SSH (headless)

En una Ubuntu de servidor (sin entorno gráfico) hay dos ajustes:

```bash
# 1) OpenCV headless (evita 'ImportError: libGL.so.1')
pip uninstall -y opencv-python && pip install -r requirements-server.txt
#    (o del sistema)  sudo apt install -y libgl1 libglib2.0-0 graphviz

# 2) matplotlib sin ventana
export MPLBACKEND=Agg
```

Entrenamiento/inferencia por línea de comandos (todo apto para SSH; usa `tmux`/`nohup`
para que sobreviva si se corta la conexión):

```bash
python scripts/train_dino.py A B     # DINO caso A (congelado) y B (fine-tuning, GPU)
python scripts/explain_dino.py       # mapas DINO + métricas vs mirada
python scripts/train_cnn.py          # VGG16-GAP (ejecuta el notebook headless)
python scripts/train_gnn.py          # GNN CuiLou 2 clases (ídem)
```

`train_cnn.py`/`train_gnn.py` ejecutan el notebook tal cual (mismos resultados) y guardan
una copia ejecutada en `runs/` (ignorado por git). Los `.pth`/CSV se escriben en las rutas
del `.env`. La primera corrida necesita Internet (pesos de `torch.hub` y HuggingFace).
Para GPU verifica `nvidia-smi` y `python -c "import torch; print(torch.cuda.is_available())"`.

### Data Preparation

* Download images and `pp2_raw_data.zip`.  
* Create a `.env` file, and add the path of the data downloaded and models.  
  ```
    DATA_PATH=/path_to/datasets/
    MODEL_PATH=/path_to/models/
  ```
* First, run the notebook `notebooks/Data/Organize_Information.ipynb`.  
  Second, run the notebook `notebooks/Data/Comparisons_to_Scores.ipynb`.  
  Then, run the notebook `notebooks/Data/Statistics.ipynb`.  

* Train models running `notebooks/Models/Convolutional_Networks.ipynb`.  
  Then, run explanations at `notebooks/Explanations/XAI.ipynb`.  
  Next, extract features at `notebooks/Models/Feature_Extraction.ipynb`.  
  Finally, perform classifier with `notebooks/Models/Linear_Models.ipynb`.  

# Reproducibility & MLOps

Additive tooling (does **not** change training, data, notebooks or results). See [`docs/MLOPS.md`](docs/MLOPS.md).

```bash
pip install -r requirements.lock      # exact, pinned environment
pip install -r requirements-dev.txt   # dev tools (pytest, ruff, pre-commit)
cd tests && python -m pytest -q        # run tests (from tests/ , see docs/MLOPS.md)
python scripts/build_model_registry.py # refresh models/registry.json (hash + metrics per checkpoint)
```

- **Pinned deps**: `requirements.lock` + `pyproject.toml`
- **Model registry**: `models/registry.json` (provenance: SHA‑256, size, date, validation metrics)
- **Tests**: `tests/` (metric functions, PlacePulse mapping) · **CI**: `.github/workflows/ci.yml`
- **Container**: `Dockerfile` · **Hooks**: `.pre-commit-config.yaml` · **Shortcuts**: `Makefile`

# Citation

```
@inproceedings{moreno2021quantifying,
    author = {Moreno-Vera, Felipe and Lavi, Bahram and Poco, Jorge},
    title = {Quantifying Urban Safety Perception on Street View Images},
    year = {2021},
    isbn = {9781450391153},
    publisher = {Association for Computing Machinery},
    address = {New York, NY, USA},
    url = {https://doi.org/10.1145/3486622.3493975},
    doi = {10.1145/3486622.3493975},
    booktitle = {IEEE/WIC/ACM International Conference on Web Intelligence and Intelligent Agent Technology},
    pages = {611–616},
    numpages = {6},
    keywords = {Image Pre-processing, Urban Perception, Place Pulse, Perception Computing, Safety Perception, Perception Learning, Computer Vision, Street View, Deep Learning, Feature Extraction, Street-level imagery, Urban Computing, Cityscape},
    location = {Melbourne, VIC, Australia},
    series = {WI-IAT '21}
}
```

# Contact us  
For any issue please kindly email to `felipe [dot] moreno [at] fgv [dot] br`
