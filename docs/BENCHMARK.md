# Benchmark de arquitecturas — clasificación binaria de seguridad (Place Pulse)

Marco **homologado**: todos los modelos viven como **carpetas hermanas** bajo
`py/models/classification/` y comparten un motor común en
`py/models/classification/common/` (registro de backbones + bucle de entrenamiento +
carga de datos + extracción de features). Todos reutilizan **el mismo split, las mismas
etiquetas binarias y el mismo filtro de confianza** que DINO (`utils.dino_data` →
`DINO_MAX_STD`), para que las métricas (accuracy / precision / recall / F1 / AUC /
PR-AUC / especificidad) sean **directamente comparables** entre arquitecturas.

Cada corrida se controla **paso a paso** con un script dedicado en `scripts/`:

| Prop. | Modelo | Modo | Carpeta motor | Script |
|---|---|---|---|---|
| — | CNN VGG16-GAP (ImageNet) | lineal (probe) | `cnn/` + `common/` | `scripts/run_benchmark_all.py --models cnn` |
| — | DINO v1 ViT-S/16 | lineal (probe) | `dino/` + `common/` | `scripts/run_benchmark_all.py --models dino` |
| A | CLIP ViT-B/16 | congelado + cabeza lineal | `clip/` | `scripts/run_proposal_A_clip.py` |
| A' | CLIP + **kNN** (sin entrenar) | retrieval k-vecinos | `knn/` | `scripts/run_proposal_A_knn.py` |
| B | DINOv2 ViT-B/14 (reg) | fine-tune / lineal | `dinov2/` | `scripts/run_proposal_B_dinov2.py` |
| C | Swin Transformer v2-B | fine-tune / lineal | `swin/` | `scripts/run_proposal_C_swin.py` |
| D | SSL street view (SimCLR) + lineal | pretrain → probe | `ssl/` | `scripts/run_proposal_D_ssl.py` |
| E | VLM zero-shot (Qwen-VL/LLaVA) | sin entrenamiento | `vlm/` | `scripts/run_proposal_E_vlm.py` |
| F | **RankNet por pares** (votes.tsv) | ranking aprendido | `ranking/` | `scripts/run_proposal_F_ranknet.py` |

Cada corrida guarda en `models/pp2/<familia>/Qscores/`:
- `<nombre>.pth` (pesos; el `registry.json` lo recoge solo con `build_model_registry.py`)
- `<nombre>_metrics.json` (métricas de validación + config usada)

**Tabla única comparativa:** `python scripts/run_benchmark_all.py` entrena el subconjunto que
pidas y junta TODOS los `*_metrics.json` en `outputs/benchmark/comparacion.csv`
(`--solo-tabla` recolecta sin entrenar).

## Correr en Azure por SSH (headless)

```bash
ssh usuario@tu-maquina-azure
git clone https://github.com/andresdlp05/urbanet.git && cd urbanet
python -m venv .venv && source .venv/bin/activate

# PyTorch segun GPU de la VM (Azure NC/ND = NVIDIA CUDA):
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.lock
pip install opencv-python-headless           # servidor sin GUI
pip install -r requirements-benchmark.txt     # CLIP/Swin/VLM

nano .env                                      # DATA_PATH=/home/usuario/urbanet/data/ ...
python scripts/fetch_assets.py                 # baja datos/pesos de Drive
export MPLBACKEND=Agg
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

Lanza cada propuesta dentro de `tmux`/`nohup` (sobreviven si se corta el SSH):

```bash
tmux new -s benchA
python scripts/run_proposal_A_clip.py                       # CLIP lineal
python scripts/run_proposal_B_dinov2.py                     # DINOv2 fine-tune
python scripts/run_proposal_C_swin.py                       # Swin fine-tune
python scripts/run_proposal_D_ssl.py pretrain --epochs 100  # SSL (lento, GPU)
python scripts/run_proposal_D_ssl.py probe --ckpt models/pp2/ssl/Qscores/simclr_resnet50.pth
python scripts/run_proposal_E_vlm.py --max-images 300       # VLM zero-shot
python scripts/run_proposal_A_knn.py --k 20                 # CLIP + kNN (sin entrenar)
python scripts/run_proposal_F_ranknet.py --backbone dino    # RankNet por pares (votes.tsv)
python scripts/run_benchmark_all.py                         # todos + tabla comparativa
```

## Notas importantes

- **Primera corrida necesita Internet**: B/D bajan pesos de `torch.hub`; A/E de HuggingFace.
- **GPU**: B y C fine-tune, D pretrain y E (VLM) piden GPU. A en modo lineal corre hasta en CPU.
- **Hiperparámetros**: salen del `.env` (los mismos que DINO: `BATCH_SIZE`, `NUM_EPOCHS`,
  `DELTA`, `DINO_BIN_THRESH`, `RANDOM_STATE`, `VAL_FRAC`). Overridea por CLI con `--epochs/--lr`.
- **Protocolo comparable**: no cambies `DELTA` ni `DINO_BIN_THRESH` entre modelos, o el ranking
  de AUC deja de ser comparable.
- **D y E son scaffolds honestos**: SimCLR entrena lento (ajusta `--epochs/--batch`), y el VLM
  depende de tu versión de `transformers`; el script avisa en vez de romper si el modelo no carga.

## Después de correr

```bash
python scripts/run_benchmark_all.py --solo-tabla   # junta todos los *_metrics.json -> comparacion.csv
python scripts/build_model_registry.py             # registra los nuevos .pth (hash + familia)
```
La tabla `outputs/benchmark/comparacion.csv` ya trae accuracy/F1/ROC-AUC y, para RankNet,
`pair_acc`/`pair_auc`. Cruza eso con la **plausibilidad/fidelidad** de la saliencia (tu eje de
tesis) en `clickexp`.

## Dos métodos nuevos (2025)

- **A' CLIP + kNN** (`knn/`): features CLIP congeladas + voto por k-vecinos (coseno), SIN
  entrenar. Baseline fuerte y barato (arXiv 2407.19719).
- **F RankNet por pares** (`ranking/`): aprende un puntaje de seguridad desde las comparaciones
  "A más seguro que B" de `data/pp2/raw_data/votes.tsv` (estudio safety), la formulación nativa
  de Place Pulse (Dubey et al., RSS-CNN). Split **disjunto por imagen** (sin fuga); reporta
  `pair_acc`/`pair_auc` + métricas binarias puente. Reutiliza cualquier backbone del registro.

## Control del entrenamiento (historial, early stopping, hiperparámetros)

El motor común evalúa el **val en cada época** y lo registra, así que puedes ver cómo mejora
cada métrica época a época y elegir hiperparámetros con evidencia:

- **Historial por época** → `models/pp2/<familia>/Qscores/<modelo>_history.csv`
  (epoch, train_loss, accuracy, f1, roc_auc, pr_auc… ; RankNet guarda pair_acc/pair_auc).
- **Early stopping + mejor época**: corta si `monitor` (default `roc_auc`) no mejora en
  `patience` épocas y **guarda el checkpoint de la MEJOR época** (no la última).
  `patience=0` desactiva el corte.
- **Gráficas**: `python scripts/plot_history.py --metrics roc_auc f1` →
  `outputs/benchmark/plots/<metrica>.png` (una línea por modelo).
- **Búsqueda de hiperparámetros** (grid): `python scripts/run_sweep.py --backbone clip
  --lrs 1e-3 1e-4 --epochs 15 30 --monitor roc_auc` → corre cada combinación por el mismo
  motor, elige la óptima y escribe `outputs/benchmark/sweeps/<backbone>_sweep.csv`.

> `outputs/` y `models/` están en `.gitignore`: los historiales, gráficas, tablas y pesos
> NO se versionan (solo el código). Genéralos en el HPC y bájalos con `scp`.

## Modo de entrenamiento por modelo (congelados + techo)

Cada backbone tiene un **modo por defecto** acorde a la literatura:

| `finetune` (backbone + cabeza) | `linear` / congelado (solo cabeza) | sin entrenar |
|---|---|---|
| VGG16, ConvNeXt, DINOv2, Swin | CLIP, SSL, DINO v1 (+ RankNet: solo cabeza) | CLIP+kNN, VLM zero-shot |

**Por qué congelados** CLIP/SSL/DINO: el *linear probe* es el protocolo estándar para evaluar la
**calidad de la representación** auto-supervisada (SimCLR/MoCo, CLIP, DINO). En DINO además el
**finetune degrada la atención emergente** que usamos para comparar con el eye-tracking (Caron 2021).
El paper de dominio CLIP+kNN (2407.19719) también usa CLIP **congelado**.

**Protocolo de comparación = dos tablas:**
1. **Principal (representación):** cada modelo en su default (congelados donde toca).
   ```bash
   python scripts/run_benchmark_all.py            # respeta el default de cada modelo
   ```
2. **Techo (rendimiento máximo):** CLIP/SSL/DINO forzados a finetune, como cota superior.
   ```bash
   python scripts/run_benchmark_all.py --models clip ssl dino --mode finetune
   ```

Ambas corridas **coexisten** sin pisarse: el checkpoint lleva el modo en el nombre
(`clip_vitb16_linear_ALL_V3.pth` vs `clip_vitb16_finetune_ALL_V3.pth`), y la tabla
`outputs/benchmark/comparacion.csv` las distingue por la columna `metodo` (linear/finetune).

> La predicción + saliencia sobre las 150 (`predict_experiment.py`) recorre **todos** los
> checkpoints, así que incluirá tanto los congelados como los de techo automáticamente.

## Test independiente: las 150 imágenes del experimento HoloLens

Las **150 imágenes de Rio** del experimento de eye-tracking (+2 duplicados que Place Pulse tiene
con otro ID) se **excluyen de train/val en TODOS los modelos** para no contaminar la prueba, y se
guardan como **test independiente** para la predicción final (como hacía el notebook `sin150`).

- Lista de IDs (versionada, reproducible en el HPC): `py/experiment_holdout_rio.json` (152 IDs).
- Se aplica en el punto único `utils.dino_data._preparar_df` → lo heredan CNN/DINO/A–F y el
  `sweep_confianza`; RankNet también las excluye de los pares.
- Recuperarlas como test: `utils.dino_data.cargar_experimento_df()` → las 150 con `_path`+`target`.
- Toggle: `DINO_EXCLUDE_EXPERIMENT=0` en `.env` lo desactiva (por defecto está activo).
