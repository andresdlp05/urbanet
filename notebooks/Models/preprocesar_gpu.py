"""
Segmentación (SegFormer) y profundidad (Depth Anything V2) de TODAS las fotos de PP2, fuera del notebook.

Si la GPU falla ("CUDA error: unknown error", típico en Windows cuando un cálculo tarda demasiado),
el proceso se reinicia solo y sigue donde quedó: las máscaras ya guardadas no se repiten.

Uso (desde la terminal, con el venv activado, en la carpeta notebooks/Models):
    python preprocesar_gpu.py                 # segmentación y profundidad
    python preprocesar_gpu.py --solo seg      # solo segmentación
    python preprocesar_gpu.py --lote 4        # lotes más chicos si sigue fallando
Después, en el notebook, las celdas de segmentación y profundidad dirán "0 por hacer".
"""
import argparse, subprocess, sys, time
from pathlib import Path

repo_path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_path))


def trabajar(a):
    import pandas as pd, torch
    from py.config import Config
    from py.models.classification.gnn import Segmentador, Profundidad, procesar_lote
    cfg = Config()
    QSCORE_PATH = f"{cfg.DATA_PATH}pp2/{cfg.SCORING_METHOD}/{cfg.PLACE_LEVEL}/"
    IMAGES_PATH = f"{cfg.DATA_PATH}pp2/images/"
    GRAPH_PATH = f"{cfg.DATA_PATH}pp2/graphs/"
    df = pd.read_csv(f"{QSCORE_PATH}scores_all.csv", sep=";", low_memory=False).dropna(subset=["image_path"])
    df = df[df[cfg.PERCEPTION_METRIC] > 0]
    df["image_path"] = IMAGES_PATH + df["image_path"]
    df["image_id"] = df["image_id"].astype(str)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("GPU:", torch.cuda.get_device_name(0) if device.type == "cuda" else "no hay (CPU)", flush=True)
    if a.solo in ("todo", "seg"):
        seg = Segmentador(modelo=a.modelo_seg, device=device)
        procesar_lote(df, seg, f"{GRAPH_PATH}masks_segformer/", lote=a.lote, desc="Segmentación")
        del seg; torch.cuda.empty_cache()
    if a.solo in ("todo", "prof"):
        prof = Profundidad(device=device)
        procesar_lote(df, prof, f"{GRAPH_PATH}depth/", lote=a.lote, desc="Profundidad")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", default="todo", choices=["todo", "seg", "prof"])
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--modelo_seg", default="nvidia/segformer-b2-finetuned-ade-512-512")
    ap.add_argument("--trabajador", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.trabajador:
        trabajar(a)
        sys.exit(0)
    # proceso vigilante: relanza al trabajador hasta que termine sin error (máximo 50 intentos)
    for intento in range(1, 51):
        print(f"\n===== intento {intento} =====", flush=True)
        r = subprocess.run([sys.executable, __file__, "--trabajador", "--solo", a.solo,
                            "--lote", str(a.lote), "--modelo_seg", a.modelo_seg])
        if r.returncode == 0:
            print("Terminado.")
            break
        print("El proceso se cayó (probablemente la GPU). Reinicio en 15 s y sigo donde quedó...", flush=True)
        time.sleep(15)
