"""Propuesta E: VLM zero-shot (LLaVA / Qwen-VL) para seguro/inseguro, sin entrenamiento.

Uso (SSH/headless, necesita GPU e Internet la primera vez):
  python scripts/run_proposal_E_vlm.py                                  # Qwen2-VL-2B
  python scripts/run_proposal_E_vlm.py --model llava-hf/llava-1.5-7b-hf
  python scripts/run_proposal_E_vlm.py --max-images 200                 # prueba rapida
Salida: models/pp2/vlm/Qscores/vlm_<modelo>_zeroshot_metrics.json
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))

from models.classification import vlm as V

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Propuesta E - VLM zero-shot")
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--max-images", type=int, default=None)
    a = ap.parse_args()
    V.run(model_id=a.model, max_images=a.max_images)
