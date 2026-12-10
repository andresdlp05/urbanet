"""Propuesta E: clasificacion zero-shot con un VLM (LLaVA / Qwen-VL), sin entrenamiento.

Para cada imagen del MISMO split de validacion que DINO, se le pregunta al VLM si la
calle se ve "safe" o "unsafe" y se compara con la etiqueta real. Reporta
accuracy/precision/recall/F1 (no hay AUC: la salida es texto, no probabilidad).

Pesos grandes (varios GB) y descarga de HuggingFace la primera vez -> necesita Internet
y, en la practica, GPU. Modelo por defecto: Qwen2-VL-2B (ligero). Es un scaffold
defensivo; si tu version de transformers no soporta el modelo, lo dira sin romper.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
from PIL import Image

import config_dino as C
from models.classification.common import data as BD

os.environ.setdefault("MPLBACKEND", "Agg")

PROMPT = ("Look at this street-level photo. Does the street look SAFE or UNSAFE "
          "to walk alone? Answer with exactly one word: safe or unsafe.")


def _parse(texto: str):
    t = texto.lower()
    if "unsafe" in t or "insegur" in t:
        return 0
    if "safe" in t or "segur" in t:
        return 1
    m = re.search(r"\b(safe|unsafe)\b", t)
    if m:
        return 1 if m.group(1) == "safe" else 0
    return None


def run(model_id="Qwen/Qwen2-VL-2B-Instruct", max_images=None, csv=None):
    import torch
    try:
        from transformers import AutoProcessor, AutoModelForImageTextToText
    except Exception as e:
        raise SystemExit(f"transformers no soporta AutoModelForImageTextToText: {e}\n"
                         f"Actualiza:  pip install -U transformers accelerate")

    device = C.DEVICE
    print(f"=== VLM zero-shot | {model_id} | device={device} ===")
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=(torch.float16 if device == "cuda" else torch.float32)
    ).to(device).eval()

    _, va_df = BD.paths_and_targets(csv)
    if max_images:
        va_df = va_df.head(int(max_images))

    y_true, y_pred = [], []
    n_sin_parse = 0
    for i, row in va_df.iterrows():
        img = Image.open(row["_path"]).convert("RGB")
        msg = [{"role": "user", "content": [{"type": "image"},
                                            {"type": "text", "text": PROMPT}]}]
        text = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
        inputs = proc(text=[text], images=[img], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=8)
        resp = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                 skip_special_tokens=True)[0]
        pred = _parse(resp)
        if pred is None:
            n_sin_parse += 1
            continue
        y_true.append(int(row["target"]))
        y_pred.append(pred)
        if (i + 1) % 20 == 0:
            print(f"  {i+1} imgs procesadas")

    from models.metrics.metrics import binary_classification_metrics
    yt, yp = np.array(y_true), np.array(y_pred)
    # salida textual (etiqueta dura): misma funcion, roc_auc/pr_auc quedan en None
    met = binary_classification_metrics(yt, yp) if len(yt) else {}
    met.update({
        "model": model_id,
        "n_val": int(len(yt)),
        "n_sin_parsear": n_sin_parse,
        "nota": "zero-shot; sin AUC (salida textual, no probabilidad)",
    })
    out_dir = C.MODEL_PATH / "pp2" / "vlm" / "Qscores"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = model_id.split("/")[-1].replace("-", "_")
    (out_dir / f"vlm_{name}_zeroshot_metrics.json").write_text(json.dumps(met, indent=2))
    print("  val:", json.dumps(met, indent=2))
    print(f"  metricas: {out_dir / ('vlm_' + name + '_zeroshot_metrics.json')}")
    return met
