# -*- coding: utf-8 -*-
"""
Mini-registro de modelos (MLOps, aditivo y de SOLO LECTURA).

Escanea los checkpoints .pth bajo models/ y escribe models/registry.json con, por modelo:
    ruta, tamaño, fecha de modificación (UTC), sha256 (procedencia/integridad) y, si existen,
    las métricas de validación de models/pp2/dino/Qscores/dino_train_metrics.json.

No abre los pesos con torch ni los modifica: solo lee bytes para el hash. Así cada checkpoint
queda trazado (qué es, de cuándo, con qué desempeño) sin tocar nada del entrenamiento.

Uso:  venv/Scripts/python.exe scripts/build_model_registry.py
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
OUT = MODELS_DIR / "registry.json"
DINO_METRICS = MODELS_DIR / "pp2" / "dino" / "Qscores" / "dino_train_metrics.json"
EVAL_METRICS = MODELS_DIR / "pp2" / "eval_metrics.json"   # unificado (todas las familias), por ruta


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def infer_meta(rel: str) -> dict:
    """Deduce familia, backbone y régimen a partir del nombre del archivo (heurística, informativa)."""
    low = rel.lower()
    familia = ("dino" if "/dino/" in low or "dino_" in low else
               "gnn" if "/gnn/" in low else
               "cnn" if "/cnn/" in low or "vgg" in low or "resnet" in low else "otro")
    if "dinov2" in low:
        backbone = "DINOv2 ViT-S/14 (reg)"
    elif "dino_vits16" in low or "vits16" in low:
        backbone = "DINO ViT-S/16"
    elif "vgg16" in low:
        backbone = "VGG16-GAP"
    else:
        backbone = ""
    regimen = ("finetune" if "finetune" in low else "frozen" if "frozen" in low
               else "lpft" if "lpft" in low else "")
    return {"familia": familia, "backbone": backbone, "regimen": regimen}


def main():
    if not MODELS_DIR.is_dir():
        raise SystemExit(f"No existe {MODELS_DIR}")
    metrics = {}
    if DINO_METRICS.exists():
        metrics = json.loads(DINO_METRICS.read_text(encoding="utf-8"))
    # metricas unificadas por ruta (scripts/reevaluate_models.py) -> prioridad para TODAS las familias
    eval_by_path = {}
    if EVAL_METRICS.exists():
        eval_by_path = json.loads(EVAL_METRICS.read_text(encoding="utf-8"))

    entradas = []
    for p in sorted(MODELS_DIR.rglob("*.pth")):
        rel = p.relative_to(ROOT).as_posix()
        st = p.stat()
        meta = infer_meta(rel)
        # metricas: 1) unificadas por ruta (reevaluate_models.py); 2) fallback DINO por backbone+caso
        met = eval_by_path.get(rel)
        if met is None and meta["familia"] == "dino":
            clave = ("dinov2_vits14_reg" if "dinov2" in rel.lower() else
                     "dino_vits16" if "vits16" in rel.lower() else "")
            caso = "casoB" if meta["regimen"] == "finetune" else "casoA" if meta["regimen"] == "frozen" else ""
            met = metrics.get(f"{clave}_{caso}") if clave and caso else None
        entradas.append({
            "ruta": rel,
            "familia": meta["familia"],
            "backbone": meta["backbone"],
            "regimen": meta["regimen"],
            "bytes": st.st_size,
            "mb": round(st.st_size / 1e6, 2),
            "modificado_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds"),
            "sha256": sha256(p),
            "metricas_validacion": met,
        })

    registro = {
        "generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "nota": "Registro de SOLO LECTURA generado por scripts/build_model_registry.py. "
                "Métricas: eval_metrics.json (reevaluate_models.py, todas las familias) con prioridad; "
                "fallback a dino_train_metrics.json para DINO.",
        "n_modelos": len(entradas),
        "modelos": entradas,
    }
    OUT.write_text(json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK -> {OUT}  ({len(entradas)} modelos)")
    for e in entradas:
        m = e["metricas_validacion"]
        acc = f" acc={m['accuracy']:.3f}" if m and "accuracy" in m else ""
        print(f"  {e['ruta']:70} {e['mb']:>7} MB  sha256:{e['sha256'][:10]}…{acc}")


if __name__ == "__main__":
    main()
