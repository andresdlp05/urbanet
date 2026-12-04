# -*- coding: utf-8 -*-
"""Descarga idempotente de assets pesados (datos y pesos de modelos) desde Google Drive.

Los archivos grandes (imagenes, df_final*.csv, pesos .pth) NO se versionan en git
(ver .gitignore). Este script los reconstruye en una maquina nueva:

    1. Mira si el archivo ya existe localmente.
    2. Si existe y hay un SHA-256 esperado (de models/registry.json), lo valida.
       - hash OK   -> lo salta (no descarga nada).
       - hash malo -> lo vuelve a bajar.
    3. Si falta -> lo descarga de Google Drive con gdown.
    4. Si el asset es un .zip, lo descomprime y (opcional) borra el zip.

Uso:
    pip install gdown
    python scripts/fetch_assets.py            # descarga lo que falte
    python scripts/fetch_assets.py --check     # solo reporta, no descarga
    python scripts/fetch_assets.py --force     # re-descarga todo
    python scripts/fetch_assets.py --only models   # solo el grupo "models"

ANTES DE USAR: rellena los IDs de Google Drive en el diccionario ASSETS de abajo.
El ID es la parte larga del link de "Compartir":
    https://drive.google.com/file/d/<ESTO_ES_EL_ID>/view?usp=sharing
Comparte cada archivo como "Cualquiera con el enlace" (lector).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]   # carpeta del repo
REGISTRY = RAIZ / "models" / "registry.json"

# ---------------------------------------------------------------------------
# 1) ASSETS A DESCARGAR  --  RELLENA LOS "gdrive_id" CON TUS LINKS DE DRIVE
# ---------------------------------------------------------------------------
# Campos por asset:
#   dest      : ruta local (relativa a la raiz del repo) donde debe quedar.
#   gdrive_id : ID del archivo en Drive (la parte larga del link). "" = pendiente.
#   grupo     : etiqueta para filtrar con --only (ej: data, models).
#   zip       : True si el archivo bajado es un .zip que hay que descomprimir.
#   extract_to: carpeta donde descomprimir (solo si zip=True); por defecto la raiz.
#   keep_zip  : True para conservar el .zip tras descomprimir (por defecto False).
#
# NOTA sobre los .pth: su SHA-256 esperado se toma automaticamente de
# models/registry.json (no hace falta escribirlo aqui). Para datos/zip no hay
# hash: se valida solo por existencia.

ASSETS = [
    # --- DATOS ---------------------------------------------------------------
    {
        "dest": "data.zip",            # se descomprime en data/
        "gdrive_id": "",               # <-- PEGA AQUI el ID de data.zip
        "grupo": "data",
        "zip": True,
        "extract_to": "data",
    },
    {
        "dest": "df_final1.csv",
        "gdrive_id": "",               # <-- df_final1.csv (168 MB)
        "grupo": "data",
    },
    {
        "dest": "df_final.csv",
        "gdrive_id": "",               # <-- df_final.csv
        "grupo": "data",
    },
    {
        "dest": "data_hololens.json",
        "gdrive_id": "",               # <-- data_hololens.json
        "grupo": "data",
    },

    # --- PESOS DE MODELOS ----------------------------------------------------
    # Opcion recomendada: sube un unico ZIP con toda la carpeta models/pp2/ y
    # descomprimelo. El hash de cada .pth se valida contra registry.json.
    {
        "dest": "models_pp2.zip",
        "gdrive_id": "",               # <-- PEGA AQUI el ID de models_pp2.zip
        "grupo": "models",
        "zip": True,
        "extract_to": "models/pp2",    # el zip debe contener la estructura cnn/ dino/ gnn/
    },
    # (Alternativa) Si prefieres subir cada .pth suelto, borra el bloque de
    # arriba y agrega una entrada por archivo, por ejemplo:
    # {"dest": "models/pp2/dino/Qscores/dino_dino_vits16_finetune_ALL_V3.pth",
    #  "gdrive_id": "...", "grupo": "models"},
]

# ---------------------------------------------------------------------------
# 2) LOGICA (normalmente no necesitas tocar nada de aqui para abajo)
# ---------------------------------------------------------------------------


def cargar_hashes_registry() -> dict[str, dict]:
    """Devuelve {ruta_relativa: {'sha256':..., 'bytes':...}} desde registry.json."""
    if not REGISTRY.exists():
        return {}
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    out = {}
    for m in data.get("modelos", []):
        ruta = m.get("ruta", "").replace("\\", "/")
        if ruta:
            out[ruta] = {"sha256": m.get("sha256"), "bytes": m.get("bytes")}
    return out


def sha256_de(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for bloque in iter(lambda: f.read(chunk), b""):
            h.update(bloque)
    return h.hexdigest()


def esperado_para(dest_rel: str, registry: dict) -> dict | None:
    """SHA/bytes esperados para un .pth segun registry.json (o None)."""
    return registry.get(dest_rel.replace("\\", "/"))


def ya_valido(path: Path, esperado: dict | None) -> bool:
    """True si el archivo existe y (si hay hash) coincide."""
    if not path.exists():
        return False
    if esperado and esperado.get("sha256"):
        return sha256_de(path) == esperado["sha256"]
    return True  # sin hash de referencia: basta con que exista


def descargar_gdrive(gdrive_id: str, destino: Path) -> None:
    try:
        import gdown  # import tardio: solo si realmente hay que bajar algo
    except ImportError:
        sys.exit("Falta 'gdown'. Instala con:  pip install gdown")
    destino.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={gdrive_id}"
    gdown.download(url, str(destino), quiet=False)


def descomprimir(zip_path: Path, extract_to: Path) -> None:
    extract_to.mkdir(parents=True, exist_ok=True)
    print(f"    descomprimiendo -> {extract_to} ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(extract_to)


def main() -> int:
    ap = argparse.ArgumentParser(description="Descarga idempotente de datos y modelos desde Drive.")
    ap.add_argument("--check", action="store_true", help="Solo reporta estado, no descarga.")
    ap.add_argument("--force", action="store_true", help="Re-descarga aunque ya exista/valide.")
    ap.add_argument("--only", metavar="GRUPO", help="Procesa solo ese grupo (ej: data, models).")
    args = ap.parse_args()

    registry = cargar_hashes_registry()
    assets = [a for a in ASSETS if not args.only or a.get("grupo") == args.only]

    n_ok = n_bajados = n_pendientes = n_faltan_id = 0
    print(f"Raiz del repo: {RAIZ}\n")

    for a in assets:
        dest_rel = a["dest"]
        dest = RAIZ / dest_rel
        es_zip = a.get("zip", False)
        esperado = esperado_para(dest_rel, registry)

        # Para un zip, "existe" se juzga por la carpeta destino ya poblada.
        if es_zip:
            carpeta = RAIZ / a.get("extract_to", ".")
            presente = carpeta.exists() and any(carpeta.iterdir())
        else:
            presente = ya_valido(dest, esperado)

        etiqueta = f"[{a.get('grupo','?')}] {dest_rel}"

        if presente and not args.force:
            marca = "hash OK" if (esperado and esperado.get("sha256")) else "presente"
            print(f"  OK   {etiqueta}  ({marca})")
            n_ok += 1
            continue

        if args.check:
            print(f"  FALTA {etiqueta}")
            n_pendientes += 1
            continue

        if not a.get("gdrive_id"):
            print(f"  SKIP {etiqueta}  -> sin gdrive_id (rellenalo en ASSETS)")
            n_faltan_id += 1
            continue

        print(f"  BAJAR {etiqueta}")
        descargar_gdrive(a["gdrive_id"], dest)

        if esperado and esperado.get("sha256"):
            real = sha256_de(dest)
            if real != esperado["sha256"]:
                print(f"    !! hash NO coincide ({real[:12]}... != {esperado['sha256'][:12]}...)")
                print("    Descarga corrupta o link equivocado. Revisa el gdrive_id.")
                return 2
            print("    hash verificado OK")

        if es_zip:
            descomprimir(dest, RAIZ / a.get("extract_to", "."))
            if not a.get("keep_zip", False):
                dest.unlink(missing_ok=True)
                print("    zip borrado tras descomprimir")

        n_bajados += 1

    print("\nResumen:")
    print(f"  ya presentes : {n_ok}")
    print(f"  descargados  : {n_bajados}")
    if args.check:
        print(f"  faltan       : {n_pendientes}")
    if n_faltan_id:
        print(f"  sin link     : {n_faltan_id}  (rellena gdrive_id en scripts/fetch_assets.py)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
