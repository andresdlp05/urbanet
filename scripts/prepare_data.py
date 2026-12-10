#!/usr/bin/env python
"""
prepare_data.py - Resolver de datos en cascada (local -> central -> Drive).

Lee manifest.json y, por cada asset pesado (blob), se asegura de que su carpeta
destino exista en DATA_ROOT (data_central). Si falta, descarga el ZIP de Google
Drive, valida el SHA-256 y lo extrae. Idempotente: si ya esta, no hace nada.

Uso:
    python scripts/prepare_data.py            # asegura todo
    python scripts/prepare_data.py --check    # solo informa que falta (no descarga)
    python scripts/prepare_data.py --only derived/graphs

Config (env):
    DATA_ROOT  carpeta raiz de data_central  (default abajo)

Requiere: gdown  (pip install gdown)
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "manifest.json"
DEFAULT_DATA_ROOT = os.getenv("DATA_ROOT", r"C:/Users/vdela/Documents/data_central")


def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(buf), b""):
            h.update(chunk)
    return h.hexdigest()


def is_present(dest: Path) -> bool:
    # Presente = contiene al menos un ARCHIVO real (no solo subcarpetas vacias
    # que otras partes del codigo crean con mkdir, p. ej. config_dino OUT_DIR/WEIGHTS_DIR).
    return dest.exists() and any(p.is_file() for p in dest.rglob("*"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="solo informar; no descargar")
    ap.add_argument("--only", default=None, help="procesar solo este dest (p. ej. derived/graphs)")
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    args = ap.parse_args()

    root = Path(args.data_root)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assets = manifest.get("assets", [])
    if args.only:
        assets = [a for a in assets if a["dest"] == args.only]

    faltan = []
    for a in assets:
        dest = root / a["dest"]
        if is_present(dest):
            print(f"  [ok]    {a['dest']}  (ya presente)")
            continue
        faltan.append(a)
        print(f"  [FALTA] {a['dest']}  <- {a['zip']}")

    if args.check:
        print(f"\nFaltan {len(faltan)} asset(s).")
        return
    if not faltan:
        print("\nTodo presente. Nada que descargar.")
        return

    try:
        import gdown
    except ImportError:
        sys.exit("ERROR: falta gdown. Instala con: pip install gdown")

    for a in faltan:
        dest = root / a["dest"]
        did = a.get("drive_id", "").strip()
        if not did:
            print(f"  [SKIP]  {a['dest']}: sin drive_id en manifest.json")
            continue
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / a["zip"]
            print(f"\n  Descargando {a['zip']} ...")
            gdown.download(id=did, output=str(zpath), quiet=False)
            got = sha256(zpath)
            if got.lower() != a["sha256"].lower():
                sys.exit(f"ERROR integridad {a['zip']}: sha256 {got} != {a['sha256']}")
            print(f"  sha256 OK. Extrayendo en {dest} ...")
            with zipfile.ZipFile(zpath) as z:
                z.extractall(dest)
        print(f"  [listo] {a['dest']}")

    print("\nprepare_data: completado.")


if __name__ == "__main__":
    main()
