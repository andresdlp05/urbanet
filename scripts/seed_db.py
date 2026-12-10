#!/usr/bin/env python
"""
seed_db.py - Construye catalogo.db (SQLite) a partir de los METADATOS tabulares
de data_central/db/ (votes, qscores, locations, places, studies, scores) y del
registro de modelos (models/registry.json).

Los BLOBS (imagenes, .pth, .npz, grafos) NO entran aqui: solo METADATOS y
referencias (image_path, ruta, sha256). Idempotente: reconstruye las tablas.

Uso:
    python scripts/seed_db.py
    python scripts/seed_db.py --db-dir "C:/Users/vdela/Documents/data_central/db"

Config:
    DATA_CENTRAL_DB  (env)  carpeta db/ de data_central  (default abajo)
"""
import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

DEFAULT_DB_DIR = os.getenv(
    "DATA_CENTRAL_DB", r"C:/Users/vdela/Documents/data_central/db"
)
REPO = Path(__file__).resolve().parents[1]
REGISTRY = REPO / "models" / "registry.json"


def clean_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Sanea nombres de columna: no-alfanumerico -> '_' (trueskill.score -> trueskill_score)."""
    df.columns = [re.sub(r"[^0-9A-Za-z_]", "_", str(c)).strip("_") for c in df.columns]
    return df


def load_table(con, name, path, sep, add_image_path=False):
    if not Path(path).exists():
        print(f"  [skip] {name}: no existe {path}")
        return 0
    df = pd.read_csv(path, sep=sep, dtype={0: str}, low_memory=False)
    df = clean_cols(df)
    if add_image_path and "image_path" not in df.columns:
        # puente a los blobs: City/image_id.JPG (igual que data/pp2/images/<City>/<id>.JPG)
        if {"city", "image_id"}.issubset(df.columns):
            df["image_path"] = df["city"].astype(str) + "/" + df["image_id"].astype(str) + ".JPG"
    df.to_sql(name, con, if_exists="replace", index=False, chunksize=50_000)
    return len(df)


def load_models(con, registry_path):
    if not Path(registry_path).exists():
        print(f"  [skip] modelos: no existe {registry_path}")
        return 0
    reg = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    rows = []
    for m in reg.get("modelos", []):
        met = m.get("metricas_validacion") or {}
        rows.append({
            "ruta": m.get("ruta"),
            "familia": m.get("familia"),
            "backbone": m.get("backbone"),
            "regimen": m.get("regimen"),
            "bytes": m.get("bytes"),
            "mb": m.get("mb"),
            "sha256": m.get("sha256"),
            "modificado_utc": m.get("modificado_utc"),
            "accuracy": met.get("accuracy"),
            "precision": met.get("precision"),
            "recall": met.get("recall"),
            "f1_score": met.get("f1_score"),
        })
    df = pd.DataFrame(rows)
    df.to_sql("modelos", con, if_exists="replace", index=False)
    return len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-dir", default=DEFAULT_DB_DIR, help="carpeta db/ de data_central")
    ap.add_argument("--registry", default=str(REGISTRY), help="models/registry.json")
    args = ap.parse_args()

    db_dir = Path(args.db_dir)
    if not db_dir.exists():
        sys.exit(f"ERROR: no existe db-dir: {db_dir}")
    out = db_dir / "catalogo.db"

    tables = [
        # (tabla, ruta relativa a db/, separador, add_image_path)
        ("votes",     db_dir / "raw" / "votes.tsv",       "\t", False),
        ("qscores",   db_dir / "raw" / "qscores.tsv",     "\t", False),
        ("locations", db_dir / "raw" / "locations.tsv",   "\t", False),
        ("places",    db_dir / "raw" / "places.tsv",      "\t", False),
        ("studies",   db_dir / "raw" / "studies.tsv",     "\t", False),
        ("imagenes",  db_dir / "qscores" / "scores_all.csv", ";", True),
        ("scores_rio", db_dir / "qscores" / "scores.csv",  ";", True),
    ]

    print(f"Construyendo {out}\n")
    con = sqlite3.connect(out)
    try:
        counts = {}
        for name, path, sep, aip in tables:
            counts[name] = load_table(con, name, path, sep, add_image_path=aip)
            print(f"  [ok] {name:<10} {counts[name]:>9,} filas")
        counts["modelos"] = load_models(con, args.registry)
        print(f"  [ok] {'modelos':<10} {counts['modelos']:>9,} filas")

        # indices utiles (puente metadatos <-> blobs y joins frecuentes)
        cur = con.cursor()
        for sql in [
            "CREATE INDEX IF NOT EXISTS ix_imagenes_id   ON imagenes(image_id)",
            "CREATE INDEX IF NOT EXISTS ix_imagenes_city ON imagenes(city)",
            "CREATE INDEX IF NOT EXISTS ix_votes_study   ON votes(study_id)",
            "CREATE INDEX IF NOT EXISTS ix_qscores_loc   ON qscores(location_id)",
            "CREATE INDEX IF NOT EXISTS ix_qscores_place ON qscores(place_id)",
            "CREATE INDEX IF NOT EXISTS ix_modelos_fam   ON modelos(familia)",
        ]:
            try:
                cur.execute(sql)
            except sqlite3.OperationalError as e:
                print(f"  [warn] indice: {e}")
        con.commit()
    finally:
        con.close()

    size_mb = out.stat().st_size / 1e6
    print(f"\nListo: {out}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
