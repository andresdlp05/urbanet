# -*- coding: utf-8 -*-
"""Carga módulos del proyecto por RUTA (no por `import py`), para evitar la colisión del
paquete local `py` con la librería `py` de PyPI que usa pytest. Los tests se ejecutan con
cwd = tests/ (ver Makefile) para que el arranque de pytest resuelva la `py` correcta."""
import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_module(relpath: str, name: str):
    """Importa <PROJECT_ROOT>/<relpath> bajo un nombre único (sin tocar el paquete `py`)."""
    path = PROJECT_ROOT / relpath
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
