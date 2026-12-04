# MLOps en UrbaNet

Todo lo de abajo es **aditivo**: no cambia el entrenamiento, los datos, los notebooks ni los
resultados. Solo añade reproducibilidad, trazabilidad, pruebas y automatización.

## Brecha → solución

| Brecha detectada | Solución añadida |
|---|---|
| Dependencias sin versiones | `requirements.lock` (pip freeze del venv real) + `pyproject.toml` |
| Sin versionado/registro de modelos | `models/registry.json` + `scripts/build_model_registry.py` (hash SHA‑256, tamaño, fecha y métricas por checkpoint) |
| Sin tests | `tests/` con pytest sobre las funciones de métrica y el mapeo PlacePulse |
| Sin CI | `.github/workflows/ci.yml` (lint + tests en cada push/PR) |
| Sin contenedor | `Dockerfile` + `.dockerignore` (entorno CPU reproducible) |
| Sin automatización del pipeline | `Makefile` con atajos (`install`, `lock`, `test`, `registry`, …) |
| Sin lint/hooks | `pyproject.toml` (ruff) + `.pre-commit-config.yaml` |
| `print()` en vez de logging | `py/utils/logging_config.py` (helper opcional, no reemplaza nada) |
| Diffs ruidosos CRLF/LF | `.gitattributes` |

## Cómo usarlo

```bash
# Reproducir el entorno EXACTO (versiones congeladas)
pip install -r requirements.lock

# Instalar herramientas de desarrollo
pip install -r requirements-dev.txt

# Correr los tests  (OJO: desde tests/ , ver más abajo)
cd tests && python -m pytest -q

# Regenerar el registro de modelos
python scripts/build_model_registry.py

# Activar los git hooks
pre-commit install
```

## Nota importante: el paquete se llama `py`

El código vive en `py/`, nombre que **colisiona con la librería `py` de PyPI** que usa pytest.
Por eso los tests se ejecutan con `cwd = tests/` (así pytest resuelve la `py` correcta) y cargan
los módulos del proyecto por ruta (`tests/_helpers.py`), no con `import py`.

**Recomendación a futuro** (requiere tocar imports, por eso NO se hizo aquí para no afectar
resultados): renombrar `py/` → `urbanet/` y publicar el paquete. Eliminaría la colisión y los
`sys.path.insert` repartidos por el código.

## Lo que queda fuera de alcance (decisión consciente)

- **No** se reentrenó ningún modelo ni se reejecutaron notebooks.
- **No** se activó `nbstripout` sobre los notebooks existentes (borraría salidas que son tus
  resultados). Queda como hook opcional comentado en `.pre-commit-config.yaml`.
- **No** se migraron los `print()` a logging (riesgo de cambiar salidas); el helper está listo
  para adopción gradual.
- Tracking de experimentos (MLflow/W&B): no añadido como dependencia; el `registry.json` + las
  métricas en JSON cubren lo mínimo. Es el siguiente paso natural si se quiere comparar runs.
