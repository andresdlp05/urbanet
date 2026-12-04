# Atajos de MLOps para UrbaNet. (En Windows sin `make`: copia el comando de cada receta.)
PY ?= python

.PHONY: help install install-dev lock test lint format registry hooks clean

help:
	@echo "install      - instala dependencias de ejecución (requirements.txt)"
	@echo "install-dev  - instala herramientas de dev (requirements-dev.txt)"
	@echo "lock         - congela el entorno actual en requirements.lock (versiones exactas)"
	@echo "test         - corre los tests (desde tests/ por la colisión del paquete 'py')"
	@echo "lint         - ruff sobre scripts/ y tests/"
	@echo "registry     - regenera models/registry.json (hash + métricas de cada checkpoint)"
	@echo "hooks        - instala los git hooks de pre-commit"

install:      ; $(PY) -m pip install -r requirements.txt
install-dev:  ; $(PY) -m pip install -r requirements-dev.txt
lock:         ; $(PY) -m pip freeze > requirements.lock
test:         ; cd tests && $(PY) -m pytest -q
lint:         ; ruff check scripts tests
format:       ; ruff format scripts tests
registry:     ; $(PY) scripts/build_model_registry.py
hooks:        ; pre-commit install

clean:
	find . -type d -name __pycache__ -not -path './venv/*' -exec rm -rf {} + 2>/dev/null || true
