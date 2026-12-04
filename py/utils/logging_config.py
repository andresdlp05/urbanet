# -*- coding: utf-8 -*-
"""Logging estructurado para UrbaNet (aditivo y OPCIONAL).

No reemplaza los `print(...)` existentes (para no alterar ninguna salida). Es un helper para
código nuevo o para migrar poco a poco:

    from utils.logging_config import get_logger
    log = get_logger(__name__)
    log.info("entrenando backbone=%s epochs=%d", name, n)

El nivel se controla con la variable de entorno LOG_LEVEL (DEBUG/INFO/WARNING/ERROR; por defecto INFO).
"""
import logging
import os

_FORMATO = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_CONFIGURADO = False


def get_logger(name: str = "urbanet") -> logging.Logger:
    global _CONFIGURADO
    if not _CONFIGURADO:
        logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(), format=_FORMATO)
        _CONFIGURADO = True
    return logging.getLogger(name)
