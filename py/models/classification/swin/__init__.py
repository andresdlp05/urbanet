"""Propuesta C - Swin Transformer v2-B: fine-tuning / cabeza lineal.

Motor homologado en models.classification.common. Control: scripts/run_proposal_C_swin.py
"""
from models.classification.common import train as T


def run(mode=None, epochs=None, lr=None, csv=None):
    return T.run("swin", mode=mode, epochs=epochs, lr=lr, family="swin", csv=csv)
