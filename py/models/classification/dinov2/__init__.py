"""Propuesta B - DINOv2 ViT-B/14 (reg): cabeza lineal / fine-tuning.

Motor homologado en models.classification.common. Control: scripts/run_proposal_B_dinov2.py
"""
from models.classification.common import train as T


def run(mode=None, epochs=None, lr=None, csv=None):
    return T.run("dinov2", mode=mode, epochs=epochs, lr=lr, family="dinov2", csv=csv)
