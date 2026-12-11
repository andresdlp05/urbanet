"""Propuesta G - ConvNeXt (familia CNN moderna): fine-tuning / cabeza lineal.

ConvNeXt (Liu et al. 2022, "A ConvNet for the 2020s") es una CNN moderna que
rivaliza con los ViT. Aqui es el contraste "CNN" del benchmark (vs VGG16 clasico).
Motor homologado en models.classification.common. Control: scripts/run_proposal_G_convnext.py
"""
from models.classification.common import train as T


def run(mode=None, epochs=None, lr=None, csv=None):
    return T.run("convnext", mode=mode, epochs=epochs, lr=lr, family="convnext", csv=csv)
