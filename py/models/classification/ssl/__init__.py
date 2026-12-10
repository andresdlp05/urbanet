"""Propuesta D - SSL street view (SimCLR): cabeza lineal (probe) sobre backbone propio.

El pre-entrenamiento SimCLR vive en el runner (scripts/run_proposal_D_ssl.py pretrain),
que guarda el backbone; aqui el 'probe' supervisado homologado. Control: ese mismo runner.
"""
from models.classification.common import train as T


def run(mode="linear", epochs=None, lr=None, ckpt=None, csv=None):
    return T.run("ssl", mode=mode, epochs=epochs, lr=lr, family="ssl", ckpt=ckpt, csv=csv)
