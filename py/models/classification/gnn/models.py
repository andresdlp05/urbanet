"""
GIN y GraphSAGE con la configuración de Cui & Lou (2025), p. 462:
3 capas ocultas, dropout 0,3, ReLU, Adam lr 1e-4, "learning rate scheduler".
No especificado en el paper (fijado aquí): 64 neuronas ocultas, pooling por suma, lote 64,
ReduceLROnPlateau, parada temprana con la pérdida de validación.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, SAGEConv, global_add_pool


class GrafoGNN(nn.Module):
    def __init__(self, tipo="gin", din=15, oculto=64, capas=3, dropout=0.3, num_clases=2):
        super().__init__()
        self.tipo = tipo
        self.convs = nn.ModuleList()
        for i in range(capas):
            d = din if i == 0 else oculto
            if tipo == "gin":   # fórmula (1): h_v = MLP((1+ε)·h_v + Σ_{u∈N(v)} h_u)
                self.convs.append(GINConv(nn.Sequential(nn.Linear(d, oculto), nn.ReLU(), nn.Linear(oculto, oculto)),
                                          train_eps=True))
            else:               # fórmula (2): h_v = σ(W · AGG({h_v} ∪ {h_u}))
                self.convs.append(SAGEConv(d, oculto))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(oculto, num_clases)

    def forward(self, x, edge_index, batch=None):
        for c in self.convs:
            x = self.drop(F.relu(c(x, edge_index)))
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        return self.head(global_add_pool(x, batch))


def estandarizador(grafos):
    """Media y desvío de los atributos (solo con los grafos de entrenamiento). 'item' no se toca."""
    X = np.concatenate([g["x"] for g in grafos])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    mu[0], sd[0] = 0.0, 1.0       # item queda como entero 1-150, igual que el paper
    return mu, sd


def a_data(g, mu, sd, y=None):
    x = (g["x"] - mu) / sd
    d = Data(x=torch.tensor(x, dtype=torch.float32), edge_index=torch.tensor(g["edge_index"]),
             edge_attr=torch.tensor(g["edge_attr"]))
    if y is not None:
        d.y = torch.tensor([int(y)])
    return d


def entrenar(modelo, train_data, val_data, device, epocas=100, paciencia=10, lr=1e-4, lote=64, verbose=True):
    modelo = modelo.to(device)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    tl = DataLoader(train_data, batch_size=lote, shuffle=True)
    vl = DataLoader(val_data, batch_size=512)
    mejor, estado, malas = np.inf, None, 0
    historia = {"train_loss": [], "val_loss": [], "val_acc": []}
    for ep in range(epocas):
        modelo.train(); tr_loss = 0
        for b in tl:
            b = b.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(modelo(b.x, b.edge_index, b.batch), b.y)
            loss.backward(); opt.step(); tr_loss += loss.item() * b.num_graphs
        modelo.eval(); v_loss, v_ok = 0, 0
        with torch.no_grad():
            for b in vl:
                b = b.to(device); o = modelo(b.x, b.edge_index, b.batch)
                v_loss += F.cross_entropy(o, b.y, reduction="sum").item(); v_ok += (o.argmax(1) == b.y).sum().item()
        v_loss /= len(val_data); sch.step(v_loss)
        historia["train_loss"].append(tr_loss / len(train_data)); historia["val_loss"].append(v_loss)
        historia["val_acc"].append(v_ok / len(val_data))
        if verbose:
            print(f"Epoch {ep + 1}: train_loss {historia['train_loss'][-1]:.4f} | val_loss {v_loss:.4f} | val_acc {historia['val_acc'][-1]:.4f}")
        if v_loss < mejor - 1e-4:
            mejor, malas = v_loss, 0
            estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
            if verbose:
                print(f" Epoch {ep + 1}: New best model saved! Val loss: {v_loss:.4f}")
        else:
            malas += 1
            if malas >= paciencia:
                print(f"Parada temprana en la época {ep + 1}")
                break
    modelo.load_state_dict(estado)
    return modelo, historia


def predecir_proba(modelo, datos, device, lote=512):
    """Probabilidad de la clase 1 (segura)."""
    modelo.eval(); out = []
    with torch.no_grad():
        for b in DataLoader(datos, batch_size=lote):
            b = b.to(device)
            out.append(torch.softmax(modelo(b.x, b.edge_index, b.batch), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def metricas(y, proba, umbral=0.5):
    from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                                 balanced_accuracy_score, roc_auc_score)
    p = (proba > umbral).astype(int)
    return dict(accuracy=accuracy_score(y, p),
                f1=f1_score(y, p, average="weighted", zero_division=0),            # como el paper
                precision=precision_score(y, p, average="weighted", zero_division=0),
                recall=recall_score(y, p, average="weighted", zero_division=0),
                bal_accuracy=balanced_accuracy_score(y, p),                         # agregadas por nosotros
                auc=roc_auc_score(y, proba) if len(np.unique(y)) > 1 else np.nan)
