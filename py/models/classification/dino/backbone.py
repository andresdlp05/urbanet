"""
Backbones DINO v1 / DINOv2: carga y extraccion de feature [CLS], tokens de parche,
atencion cruda y PCA. Mismo rol que vgg/vgg16.py dentro de classification/cnn.
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F

try:
    import config_dino as C
except Exception:
    from .... import config_dino as C   # type: ignore


def _hub_load(repo, name):
    """
    Carga via torch.hub evitando el choque entre el 'utils.py'/'vision_transformer.py'
    del repo DINO y el paquete py/utils del proyecto. Oculta esos modulos del cache
    durante la carga (torch.hub pone su carpeta primero en el path) y los restaura.
    """
    chocan = ("utils", "vision_transformer", "hubconf")
    guardado = {k: sys.modules[k] for k in list(sys.modules)
                if k in chocan or k.startswith("utils.")}
    for k in guardado:
        del sys.modules[k]
    try:
        return torch.hub.load(repo, name, trust_repo=True)
    finally:
        for k in list(sys.modules):
            if k in chocan or k.startswith("utils."):
                del sys.modules[k]
        sys.modules.update(guardado)                 # restaura tu py/utils


def load_backbone(name):
    """Devuelve (modelo, patch, version) para 'dino_vitsXX' o 'dinov2_*'."""
    if name.startswith("dinov2"):
        model = _hub_load("facebookresearch/dinov2", name)
        patch, version = 14, "v2"
    else:
        model = _hub_load("facebookresearch/dino:main", name)
        patch = int(name.split("vit")[1][1:]) if "vit" in name else 16
        version = "v1"
    return model.to(C.DEVICE).eval(), patch, version


def cls_feature(model, version, x):
    """Embedding global (para la cabeza). x: [B,3,H,W] normalizado ImageNet."""
    if version == "v2":
        return model.forward_features(x)["x_norm_clstoken"]
    return model(x)


def patch_tokens(model, version, x):
    """Tokens por parche [B,N,D] y rejilla (gh,gw)."""
    gh = gw = x.shape[-1] // (14 if version == "v2" else 16)
    if version == "v2":
        t = model.forward_features(x)["x_norm_patchtokens"]
    else:
        t = model.get_intermediate_layers(x, n=1)[0][:, 1:, :]
    return t, (gh, gw)


def feature_dim(model, version):
    with torch.no_grad():
        x = torch.zeros(1, 3, C.IMG_SIZE, C.IMG_SIZE, device=C.DEVICE)
        return cls_feature(model, version, x).shape[-1]


def raw_attention(model, patch, version, x):
    """
    Mapa 'donde ve objetos' SIN entrenar (Caso A generico).
    v1 -> atencion [CLS] (Caron 2021). v2 -> 1er PCA de parches (Oquab 2023).
    Devuelve 2D (gh,gw) normalizado 0-1.
    """
    gh = gw = x.shape[-1] // patch
    if version == "v1":
        attn = model.get_last_selfattention(x)          # [1,nh,N+1,N+1]
        nh = attn.shape[1]
        a = attn[0, :, 0, 1:].reshape(nh, gh, gw).mean(0).detach().cpu().numpy()
    else:
        t, (gh, gw) = patch_tokens(model, version, x)
        f = t[0].detach().cpu().numpy()
        f = f - f.mean(0, keepdims=True)
        _, _, vt = np.linalg.svd(f, full_matrices=False)
        a = (f @ vt[0]).reshape(gh, gw)
        if a.mean() < 0:
            a = -a
    a = a - a.min()
    return a / (a.max() + 1e-12)


def upscale(map2d):
    """Reescala (gh,gw) a (H_MAP,W_MAP) bilineal."""
    t = torch.tensor(map2d, dtype=torch.float32)[None, None]
    t = F.interpolate(t, size=(C.H_MAP, C.W_MAP), mode="bilinear", align_corners=False)
    return t[0, 0].numpy()
