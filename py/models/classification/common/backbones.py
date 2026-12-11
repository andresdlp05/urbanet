"""Fabrica de backbones para el benchmark.

Cada backbone expone un EXTRACTOR (imagen -> vector de features) + su transform + la
dimension de features. La cabeza lineal (2 clases) la pone benchmark.train. Asi un mismo
bucle de entrenamiento sirve para CLIP / DINOv2 / Swin / SSL.

Imports pesados (torch.hub, transformers) son perezosos: importar este modulo es barato.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
from torchvision import transforms

import config_dino as C

_IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
_CLIP = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])


def _tf(size, mean_std):
    m, s = mean_std
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(m, s),
    ])


@dataclass
class BackboneSpec:
    name: str
    extractor: nn.Module       # imagen [B,3,H,W] -> features [B,D]
    feat_dim: int
    transform: Callable
    default_kind: str          # "linear" (congelado) o "finetune"


# ----------------------------------------------------------------- CLIP (A) ----
class _ClipFeat(nn.Module):
    def __init__(self, model_id="openai/clip-vit-base-patch16"):
        super().__init__()
        from transformers import CLIPModel
        self.clip = CLIPModel.from_pretrained(model_id)

    def forward(self, x):
        # Proyeccion manual: estable entre versiones de transformers.
        # (get_image_features puede devolver un objeto BaseModelOutputWithPooling
        #  en versiones nuevas en vez del tensor 512-dim -> rompe el Linear head)
        v = self.clip.vision_model(pixel_values=x)
        pooled = v.pooler_output if getattr(v, "pooler_output", None) is not None else v[1]
        return self.clip.visual_projection(pooled)


def _clip():
    ext = _ClipFeat()
    return BackboneSpec("clip_vitb16", ext, 512, _tf(224, _CLIP), "linear")


# --------------------------------------------------------------- DINOv2 (B) ----
class _HubFeat(nn.Module):
    def __init__(self, repo, name):
        super().__init__()
        self.net = torch.hub.load(repo, name, trust_repo=True)

    def forward(self, x):
        return self.net(x)          # CLS embedding


def _dinov2(variant="dinov2_vitb14_reg"):
    ext = _HubFeat("facebookresearch/dinov2", variant)
    dim = {"dinov2_vits14_reg": 384, "dinov2_vitb14_reg": 768,
           "dinov2_vitl14_reg": 1024}.get(variant, 768)
    return BackboneSpec(variant, ext, dim, _tf(224, _IMAGENET), "finetune")


# ----------------------------------------------------------------- Swin (C) ----
def _swin(variant="swin_v2_b"):
    from torchvision import models
    weights = models.get_model_weights(variant).DEFAULT
    net = models.get_model(variant, weights=weights)
    dim = net.head.in_features
    net.head = nn.Identity()        # extractor -> vector pooled
    tf = weights.transforms()       # preprocesado oficial del peso
    return BackboneSpec(variant, net, dim, tf, "finetune")


# ----------------------------------------------------- ConvNeXt (familia CNN) ---
def _convnext(variant="convnext_tiny"):
    """ConvNeXt (Liu et al. 2022, 'A ConvNet for the 2020s'): CNN moderna.
    El clasificador es Sequential(LayerNorm2d, Flatten, Linear); dejamos todo menos
    la Linear final -> extractor que devuelve un vector [B, dim]."""
    from torchvision import models
    weights = models.get_model_weights(variant).DEFAULT
    net = models.get_model(variant, weights=weights)
    dim = net.classifier[-1].in_features       # in_features de la Linear final
    net.classifier[-1] = nn.Identity()         # quita la cabeza de clases (queda norm+flatten)
    tf = weights.transforms()                  # preprocesado oficial del peso
    return BackboneSpec(variant, net, dim, tf, "finetune")


# ------------------------------------------------------- SSL ResNet50 (D) ------
def _ssl_resnet50(ckpt: Optional[str]):
    from torchvision import models
    net = models.resnet50(weights=None)
    dim = net.fc.in_features
    net.fc = nn.Identity()
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu")
        sd = sd.get("encoder", sd.get("state_dict", sd))
        net.load_state_dict({k.replace("encoder.", ""): v for k, v in sd.items()
                             if "projector" not in k and "fc" not in k}, strict=False)
        print(f"[ssl] backbone cargado de {ckpt}")
    return BackboneSpec("ssl_resnet50", net, dim, _tf(224, _IMAGENET), "linear")


# --------------------------------------------- CNN VGG16-GAP (clasico) ---------
class _Vgg16GapFeat(nn.Module):
    """VGG16 ImageNet -> GAP -> vector 512. Mismo extractor que el VGG16_GAP clasico,
    pero expuesto como feature-extractor para el bucle comun del benchmark."""
    def __init__(self):
        super().__init__()
        from torchvision import models
        m = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        self.features = m.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        return torch.flatten(self.pool(self.features(x)), 1)   # [B,512]


def _cnn_vgg16gap():
    # finetune por defecto: se ajusta el backbone VGG16 + cabeza con todas las
    # imagenes de Place Pulse (menos las 150 del experimento), como en la tesis.
    return BackboneSpec("vgg16_gap", _Vgg16GapFeat(), 512, _tf(224, _IMAGENET), "finetune")


# ------------------------------------------------- DINO v1 / v2 (clasico) -------
class _DinoFeat(nn.Module):
    """Envuelve el backbone DINO del proyecto (models.classification.dino.backbone)
    exponiendo la feature [CLS] como un extractor estandar."""
    def __init__(self, name):
        super().__init__()
        from models.classification.dino import backbone as DB
        self._DB = DB
        self.model, self.patch, self.version = DB.load_backbone(name)

    def forward(self, x):
        return self._DB.cls_feature(self.model, self.version, x)


def _dino(name="dino_vits16"):
    ext = _DinoFeat(name)
    dim = ext._DB.feature_dim(ext.model, ext.version)
    return BackboneSpec(name, ext, dim, _tf(224, _IMAGENET), "linear")


def get_backbone(name: str, ckpt: Optional[str] = None) -> BackboneSpec:
    name = name.lower()
    if name in ("clip", "a"):
        return _clip()
    if name in ("dinov2", "b"):
        return _dinov2()
    if name in ("swin", "c"):
        return _swin()
    if name in ("ssl", "d"):
        return _ssl_resnet50(ckpt)
    if name in ("convnext", "g", "convnext_tiny"):
        return _convnext("convnext_tiny")
    if name in ("convnext_base",):
        return _convnext("convnext_base")
    # --- arquitecturas "clasicas" homologadas al mismo marco ---
    if name in ("cnn", "vgg16", "vgg16_gap"):
        return _cnn_vgg16gap()
    if name in ("dino", "dino_v1", "dino_vits16"):
        return _dino("dino_vits16")
    if name in ("dino_v2", "dinov2_reg", "dinov2_vits14_reg"):
        return _dino("dinov2_vits14_reg")
    raise ValueError(f"backbone desconocido: {name}")
