"""
Explainer de DINO (al lado de gradcam.py).
  - attention_map : atencion cruda (v1 [CLS] / v2 PCA) -> donde VE objetos (exploracion).
  - judgment_map  : Grad-CAM para ViT condicionado a la salida de seguridad
                    -> donde mira para DECIDIR (juicio). Funciona con backbone
                    congelado (Caso A) o afinado (Caso B).
Ambos devuelven un mapa 2D ya reescalado a (H_MAP, W_MAP), normalizado 0-1.
"""
import torch
import torch.nn.functional as F

try:
    import config_dino as C
    from models.classification.dino import backbone as B
except Exception:
    from ... import config_dino as C          # type: ignore
    from ..classification.dino import backbone as B


def attention_map(dino_clf, x):
    """Atencion cruda del backbone (sin usar la cabeza)."""
    a = B.raw_attention(dino_clf.model, dino_clf.patch, dino_clf.version, x)
    return B.upscale(a)


def judgment_map(dino_clf, x):
    """
    Grad-CAM para ViT: usa los tokens de parche como activacion y los pondera por
    el gradiente de la salida de seguridad (clase 'seguro' o el score de regresion).
    """
    model, version, head = dino_clf.model, dino_clf.version, dino_clf.head
    x = x.clone().to(C.DEVICE)

    if version == "v2":
        feats = model.forward_features(x)
        tok, cls = feats["x_norm_patchtokens"], feats["x_norm_clstoken"]
    else:
        out = model.get_intermediate_layers(x, n=1)[0]
        cls, tok = out[:, 0], out[:, 1:]
    tok.retain_grad()

    logit = head(cls)                                   # [1,1] o [1,2]
    target = logit[0, -1] if logit.ndim == 2 and logit.shape[1] > 1 else logit.sum()
    model.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)
    target.backward()

    weights = tok.grad[0].mean(0)                       # importancia por canal
    cam = F.relu((tok[0] * weights).sum(-1))            # [N]
    gh = gw = x.shape[-1] // (14 if version == "v2" else 16)
    cam = cam.reshape(gh, gw).detach().cpu().numpy()
    cam = cam - cam.min()
    return B.upscale(cam / (cam.max() + 1e-12))
