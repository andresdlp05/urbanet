"""
Grafos de escena al estilo de Cui & Lou (2025), CAADRIA 2025, vol. 4, pp. 459-468.

Paso 2 (segmentación): el paper usa PSPNet en ADE20K (p. 461). Aquí: SegFormer ADE20K de
    Hugging Face (sustituto declarado, mismas 150 clases). Opcional: máscaras manuales UPD4K.
Paso 3 (profundidad): el paper usa MonoDepth, valores 0-255 (p. 461). Aquí: Depth Anything V2
    Small (sustituto declarado), normalizado a 0-255 por imagen.
Paso 4 (nodos): cada componente conectada de cada clase (OpenCV), 15 atributos (p. 461).
Paso 5 (aristas): componentes que se tocan; atributo = distancia entre centroides (p. 461).
"""
import os
import numpy as np
import cv2
from PIL import Image

H, W = 300, 400   # tamaño de las fotos de Place Pulse 2 (el paper también usa 400x300, p. 463)
ATRIBUTOS = ["item", "centroid_x", "centroid_y", "center_depth", "mean_depth", "std_depth", "var_depth",
             "proportion", "elongation", "circularity", "rectangularity", "aspect_ratio", "convexity",
             "eccentricity", "symmetry"]


# ------------------------------------------------------------------------------------------
# Paso 2: segmentación
# ------------------------------------------------------------------------------------------
class Segmentador:
    """SegFormer entrenado en ADE20K. Devuelve máscaras 300x400 con ids 1-150 (como UPD4K/ADE20K 1-based)."""

    def __init__(self, modelo="nvidia/segformer-b2-finetuned-ade-512-512", device="cuda", sumar_id=1, fp16=True):
        from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
        import torch
        self.torch = torch
        self.device = device
        self.fp16 = fp16 and str(device).startswith("cuda")   # media precisión: menos memoria y cálculos más cortos
        self.proc = SegformerImageProcessor.from_pretrained(modelo)
        self.net = SegformerForSemanticSegmentation.from_pretrained(modelo).to(device).eval()
        if self.fp16:
            self.net = self.net.half()
        self.sumar_id = sumar_id   # ADE20K en HF es 0-based; +1 para que cielo = 3 como en UPD4K

    def __call__(self, rutas):
        imgs = [Image.open(r).convert("RGB").resize((W, H)) for r in rutas]
        x = self.proc(images=imgs, return_tensors="pt")["pixel_values"].to(self.device)
        if self.fp16:
            x = x.half()
        with self.torch.no_grad():
            logits = self.net(pixel_values=x).logits.float()
            logits = self.torch.nn.functional.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        return (logits.argmax(1).cpu().numpy() + self.sumar_id).astype(np.uint8)


# ------------------------------------------------------------------------------------------
# Paso 3: profundidad
# ------------------------------------------------------------------------------------------
class Profundidad:
    """Depth Anything V2 Small. Devuelve mapas 300x400 en 0-255 (mayor = más cerca)."""

    def __init__(self, modelo="depth-anything/Depth-Anything-V2-Small-hf", device="cuda", fp16=True):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        import torch
        self.torch = torch
        self.device = device
        self.fp16 = fp16 and str(device).startswith("cuda")
        self.proc = AutoImageProcessor.from_pretrained(modelo)
        self.net = AutoModelForDepthEstimation.from_pretrained(modelo).to(device).eval()
        if self.fp16:
            self.net = self.net.half()

    def __call__(self, rutas):
        imgs = [Image.open(r).convert("RGB").resize((W, H)) for r in rutas]
        x = self.proc(images=imgs, return_tensors="pt")["pixel_values"].to(self.device)
        if self.fp16:
            x = x.half()
        with self.torch.no_grad():
            d = self.net(pixel_values=x).predicted_depth.float().unsqueeze(1)
            d = self.torch.nn.functional.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        d = d.cpu().numpy()
        mn = d.reshape(len(d), -1).min(1)[:, None, None]
        mx = d.reshape(len(d), -1).max(1)[:, None, None]
        return ((d - mn) / (mx - mn + 1e-9) * 255).astype(np.uint8)


def procesar_lote(df, funcion, carpeta, col_ruta="image_path", lote=16, desc=""):
    """Aplica segmentación o profundidad a todas las fotos y guarda un PNG por foto (salta las ya hechas)."""
    from tqdm import tqdm
    os.makedirs(carpeta, exist_ok=True)
    faltan = df[[not os.path.exists(f"{carpeta}{i}.png") for i in df.image_id]]
    print(f"{desc}: {len(df) - len(faltan)} ya hechas, {len(faltan)} por hacer")
    for k in tqdm(range(0, len(faltan), lote), desc=desc, mininterval=30):
        b = faltan.iloc[k:k + lote]
        try:
            salida = funcion(b[col_ruta].tolist())
        except (OSError, ValueError) as e:      # foto dañada o que no existe: se salta y se avisa
            print("Saltando lote por foto ilegible:", e)
            continue
        for iid, arr in zip(b.image_id, salida):
            Image.fromarray(arr).save(f"{carpeta}{iid}.png")


# ------------------------------------------------------------------------------------------
# Paso 4-5: máscara (+ profundidad) -> grafo
# ------------------------------------------------------------------------------------------
def quitar_desorden(m):
    """Máscara UPD4K -> solo ADE20K: los píxeles 151-163 toman la clase del vecino no-desorden más cercano."""
    from scipy.ndimage import distance_transform_edt
    d = m >= 151
    if not d.any():
        return m
    iy, ix = distance_transform_edt(d, return_distances=False, return_indices=True)
    return m[iy, ix]


def _forma(comp):
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    A = float(comp.sum()); P = cv2.arcLength(c, True) or 1.0
    x, y, w, h = cv2.boundingRect(c)
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    hull = cv2.convexHull(c)
    mu = cv2.moments(comp, binaryImage=True)
    cov = np.array([[mu["mu20"], mu["mu11"]], [mu["mu11"], mu["mu02"]]]) / max(mu["m00"], 1)
    l1, l2 = sorted(np.linalg.eigvalsh(cov))[::-1]
    sub = comp[y:y + h, x:x + w].astype(bool)
    return [
        max(rw, rh) / max(min(rw, rh), 1e-9),                       # elongation = lado largo / corto (Fig. 1: 3,24)
        min(4 * np.pi * A / P ** 2, 1.0),                           # circularity = 4πA/P²
        A / max(rw * rh, 1.0),                                      # rectangularity = A / rectángulo mínimo
        w / max(h, 1),                                              # aspect_ratio = ancho / alto
        cv2.arcLength(hull, True) / P,                              # convexity = perímetro casco / perímetro
        float(np.sqrt(1 - l2 / l1)) if l1 > 0 else 0.0,             # eccentricity (momentos)
        (sub & sub[:, ::-1]).sum() / max((sub | sub[:, ::-1]).sum(), 1),  # symmetry = IoU con su espejo
    ]


def mascara_a_grafo(mask, depth=None, min_px=50):
    """Devuelve dict con x (n x 15), edge_index (2 x e) y edge_attr (e x 1)."""
    mask = np.asarray(mask)
    nodos, comps = [], []
    for k in np.unique(mask):
        n, lab = cv2.connectedComponents((mask == k).astype(np.uint8), connectivity=8)
        for j in range(1, n):
            comp = (lab == j).astype(np.uint8)
            if comp.sum() < min_px:
                continue
            ys, xs = np.nonzero(comp)
            cx, cy = xs.mean(), ys.mean()
            if depth is not None:
                dv = depth[ys, xs].astype(np.float32)
                dep = [float(depth[int(round(cy)), int(round(cx))]), dv.mean(), dv.std(), dv.var()]
            else:
                dep = [0.0, 0.0, 0.0, 0.0]
            nodos.append([int(k), cx, cy, *dep, comp.sum() / mask.size, *_forma(comp)])
            comps.append(comp)
    idmap = np.full(mask.shape, -1, int)
    for i, c in enumerate(comps):
        idmap[c.astype(bool)] = i
    ker = np.ones((3, 3), np.uint8); src, dst, ea = [], [], []
    for i, c in enumerate(comps):
        vec = np.unique(idmap[(cv2.dilate(c, ker) > 0) & (c == 0)])
        for j in vec[vec > i]:
            d = float(np.hypot(nodos[i][1] - nodos[j][1], nodos[i][2] - nodos[j][2]))
            src += [i, j]; dst += [j, i]; ea += [d, d]
    return dict(x=np.array(nodos, np.float32).reshape(-1, 15),
                edge_index=np.array([src, dst], np.int64).reshape(2, -1),
                edge_attr=np.array(ea, np.float32).reshape(-1, 1))


def _un_grafo(iid, carpeta_mascaras, carpeta_profundidad, formato, sin_desorden, min_px):
    if formato == "pkl":
        import joblib
        m = np.asarray(joblib.load(f"{carpeta_mascaras}{iid}.pkl"))
    else:
        m = np.array(Image.open(f"{carpeta_mascaras}{iid}.png"))
    if sin_desorden:
        m = quitar_desorden(m)
    d = None
    if carpeta_profundidad and os.path.exists(f"{carpeta_profundidad}{iid}.png"):
        d = np.array(Image.open(f"{carpeta_profundidad}{iid}.png"))
    g = mascara_a_grafo(m, d, min_px)
    g["image_id"] = iid
    return g


def construir_grafos(ids, carpeta_mascaras, carpeta_profundidad=None, formato="png",
                     sin_desorden=False, min_px=50, n_jobs=-1):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs, batch_size=64, verbose=5)(
        delayed(_un_grafo)(i, carpeta_mascaras, carpeta_profundidad, formato, sin_desorden, min_px) for i in ids)
