"""Propuesta D: SSL sobre street view propio (SimCLR) + cabeza lineal.

Dos pasos:
  1) pretrain : pre-entrena un ResNet-50 de forma AUTO-SUPERVISADA (SimCLR) sobre TUS
                imagenes de street view (sin etiquetas). Guarda el backbone.
  2) probe    : congela ese backbone y entrena una cabeza lineal para seguro/inseguro
                (mismo split/etiquetas que DINO), reportando accuracy/.../AUC.

Uso (SSH/headless):
  python scripts/run_proposal_D_ssl.py pretrain --epochs 100 --batch 256
  python scripts/run_proposal_D_ssl.py probe --ckpt models/pp2/ssl/Qscores/simclr_resnet50.pth

Es un SCAFFOLD honesto: SimCLR entrena lento y quiere GPU. Ajusta epochs/batch a tu Azure.
Idea alineada con 'Learning Street View Representations with Spatiotemporal Contrast'
(arXiv:2502.04638), pero en variante SimCLR estandar y sobre tu propio corpus.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "py"))

import config_dino as C  # noqa: E402


# ------------------------------------------------------------- PRETRAIN --------
def pretrain(epochs, batch, lr, max_images):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torchvision import models, transforms
    from PIL import Image

    exts = (".jpg", ".JPG", ".jpeg", ".png", ".PNG")
    base = C.TRAIN_IMAGES
    paths = [p for p in base.rglob("*") if p.suffix in exts]
    if max_images:
        paths = paths[:int(max_images)]
    if not paths:
        sys.exit(f"No encontre imagenes bajo {base} (revisa DINO_TRAIN_IMAGES en .env)")
    print(f"[ssl] {len(paths)} imagenes para pre-entrenar (SimCLR)")

    aug = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    class TwoViews(Dataset):
        def __init__(self, paths):
            self.paths = paths

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            img = Image.open(self.paths[i]).convert("RGB")
            return aug(img), aug(img)

    device = C.DEVICE
    enc = models.resnet50(weights=None)
    feat_dim = enc.fc.in_features
    enc.fc = nn.Identity()
    projector = nn.Sequential(nn.Linear(feat_dim, 2048), nn.ReLU(), nn.Linear(2048, 128))
    enc, projector = enc.to(device), projector.to(device)

    dl = DataLoader(TwoViews(paths), batch_size=batch, shuffle=True,
                    num_workers=C.WORKERS, drop_last=True)
    opt = torch.optim.Adam(list(enc.parameters()) + list(projector.parameters()), lr=lr)

    def nt_xent(z1, z2, temp=0.5):
        z = F.normalize(torch.cat([z1, z2], 0), dim=1)
        n = z1.shape[0]
        sim = z @ z.t() / temp
        sim.fill_diagonal_(-9e15)
        targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
        return F.cross_entropy(sim, targets)

    print(f"=== SimCLR pretrain | epochs={epochs} batch={batch} lr={lr} device={device} ===")
    enc.train()
    for ep in range(epochs):
        tot = 0.0
        for v1, v2 in dl:
            v1, v2 = v1.to(device), v2.to(device)
            opt.zero_grad()
            loss = nt_xent(projector(enc(v1)), projector(enc(v2)))
            loss.backward()
            opt.step()
            tot += loss.item()
        print(f"  epoch {ep+1}/{epochs}  loss={tot/len(dl):.4f}")

    out_dir = C.MODEL_PATH / "pp2" / "ssl" / "Qscores"
    out_dir.mkdir(parents=True, exist_ok=True)
    pth = out_dir / "simclr_resnet50.pth"
    torch.save({"encoder": enc.state_dict()}, pth)
    print(f"[ssl] backbone guardado en {pth}")
    print("  siguiente paso:  python scripts/run_proposal_D_ssl.py probe --ckpt", pth)


# --------------------------------------------------------------- PROBE ---------
def probe(ckpt, epochs, lr):
    from models.classification.ssl import run
    run(mode="linear", epochs=epochs, lr=lr, ckpt=ckpt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Propuesta D - SSL street view (SimCLR)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("pretrain", help="SimCLR auto-supervisado sobre street view")
    p1.add_argument("--epochs", type=int, default=100)
    p1.add_argument("--batch", type=int, default=256)
    p1.add_argument("--lr", type=float, default=1e-3)
    p1.add_argument("--max-images", type=int, default=None, help="submuestra para prueba rapida")

    p2 = sub.add_parser("probe", help="cabeza lineal supervisada sobre el backbone SSL")
    p2.add_argument("--ckpt", required=True)
    p2.add_argument("--epochs", type=int, default=None)
    p2.add_argument("--lr", type=float, default=None)

    a = ap.parse_args()
    if a.cmd == "pretrain":
        pretrain(a.epochs, a.batch, a.lr, a.max_images)
    else:
        probe(a.ckpt, a.epochs, a.lr)
