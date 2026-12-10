"""
Clasificador/regresor de seguridad sobre DINO.
  Caso A: backbone CONGELADO + cabeza (linear probe).  No necesita GPU potente.
  Caso B: fine-tuning COMPLETO del backbone.           Necesita GPU.
La cabeza va sobre la feature [CLS]. La tarea (clasificacion/regresion) sale de
Config.ML_TASK. Las metricas de desempeno se reportan con EvaluationMetrics (tu metrics.py).
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

try:
    import config_dino as C
    from models.classification.dino import backbone as B
    from models.metrics.metrics import EvaluationMetrics
except Exception:                                    # imports relativos
    from .... import config_dino as C                # type: ignore
    from . import backbone as B
    from ...metrics.metrics import EvaluationMetrics


class SafetyHead(nn.Module):
    """MLP pequena sobre [CLS]. salida 1 (regresion) o 2 (clasificacion)."""
    def __init__(self, dim, n_out):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256),
                                 nn.GELU(), nn.Dropout(0.2), nn.Linear(256, n_out))

    def forward(self, z):
        return self.net(z)


class DinoClassifier:
    """Envuelve backbone + cabeza; entrena, evalua, guarda y carga."""
    def __init__(self, backbone_name):
        self.name = backbone_name
        self.model, self.patch, self.version = B.load_backbone(backbone_name)
        self.n_out = C.n_salidas()
        self.head = SafetyHead(B.feature_dim(self.model, self.version), self.n_out).to(C.DEVICE)
        self.is_class = "class" in C.ML_TASK.lower()

    # --------------------------------------------- extraer features (cache) -----
    @torch.no_grad()
    def _extract(self, dl, etiqueta):
        """Pasa las imagenes por el backbone UNA vez y devuelve (features, targets)."""
        self.model.eval()
        feats, ys, n = [], [], 0
        for x, y in dl:
            feats.append(B.cls_feature(self.model, self.version, x.to(C.DEVICE)).cpu())
            ys.append(torch.as_tensor(y))
            n += len(y)
            print(f"\r[{self.name}] features {etiqueta}: {n}", end="")
        print()
        return torch.cat(feats), torch.cat(ys)

    def _loss_fn(self):
        return nn.CrossEntropyLoss(label_smoothing=0.1) if self.is_class else nn.MSELoss()

    # ------------------------------------------------------------------ train --
    def train(self, dl_tr, dl_va, caso="A"):
        torch.manual_seed(C.SEED)
        if caso == "A":
            return self._train_frozen(dl_tr, dl_va)          # backbone congelado + cache
        return self._train_finetune(dl_tr, dl_va)            # fine-tuning completo

    # ---- Caso A: cachear features una vez y entrenar solo la cabeza (rapido) ----
    def _train_frozen(self, dl_tr, dl_va):
        for p in self.model.parameters():
            p.requires_grad = False
        Xtr, ytr = self._extract(dl_tr, "train")
        Xva, yva = self._extract(dl_va, "val")
        Xtr, Xva = Xtr.to(C.DEVICE), Xva.to(C.DEVICE)
        ytr_d = (ytr.long() if self.is_class else ytr.float()).to(C.DEVICE)
        yva_d = (yva.long() if self.is_class else yva.float()).to(C.DEVICE)

        opt = torch.optim.AdamW(self.head.parameters(), lr=C.LR_A)
        lossf = self._loss_fn()
        best_val, best_state = float("inf"), None
        bs = max(256, C.BATCH)                                 # la cabeza es chica: lotes grandes
        for ep in range(C.EPOCHS_A):
            self.head.train()
            perm = torch.randperm(Xtr.size(0), device=C.DEVICE)
            tl = []
            for i in range(0, Xtr.size(0), bs):
                idx = perm[i:i+bs]
                out = self.head(Xtr[idx])
                out = out if self.is_class else out.squeeze(-1)
                loss = lossf(out, ytr_d[idx])
                opt.zero_grad(); loss.backward(); opt.step()
                tl.append(loss.item())
            self.head.eval()
            with torch.no_grad():
                ov = self.head(Xva); ov = ov if self.is_class else ov.squeeze(-1)
                vl = lossf(ov, yva_d).item()
            if vl < best_val:                                 # guarda la MEJOR epoca por val
                best_val = vl
                best_state = {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()}
            print(f"[{self.name} caso A] {ep+1}/{C.EPOCHS_A} train {np.mean(tl):.4f}  val {vl:.4f}")
        if best_state is not None:
            self.head.load_state_dict(best_state)             # restaura la mejor
        print(f"[{self.name} caso A] mejor val {best_val:.4f}")
        self.model.eval()
        return self

    # ---- Caso B: fine-tuning del backbone completo (no se puede cachear) --------
    def _train_finetune(self, dl_tr, dl_va):
        # Fine-tuning completo (FT_BLOCKS=0) o parcial (solo ultimos N bloques + norm)
        n = getattr(C, "FT_BLOCKS", 0)
        if n and n > 0:
            for p in self.model.parameters():
                p.requires_grad = False
            blocks = getattr(self.model, "blocks", None)
            if blocks is not None:
                for blk in list(blocks)[-n:]:
                    for p in blk.parameters():
                        p.requires_grad = True
            for attr in ("norm", "norm_last", "fc_norm"):
                mod = getattr(self.model, attr, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad = True
            print(f"[{self.name}] fine-tuning parcial: ultimos {n} bloques")
        else:
            for p in self.model.parameters():
                p.requires_grad = True
        bb_params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": self.head.parameters(), "lr": C.LR_A},
                                 {"params": bb_params, "lr": C.LR_B}])
        lossf = self._loss_fn()
        best_val, best_state = float("inf"), None
        use_amp = (C.DEVICE == "cuda")                       # precision mixta: menos VRAM y carga
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        def step(x, y, train):
            x = x.to(C.DEVICE, non_blocking=True)
            y = (y.long() if self.is_class else y.float()).to(C.DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                z = B.cls_feature(self.model, self.version, x)
                out = self.head(z)
                if not self.is_class:
                    out = out.squeeze(-1)
                loss = lossf(out, y)
            if train:
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            return loss.item()

        for ep in range(C.EPOCHS_B):
            self.head.train(); self.model.train()
            tl = [step(x, y, True) for x, y in dl_tr]
            self.head.eval(); self.model.eval()
            with torch.no_grad():
                vl = np.mean([step(x, y, False) for x, y in dl_va])
            if vl < best_val:
                best_val = vl
                best_state = {"head": {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()},
                              "backbone": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}}
            print(f"[{self.name} caso B] {ep+1}/{C.EPOCHS_B} train {np.mean(tl):.4f}  val {vl:.4f}")
        if best_state is not None:
            self.head.load_state_dict(best_state["head"])
            self.model.load_state_dict(best_state["backbone"])
        print(f"[{self.name} caso B] mejor val {best_val:.4f}")
        self.model.eval()
        return self

    # ----------------------------------------------------------------- evaluar --
    @torch.no_grad()
    def evaluate(self, dl):
        em = EvaluationMetrics(task=C.ML_TASK, device=C.DEVICE)
        if self.is_class:                                    # pasa PROBABILIDAD -> AUC/PR-AUC reales
            yt, prob1 = self.predict_proba(dl)
            return em.calculate(yt, prob1)
        # regresion: salida continua
        self.head.eval(); self.model.eval()
        use_amp = (C.DEVICE == "cuda")
        yt, yp = [], []
        for x, y in dl:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = self.head(B.cls_feature(self.model, self.version, x.to(C.DEVICE)))
            yp += out.float().squeeze(-1).cpu().tolist()
            yt += y.tolist()
        return em.calculate(np.array(yt), np.array(yp))

    # ----------------------------------------------------------- probabilidades --
    @torch.no_grad()
    def predict_proba(self, dl):
        """Devuelve (y_true, prob_clase1) para metricas con probabilidad real
        (ROC-AUC, PR-AUC) y para barrer el umbral. Solo clasificacion."""
        self.head.eval(); self.model.eval()
        use_amp = (C.DEVICE == "cuda")
        yt, pp = [], []
        for x, y in dl:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = self.head(B.cls_feature(self.model, self.version, x.to(C.DEVICE)))
            prob1 = torch.softmax(out.float(), 1)[:, 1]
            pp += prob1.cpu().tolist()
            yt += y.tolist()
        return np.array(yt), np.array(pp)

    # ------------------------------------------------------------ guardar/leer --
    def save(self, caso):
        f = C.WEIGHTS_DIR / f"dino_{self.name}_{'frozen' if caso=='A' else 'finetune'}_{C.SPLIT}.pth"
        torch.save({"head": self.head.state_dict(),
                    "backbone": self.model.state_dict() if caso == "B" else None,
                    "version": self.version, "patch": self.patch,
                    "task": C.ML_TASK, "name": self.name, "caso": caso}, f)
        print("Guardado:", f)
        return f

    @classmethod
    def load(cls, backbone_name, caso):
        f = C.WEIGHTS_DIR / f"dino_{backbone_name}_{'frozen' if caso=='A' else 'finetune'}_{C.SPLIT}.pth"
        if not f.exists():
            return None
        ck = torch.load(f, map_location=C.DEVICE, weights_only=False)
        obj = cls(backbone_name)
        if caso == "B" and ck.get("backbone") is not None:
            obj.model.load_state_dict(ck["backbone"])
        obj.head.load_state_dict(ck["head"]); obj.head.eval(); obj.model.eval()
        return obj
