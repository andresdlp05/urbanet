import numpy as np
import torch

from py.models.basemodel import BaseModel

from .vgg import VGG16
from .resnet.resnet50 import ResNet50

try:
    from py.models.metrics.metrics import EvaluationMetrics, binary_classification_metrics
except Exception:                                    # imports relativos / notebook
    from ...metrics.metrics import EvaluationMetrics, binary_classification_metrics

class ConvolutionClassifier(BaseModel):
    def __init__(self, model_name, device=None, num_classes=None):
        self.num_classes = num_classes
        if num_classes is None:
            raise ValueError(f"Invalid numclasses: {num_classes}, must be Int.")
            
        super().__init__(model_name, device)
    
    def model_zoo(self):
        model_zoo = [#ImageNet
                     "VGG16_gap", "VGG16_mlp", "VGG16",
                     "ResNet50_gap", "ResNet50_mlp", "ResNet50"
                     ]
    
        print( "Model zoo:", model_zoo, "\n" )
        
    # def initialize_model(self, model_name):
        
    #     if "vgg16" in model_name.lower(): # vgg16_mlp vgg16_gap vgg16
    #         set_gap = True if "gap" in model_name.lower() else False
    #         set_mlp = True if "mlp" in model_name.lower() else False
    #         self.model = VGG16(num_classes=self.num_classes, 
    #                            use_mlp=set_mlp,  
    #                            use_gap=set_gap,
    #                            )
        
    #     else:
    #         self.model = None
            
    #     self.model_name = self.get_model_name()
    
    def initialize_model(self, model_name):
            
            # Verificamos las banderas de GAP/MLP una sola vez para simplificar
            set_gap = True if "gap" in model_name.lower() else False
            set_mlp = True if "mlp" in model_name.lower() else False
            
            if "vgg16" in model_name.lower(): 
                self.model = VGG16(num_classes=self.num_classes, 
                                use_mlp=set_mlp,  
                                use_gap=set_gap)
                                
            # 3. Añadimos la lógica de inicialización para ResNet-50
            elif "resnet50" in model_name.lower():
                self.model = ResNet50(num_classes=self.num_classes,
                                    use_mlp=set_mlp,
                                    use_gap=set_gap)
            
            else:
                self.model = None

            self.model_name = self.get_model_name()

    # ------------------------------------------------------------ evaluacion ----
    @staticmethod
    def _desempaqueta(batch):
        """Soporta loaders que entregan (x, y) o {'images': x, 'targets': y}."""
        if isinstance(batch, dict):
            return batch["images"], batch["targets"]
        return batch[0], batch[1]

    @torch.no_grad()
    def predict_proba(self, data_loader):
        """(y_true, prob_clase1) via softmax -> habilita ROC-AUC/PR-AUC reales.
        Solo clasificacion binaria (2 salidas)."""
        self.model.eval()
        yt, pp = [], []
        for batch in data_loader:
            x, y = self._desempaqueta(batch)
            out = self.model(x.to(self.device))
            pp += torch.softmax(out, dim=1)[:, 1].detach().cpu().tolist()
            yt += list(np.asarray(y))
        return np.array(yt), np.array(pp)

    @torch.no_grad()
    def evaluate(self, data_loader, regression=False):
        """Metricas UNIFICADAS del proyecto (misma funcion que DINO/GNN/benchmark).
        En clasificacion pasa PROBABILIDAD -> AUC/PR-AUC reales (no la prediccion dura)."""
        if regression or (self.num_classes or 0) <= 1:
            self.model.eval()
            yt, yp = [], []
            for batch in data_loader:
                x, y = self._desempaqueta(batch)
                out = self.model(x.to(self.device))
                yp += out.float().squeeze(-1).detach().cpu().tolist()
                yt += list(np.asarray(y))
            return EvaluationMetrics(task="regression").calculate(np.array(yt), np.array(yp))
        yt, prob1 = self.predict_proba(data_loader)
        return binary_classification_metrics(yt, prob1)