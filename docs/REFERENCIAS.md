# Referencias por modelo / técnica (para justificar en la tesis)

Para cada técnica del marco se listan **(M) el paper del método** (origen de la técnica) y
**(D) aplicación al dominio** (percepción / seguridad urbana desde street view, idealmente
Place Pulse). Así se justifica: *"usamos X (M) como se hace en Y (D)"*.

> ⚠️ Verifica cada cita (autores/año/venue) antes de incluirla formalmente; los IDs de arXiv
> y venues de abajo son los canónicos pero conviene confirmarlos en la fuente.

---

## 0. Dataset y tarea (base de todo)
- **(D)** Salesses, Schechtner, Hidalgo (2013). *The Collaborative Image of the City: Mapping
  the Inequality of Urban Perception.* PLoS ONE. — origen de Place Pulse (votación por pares).
- **(D)** Naik, Philipoom, Raskar, Hidalgo (2014). *Streetscore — Predicting the Perceived
  Safety of One Million Streetscapes.* CVPR Workshops. — primer predictor de seguridad percibida.
- **(D)** Dubey, Naik, Parikh, Raskar, Hidalgo (2016). *Deep Learning the City: Quantifying
  Urban Perception at a Global Scale.* ECCV. arXiv:1608.01769. — **Place Pulse 2.0**, SS-CNN y
  RSS-CNN (ranking). Cita obligatoria.

## 1. CNN (VGG16-GAP / ResNet / ConvNeXt)
- **(M)** Simonyan & Zisserman (2015). *Very Deep Convolutional Networks (VGG).* ICLR. arXiv:1409.1556.
- **(M)** He, Zhang, Ren, Sun (2016). *Deep Residual Learning (ResNet).* CVPR. arXiv:1512.03385.
- **(M)** Zhou, Khosla, Lapedriza, Oliva, Torralba (2016). *Learning Deep Features for
  Discriminative Localization (CAM/GAP).* CVPR. arXiv:1512.04150. — justifica la cabeza **GAP**.
- **(M)** Liu, Mao, Wu, Feichtenhofer, Darrell, Xie (2022). *A ConvNet for the 2020s (ConvNeXt).*
  CVPR. arXiv:2201.03545. — **CNN moderna** que rivaliza con ViT; contraste directo con VGG16.
- **(D)** Dubey et al. (2016), arXiv:1608.01769 — CNN sobre Place Pulse 2.0.

## 2. ViT — Vision Transformer (base de DINO/CLIP/Swin)
- **(M)** Dosovitskiy et al. (2021). *An Image is Worth 16×16 Words (ViT).* ICLR. arXiv:2010.11929.

## 3. DINO / DINOv2 (ViT auto-supervisado) — tu familia principal
- **(M)** Caron et al. (2021). *Emerging Properties in Self-Supervised Vision Transformers
  (DINO).* ICCV. arXiv:2104.14294. — atención [CLS] como saliencia no supervisada.
- **(M)** Oquab et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision.*
  arXiv:2304.07193.
- **(D)** Trabajo reciente que usa DINOv2 para predicción street-level / edificios y lo compara
  con ResNet-50 (ver *Do Vision–Language Models See Urban Scenes as People Do?* arXiv:2509.14574
  para el contexto de percepción urbana).

## 4. CLIP (linear probe) — Propuesta A
- **(M)** Radford et al. (2021). *Learning Transferable Visual Models from Natural Language
  Supervision (CLIP).* ICML. arXiv:2103.00020.
- **(D)** Levering et al. / autores de *Urban Safety Perception via MLLMs + Street View Images*
  (2024). arXiv:2407.19719 — CLIP como extractor para seguridad urbana.

## 4'. CLIP + kNN (sin entrenamiento) — Propuesta A'
- **(D)** arXiv:2407.19719 (2024). *Urban Safety Perception Assessments via Integrating MLLMs
  with Street View Images.* — **CLIP + k-vecinos** supera baselines entrenados (R²≈0.47–0.51).
  Justificación directa del método kNN.

## 5. Swin Transformer — Propuesta C
- **(M)** Liu et al. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted
  Windows.* ICCV. arXiv:2103.14030.
- **(M)** Liu et al. (2022). *Swin Transformer V2.* CVPR. arXiv:2111.09883.

## 6. SSL street view (SimCLR / MoCo / MAE) — Propuesta D
- **(M)** Chen, Kornblith, Norouzi, Hinton (2020). *A Simple Framework for Contrastive Learning
  (SimCLR).* ICML. arXiv:2002.05709.
- **(M)** He, Fan, Wu, Xie, Girshick (2020). *Momentum Contrast (MoCo).* CVPR. arXiv:1911.05722.
- **(M)** He et al. (2022). *Masked Autoencoders Are Scalable Vision Learners (MAE).* CVPR.
  arXiv:2111.06377.
- **(D)** *GAIR: Location-Aware Self-Supervised Contrastive Pre-Training* (2025). arXiv:2503.16683
  — SSL (MAE/MoCoV3) sobre street view + benchmark de percepción humana (Streetscapes1M).
- **(D)** *Learning Street View Representations with Spatiotemporal Contrast* (2025).
  arXiv:2502.04638 — SSL contrastivo en street view, mejora en percepción humana.

## 7. VLM / MLLM zero-shot (LLaVA / Qwen-VL / GPT-4V) — Propuesta E
- **(M)** Liu, Li, Wu, Lee (2023). *Visual Instruction Tuning (LLaVA).* NeurIPS. arXiv:2304.08485.
- **(M)** Wang et al. (2024). *Qwen2-VL.* arXiv:2409.12191 (base Qwen-VL: arXiv:2308.12966).
- **(M)** OpenAI (2023). *GPT-4V(ision) System Card.*
- **(D)** *MLLMs Predict Urban Safety Perception but Encode Non-Neutral Demographic Priors* (2025).
  arXiv:2503.00610 — zero-shot sobre Place Pulse (56 ciudades), F1 65–69%. **Clave + sesgos.**
- **(D)** arXiv:2407.19719 (2024) — GPT-4V con anclas para ranking de seguridad.
- **(D)** *Do Vision–Language Models See Urban Scenes as People Do?* (2025). arXiv:2509.14574.

## 8. Ranking por pares (RankNet) — Propuesta F
- **(M)** Burges et al. (2005). *Learning to Rank using Gradient Descent (RankNet).* ICML.
- **(D)** Dubey et al. (2016), arXiv:1608.01769 — **RSS-CNN** (ranking siamés) sobre Place Pulse.
  Es la formulación nativa del dataset (votos por pares).

## 9. Filtro de confianza de etiquetas (TrueSkill)
- **(M)** Herbrich, Minka, Graepel (2007). *TrueSkill™: A Bayesian Skill Rating System.* NeurIPS 2006.
  — μ/σ por imagen; el filtro `std≤3.0` se apoya en σ (incertidumbre de la etiqueta).

## 10. IA explicativa / saliencia (para el cruce con eye-tracking)
- **(M)** Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks.* ICCV.
  arXiv:1610.02391. — saliencia de la CNN (VGG16).
- **(M)** Ribeiro, Singh, Guestrin (2016). *"Why Should I Trust You?" (LIME).* KDD. arXiv:1602.04938.
- **(M)** Chefer, Gur, Wolf (2021). *Transformer Interpretability Beyond Attention Visualization.*
  CVPR. arXiv:2012.09838. — Grad-CAM/relevancia para ViT (justifica `judgment_map` de DINO).
- **(D)** *Decoding human safety perception with eye-tracking, street view images, and explainable
  AI* (2025). ScienceDirect S0198971525001097. — **cruce saliencia-vs-mirada**, tu eje de tesis.

## 11. Métricas de evaluación (clasificación binaria + ranking)
- **(M)** Davis & Goadrich (2006). *The Relationship Between Precision-Recall and ROC Curves.* ICML.
  — justifica reportar **PR-AUC** además de ROC-AUC en clases desbalanceadas.
- Scikit-learn para la implementación (accuracy, F1, ROC-AUC, PR-AUC, matriz de confusión).

---

### Cómo usarlas en el texto (patrón de justificación)
> "Para la línea base supervisada empleamos una CNN (VGG16 con Global Average Pooling [Zhou 2016]),
> siguiendo la práctica establecida en Place Pulse 2.0 [Dubey 2016]. Como alternativa sin etiquetas
> usamos representaciones auto-supervisadas DINOv2 [Oquab 2023] y CLIP [Radford 2021], esta última
> también en modo *retrieval* kNN, que ha mostrado superar baselines entrenados en seguridad urbana
> [arXiv:2407.19719]. Explotamos además la estructura nativa de votos por pares con RankNet
> [Burges 2005; Dubey 2016]. La explicabilidad se evalúa con Grad-CAM [Selvaraju 2017] y atención de
> ViT [Chefer 2021], contrastada con la mirada humana [eye-tracking XAI, 2025]."
