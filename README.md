# 🩹 Skin Wound Tracker — Seguimiento de Heridas Crónicas con Visión Computacional y Deep Learning

> **Proyecto Final · Visión Computacional con Deep Learning**  
> Especialización en Inteligencia Artificial — Universidad Autónoma de Occidente (UAO) · Semestre 2026-1  
> **Docente:** Prof. Nicolás Llanos Neuta

---

## 1. Resumen del Proyecto

**`skin-wound-tracker`** es un sistema funcional de apoyo al diagnóstico y seguimiento longitudinal de heridas cutáneas a partir de fotografía clínica RGB. El sistema integra **clasificación en 4 clases**, **segmentación semántica condicional**, **explicabilidad visual (`Grad-CAM`)** y **posprocesamiento clínico con historial por paciente** en un pipeline modular de 5 bloques (`01 → 05`):

```text
01 · INGESTA  ──►  02 · PREPROCESO  ──►  03A · CLASIFICACIÓN (EfficientNet-B0 + Grad-CAM)
(EXIF, RGB,        (CLAHE + 224/256)          │
 ≥ 64×64 px)                                  ├── has_wound == False ──► VERDE (Piel sana, sin segmentar)
                                              └── has_wound == True  ──► 03B · SEGMENTACIÓN (UNetResNet34)
                                                                              │
                                                                              ▼
                                              05 · INTERFAZ / REPORTE ◄── 04 · POSPROCESO + DB HISTORIAL
                                              (Contorno, Grad-CAM,        (Área px/%, tejido HSV, inflamación,
                                               evolución, semáforo, JSON)  exudado, delta_area_pct, alertas)
```

---

## 2. Dataset Unificado (`dataset/` + `anotaciones_coco.json`) y Preparación en el Notebook

El repositorio reúne **`976` fotografías clínicas reales** en **4 clases** (`dataset/`) junto con un **único archivo estándar COCO** (`annotations_coco/anotaciones_coco.json`) elaborado **a mano** con **`689` polígonos** sobre las `608` heridas.

Directamente en la **Fase 2 del notebook (`skin_wound_tracker.ipynb`)** se ejecuta:
1. **Partición estratificada sin fuga por paciente (`70 % train / 15 % val / 15 % test`)** mediante `train_test_split`, dejando `val` (`146`) y `test` (`146`) completamente intactos.
2. **Balanceo controlado exclusivamente en `train`**, igualando las 4 clases a **`258` muestras cada una** (`1,032` imágenes en `train` para clasificación y `774` heridas con polígonos sincronizados para segmentación):

| Clase clínica | `dataset/` original | `train` (antes) | **`train` (balanceado)** | `val` *(intacto)* | `test` *(intacto)* |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `diabetic_foot_ulcer` (DFU) | 332 | 232 | **258** | 50 | 50 |
| `venous_ulcer` (VU) | 152 | 107 | **258** | 23 | 22 |
| `surgical_wound` (SW) | 124 | 87 | **258** | 18 | 19 |
| `normal_skin` | 368 | 258 | **258** | 55 | 55 |
| **TOTAL** | **976** | **684** | **1,032** | **146** | **146** |

---

## 3. Resultados Verificados (100 Épocas Completas)

### 3.1 Clasificación Multiclase (`Bloque 03A` — 7 arquitecturas comparadas, 4 clases)

Se entrenaron 7 arquitecturas desde pesos limpios de ImageNet (`100` épocas, `LR 5e-5 / 2e-4`, `Dropout 0.3`, `weight_decay = 2e-2`, `label_smoothing = 0.01`). Se seleccionó **`EfficientNet-B0`** como clasificador productivo (`models/best_classifier.pt`) por combinar el **máximo `Macro-F1` en validación (`0.9828`, `Acc = 98.63 %`)**, la **menor variabilidad temporal en las 100 épocas (`σ_Loss = 0.0037`)** y el **menor peso (`16.36 MB`)**:

| Arquitectura | Macro-F1 (`val`) | Mín. `loss_val` | **`σ` Loss (últ. 50 ép.)** | **Accuracy (`test`)** | **Macro-F1 (`test`)** | Peso `.pt` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`efficientnet_b0`** *(Seleccionado)* | **`0.9828`** | `0.1290` | **`0.0037`** | **`93.15 %`** | **`0.9026`** | **`16.36 MB`** |
| `densenet121` | **`0.9828`** | **`0.1265`** | `0.0082` | `95.21 %` | `0.9370` | `28.48 MB` |
| `resnet34` | `0.9811` | `0.1406` | `0.0068` | `93.84 %` | `0.9185` | `85.29 MB` |
| `efficientnet_v2_s` | `0.9748` | `0.1556` | `0.0138` | `95.89 %` | `0.9395` | `81.64 MB` |
| `resnet50` | `0.9734` | `0.1619` | `0.0099` | `93.15 %` | `0.8974` | `94.39 MB` |
| `convnext_tiny` | `0.9732` | `0.1447` | `0.0104` | **`96.58 %`** | **`0.9531`** | `111.36 MB` |
| `mobilenet_v3_large` | `0.9579` | `0.1547` | `0.0039` | `93.84 %` | `0.9139` | `17.04 MB` |

- **`normal_skin` (`55/55`):** **`1.000` Precision, `1.000` Recall y `1.000` F1** en `test` con `EfficientNet-B0` → compuerta `has_wound` 100 % confiable.

### 3.2 Segmentación Semántica Condicional (`Bloque 03B` — `UNetResNet34`, `test = 91` heridas)

| Clase de herida | `n` (`test`) | **Dice medio** | **IoU medio** | **MAE área (%)** |
| :--- | ---: | :---: | :---: | :---: |
| `venous_ulcer` | 22 | **`0.9071`** | `0.8471` | `0.93 %` |
| `diabetic_foot_ulcer` | 50 | **`0.8257`** | `0.7329` | `1.03 %` |
| `surgical_wound` | 19 | **`0.7885`** | `0.6798` | `1.94 %` |
| **GLOBAL (`test`)** | **91** | **`0.8376`** | **`0.7494`** | **`1.20 %`** |

*(En validación alcanzó **`Dice = 0.8709`** e **`IoU = 0.7950`** en la época `82/100`).*

---

## 4. Estructura del Repositorio

```text
skin-wound-tracker/
├── dataset/                      # 976 imágenes clínicas unificadas en 4 clases (sin pre-particionar)
├── annotations_coco/
│   └── anotaciones_coco.json     # Archivo único COCO (689 polígonos sobre las 608 heridas)
├── metadata/
│   └── fuentes_clinicas.csv      # Fuente académica y grupo de paciente por imagen
├── docs/
│   ├── PIPELINE.md               # Diagrama de bloques (01–05) y diseño del sistema
│   └── GUIA_SUSTENTACION.md      # Guía de sustentación oral y respuestas a la rúbrica oficial
├── models/
│   ├── cls_histories.json        # Historial de 100 épocas de las 7 arquitecturas
│   ├── seg_history.json          # Historial de 100 épocas de UNetResNet34
│   └── test_evaluation.json      # Métricas consolidadas en test
├── reports/
│   ├── ranking_7_clasificadores_4clases.* # Ranking descargable (md, csv, png)
│   ├── patient_history.json      # Historial longitudinal de visitas del demo funcional
│   └── clinical_report_*.json    # Reportes clínicos estructurados exportados por el pipeline
├── skin_wound_tracker.ipynb      # Notebook principal ejecutado (Fases 1–6 + Discusión y Conclusiones)
└── README.md
```
## 5. Video Presentación del proyecto

Este link te redirige al video presentación del proyecto: https://youtu.be/vXwHKxEEwfw?si=zFoAh_pVScxuC5IJ
