# 🩹 Skin Wound Tracker — Seguimiento de Heridas Crónicas con Visión Computacional y Deep Learning

> **Proyecto Final · Visión Computacional con Deep Learning**  
> Especialización en Inteligencia Artificial — Universidad Autónoma de Occidente (UAO) · Semestre 2026-1  
> **Docente:** Prof. Nicolás Llanos Neuta

---

## 1. Resumen del Proyecto

**`skin-wound-tracker`** es un sistema funcional de apoyo al diagnóstico y seguimiento longitudinal de heridas crónicas a partir de fotografía clínica RGB. El sistema combina **clasificación multiclase**, **segmentación semántica condicional**, **explicabilidad visual (`Grad-CAM`)** y **posprocesamiento clínico con historial por paciente** en un pipeline modular de 5 bloques (`01 → 05`):

```text
01 · INGESTA  ──►  02 · PREPROCESO  ──►  03A · CLASIFICACIÓN (5 clases + Grad-CAM)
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

## 2. Dataset Auditado e Incluido en el Repositorio (`1,130` imágenes)

El conjunto de datos fue consolidado a partir de 5 fuentes académicas de fotografía clínica real (**AZH/UWM**, **Medetec**, **SurgWound**, **FUSeg MICCAI 2021** y **Mendeley v3 `hsj38fwnvr`**), desduplicado con **SHA-256 + dHash**, particionado sin fuga por paciente (`0` solapamiento de hashes o grupos entre `train`, `val` y `test`) y revisado visualmente 1 a 1 al 100 %:

| Clase clínica | `train` | `val` | `test` | Total | Rol en el sistema |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `diabetic_foot_ulcer` (DFU) | 234 | 43 | 55 | **332** | Herida crónica (clasificación + segmentación) |
| `pressure_ulcer` (PU) | 108 | 20 | 26 | **154** | Herida crónica (clasificación + segmentación) |
| `venous_ulcer` (VU) | 104 | 25 | 23 | **152** | Herida crónica (clasificación + segmentación) |
| `surgical_wound` (SW) | 80 | 22 | 22 | **124** | Herida quirúrgica (clasificación + segmentación) |
| `normal_skin` | 255 | 55 | 58 | **368** | Clase negativa (compuerta `has_wound`) |
| **TOTAL** | **781** | **165** | **184** | **1,130** | **762 heridas anotadas COCO (`856` polígonos) + 368 piel sana** |

- **Anotaciones COCO (`annotations_coco/`):** `train_anotaciones.json`, `val_anotaciones.json` y `test_anotaciones.json` anotados **a mano** (integrando las máscaras clínicas de referencia de FUSeg), junto con hojas de verificación visual en `annotations_coco/auditoria_visual/`.

---

## 3. Resultados Verificados en `test` (100 Épocas Completas)

Todos los modelos se entrenaron durante **100 épocas completas** en GPU NVIDIA GeForce RTX 3050 (4 GB VRAM) con precisión mixta (`AMP`), `AdamW` y `CosineAnnealingLR`. Los resultados reportados corresponden al conjunto **`test` completamente independiente** (`184` imágenes de clasificación y `126` heridas de segmentación):

### 3.1 Clasificación Multiclase (`Bloque 03A` — 5 clases, `LR=1e-4`, `batch=32`, `wd=1e-2`, `grad_clip=1.0`)

| Arquitectura | Macro-F1 (`val`) | **Accuracy (`test`)** | **Macro-F1 (`test`)** | Weighted-F1 (`test`) | Latencia (`test`) | Tamaño `.pt` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EfficientNet-B0`** *(Ganador `val`)* | **`0.8923`** | `90.22 %` | `0.8780` | `0.9012` | **`3.52 ms/img`** | **`16.36 MB`** |
| **`ConvNeXt-Tiny`** | `0.8842` | **`90.76 %`** | **`0.8817`** | **`0.9081`** | `5.18 ms/img` | `111.36 MB` |
| **`ResNet-50`** | `0.8681` | `90.22 %` | `0.8730` | `0.9010` | `4.72 ms/img` | `94.39 MB` |

- **`normal_skin` (`58/58`):** **`1.000` Precision, `1.000` Recall y `1.000` F1** en `test` → compuerta `has_wound` libre de falsos positivos.
- **`EfficientNet-B0`** fue seleccionado por obtener el mejor `Macro-F1` en validación (`0.8923`), la curva más estable (`σ_Acc = 0.0064` en las últimas 50 épocas) y un peso `6.8×` menor que `ConvNeXt-Tiny`.

### 3.2 Segmentación Semántica Condicional (`Bloque 03B` — `UNetResNet34`, `BCEDiceLoss`, `256×256`)

| Clase de herida | `n` (`test`) | **Dice medio** | **IoU medio** | **MAE área (%)** |
| :--- | ---: | :---: | :---: | :---: |
| `pressure_ulcer` | 26 | **`0.9440`** | `0.8955` | `0.74 %` |
| `venous_ulcer` | 23 | **`0.9180`** | `0.8561` | `1.16 %` |
| `surgical_wound` | 22 | **`0.8488`** | `0.7583` | `0.98 %` |
| `diabetic_foot_ulcer` | 55 | **`0.8104`** | `0.7114` | `1.06 %` |
| **GLOBAL (`test`)** | **126** | **`0.8643`** | **`0.7840`** | **`1.00 %`** |

---

## 4. Estructura del Repositorio (`develop`)

```text
skin-wound-tracker/
├── dataset_unified/              # 1,130 imágenes clínicas depuradas (train / val / test × 5 clases)
├── annotations_coco/             # JSON COCO (bbox + polígonos manuales) por split + hojas de auditoría
├── docs/
│   ├── PIPELINE.md               # Diagrama de bloques (01–05), anatomía y diseño del sistema
│   └── GUIA_SUSTENTACION.md      # Guía de sustentación oral y respuestas a la rúbrica oficial
├── models/
│   ├── cls_histories.json        # Historial completo de 100 épocas (3 clasificadores)
│   ├── seg_history.json          # Historial completo de 100 épocas (UNetResNet34)
│   └── test_evaluation.json      # Métricas consolidadas en test (clasificación + segmentación)
├── reports/
│   ├── patient_history.json      # Base de datos longitudinal de visitas del demo funcional
│   └── clinical_report_*.json    # Reportes clínicos estructurados exportados por el pipeline
├── scripts/
│   ├── download_and_integrate.py # Integración reproducible de fuentes y auditoría SHA-256/dHash
│   └── wound_dataset.py          # Datasets y DataLoaders en PyTorch
├── metadata/
│   ├── deduplication_report.json # Auditoría de desduplicación y cero data leakage
│   ├── manifest_balanced.csv     # Manifiesto sincronizado con las 1,130 imágenes limpias
│   ├── manifest_full.csv         # Pool inicial escaneado
│   └── manifest_segmentation.csv # Referencia de máscaras clínicas
├── figures/                      # Figuras exploratorias del dataset
├── skin_wound_tracker.ipynb      # Notebook principal ejecutado (Fases 1–6 + Discusión y Conclusiones)
└── README.md
```

---

## 5. Reproducción Rápida

1. Clonar la rama `develop` e instalar dependencias principales (`torch`, `torchvision`, `opencv-python`, `pillow`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`, `jupyter`):
   ```bash
   git clone -b develop https://github.com/violetaespana/skin-wound-tracker.git
   cd skin-wound-tracker
   ```
2. Abrir y ejecutar **`skin_wound_tracker.ipynb`**:
   - El dataset (`dataset_unified/`) y las anotaciones (`annotations_coco/`) ya están incluidos en el repositorio.
   - Si ya existen los checkpoints en `models/` (`best_classifier.pt` y `best_unet.pt`) y `FORZAR_REENTRENAMIENTO = False`, el notebook reutiliza los historiales guardados y ejecuta evaluación + pipeline funcional en ~40 segundos.
   - Para reproducir desde cero el entrenamiento completo de 100 épocas, cambiar `FORZAR_REENTRENAMIENTO = True` en la Fase 4.
