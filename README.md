# 🩹 Skin Wound Tracker — Seguimiento de Heridas Crónicas con Visión Computacional y Deep Learning

> **Proyecto Final · Visión Computacional con Deep Learning**  
> Especialización en Inteligencia Artificial — Universidad Autónoma de Occidente (UAO) · Semestre 2026-1  
> **Docente:** Prof. Nicolás Llanos Neuta

---

## 1. Resumen del Proyecto

**`skin-wound-tracker`** es un sistema funcional de apoyo al diagnóstico y seguimiento longitudinal de heridas crónicas a partir de fotografía clínica RGB. El sistema integra **clasificación multiclase**, **segmentación semántica condicional**, **explicabilidad visual (`Grad-CAM`)** y **posprocesamiento clínico con historial por paciente** en un pipeline modular de 5 bloques (`01 → 05`):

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

## 2. Dataset Unificado (`dataset/` + `anotaciones_coco.json`) y Partición en el Notebook

El repositorio contiene el conjunto unificado de **`1,130` fotografías clínicas** (5 fuentes académicas: **AZH/UWM**, **Medetec**, **SurgWound**, **FUSeg MICCAI 2021** y **Mendeley v3**) junto con un **único archivo estándar COCO** (`annotations_coco/anotaciones_coco.json`) elaborado **a mano** con **`856` polígonos** sobre las `762` heridas.

Directamente en la **Fase 2 del notebook (`skin_wound_tracker.ipynb`)** se ejecuta:
1. **Partición estratificada sin fuga por paciente (`70 % train / 15 % val / 15 % test`)** mediante `train_test_split`, dejando `val` (`169`) y `test` (`169`) completamente intactos.
2. **Balanceo controlado exclusivamente en `train`**, igualando las 5 clases a **`258` muestras cada una** (`1,290` imágenes en `train` para clasificación y `1,032` heridas con polígonos sincronizados para segmentación):

| Clase clínica | `dataset/` original | `train` (antes) | **`train` (balanceado)** | `val` *(intacto)* | `test` *(intacto)* |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `diabetic_foot_ulcer` (DFU) | 332 | 232 | **258** | 50 | 50 |
| `pressure_ulcer` (PU) | 154 | 108 | **258** | 23 | 23 |
| `venous_ulcer` (VU) | 152 | 107 | **258** | 23 | 22 |
| `surgical_wound` (SW) | 124 | 87 | **258** | 18 | 19 |
| `normal_skin` | 368 | 258 | **258** | 55 | 55 |
| **TOTAL** | **1,130** | **792** | **1,290** | **169** | **169** |

---

## 3. Resultados Verificados en `test` (100 Épocas Completas)

### 3.1 Clasificación Multiclase (`Bloque 03A` — 5 clases, `test = 169` fotos nunca vistas)

| Arquitectura | Macro-F1 (`val`) | **Accuracy (`test`)** | **Macro-F1 (`test`)** | Weighted-F1 (`test`) | Latencia (`test`) | Tamaño `.pt` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EfficientNet-B0`** *(Ganador `val`)* | **`0.9074`** | `86.39 %` | `0.8245` | `0.8656` | **`3.40 ms/img`** | **`16.36 MB`** |
| **`ConvNeXt-Tiny`** | `0.8767` | **`86.98 %`** | **`0.8246`** | **`0.8722`** | `4.84 ms/img` | `111.36 MB` |
| **`ResNet-50`** | `0.8721` | **`86.98 %`** | `0.8166` | `0.8657` | `5.70 ms/img` | `94.39 MB` |

- **`normal_skin` (`55/55`):** **`1.000` Precision, `1.000` Recall y `1.000` F1** en `test` → compuerta `has_wound` libre de falsos positivos.

### 3.2 Segmentación Semántica Condicional (`Bloque 03B` — `UNetResNet34`, `test = 114` heridas)

| Clase de herida | `n` (`test`) | **Dice medio** | **IoU medio** | **MAE área (%)** |
| :--- | ---: | :---: | :---: | :---: |
| `venous_ulcer` | 22 | **`0.9412`** | `0.8950` | `0.77 %` |
| `pressure_ulcer` | 23 | **`0.9114`** | `0.8504` | `1.24 %` |
| `surgical_wound` | 19 | **`0.9040`** | `0.8321` | `0.56 %` |
| `diabetic_foot_ulcer` | 50 | **`0.8420`** | `0.7546` | `0.74 %` |
| **GLOBAL (`test`)** | **114** | **`0.8855`** | **`0.8139`** | **`0.82 %`** |

---

## 4. Estructura del Repositorio

```text
skin-wound-tracker/
├── dataset/                      # 1,130 imágenes clínicas unificadas (5 carpetas de clase, sin pre-particionar)
├── annotations_coco/
│   └── anotaciones_coco.json     # Archivo único COCO (856 polígonos + cajas sobre las 762 heridas)
├── metadata/
│   └── fuentes_clinicas.csv      # Trazabilidad de fuente académica y grupo de paciente por imagen
├── docs/
│   ├── PIPELINE.md               # Diagrama de bloques (01–05) y diseño del sistema
│   └── GUIA_SUSTENTACION.md      # Guía de sustentación oral y respuestas a la rúbrica oficial
├── models/
│   ├── cls_histories.json        # Historial de 100 épocas (3 clasificadores)
│   ├── seg_history.json          # Historial de 100 épocas (UNetResNet34)
│   └── test_evaluation.json      # Métricas consolidadas en test
├── reports/
│   ├── patient_history.json      # Base de datos longitudinal de visitas del demo funcional
│   └── clinical_report_*.json    # Reportes clínicos estructurados exportados por el pipeline
├── skin_wound_tracker.ipynb      # Notebook principal ejecutado (Fases 1–6 + Discusión y Conclusiones)
└── README.md
```

---

## 5. Reproducción Rápida

1. Clonar el repositorio e instalar dependencias (`torch`, `torchvision`, `opencv-python`, `pillow`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`, `jupyter`).
2. Abrir y ejecutar **`skin_wound_tracker.ipynb`**:
   - La **Fase 2** genera automáticamente `dataset_split/{train,val,test}` y `annotations_coco_split/` con la partición estratificada y el balanceo de `train` (`258/clase`).
   - Con `FORZAR_REENTRENAMIENTO = False` reutiliza los checkpoints guardados en `models/`; cambiando a `True` reproduce las 100 épocas desde cero.
