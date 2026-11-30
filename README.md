# skin-wound-tracker

Computer vision application for skin wound classification and longitudinal monitoring through area, tissue coloration, inflammation, and exudate analysis.

**Proyecto Final — Visión Computacional con Deep Learning (UAO, 2026-1)**  
**Enfoque:** Heridas Crónicas / Clínicas (5 clases de clasificación + segmentación binaria para cuantificación de área), trabajando exclusivamente con **imágenes clínicas reales**.

---

## 1. Arquitectura y Pipeline

Consulta el diseño completo bloque por bloque (`01 DATOS` → `05 INTERFAZ / USO`), anatomía de bloques y las 5 preguntas encadenadas en [`docs/PIPELINE.md`](docs/PIPELINE.md).

---

## 2. Fuentes de Datos Clínicas (Solo Imágenes RGB)

Todas las fuentes descargadas corresponden a fotografía clínica hospitalaria real (excluyendo colecciones con copias sintéticas `Augmentor` como `b1b3k47` y capturas web no clínicas `google-images-medetec-*`):

| Fuente académica | Repositorio / Origen | Uso en el proyecto |
| :--- | :--- | :--- |
| **AZH / UWM** | [`VincenzoPalma/WoundTypeClassifier`](https://github.com/VincenzoPalma/WoundTypeClassifier) + [`uwm-bigdata/wound_classification`](https://github.com/uwm-bigdata/wound_classification) | 5 clases (`D, P, V, S, N`; se descarta `BG`) |
| **Medetec Wound Database** | [`mlaradji/deep-learning-for-wound-care`](https://github.com/mlaradji/deep-learning-for-wound-care) *(solo `data/medetec-dataset/`)* | 4 clases de heridas (`pressure`, `venous`, `diabetic`, `surgical`) |
| **SurgWound (OSWUMC)** | [`xuxuxuxuxu/SurgWound`](https://huggingface.co/datasets/xuxuxuxuxu/SurgWound) *(solo imágenes, sin textos)* | `surgical_wound` (686 imágenes únicas) |
| **FUSeg (MICCAI 2021)** | [`uwm-bigdata/wound-segmentation`](https://github.com/uwm-bigdata/wound-segmentation) | `diabetic_foot_ulcer` + pares imagen/máscara de segmentación |
| **Mendeley v3 (`hsj38fwnvr`)** | [Mendeley Data `hsj38fwnvr`](https://data.mendeley.com/datasets/hsj38fwnvr/3) | `normal_skin` (`Nomal/`) + pares imagen/máscara de segmentación |
| **PIID** *(candidato adicional)* | [`FU-MedicalAI/PIID`](https://github.com/FU-MedicalAI/PIID) | +1,091 imágenes RGB de `pressure_ulcer` (Estadios 1–4) |

---

## 3. Dataset Auditado Incluido en el Repositorio (`1,130` imágenes)

El dataset depurado tras auditoría técnica y revisión visual 1 a 1 del 100 % de las imágenes se incluye **directamente en el repositorio** (`dataset_unified/` + `annotations_coco/` + `metadata/manifest_balanced.csv`), listo para clonar y entrenar sin descargas externas:

- **Dataset final auditado (`dataset_unified/` y `metadata/manifest_balanced.csv`):** `1,130` fotografías clínicas de alta pureza (`train=781`, `val=165`, `test=184`), con **0 solapamiento de hashes y 0 fuga por paciente**:
  - `diabetic_foot_ulcer`: `332` (`234 / 43 / 55`)
  - `pressure_ulcer`: `154` (`108 / 20 / 26`)
  - `venous_ulcer`: `152` (`104 / 25 / 23`)
  - `surgical_wound`: `124` (`80 / 22 / 22`)
  - `normal_skin` *(clase negativa / piel sana)*: `368` (`255 / 55 / 58`)
- **Cajas y polígonos COCO (`annotations_coco/`):** `train_anotaciones.json`, `val_anotaciones.json` y `test_anotaciones.json` con `856` instancias validadas (`bbox` + `segmentation` poligonal) sobre las 4 clases de heridas, más hojas de verificación en `annotations_coco/auditoria_visual/`.

---

## 4. Estructura de la Rama `develop`

```text
skin-wound-tracker/
├── dataset_unified/              # 1,130 imágenes clínicas depuradas (train / val / test × 5 clases)
├── annotations_coco/             # JSON COCO (bbox + polígonos) por split + hojas de auditoría visual
├── docs/
│   └── PIPELINE.md               # Diagrama de bloques (01–05), anatomía y 5 preguntas encadenadas
├── scripts/
│   ├── annotate_coco_4classes.py # Pipeline Grounding DINO + SAM 2.1 + FUSeg GT para COCO 4 clases
│   ├── download_and_integrate.py # Integración reproducible de fuentes crudas y auditoría SHA-256/dHash
│   └── wound_dataset.py          # Datasets y DataLoaders en PyTorch
├── metadata/
│   ├── deduplication_report.json # Auditoría de desduplicación y cero data leakage
│   ├── manifest_balanced.csv     # Manifiesto sincronizado con las 1,130 imágenes limpias
│   ├── manifest_full.csv         # Pool histórico inicial escaneado
│   └── manifest_segmentation.csv # Referencia de máscaras binarias FUSeg / Mendeley
├── figures/                      # Figuras exploratorias del dataset
├── skin_wound_tracker.ipynb      # Notebook principal del proyecto
└── README.md
```

---

## 5. Reproducción Rápida

```bash
# 1. Descargar fuentes, auditar duplicados y construir datasets localmente
python scripts/download_and_integrate.py --max-per-class 500

# 2. Verificar PyTorch Datasets y DataLoaders
python scripts/wound_dataset.py
```
