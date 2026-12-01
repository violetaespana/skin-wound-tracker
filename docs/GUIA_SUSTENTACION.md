# Guía de Sustentación Oral — `skin-wound-tracker`

> **Proyecto Final · Visión Computacional con Deep Learning (UAO 2026-1)**  
> **Documento de apoyo para responder las 6 preguntas de verificación de la rúbrica y defender decisiones técnicas clave.**

---

## 1. Respuestas Directas a las 6 Preguntas de Verificación de la Rúbrica

### 1. ¿El problema está bien definido?
**Sí.** El seguimiento clínico de heridas crónicas (pie diabético, presión, venosas y quirúrgicas) suele realizarse mediante estimación visual o regla manual, generando alta variabilidad entre consultas y demora al detectar estancamiento o deterioro. Nuestro objetivo fue construir un sistema que, a partir de una fotografía clínica RGB, clasifique la lesión, segmente su área exacta, cuantifique signos visuales del lecho y compare su evolución longitudinal para emitir alertas objetivas de apoyo clínico.

### 2. ¿El modelo aporta valor?
**Sí, con evidencia cuantitativa en `test` nunca visto:**
- **Clasificación (`EfficientNet-B0`, `16.36 MB`, `3.40 ms/img`):** ganador en validación con **`Macro-F1 val = 0.9074`** (`Acc val = 91.72 %`); en `test` logró **`86.39 %` de Accuracy** (`ConvNeXt-Tiny` `86.98 %` pesando `6.8×` más) y **`1.000` de F1 (`55/55`) en `normal_skin`**, evitando cualquier falsa alarma sobre piel sana.
- **Segmentación (`UNetResNet34`, `14.7 ms/img`):** alcanzó **`Dice = 0.8855`**, **`IoU = 0.8139`** y solo **`0.82 %` de error absoluto medio de área** sobre `114` heridas de `test` (`Dice = 0.9412` en venosas, `0.9114` en presión, `0.9040` en quirúrgicas y `0.8420` en pie diabético).

### 3. ¿Las seis fases tienen evidencia?
**Sí, todas están ejecutadas paso a paso dentro de `skin_wound_tracker.ipynb`:**
1. **Recolección:** dataset unificado de `1,130` fotografías clínicas de 5 fuentes reales (`dataset/`) + archivo único `annotations_coco/anotaciones_coco.json` elaborado a mano (`856` polígonos sobre `762` heridas).
2. **Preparación:** partición estratificada por paciente en el propio notebook (`train_test_split` `70/15/15`, `0` *data leakage*), seguida de **balanceo exclusivo en `train`** igualando las 5 clases a `258` muestras cada una (`1,290` clasificación / `1,032` heridas COCO) sin tocar `val` (`169`) ni `test` (`169`).
3. **Selección de técnicas y modelos:** Transfer Learning justificado por VRAM (4 GB) y tamaño de muestra, comparando `ResNet-50`, `EfficientNet-B0` y `ConvNeXt-Tiny` junto a `UNetResNet34` con `BCEDiceLoss`.
4. **Implementación y entrenamiento:** 100 épocas completas estabilizadas (`LR=1e-4`, `batch=32`, `weight_decay=1e-2`, `clip_grad_norm=1.0`, `AMP`).
5. **Evaluación:** métricas en `test`, matriz de confusión, mapas `Grad-CAM` en aciertos y errores, y galería de 3 mejores y 3 peores segmentaciones.
6. **Interpretación y aplicación:** pipeline funcional `01 → 05`, seguimiento longitudinal en 3 visitas reales + control de piel sana, exportación de reportes JSON, limitaciones y conclusiones.

### 4. ¿El pipeline funciona de principio a fin?
**Sí.** `ejecutar_pipeline_clinico()` encadena `01 Ingesta` → `02 Preproceso (CLAHE + 224/256)` → `03A Clasificación + Grad-CAM` → `03B Segmentación condicional (solo si has_wound == True)` → `04 Análisis tisular HSV/LAB + HistorialClinicoDB` → `05 Dashboard clínico + clinical_report_*.json`.

### 5. ¿La salida se utiliza para algo útil?
**Sí.** La salida alimenta decisiones y automatización clínica real: mide área (`px` y `%`), estima % de granulación, esfacelo y necrosis, evalúa inflamación perilesional y exudado, compara `delta_area_pct` contra la visita previa en `patient_history.json` y dispara el semáforo (`VERDE`, `AMARILLO` por estancamiento `< 20 %` o baja confianza `< 70 %`, y `ROJO` por deterioro o necrosis `≥ 25 %`).

### 6. ¿Los resultados respaldan las conclusiones?
**Sí.** La elección de `EfficientNet-B0` (`Macro-F1 val = 0.9074`, pérdida de validación plana en `0.45` durante 100 épocas y peso de `16.4 MB`) y el rendimiento de `UNetResNet34` (`Dice = 0.8855`, `MAE = 0.82 %`), junto con el análisis de confusión `PU ↔ DFU` y la necesidad de un marcador métrico (`cm²`), provienen directamente de las tablas y figuras obtenidas en `test`.
