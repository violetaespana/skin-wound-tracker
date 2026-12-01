# Guía de Sustentación Oral — `skin-wound-tracker`

> **Proyecto Final · Visión Computacional con Deep Learning (UAO 2026-1)**  
> **Documento de apoyo para responder las 6 preguntas de verificación de la rúbrica y defender decisiones técnicas clave.**

---

## 1. Respuestas Directas a las 6 Preguntas de Verificación de la Rúbrica

### 1. ¿El problema está bien definido?
**Sí.** El seguimiento clínico de heridas crónicas (úlceras de pie diabético, úlceras por presión, úlceras venosas y heridas quirúrgicas) suele hacerse de forma manual y subjetiva (estimación visual o regla física), generando alta variabilidad entre consultas y retrasos al detectar estancamiento o deterioro. Nuestro objetivo concreto fue construir un sistema de visión computacional que, a partir de una fotografía clínica estándar, clasifique la herida, segmente su área exacta, caracterice signos visuales del lecho y compare su evolución en el tiempo para emitir alertas tempranas de apoyo clínico.

### 2. ¿El modelo aporta valor?
**Sí, valor cuantitativo y verificable:**
- **Clasificador (`EfficientNet-B0`, `16.36 MB`, `3.52 ms/img`):** alcanzó **`90.22 %` de Accuracy** y **`0.8780` de Macro-F1** en `test` (`184` fotos nunca vistas), con **`1.000` de F1 (`58/58`) en `normal_skin`**, evitando falsas alarmas sobre piel sana.
- **Segmentador (`UNetResNet34`, `16.6 ms/img`):** alcanzó **`Dice = 0.8643`**, **`IoU = 0.7840`** y solo **`1.00 %` de error absoluto medio de área** sobre `126` heridas de `test` de 4 etiologías distintas (llegando a `Dice = 0.9440` en úlceras por presión y `0.9180` en úlceras venosas).

### 3. ¿Las seis fases tienen evidencia?
**Sí, todas están ejecutadas y documentadas en `skin_wound_tracker.ipynb`:**
1. **Recolección:** 5 fuentes académicas reales (`AZH/UWM`, `Medetec`, `SurgWound`, `FUSeg`, `Mendeley v3`), partiendo de `7,869` imágenes escaneadas (`5,695` únicas).
2. **Preparación:** desduplicación `SHA-256` + `dHash`, partición por paciente sin *data leakage* (`0` solapamiento), auditoría visual 1 a 1 (`1,130` imágenes limpias), anotación manual COCO (`856` polígonos/cajas sobre `762` heridas) y *DataLoaders* duales (`224×224` y `256×256`).
3. **Selección de técnicas y modelos:** justificación de Transfer Learning (GPU 4 GB VRAM + dataset médico mediano) y comparación de 3 familias CNN (`ResNet-50`, `EfficientNet-B0`, `ConvNeXt-Tiny`) + `UNetResNet34` con `BCEDiceLoss`.
4. **Implementación y experimentación:** entrenamiento reproducible de 100 épocas completas + experimento documentado de estabilización de hiperparámetros (`LR=1e-4`, `batch=32`, `weight_decay=1e-2`, `clip_grad_norm=1.0`).
5. **Evaluación:** tabla comparativa en `test`, reporte por clase, matriz de confusión, explicabilidad `Grad-CAM` (aciertos y errores) y galería de 3 mejores + 3 peores segmentaciones.
6. **Interpretación y aplicación:** pipeline funcional `01 → 05`, demostración longitudinal en 3 visitas reales + caso de piel sana, exportación de reportes JSON, análisis de limitaciones y conclusiones.

### 4. ¿El pipeline funciona de principio a fin?
**Sí.** La función `ejecutar_pipeline_clinico()` conecta los 5 bloques en secuencia real sobre fotografías del conjunto `test`:
- `01 · ingest_clinical_image` (EXIF, RGB, resolución ≥ 64×64, nitidez)
- `02 · preprocess_dual_inputs` (CLAHE en LAB + tensores `224×224` y `256×256`)
- `03A · infer_wound_classifier` (`EfficientNet-B0` + `Grad-CAM` + `has_wound`)
- `03B · infer_wound_segmenter` (`UNetResNet34` ejecutado **solo si `has_wound == True`**)
- `04 · postprocess_clinical_metrics` + `HistorialClinicoDB` (`patient_history.json`) → `05 · render_clinical_dashboard` + `clinical_report_*.json`.

### 5. ¿La salida se utiliza para algo útil?
**Sí, va mucho más allá de imprimir una etiqueta o una máscara:**
- La máscara predicha alimenta el cálculo de **área (`px` y `%`)**, la **composición tisular en HSV** (% granulación roja, esfacelo amarillo, necrosis oscura), la **inflamación perilesional** (anillo dilatado de 12 px en canal `a*` LAB) y el **nivel de exudado**.
- El resultado se guarda en el **historial longitudinal del paciente** y calcula `delta_area_pct` frente a la visita anterior para disparar un **semáforo clínico automático**:
  - `VERDE`: piel sana o reducción de área `≥ 20 %`.
  - `AMARILLO`: estancamiento (reducción `< 20 %`) o baja confianza (`< 70 %`, escalamiento a revisión humana).
  - `ROJO`: aumento de área (`delta > 0`) o necrosis relevante (`≥ 25 %`).

### 6. ¿Los resultados respaldan las conclusiones?
**Sí.** Cada conclusión está respaldada por métricas reales en `test`:
- Por qué elegimos `EfficientNet-B0` (`90.22 %` Acc, `0.8780` F1, `16.36 MB`, `3.52 ms/img`) sobre `ConvNeXt-Tiny` (`90.76 %`, `111.36 MB`): `+0.0037` de Macro-F1 no justifica multiplicar `6.8×` el tamaño en despliegue clínico.
- Por qué `pressure_ulcer` tiene menor Recall (`0.731`) y por qué los 3 peores Dice en segmentación son `DFU` diminutas (`< 0.2 %` del área): respaldado directamente por la matriz de confusión, los mapas `Grad-CAM` y la galería de errores.

---

## 2. Preguntas Difíciles que Puede Hacer el Profesor (y Cómo Responderlas)

1. **¿Cómo garantizaron que no hubo *data leakage* al juntar 5 datasets?**
   - Aplicamos desduplicación exacta (`SHA-256`) y perceptual (`dHash`), además de agrupar por `group_id` de paciente/lesión antes de dividir en `train/val/test`. El notebook verifica automáticamente `0` solapamientos de hashes y `0` solapamientos de grupos entre particiones.
2. **¿Por qué estabilizaron los clasificadores con `LR=1e-4`, `batch=32`, `weight_decay=1e-2` y *gradient clipping*?**
   - En la primera corrida de 100 épocas con `LR=3e-4` y `batch=16`, las curvas de validación oscilaban ±3–4 % porque el paso era alto para *fine-tuning* completo y el `BatchNorm` era ruidoso. Al aplicar esos ajustes vistos en clase, la desviación estándar de `Accuracy` en las últimas 50 épocas bajó a `0.0064` (±1 imagen de 165) y los 3 modelos superaron el `90 %` en `test`.
3. **¿Por qué usaron `BCEDiceLoss` en `UNetResNet34` en vez de solo `BCE`?**
   - Porque muchas heridas ocupan menos del `10 %` de la imagen (fuerte desbalance de píxeles fondo vs herida). `BCE` da estabilidad píxel a píxel, mientras `DiceLoss` optimiza directamente el solapamiento de la región de la herida independientemente de su tamaño.
4. **¿Por qué el área está en `%` y `px` y no en `cm²`?**
   - Porque las fotografías públicas no incluyen un marcador de escala uniforme. Lo declaramos explícitamente como limitación y proponemos incorporar una regla desechable o marcador fiduciario (ArUco) en consulta real para convertir automáticamente a `cm²`.
5. **¿El sistema reemplaza al médico?**
   - No. Es una herramienta de **apoyo a la decisión** con explicabilidad (`Grad-CAM`), umbral de escalamiento humano (`confianza < 70 %`) y alertas objetivas que priorizan qué pacientes requieren valoración especializada.

---

## 3. Guion Sugerido para el Video Demo (Máximo 3 Minutos)

| Minuto | Sección | Qué mostrar en pantalla |
| :--- | :--- | :--- |
| **0:00 – 0:30** | Problema y arquitectura | Diagrama del pipeline `01 → 05` en el notebook / `README.md`. Explicar las 5 clases y por qué se segmenta solo cuando hay herida. |
| **0:30 – 1:10** | Datos y modelos | Resumen del dataset (`1,130` fotos, `0` leakage, anotación manual COCO) + curvas estabilizadas de 100 épocas (`EfficientNet-B0` vs `ResNet-50` vs `ConvNeXt-Tiny` y `UNetResNet34`). |
| **1:10 – 1:50** | Resultados en `test` + `Grad-CAM` | Tabla comparativa (`90.22 %` Acc / `0.878` F1; `Dice = 0.8643` / `1.00 %` MAE área), matriz de confusión (`normal_skin = 1.00`), mapas `Grad-CAM` y mejores/peores segmentaciones. |
| **1:50 – 2:45** | Demo funcional `01 → 05` | Ejecutar la celda de Fase 6 en vivo: mostrar `PAC-001` (Visita 2 `[ROJO]` por necrosis `56 %`, Visita 3 `[AMARILLO]` por estancamiento `-2.6 %`), `PAC-002` (`[VERDE]` piel sana sin segmentación) y el `clinical_report_*.json` generado. |
| **2:45 – 3:00** | Cierre | Valor clínico logrado, limitación de calibración en `cm²` (marcador ArUco a futuro) y cierre. |
