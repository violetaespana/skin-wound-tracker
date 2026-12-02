# Guía de Sustentación Oral — `skin-wound-tracker`

> **Proyecto Final · Visión Computacional con Deep Learning (UAO 2026-1)**  
> **Respuestas directas a las 6 preguntas de verificación de la rúbrica oficial y defensa de la selección de `EfficientNet-B0` + `UNetResNet34`.**

---

## 1. Respuestas a las 6 Preguntas de Verificación de la Rúbrica

1. **¿El problema está bien definido?**  
   **Sí.** El seguimiento clínico de heridas (pie diabético, venosas y quirúrgicas) hecho a ojo o con regla física introduce variabilidad y retrasa la detección de deterioro o estancamiento. Nuestro sistema automatiza clasificación, medición de área, análisis tisular y seguimiento longitudinal entre visitas.

2. **¿El modelo aporta valor?**  
   **Sí:**
   - **`EfficientNet-B0` (`16.36 MB`, `4.26 ms/img`):** alcanzó **`98.63 %` Accuracy (`0.9828` Macro-F1) en validación** con pérdida mínima de **`0.1290`** y la **menor variabilidad temporal de las 7 redes evaluadas (`σ_Loss = 0.0037`)**, logrando en `test` **`93.15 %` Accuracy** y **`1.000` F1 en `normal_skin` (`55/55`)**.
   - **`UNetResNet34` (`16.3 ms/img`):** alcanzó **`Dice val = 0.8709`** y **`Dice test = 0.8376`** (`0.9071` en úlceras venosas) con **`1.20 %` de error absoluto medio de área**.

3. **¿Las seis fases tienen evidencia?**  
   **Sí, todas ejecutadas en `skin_wound_tracker.ipynb`:**
   - **Fase 1:** `976` fotos clínicas unificadas en 4 clases (`dataset/`) + `anotaciones_coco.json` elaborado a mano (`689` polígonos).
   - **Fase 2:** `train_test_split` estratificado por paciente (`70/15/15`, `0` fuga) + balanceo en `train` a `258/clase` (`1,032` fotos cls / `774` heridas seg), dejando `val` (`146`) y `test` (`146`) intactos.
   - **Fase 3 y 4:** comparación de **7 arquitecturas** durante `100` épocas desde ImageNet (`LR 5e-5 / 2e-4`, `Dropout 0.3`, `weight_decay = 2e-2`, `label_smoothing = 0.01`) + `UNetResNet34` con `BCEDiceLoss`.
   - **Fase 5:** métricas en `test`, matriz de confusión, mapas `Grad-CAM` en aciertos y errores, y mejores/peores segmentaciones.
   - **Fase 6:** pipeline funcional `01 → 05` con seguimiento longitudinal en 3 visitas reales (`[VERDE]` mejora `-51.1 %` → `[ROJO]` aumento `+10.7 %`) y control de piel sana (`PAC-002`), exportando JSON.

4. **¿El pipeline funciona de principio a fin?**  
   **Sí.** `ejecutar_pipeline_clinico()` conecta `01 Ingesta` → `02 Preproceso CLAHE` → `03A Clasificación EfficientNet-B0 + Grad-CAM` → `03B Segmentación condicional UNetResNet34` → `04 Análisis HSV/LAB + HistorialClinicoDB` → `05 Dashboard clínico + clinical_report_*.json`.

5. **¿La salida se utiliza para algo útil?**  
   **Sí.** Alimenta el cálculo objetivo de área (`px` y `%`), composición tisular (% granulación, esfacelo, necrosis), inflamación perilesional, exudado, comparación temporal `delta_area_pct` y disparo automático del semáforo clínico (`VERDE`, `AMARILLO`, `ROJO`).

6. **¿Los resultados respaldan las conclusiones?**  
   **Sí.** Demostramos experimentalmente con 7 arquitecturas que depurar las clases con ambigüedad anatómica y estabilizar la regularización redujo `loss_val` de `~0.45` a **`0.129`**, y justificamos con métricas objetivas por qué se elige **`EfficientNet-B0`** (empate #1 en `Macro-F1 val = 0.9828`, curva más estable en el tiempo `σ = 0.0037` y modelo más liviano `16.4 MB`).
