# Ranking Final de las 7 Arquitecturas en 4 Clases (Sin `pressure_ulcer`)

Todas entrenadas **100 épocas desde cero con pesos limpios de ImageNet** (`SEED = 42`, `LR 5e-5 / 2e-4`, `Dropout 0.3`, `weight_decay = 2e-2`, `label_smoothing = 0.01`) sobre la misma partición (`train = 1,032` igualado `258/clase`, `val = 146`, `test = 146`).

![Ranking 7 Clasificadores 4 Clases](./ranking_7_clasificadores_4clases.png)

| # | Arquitectura | Mejor Época | Mín. Loss (val) | Acc (val) | Macro-F1 (val) | **Acc (test)** | **Macro-F1 (test)** | Weighted-F1 (test) | Latencia (ms) | Peso (MB) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `convnext_tiny` | 21 | **0.1447** | 97.95% | 0.9732 | **96.58%** | **0.9531** | 0.9657 | 7.56 | 111.36 |
| 2 | `efficientnet_v2_s` | 41 | **0.1556** | 97.95% | 0.9748 | **95.89%** | **0.9395** | 0.9587 | 5.75 | 81.64 |
| 3 | `densenet121` | 47 | **0.1265** | 98.63% | 0.9828 | **95.21%** | **0.9370** | 0.9523 | 8.37 | 28.48 |
| 4 | `resnet34` | 47 | **0.1406** | 98.63% | 0.9811 | **93.84%** | **0.9185** | 0.9373 | 4.34 | 85.29 |
| 5 | `mobilenet_v3_large` | 45 | **0.1547** | 96.58% | 0.9579 | **93.84%** | **0.9139** | 0.9370 | 3.11 | 17.04 |
| 6 | `efficientnet_b0` | 31 | **0.1290** | 98.63% | 0.9828 | **93.15%** | **0.9026** | 0.9301 | 3.42 | 16.36 |
| 7 | `resnet50` | 36 | **0.1619** | 97.95% | 0.9734 | **93.15%** | **0.8974** | 0.9295 | 6.39 | 94.39 |
