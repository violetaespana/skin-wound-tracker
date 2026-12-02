# Ranking de las 7 Arquitecturas de Clasificación (`skin-wound-tracker`)

Evaluadas todas durante **100 épocas** sobre la misma partición (`train = 1,290` balanceado `258/clase`, `val = 169`, `test = 169` intactos).

![Ranking 7 Clasificadores](./ranking_7_clasificadores.png)

| # | Arquitectura | Mejor Época | Mín. Loss (val) | Acc (val) | Macro-F1 (val) | **Acc (test)** | **Macro-F1 (test)** | Weighted-F1 (test) | Latencia (ms) | Peso (MB) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | `resnet34` | 17 | 0.4254 | 91.72% | 0.8990 | **89.35%** | **0.8651** | 0.8916 | 4.46 | 85.29 |
| 2 | `efficientnet_v2_s` | 12 | 0.4592 | 92.90% | 0.9132 | **89.94%** | **0.8637** | 0.8958 | 5.70 | 81.65 |
| 3 | `mobilenet_v3_large` | 18 | 0.5091 | 89.35% | 0.8704 | **89.35%** | **0.8593** | 0.8919 | 3.05 | 17.04 |
| 4 | `convnext_tiny` | 34 | 0.5085 | 89.94% | 0.8767 | **86.98%** | **0.8246** | 0.8722 | 4.84 | 111.36 |
| 5 | `efficientnet_b0` | 8 | 0.4276 | 91.72% | 0.9074 | **86.39%** | **0.8245** | 0.8656 | 3.40 | 16.36 |
| 6 | `densenet121` | 32 | 0.3131 | 91.12% | 0.8933 | **86.39%** | **0.8189** | 0.8638 | 5.95 | 28.48 |
| 7 | `resnet50` | 11 | 0.5254 | 89.94% | 0.8721 | **86.98%** | **0.8166** | 0.8657 | 5.70 | 94.39 |
