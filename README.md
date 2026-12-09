# Acceso Tecnológico y Desempeño Cuantitativo en la Educación Media Colombiana: Un Modelado Descriptivo y Predictivo (2025-2026)

[![Versión](https://img.shields.io/badge/release-v1.0-1B365D.svg)]()
[![Metodología](https://img.shields.io/badge/Metodología-CRISP--DM-84BD00.svg)]()
[![Python](https://img.shields.io/badge/Python-3.13.18-2E86AB.svg)]()
[![Licencia Datos](https://img.shields.io/badge/Datos_DANE-CC_BY_4.0-green.svg)]()

Proyecto de Grado presentado para optar al título de **Especialista en Analítica de Datos (51ST2)** — Corporación Unificada Nacional de Educación Superior (**CUN**).

- **Autor:** Fredy Horacio Otalora Torres
- **Director:** Profesor Andrés Felipe Solís Pino
- **Cuaderno integral en Google Colab:** [Abrir en Google Colab](https://colab.research.google.com/drive/1yvZg9vdEPsb1XEiJWwFCWECrw-bjMbnx)
- **Fuente Oficial de Datos Abiertos:** DANE — Encuesta Nacional de Calidad de Vida (ECV), Módulo de Tenencia y Uso de TIC en Hogares 2025 (`anex-TICH-2025.xlsx`).

---

## Resumen de Resultados Principales (v1.0)

| Componente | Resultado Verificado | Archivo de Evidencia |
| :--- | :--- | :--- |
| **Conciliación ETL vs. DANE** | Diferencia exacta **`0.000000`** en las 4 matrices (50,076.10 miles; 130 segmentos; 0.0 % nulos) | `FILES/Modelo_Estrella_PowerBI_TICH2025.xlsx` |
| **Ilusión de Digitalización (EDA)** | Uso de PC vs. Excel STEM: **$r = 0.782, p < 0.001$** ($R^2 = 61.2\%$) vs. Internet: **$r = 0.235, p = 0.188$ (n.s.)** | `results/figures/` |
| **Dashboard Power BI** | 4 páginas interactivas, 14 KPIs DAX en `_Medidas`, jerarquía `Pais → Departamento` | `TABLERO_2.pbix` |
| **Modelo Final Seleccionado** | **ElasticNet (L1+L2)** (`alpha=0.1, l1_ratio=0.9`) — Rango Friedman #1 (`2.20`) | `models/model_card.md` |
| **Desempeño vs. Línea Base** | RMSE CV 5×2 = **`5.15 pp`** (-52.1 %); RMSE Holdout = **`5.58 [3.46, 8.03]`** vs. Dummy **`12.00 [9.67, 14.32]`** ($R^2 = 0.784$) | `results/tables/intervalos_confianza_bootstrap.csv` |
| **Inferencia Estadística** | Friedman **$\chi^2 = 26.97, p = 5.78 \times 10^{-5}$**; CD Nemenyi = `2.38`; Wilcoxon-Holm vs. Base **`p = 0.0156`** | `results/tables/comparacion_estadistica_wilcoxon_holm.csv` |
| **Ablación Completa** | Retirar bloque PC degrada **`+1.47 pp (+28.5 %)`** vs. retirar ocio/móvil **`+0.29 pp (+5.7 %)`** (**5×** mayor impacto) | `results/tables/ablacion.csv` |
| **Explicabilidad (SHAP + Perm.)** | Top 1 unánime: **`Ratio_PC_sobre_Int`** (`SHAP = 6.00 pp`, `ΔRMSE = +7.56 pp`); Top 2: **`Es_Rural`** (`1.85 pp`) | `results/tables/explicabilidad_shap_permutacion.csv` |

---

## Estructura del Repositorio (`v1.0`)

```text
PROYECTO_GRADO/
├── FILES/
│   ├── anex-TICH-2025.xlsx                     # Fuente oficial DANE Módulo TIC 2025
│   └── Modelo_Estrella_PowerBI_TICH2025.xlsx   # Modelo dimensional (4 Dim + 4 Fact + QA)
├── models/
│   └── model_card.md                           # Ficha técnica, límites éticos y métricas del modelo final
├── results/
│   ├── Resultados_Completos_ACA3.xlsx          # Consolidado tabular de validación final
│   ├── tables/
│   │   ├── metricas_por_particion.csv          # 60 evaluaciones (6 modelos × 10 particiones 5×2)
│   │   ├── comparacion_estadistica_wilcoxon_holm.csv
│   │   ├── intervalos_confianza_bootstrap.csv  # Bootstrap B = 1,000 en Test Holdout 20 %
│   │   ├── ablacion.csv                        # 6 variantes con IC 95 %
│   │   ├── explicabilidad_shap_permutacion.csv # SHAP global vs. Importancia por Permutación
│   │   ├── casos_individuales_shap.csv         # 3 casos locales (Bogotá, Risaralda, Vichada)
│   │   └── tiempos_entrenamiento_entorno.csv   # Tiempos de optimización GridSearchCV
│   └── figures/
│       ├── fig_diferencia_critica.png          # Diagrama CD (Friedman + Nemenyi)
│       ├── fig_bootstrap_ic95.png              # Intervalos de confianza Bootstrap 95 %
│       ├── fig_ablacion_completa_aca3.png      # Estudio de ablación completo
│       ├── fig_shap_resumen.png                # Beeswarm SHAP global
│       ├── fig_shap_vs_permutacion.png         # Contraste SHAP vs. Permutación
│       ├── fig_shap_dependencia_top3.png       # Dependencia Top 3 variables
│       └── fig_shap_casos_individuales.png     # Descomposición local de 3 segmentos
├── scripts/
│   ├── Modelado_Predictivo_ACA2_OTALORA.py     # Ingeniería, selección VIF/MI/Lasso y Pipeline 5×2
│   └── Evaluacion_Final_ACA3_OTALORA.py        # Friedman, Nemenyi, Bootstrap, Ablación y SHAP
├── TABLERO_2.pbix                              # Dashboard interactivo Power BI (4 páginas)
├── requirements.txt                            # Versiones exactas de librerías Python
└── README.md                                   # Esta guía de reproducibilidad
```

---

## Cómo Regenerar Todas las Tablas y Figuras

### Opción A: En Google Colab (recomendada)
1. Abre el cuaderno oficial: [Google Colab — Proyecto de Grado](https://colab.research.google.com/drive/1yvZg9vdEPsb1XEiJWwFCWECrw-bjMbnx).
2. Ejecuta `!pip install -q shap` (si no está instalado en la sesión).
3. Selecciona **Entorno de ejecución → Ejecutar todas (`Ctrl + F9`)**.
4. El cuaderno descarga `anex-TICH-2025.xlsx` directamente desde GitHub Raw URL, construye `Modelo_Estrella_PowerBI_TICH2025.xlsx`, ejecuta el EDA y corre la batería completa del ACA 3 generando automáticamente `results/tables/*.csv`, `results/figures/*.png`, `models/model_card.md` y `requirements.txt` con semilla fija `RANDOM_SEED = 42`.

### Opción B: Ejecución Local (Python ≥ 3.10)
```bash
git clone [https://github.com/fredyotalora-maker/PROYECTO_GRADO.git](https://github.com/fredyotalora-maker/PROYECTO_GRADO.git)
cd PROYECTO_GRADO
pip install -r requirements.txt

# 1. Ejecutar pipeline predictivo ACA 2 (genera Resultados_Modelado_ACA2.xlsx)
python scripts/Modelado_Predictivo_ACA2_OTALORA.py

# 2. Ejecutar evaluación estadística final ACA 3 (genera results/tables/, results/figures/ y models/model_card.md)
python scripts/Evaluacion_Final_ACA3_OTALORA.py
```

---

## Entorno de Cómputo y Tiempos de Entrenamiento

Ejecución verificada sobre **Google Colab** (sin aceleración GPU requerida):
- **Versión de Python:** `3.13.18`
- **Sistema Operativo / Hardware:** `Linux-6.6.159+-x86_64-with-glibc2.39` — CPU (`2 vCPUs`)
- **Semilla de reproducibilidad:** `RANDOM_SEED = 42`
- **Dependencias exactas:** ver `requirements.txt` (`numpy`, `pandas`, `scikit-learn`, `scipy`, `statsmodels`, `shap`, `matplotlib`, `seaborn`, `openpyxl`, `requests`).

| Modelo | Mejores Hiperparámetros (`GridSearchCV` 5×2) | Tiempo de Optimización (s) | RMSE CV 5×2 (pp) | RMSE Holdout (pp) | $R^2$ Holdout |
| :--- | :--- | :-: | :-: | :-: | :-: |
| **Ridge (L2)** | `{'alpha': 1.0}` | 1.49 s | 5.1586 | 5.7835 | 0.7677 |
| **ElasticNet (L1+L2)** *(Final)* | `{'alpha': 0.1, 'l1_ratio': 0.9}` | **4.83 s** | **5.1497** | **5.5834** | **0.7835** |
| **Línea Base (Dummy Mean)** | `{'strategy': 'mean'}` | 5.70 s | 10.7554 | 12.0014 | -0.0002 |
| **SVR (Kernel RBF)** | `{'C': 50.0, 'epsilon': 1.0, 'gamma': 0.01}` | 10.42 s | 5.1120 | 6.5795 | 0.6994 |
| **Gradient Boosting** | `{'learning_rate': 0.1, 'max_depth': 2, 'n_estimators': 100}` | 29.25 s | 5.5993 | 5.4837 | 0.7912 |
| **Random Forest** | `{'max_depth': None, 'min_samples_leaf': 1, 'n_estimators': 100}` | 78.58 s | 5.4248 | 5.7131 | 0.7734 |

---

## Licencia y Uso Ético
Los microdatos originales pertenecen al **DANE** (Datos Abiertos del Estado Colombiano, **CC BY 4.0**, Ley 1712 de 2014) y no contienen información personal identificable (cumplimiento Ley 1581 de 2012). Ver restricciones de uso y prevención de falacia ecológica en [`models/model_card.md`](models/model_card.md).
