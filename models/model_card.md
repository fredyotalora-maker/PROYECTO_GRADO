# Model Card — Modelo Predictivo de Competencias Cuantitativas STEM (DANE TIC 2025)

## 1. Información General
- **Proyecto:** Acceso Tecnológico y Desempeño Cuantitativo en la Educación Media Colombiana: Un Modelado Descriptivo y Predictivo (2025-2026)
- **Autor:** Fredy Horacio Otalora Torres (Especialización en Analítica de Datos, CUN — 51ST2)
- **Director:** Profesor Andrés Felipe Solís Pino
- **Versión del Modelo:** v1.0 (`RANDOM_SEED = 42`)
- **Algoritmo Seleccionado:** ElasticNet (L1+L2)
- **Hiperparámetros Óptimos:** `{'alpha': 0.1, 'l1_ratio': 0.9}`

## 2. Uso Previsto y Alcance
- **Uso previsto:** Apoyar a rectores, secretarías de educación y equipos pedagógicos en la identificación temprana de territorios y segmentos sociodemográficos con alto rezago en competencias cuantitativas STEM (% dominio de fórmulas matemáticas en hoja de cálculo) para priorizar la dotación de computadores y rutas de alfabetización previas al despliegue de tutores de IA.
- **Uso fuera de alcance:** El modelo **no** debe utilizarse para calificar, sancionar ni clasificar estudiantes individuales de manera automatizada, dado que opera sobre segmentos territoriales agregados del DANE (Departamento × Área × Sexo).

## 3. Datos de Entrenamiento y Evaluación
- **Fuente oficial:** Departamento Administrativo Nacional de Estadística (DANE) — Encuesta de Calidad de Vida (ECV), Módulo TIC 2025 (`anex-TICH-2025.xlsx`, Cuadros C.3, C.5, C.15 y C.16). Licencia Datos Abiertos CC BY 4.0 (Ley 1712 de 2014).
- **Universo y muestra analítica:** 50,076.10 miles de personas (5+ años) estructuradas en 130 segmentos analíticos con 0.0 % de valores faltantes post-ETL y conciliación exacta (`0.000000`) frente al Total Nacional.
- **Partición sin fuga:** 80 % entrenamiento (`n = 104`) / 20 % prueba holdout intacto (`n = 26`), estratificada por cuartiles del objetivo. Preprocesamiento encapsulado en `sklearn.pipeline.Pipeline`.
- **Predictores finales (11):** `Pct_Computador, Indice_Disp_Productivo, Ratio_PC_sobre_Int, Pct_Internet, Pct_Celular, Pct_Smartphone, Indice_Disp_Ocio_Movil, Ratio_Productivo_Ocio, Es_Rural, Es_Mujer, Log_Poblacion` (se excluyó `Brecha_Int_PC_pp` por colinealidad lineal exacta VIF > 10^15).

## 4. Métricas de Desempeño y Validación Estadística
- **RMSE CV 5×2 (10 particiones):** 5.15 pp
- **RMSE Test Holdout (20 %):** 5.58 pp (IC 95 % Bootstrap: [3.46, 8.03])
- **R² Test Holdout (20 %):** 0.784 (IC 95 % Bootstrap: [0.592, 0.907])
- **MAE Test Holdout (20 %):** 4.10 pp
- **Línea Base (Dummy Mean):** RMSE Test = 12.00 pp (IC 95 %: [9.67, 14.32])
- **Mejora frente a Línea Base (Bootstrap IC 95 %):** +6.42 pp ([+4.16, +8.76])
- **Prueba de Friedman (6 modelos × 10 particiones):** χ² = 26.97, p = 5.78e-05 (CD Nemenyi = 2.38)

## 5. Explicabilidad (SHAP y Permutación)
- **Top 3 variables explicativas (SHAP):** Ratio_PC_sobre_Int, Es_Rural, Log_Poblacion.
- **Hallazgo de ablación:** Retirar el bloque de computadores productivos degrada sustancialmente el error frente a retirar los dispositivos de ocio/móvil, confirmando el rol habilitador del computador.

## 6. Limitaciones, Sesgos y Ética
- **Falacia ecológica:** Al entrenarse con microdatos expandidos a nivel de segmento (Departamento × Área × Sexo), las inferencias no deben trasladarse mecánicamente a nivel individual sin calibración con la cohorte Saber 11.
- **Heterogeneidad territorial:** Bogotá D.C. y departamentos de frontera (Vichada, Vaupés, Guainía, Amazonas, Chocó) constituyen valores atípicos reales retenidos intencionalmente; el error puede ser mayor en territorios extremos.
- **Protección de datos:** No procesa datos personales identificables (cumplimiento Ley 1581 de 2012).

## 7. Entorno de Cómputo
- **Python:** 3.13.18
- **Sistema / CPU:** Linux-6.6.159+-x86_64-with-glibc2.39 (2 vCPUs)
- **Tiempo de optimización (GridSearchCV 5×2):** 4.83 s
