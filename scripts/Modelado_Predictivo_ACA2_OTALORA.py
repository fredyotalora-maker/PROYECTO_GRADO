# ==============================================================================
# MODELADO PREDICTIVO SIN FUGA, SELECCIÓN DE VARIABLES Y ABLACIÓN POR BLOQUES
# Proyecto de Grado — Especialización en Analítica de Datos (CUN)
# Autor: Fredy Horacio Otalora Torres | Semilla fija: RANDOM_SEED = 42
# ==============================================================================
# Instrucciones en Google Colab:
# 1. Ejecuta primero tu celda ETL (que genera 'Modelo_Estrella_PowerBI_TICH2025.xlsx')
#    o asegúrate de tener ese archivo subido en GitHub (URL Raw abajo).
# 2. Ejecuta este script completo: genera las Tablas 7, 10, 11 y 12 exactas,
#    el reporte de traducción del error a decisiones Saber 11, el Excel resumen
#    'Resultados_Modelado_ACA2.xlsx' y las gráficas a 300 dpi para el Word.
# ==============================================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, RepeatedKFold, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, ElasticNet, LassoCV
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ==============================================================================
# 1. CARGA DEL MODELO ESTRELLA (LOCAL EN COLAB O DESDE GITHUB RAW)
# ==============================================================================
LOCAL_XLSX = "Modelo_Estrella_PowerBI_TICH2025.xlsx"
GITHUB_RAW = "https://github.com/fredyotalora-maker/PROYECTO_GRADO/raw/refs/heads/main/FILES/Modelo_Estrella_PowerBI_TICH2025.xlsx"
xlsx_path = LOCAL_XLSX if os.path.exists(LOCAL_XLSX) else GITHUB_RAW

print(f"Cargando Modelo Estrella desde: {xlsx_path}")
dim_depto = pd.read_excel(xlsx_path, sheet_name="Dim_Departamento")
dim_area  = pd.read_excel(xlsx_path, sheet_name="Dim_Area")
dim_sexo  = pd.read_excel(xlsx_path, sheet_name="Dim_Sexo")
fact_c3   = pd.read_excel(xlsx_path, sheet_name="Fact_C3_Acceso_TIC")
fact_c5   = pd.read_excel(xlsx_path, sheet_name="Fact_C5_Dispositivos")
fact_c16  = pd.read_excel(xlsx_path, sheet_name="Fact_C16_Habilidades")

# ==============================================================================
# 2. INGENIERÍA DE CARACTERÍSTICAS (TABLA 6 DEL DOCUMENTO) — 130 SEGMENTOS
# ==============================================================================
keys = ["Departamento_ID", "Area_ID", "Sexo_ID"]
eps = 1e-6

# Base C.3 + Dimensiones
df = (
    fact_c3
    .merge(dim_depto[["Departamento_ID", "Departamento"]], on="Departamento_ID", how="left")
    .merge(dim_area[["Area_ID", "Area", "Area_Corta"]], on="Area_ID", how="left")
    .merge(dim_sexo[["Sexo_ID", "Sexo", "Sexo_Etiqueta"]], on="Sexo_ID", how="left")
)

# Agregación por bloques de dispositivos en C.5 (Productivo vs. Ocio/Móvil)
c5_agg = fact_c5.copy()
c5_agg["Bloque_C5"] = np.where(
    c5_agg["Tipo_Dispositivo"].astype(str).str.lower().str.contains("product|acad|pc|comp|escrit|port|tabl"),
    "Disp_Productivo",
    "Disp_Ocio_Movil"
)
c5_piv = c5_agg.pivot_table(index=keys, columns="Bloque_C5", values="Usuarios_Miles", aggfunc="sum", fill_value=0).reset_index()

# Target STEM en C.16: % Habilidad Excel Matemático
c16_excel = (
    fact_c16[fact_c16["Habilidad"].astype(str).str.contains("matem", case=False, na=False)]
    .groupby(keys, as_index=False)["Usuarios_Miles"]
    .sum()
    .rename(columns={"Usuarios_Miles": "Usuarios_Excel_STEM"})
)

df = df.merge(c5_piv, on=keys, how="left").merge(c16_excel, on=keys, how="left")

# Variables creadas (exactas a Tabla 6)
df["Pct_Internet"]           = (df["Uso_Internet"] / (df["Total_Personas_5_Mas"] + eps)) * 100
df["Pct_Computador"]         = (df["Uso_Computador_Total"] / (df["Total_Personas_5_Mas"] + eps)) * 100
df["Pct_Celular"]            = (df["Uso_Celular"] / (df["Total_Personas_5_Mas"] + eps)) * 100
df["Pct_Smartphone"]         = (df["Tiene_Smartphone"] / (df["Total_Personas_5_Mas"] + eps)) * 100
df["Brecha_Int_PC_pp"]       = df["Pct_Internet"] - df["Pct_Computador"]
df["Ratio_PC_sobre_Int"]     = df["Uso_Computador_Total"] / (df["Uso_Internet"] + eps)
df["Indice_Disp_Productivo"] = (df["Disp_Productivo"] / (df["Base_Internet_C5"] + eps)) * 100
df["Indice_Disp_Ocio_Movil"] = (df["Disp_Ocio_Movil"] / (df["Base_Internet_C5"] + eps)) * 100
df["Ratio_Productivo_Ocio"]  = df["Indice_Disp_Productivo"] / (df["Indice_Disp_Ocio_Movil"] + eps)
df["Es_Rural"]               = df["Area"].astype(str).str.upper().str.contains("RURAL").astype(int)
df["Es_Mujer"]               = df["Sexo_Etiqueta"].astype(str).str.lower().str.contains("mujer").astype(int)
df["Log_Poblacion"]          = np.log1p(df["Total_Personas_5_Mas"])
df["Pct_Excel_STEM"]         = (df["Usuarios_Excel_STEM"] / (df["Base_PC_Internet_C16"] + eps)) * 100

feature_cols = [
    "Pct_Computador", "Indice_Disp_Productivo", "Ratio_PC_sobre_Int",
    "Pct_Internet", "Brecha_Int_PC_pp",
    "Pct_Celular", "Pct_Smartphone", "Indice_Disp_Ocio_Movil", "Ratio_Productivo_Ocio",
    "Es_Rural", "Es_Mujer", "Log_Poblacion"
]
target_col = "Pct_Excel_STEM"

model_df = df[feature_cols + [target_col, "Departamento", "Area_Corta", "Sexo_Etiqueta"]].dropna().reset_index(drop=True)
print(f"\nDataset de modelado consolidado: {model_df.shape[0]} segmentos x {len(feature_cols)} predictores.")

# ==============================================================================
# 3. PARTICIÓN HOLDOUT 80/20 ESTRATIFICADA POR CUARTILES (SIN FUGA)
# ==============================================================================
X = model_df[feature_cols]
y = model_df[target_col]
y_bins = pd.qcut(y, q=4, labels=False, duplicates="drop")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y_bins
)
print(f"Partición sin fuga -> Train: {len(X_train)} (80 %) | Test Holdout: {len(X_test)} (20 %)")

# ==============================================================================
# 4. SELECCIÓN Y REDUCCIÓN DE VARIABLES (SOLO EN TRAIN 80 % — TABLA 7)
# ==============================================================================
scaler_fs = StandardScaler()
X_tr_scaled = pd.DataFrame(scaler_fs.fit_transform(X_train), columns=feature_cols)

vif_vals = [variance_inflation_factor(X_tr_scaled.values, i) for i in range(len(feature_cols))]
mi_vals  = mutual_info_regression(X_tr_scaled, y_train, random_state=RANDOM_SEED)
lasso_fs = LassoCV(cv=5, random_state=RANDOM_SEED, max_iter=10000).fit(X_tr_scaled, y_train)

tabla_fs = pd.DataFrame({
    "Variable": feature_cols,
    "VIF_Inicial": np.round(vif_vals, 2),
    "Info_Mutua": np.round(mi_vals, 4),
    "Coef_Lasso_L1": np.round(lasso_fs.coef_, 4),
}).sort_values("Info_Mutua", ascending=False).reset_index(drop=True)

# Criterio de selección: retener variables no redundantes (eliminar colinealidad perfecta / VIF extremo)
# Brecha_Int_PC_pp = Pct_Internet - Pct_Computador (colinealidad lineal exacta -> VIF infinito)
selected_features = [c for c in feature_cols if c != "Brecha_Int_PC_pp"]
tabla_fs["Decision"] = np.where(
    tabla_fs["Variable"] == "Brecha_Int_PC_pp",
    "Excluida (colinealidad exacta: Int - PC)",
    np.where(tabla_fs["Coef_Lasso_L1"].abs() > 0.01, "Retenida (señal activa)", "Retenida (contraste ablación)")
)

print("\n=== TABLA 7: SELECCIÓN Y REDUCCIÓN DE VARIABLES (SOLO TRAIN 80 %) ===")
print(tabla_fs.to_string(index=False))

# ==============================================================================
# 5. PIPELINE SIN FUGA + BATERÍA DE MODELOS + GRIDSEARCHCV (CV REPETIDA 5x2)
# ==============================================================================
cv_5x2 = RepeatedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_SEED)

def build_pipeline(cols, estimator):
    prep = ColumnTransformer(
        transformers=[("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), cols)],
        remainder="drop"
    )
    return Pipeline([("prep", prep), ("model", estimator)])

model_specs = {
    "Línea Base (Dummy Mean)": (
        DummyRegressor(strategy="mean"),
        {"model__strategy": ["mean"]}
    ),
    "Ridge (L2)": (
        Ridge(random_state=RANDOM_SEED),
        {"model__alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]}
    ),
    "ElasticNet (L1+L2)": (
        ElasticNet(random_state=RANDOM_SEED, max_iter=10000),
        {"model__alpha": [0.01, 0.1, 1.0, 10.0], "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]}
    ),
    "SVR (Kernel RBF)": (
        SVR(kernel="rbf"),
        {"model__C": [0.5, 1.0, 5.0, 10.0, 50.0], "model__epsilon": [0.1, 0.5, 1.0], "model__gamma": ["scale", 0.1, 0.01]}
    ),
    "Random Forest": (
        RandomForestRegressor(random_state=RANDOM_SEED),
        {"model__n_estimators": [100, 300], "model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 3, 5]}
    ),
    "Gradient Boosting": (
        GradientBoostingRegressor(random_state=RANDOM_SEED),
        {"model__n_estimators": [50, 100, 200], "model__learning_rate": [0.03, 0.05, 0.1], "model__max_depth": [2, 3, 4]}
    ),
}

results_rows = []
hyper_rows = []
cv_fold_rmses = {}
best_estimators = {}

for name, (est, grid) in model_specs.items():
    pipe = build_pipeline(selected_features, est)
    gs = GridSearchCV(
        pipe, param_grid=grid, cv=cv_5x2,
        scoring="neg_root_mean_squared_error", n_jobs=-1, refit=True
    )
    gs.fit(X_train[selected_features], y_train)

    best_pipe = gs.best_estimator_
    best_estimators[name] = best_pipe

    # Métricas en los 10 pliegues 5x2 con el mejor estimador
    cv_res = cross_validate(
        best_pipe, X_train[selected_features], y_train, cv=cv_5x2,
        scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"], n_jobs=-1
    )
    fold_rmse = -cv_res["test_neg_root_mean_squared_error"]
    cv_fold_rmses[name] = fold_rmse
    rmse_cv_mean = fold_rmse.mean()
    rmse_cv_std  = fold_rmse.std(ddof=1)
    ci_half      = 1.96 * rmse_cv_std / np.sqrt(len(fold_rmse))

    # Evaluación final en Test Holdout intacto (20 %)
    y_pred_test = best_pipe.predict(X_test[selected_features])
    rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
    mae_test  = mean_absolute_error(y_test, y_pred_test)
    r2_test   = r2_score(y_test, y_pred_test)

    clean_params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
    hyper_rows.append({
        "Modelo": name,
        "Mejores_Hiperparametros": str(clean_params),
        "RMSE_CV_5x2": f"{rmse_cv_mean:.3f} ± {rmse_cv_std:.3f}"
    })
    results_rows.append({
        "Modelo": name,
        "RMSE_CV_Media": rmse_cv_mean,
        "RMSE_CV_IC95": f"{rmse_cv_mean:.2f} [{rmse_cv_mean - ci_half:.2f}, {rmse_cv_mean + ci_half:.2f}]",
        "RMSE_Test": rmse_test,
        "MAE_Test": mae_test,
        "R2_Test": r2_test
    })

tabla_hiper = pd.DataFrame(hyper_rows)
tabla_comp  = pd.DataFrame(results_rows)

baseline_rmse_test = tabla_comp.loc[tabla_comp["Modelo"] == "Línea Base (Dummy Mean)", "RMSE_Test"].values[0]
baseline_rmse_cv   = tabla_comp.loc[tabla_comp["Modelo"] == "Línea Base (Dummy Mean)", "RMSE_CV_Media"].values[0]

tabla_comp["Mejora_CV_%"]   = ((baseline_rmse_cv - tabla_comp["RMSE_CV_Media"]) / baseline_rmse_cv) * 100
tabla_comp["Mejora_Test_%"] = ((baseline_rmse_test - tabla_comp["RMSE_Test"]) / baseline_rmse_test) * 100
tabla_comp["Cumple_15%"]    = np.where(tabla_comp["Mejora_CV_%"] >= 15.0, "SÍ", "NO (Ref.)")

print("\n=== TABLA 10: MEJORES HIPERPARÁMETROS (GRIDSEARCHCV 5x2) ===")
print(tabla_hiper.to_string(index=False))

print("\n=== TABLA 11: COMPARACIÓN DE MODELOS (CV 5x2 Y TEST HOLDOUT 20 %) ===")
print(tabla_comp[["Modelo", "RMSE_CV_IC95", "RMSE_Test", "MAE_Test", "R2_Test", "Mejora_CV_%", "Mejora_Test_%", "Cumple_15%"]].round(3).to_string(index=False))

# Seleccionar mejor modelo según RMSE CV 5x2 (excluyendo Dummy)
best_model_name = tabla_comp[tabla_comp["Modelo"] != "Línea Base (Dummy Mean)"].sort_values("RMSE_CV_Media").iloc[0]["Modelo"]
best_model_pipe = best_estimators[best_model_name]
best_rmse_test  = tabla_comp.loc[tabla_comp["Modelo"] == best_model_name, "RMSE_Test"].values[0]
print(f"\n>>> MEJOR MODELO SELECCIONADO POR CV 5x2: {best_model_name} (RMSE Test = {best_rmse_test:.2f} pp)")

# ==============================================================================
# 6. ANÁLISIS DE ABLACIÓN POR BLOQUES (OCIO/MÓVIL VS. COMPUTADOR — TABLA 12)
# ==============================================================================
bloque_pc      = ["Pct_Computador", "Indice_Disp_Productivo", "Ratio_PC_sobre_Int", "Ratio_Productivo_Ocio"]
bloque_ocio    = ["Pct_Celular", "Pct_Smartphone", "Indice_Disp_Ocio_Movil", "Ratio_Productivo_Ocio"]
bloque_context = ["Es_Rural", "Es_Mujer", "Log_Poblacion"]

ablation_configs = {
    "A. Modelo Completo (Referencia)": selected_features,
    "B. Sin Bloque Ocio / Móvil":      [c for c in selected_features if c not in bloque_ocio],
    "C. Sin Bloque Computador (PC)":   [c for c in selected_features if c not in bloque_pc],
    "D. Solo Conectividad Pasiva":     ["Pct_Internet", "Pct_Celular", "Pct_Smartphone"] + bloque_context,
}

ablation_rows = []
base_estimator_clone = best_model_pipe.named_steps["model"]

for cfg_name, cols in ablation_configs.items():
    pipe_ab = build_pipeline(cols, base_estimator_clone)
    cv_ab = cross_validate(
        pipe_ab, X_train[cols], y_train, cv=cv_5x2,
        scoring=["neg_root_mean_squared_error", "r2"], n_jobs=-1
    )
    rmse_ab = -cv_ab["test_neg_root_mean_squared_error"].mean()
    r2_ab   = cv_ab["test_r2"].mean()
    ablation_rows.append({"Configuracion": cfg_name, "N_Vars": len(cols), "RMSE_CV_5x2": rmse_ab, "R2_CV_5x2": r2_ab})

tabla_ablacion = pd.DataFrame(ablation_rows)
ref_rmse = tabla_ablacion.loc[0, "RMSE_CV_5x2"]
tabla_ablacion["Delta_RMSE_pp"] = tabla_ablacion["RMSE_CV_5x2"] - ref_rmse
tabla_ablacion["Cambio_%"]      = (tabla_ablacion["Delta_RMSE_pp"] / ref_rmse) * 100

print(f"\n=== TABLA 12: ABLACIÓN POR BLOQUES SOBRE {best_model_name} (CV 5x2) ===")
print(tabla_ablacion.round(3).to_string(index=False))

# ==============================================================================
# 7. TRADUCCIÓN DE MÉTRICAS A DECISIONES EDUCATIVAS (SABER 11)
# ==============================================================================
# Equivalencia proporcional sobre escala 0-100 Saber 11 Matemáticas (DE histórica ~12.5 pts)
sigma_y_dane   = y.std(ddof=1)
sigma_saber11  = 12.5  # Desviación estándar típica nacional Matemáticas Saber 11 (ICFES)
err_saber11_eq = best_rmse_test * (sigma_saber11 / sigma_y_dane)
# En una cohorte normal alrededor de 50 pts (umbral Mínimo/Satisfactorio), proporción dentro de ±RMSE:
pct_frontera = (stats.norm.cdf(50 + err_saber11_eq, loc=50, scale=sigma_saber11) -
                stats.norm.cdf(50 - err_saber11_eq, loc=50, scale=sigma_saber11)) * 100

print("\n=== TRADUCCIÓN DEL MARGEN DE ERROR A DECISIONES DE NEGOCIO ===")
print(f"  Error RMSE Holdout ({best_model_name}): ±{best_rmse_test:.2f} pp en dominio Excel STEM (DE = {sigma_y_dane:.2f} pp)")
print(f"  Equivalencia estandarizada en escala Saber 11 (DE = {sigma_saber11} pts): ±{err_saber11_eq:.2f} puntos")
print(f"  Estudiantes en zona de frontera crítica (50 ± {err_saber11_eq:.1f} pts): ~{pct_frontera:.1f} % de la cohorte (aprox. {round(pct_frontera)} de cada 100 estudiantes)")

# ==============================================================================
# 8. EXPORTACIÓN DE FIGURAS A 300 DPI Y EXCEL RESUMEN
# ==============================================================================
sns.set_theme(style="whitegrid", font_scale=1.05)
NAVY, TEAL, CORAL, GREEN = "#1B365D", "#2E86AB", "#D9534F", "#2E7D32"

# Figura 8: Comparación de modelos (RMSE CV 5x2 + R2 Test)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=300)
df_plot = tabla_comp.sort_values("RMSE_CV_Media", ascending=True)
colors_m = [CORAL if "Dummy" in m else (GREEN if m == best_model_name else NAVY) for m in df_plot["Modelo"]]
bars = ax1.barh(df_plot["Modelo"], df_plot["RMSE_CV_Media"], color=colors_m)
for bar, val in zip(bars, df_plot["RMSE_CV_Media"]):
    ax1.text(val + 0.15, bar.get_y() + bar.get_height()/2, f"{val:.2f}", va="center", fontweight="bold", fontsize=9)
ax1.set_title("Comparación RMSE (Validación 5×2)", fontweight="bold")
ax1.set_xlabel("RMSE (pp — menor es mejor)", fontweight="bold")
ax1.invert_yaxis()

bars2 = ax2.barh(df_plot["Modelo"], df_plot["R2_Test"], color=colors_m)
for bar, val in zip(bars2, df_plot["R2_Test"]):
    ax2.text(max(val, 0) + 0.02, bar.get_y() + bar.get_height()/2, f"{val:.3f}", va="center", fontweight="bold", fontsize=9)
ax2.set_title("Capacidad Explicativa R² (Test Holdout 20 %)", fontweight="bold")
ax2.set_xlabel("R² (mayor es mejor)", fontweight="bold")
ax2.set_xlim(min(0, df_plot["R2_Test"].min() - 0.1), 1.05)
ax2.invert_yaxis()
sns.despine()
plt.tight_layout()
plt.savefig("fig_comparacion_modelos.png", dpi=300)
plt.show()

# Figura 9: Ablación por bloques
fig, ax = plt.subplots(figsize=(9, 4.5), dpi=300)
ab_cols = [NAVY, GREEN, CORAL, "#7A7A7A"]
b_ab = ax.bar(tabla_ablacion["Configuracion"], tabla_ablacion["RMSE_CV_5x2"], color=ab_cols, width=0.55)
for bar, val, delta in zip(b_ab, tabla_ablacion["RMSE_CV_5x2"], tabla_ablacion["Delta_RMSE_pp"]):
    lbl = f"{val:.2f}\n({delta:+.2f} pp)"
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.15, lbl, ha="center", va="bottom", fontweight="bold", fontsize=9)
ax.set_title(f"Análisis de Ablación por Bloques ({best_model_name} — CV 5×2)", fontweight="bold", pad=12)
ax.set_ylabel("RMSE CV 5×2 (pp — menor es mejor)", fontweight="bold")
ax.set_xticklabels(tabla_ablacion["Configuracion"], rotation=12, ha="right", fontweight="bold")
ax.set_ylim(0, tabla_ablacion["RMSE_CV_5x2"].max() * 1.25)
sns.despine(left=True)
plt.tight_layout()
plt.savefig("fig_ablacion_bloques.png", dpi=300)
plt.show()

# Guardar todas las tablas en Excel
with pd.ExcelWriter("Resultados_Modelado_ACA2.xlsx") as writer:
    tabla_fs.to_excel(writer, sheet_name="Tabla7_Seleccion_Vars", index=False)
    tabla_hiper.to_excel(writer, sheet_name="Tabla10_Hiperparametros", index=False)
    tabla_comp.to_excel(writer, sheet_name="Tabla11_Comparacion", index=False)
    tabla_ablacion.to_excel(writer, sheet_name="Tabla12_Ablacion", index=False)

print("\nArchivos exportados: fig_comparacion_modelos.png, fig_ablacion_bloques.png, Resultados_Modelado_ACA2.xlsx")
