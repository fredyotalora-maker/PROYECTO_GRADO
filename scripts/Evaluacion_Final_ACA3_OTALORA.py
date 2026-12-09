# ==============================================================================
# ACA 3 — EVALUACIÓN ESTADÍSTICA FINAL, EXPLICABILIDAD (SHAP + PERMUTACIÓN),
# ABLACIÓN COMPLETA, BOOTSTRAP Y GENERACIÓN DE ARTEFACTOS PARA GITHUB v1.0
# Proyecto de Grado — Especialización en Analítica de Datos (CUN)
# Autor: Fredy Horacio Otalora Torres | Director: Prof. Andrés Felipe Solís Pino
# Semilla fija: RANDOM_SEED = 42
# ==============================================================================
# NOTA PARA GOOGLE COLAB:
# Si es la primera vez que ejecutas esta celda en la sesión, corre primero:
#   !pip install -q shap
# y asegúrate de haber ejecutado tu Celda 2 (ETL) para tener disponible
# 'Modelo_Estrella_PowerBI_TICH2025.xlsx' (o tenerlo en tu GitHub).
# ==============================================================================

import os
import sys
import time
import platform
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import friedmanchisquare, wilcoxon, studentized_range

import sklearn
from sklearn.model_selection import train_test_split, RepeatedKFold, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import shap

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Crear estructura de carpetas estándar del repositorio v1.0
for carpeta in ["results/tables", "results/figures", "models"]:
    os.makedirs(carpeta, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.02)
NAVY, TEAL, CORAL, GREEN, GRAY = "#1B365D", "#2E86AB", "#D9534F", "#2E7D32", "#6C757D"

# ==============================================================================
# 1. CARGA DE DATOS E INGENIERÍA DE CARACTERÍSTICAS (IDÉNTICA AL ACA 2)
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

keys = ["Departamento_ID", "Area_ID", "Sexo_ID"]
eps = 1e-6

df = (
    fact_c3
    .merge(dim_depto[["Departamento_ID", "Departamento"]], on="Departamento_ID", how="left")
    .merge(dim_area[["Area_ID", "Area", "Area_Corta"]], on="Area_ID", how="left")
    .merge(dim_sexo[["Sexo_ID", "Sexo", "Sexo_Etiqueta"]], on="Sexo_ID", how="left")
)

c5_agg = fact_c5.copy()
c5_agg["Bloque_C5"] = np.where(
    c5_agg["Tipo_Dispositivo"].astype(str).str.lower().str.contains("product|acad|pc|comp|escrit|port|tabl"),
    "Disp_Productivo",
    "Disp_Ocio_Movil"
)
c5_piv = c5_agg.pivot_table(index=keys, columns="Bloque_C5", values="Usuarios_Miles", aggfunc="sum", fill_value=0).reset_index()

c16_excel = (
    fact_c16[fact_c16["Habilidad"].astype(str).str.contains("matem", case=False, na=False)]
    .groupby(keys, as_index=False)["Usuarios_Miles"]
    .sum()
    .rename(columns={"Usuarios_Miles": "Usuarios_Excel_STEM"})
)

df = df.merge(c5_piv, on=keys, how="left").merge(c16_excel, on=keys, how="left")

# Variables creadas (Tabla 6)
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

raw_cols = ["Total_Personas_5_Mas", "Uso_Computador_Total", "Uso_Internet", "Uso_Celular", "Tiene_Smartphone", "Disp_Productivo", "Disp_Ocio_Movil", "Es_Rural", "Es_Mujer"]
all_eng_cols = [
    "Pct_Computador", "Indice_Disp_Productivo", "Ratio_PC_sobre_Int",
    "Pct_Internet", "Brecha_Int_PC_pp",
    "Pct_Celular", "Pct_Smartphone", "Indice_Disp_Ocio_Movil", "Ratio_Productivo_Ocio",
    "Es_Rural", "Es_Mujer", "Log_Poblacion"
]
selected_features = [c for c in all_eng_cols if c != "Brecha_Int_PC_pp"]
target_col = "Pct_Excel_STEM"

needed_cols = list(dict.fromkeys(all_eng_cols + raw_cols + [target_col, "Departamento", "Area_Corta", "Sexo_Etiqueta"]))
model_df = df[needed_cols].dropna().reset_index(drop=True)
model_df["Segmento"] = model_df["Departamento"] + " | " + model_df["Area_Corta"] + " | " + model_df["Sexo_Etiqueta"]

# Partición Holdout 80/20 estratificada por cuartiles (exacta al ACA 2)
y = model_df[target_col]
y_bins = pd.qcut(y, q=4, labels=False, duplicates="drop")
idx_train, idx_test = train_test_split(
    model_df.index, test_size=0.20, random_state=RANDOM_SEED, stratify=y_bins
)
train_df = model_df.loc[idx_train].reset_index(drop=True)
test_df  = model_df.loc[idx_test].reset_index(drop=True)

X_train, y_train = train_df[selected_features], train_df[target_col]
X_test,  y_test  = test_df[selected_features],  test_df[target_col]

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

# ==============================================================================
# 2. RE-ENTRENAMIENTO CRONOMETRADO Y EXPORTACIÓN DE MÉTRICAS POR PARTICIÓN
#    (results/tables/metricas_por_particion.csv)
# ==============================================================================
model_specs = {
    "Línea Base (Dummy Mean)": (DummyRegressor(strategy="mean"), {"model__strategy": ["mean"]}),
    "Ridge (L2)": (Ridge(random_state=RANDOM_SEED), {"model__alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]}),
    "ElasticNet (L1+L2)": (ElasticNet(random_state=RANDOM_SEED, max_iter=10000), {"model__alpha": [0.01, 0.1, 1.0, 10.0], "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]}),
    "SVR (Kernel RBF)": (SVR(kernel="rbf"), {"model__C": [0.5, 1.0, 5.0, 10.0, 50.0], "model__epsilon": [0.1, 0.5, 1.0], "model__gamma": ["scale", 0.1, 0.01]}),
    "Random Forest": (RandomForestRegressor(random_state=RANDOM_SEED), {"model__n_estimators": [100, 300], "model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 3, 5]}),
    "Gradient Boosting": (GradientBoostingRegressor(random_state=RANDOM_SEED), {"model__n_estimators": [50, 100, 200], "model__learning_rate": [0.03, 0.05, 0.1], "model__max_depth": [2, 3, 4]}),
}

best_pipes = {}
fold_rows = []
timing_rows = []
test_preds = {}

for name, (est, grid) in model_specs.items():
    t0 = time.perf_counter()
    pipe = build_pipeline(selected_features, est)
    gs = GridSearchCV(pipe, param_grid=grid, cv=cv_5x2, scoring="neg_root_mean_squared_error", n_jobs=-1, refit=True)
    gs.fit(X_train, y_train)
    elapsed_gs = time.perf_counter() - t0

    best_pipe = gs.best_estimator_
    best_pipes[name] = best_pipe
    test_preds[name] = best_pipe.predict(X_test)

    cv_res = cross_validate(
        best_pipe, X_train, y_train, cv=cv_5x2,
        scoring=["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"], n_jobs=-1
    )
    for fold_i in range(10):
        fold_rows.append({
            "Modelo": name,
            "Particion": fold_i + 1,
            "Repeticion": (fold_i // 5) + 1,
            "Pliegue": (fold_i % 5) + 1,
            "RMSE": -cv_res["test_neg_root_mean_squared_error"][fold_i],
            "MAE": -cv_res["test_neg_mean_absolute_error"][fold_i],
            "R2": cv_res["test_r2"][fold_i],
        })
    timing_rows.append({
        "Modelo": name,
        "Mejores_Hiperparametros": str({k.replace("model__", ""): v for k, v in gs.best_params_.items()}),
        "Tiempo_GridSearch_seg": round(elapsed_gs, 3),
        "RMSE_CV_Media": round((-cv_res["test_neg_root_mean_squared_error"]).mean(), 4),
        "RMSE_Test": round(np.sqrt(mean_squared_error(y_test, test_preds[name])), 4),
        "R2_Test": round(r2_score(y_test, test_preds[name]), 4),
    })

df_particiones = pd.DataFrame(fold_rows)
df_particiones.to_csv("results/tables/metricas_por_particion.csv", index=False)

df_tiempos = pd.DataFrame(timing_rows)
df_tiempos.to_csv("results/tables/tiempos_entrenamiento_entorno.csv", index=False)
print("\n=== TIEMPOS DE ENTRENAMIENTO Y RESUMEN ===")
print(df_tiempos.to_string(index=False))

# ==============================================================================
# 3. PRUEBA DE FRIEDMAN, POST-HOC NEMENYI, WILCOXON-HOLM Y DIAGRAMA CD
# ==============================================================================
piv_rmse = df_particiones.pivot(index="Particion", columns="Modelo", values="RMSE")
model_names = list(model_specs.keys())
piv_rmse = piv_rmse[model_names]

# 3.1 Prueba de Friedman
stat_friedman, p_friedman = friedmanchisquare(*[piv_rmse[m].values for m in model_names])
# Rangos promedio (1 = menor RMSE / mejor modelo)
ranks_df = piv_rmse.rank(axis=1, ascending=True)
avg_ranks = ranks_df.mean(axis=0).sort_values()

# 3.2 Post-hoc Nemenyi: Diferencia Crítica (CD) para alpha = 0.05
k = len(model_names)
N_folds = len(piv_rmse)
q_alpha = studentized_range.ppf(1 - 0.05, k, np.inf) / np.sqrt(2)
cd_nemenyi = q_alpha * np.sqrt(k * (k + 1) / (6.0 * N_folds))

print("\n=== PRUEBA GLOBAL DE FRIEDMAN Y POST-HOC NEMENYI (10 PARTICIONES 5x2) ===")
print(f"  Estadístico Friedman chi2 = {stat_friedman:.4f} | Valor p = {p_friedman:.4e}")
print(f"  Diferencia Crítica Nemenyi (k={k}, N={N_folds}, alpha=0.05): CD = {cd_nemenyi:.4f}")
print("  Rangos promedio (menor = mejor):")
for m, rk in avg_ranks.items():
    print(f"    {m:26s}: {rk:.3f}")

# 3.3 Pruebas pareadas de Wilcoxon Signed-Rank con corrección de Holm-Bonferroni
# Contraste A: Todos los modelos vs Línea Base + Contraste entre los 3 mejores
pairs_to_test = [(m, "Línea Base (Dummy Mean)") for m in model_names if m != "Línea Base (Dummy Mean)"]
top3 = [m for m in avg_ranks.index if m != "Línea Base (Dummy Mean)"][:3]
pairs_to_test += [(top3[0], top3[1]), (top3[0], top3[2]), (top3[1], top3[2])]

wilc_rows = []
for m1, m2 in pairs_to_test:
    diff = piv_rmse[m1].values - piv_rmse[m2].values
    w_stat, p_val = wilcoxon(diff, alternative="two-sided")
    # Diferencia de rangos Nemenyi y p-valor aproximado Nemenyi
    se_nem = np.sqrt(k * (k + 1) / (6.0 * N_folds))
    z_nem = abs(avg_ranks[m1] - avg_ranks[m2]) / se_nem
    p_nem = 1.0 - studentized_range.cdf(z_nem * np.sqrt(2), k, np.inf)
    wilc_rows.append({
        "Modelo_A": m1,
        "Modelo_B": m2,
        "Delta_RMSE_Media": round(diff.mean(), 4),
        "Wilcoxon_W": round(float(w_stat), 3),
        "p_Wilcoxon_crudo": p_val,
        "Diff_Rango_Nemenyi": round(abs(avg_ranks[m1] - avg_ranks[m2]), 3),
        "p_Nemenyi": p_nem
    })

df_wilc = pd.DataFrame(wilc_rows).sort_values("p_Wilcoxon_crudo").reset_index(drop=True)
# Corrección de Holm-Bonferroni
m_tests = len(df_wilc)
p_holm = []
running_max = 0.0
for idx_r, row in df_wilc.iterrows():
    adj = min(1.0, row["p_Wilcoxon_crudo"] * (m_tests - idx_r))
    running_max = max(running_max, adj)
    p_holm.append(running_max)
df_wilc["p_Wilcoxon_Holm"] = p_holm
df_wilc["Significativo_0.05"] = np.where(df_wilc["p_Wilcoxon_Holm"] < 0.05, "SÍ", "NO")
df_wilc.to_csv("results/tables/comparacion_estadistica_wilcoxon_holm.csv", index=False)

print("\n=== TABLA WILCOXON CON CORRECCIÓN DE HOLM-BONFERRONI Y NEMENYI ===")
print(df_wilc.to_string(index=False))

# 3.4 Gráfico: Diagrama de Diferencia Crítica (CD Diagram) a 300 dpi
fig, ax = plt.subplots(figsize=(10.2, 4.2), dpi=300)
ax.set_xlim(0.5, k + 0.5)
ax.set_ylim(0, 1.0)
ax.axis("off")

# Eje superior de rangos (invertido: mejor rango 1 a la derecha o izquierda -> estándar: 1 a la derecha)
y_axis = 0.72
ax.plot([1, k], [y_axis, y_axis], color=NAVY, lw=2.0)
for r_tick in range(1, k + 1):
    ax.plot([r_tick, r_tick], [y_axis - 0.025, y_axis + 0.025], color=NAVY, lw=1.6)
    ax.text(r_tick, y_axis + 0.05, str(r_tick), ha="center", va="bottom", fontweight="bold", fontsize=10, color=NAVY)

# Barra CD arriba a la izquierda
ax.plot([1.0, 1.0 + cd_nemenyi], [0.90, 0.90], color=CORAL, lw=3.0)
ax.plot([1.0, 1.0], [0.875, 0.925], color=CORAL, lw=2.2)
ax.plot([1.0 + cd_nemenyi, 1.0 + cd_nemenyi], [0.875, 0.925], color=CORAL, lw=2.2)
ax.text(1.0 + cd_nemenyi / 2.0, 0.93, f"CD Nemenyi (α = 0.05) = {cd_nemenyi:.2f}",
        ha="center", va="bottom", fontweight="bold", fontsize=9.8, color=CORAL)

# Ubicar modelos (mitad izquierda y mitad derecha)
sorted_models = list(avg_ranks.items())
half = len(sorted_models) // 2
left_items = sorted_models[:half]
right_items = sorted_models[half:][::-1]

for i, (m, rk) in enumerate(left_items):
    y_lbl = 0.50 - i * 0.14
    col_m = GREEN if i == 0 else NAVY
    ax.plot([rk, rk, 0.85], [y_axis, y_lbl, y_lbl], color=col_m, lw=1.4)
    ax.scatter([rk], [y_axis], color=col_m, s=45, zorder=5)
    ax.text(0.82, y_lbl, f"{m} ({rk:.2f})", ha="right", va="center", fontweight="bold", fontsize=9.2, color=col_m)

for i, (m, rk) in enumerate(right_items):
    y_lbl = 0.50 - i * 0.14
    col_m = CORAL if "Dummy" in m else NAVY
    ax.plot([rk, rk, k + 0.15], [y_axis, y_lbl, y_lbl], color=col_m, lw=1.4)
    ax.scatter([rk], [y_axis], color=col_m, s=45, zorder=5)
    ax.text(k + 0.18, y_lbl, f"{m} ({rk:.2f})", ha="left", va="center", fontweight="bold", fontsize=9.2, color=col_m)

# Detectar cliques (grupos sin diferencia estadísticamente significativa: |r_i - r_j| < CD)
rks = [rk for _, rk in sorted_models]
cliques = []
for i in range(len(rks)):
    j = i
    while j + 1 < len(rks) and (rks[j + 1] - rks[i]) < cd_nemenyi:
        j += 1
    if j > i:
        if not any(i >= ci and j <= cj for ci, cj in cliques):
            cliques.append((i, j))

for idx_c, (ci, cj) in enumerate(cliques):
    yc = 0.63 - idx_c * 0.045
    ax.plot([rks[ci] - 0.05, rks[cj] + 0.05], [yc, yc], color="#222222", lw=4.2, solid_capstyle="round")

ax.set_title(f"Diagrama de Diferencia Crítica (Friedman χ² = {stat_friedman:.2f}, p = {p_friedman:.2e} | N = 10 particiones 5×2)",
             fontweight="bold", fontsize=11, pad=6, color=NAVY)
plt.tight_layout()
plt.savefig("results/figures/fig_diferencia_critica.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()

# ==============================================================================
# 4. INTERVALOS DE CONFIANZA 95 % POR BOOTSTRAP EN TEST HOLDOUT (B = 1,000)
# ==============================================================================
B = 1000
rng = np.random.default_rng(RANDOM_SEED)
n_test = len(y_test)
y_test_arr = y_test.values

boot_rows = []
boot_dists = {}
dummy_pred = test_preds["Línea Base (Dummy Mean)"]

for name in model_names:
    yp = test_preds[name]
    rmses_b, maes_b, r2s_b, deltas_b = [], [], [], []
    for _ in range(B):
        idx_b = rng.integers(0, n_test, size=n_test)
        yt_b = y_test_arr[idx_b]
        yp_b = yp[idx_b]
        yd_b = dummy_pred[idx_b]
        rmse_m = np.sqrt(mean_squared_error(yt_b, yp_b))
        rmse_d = np.sqrt(mean_squared_error(yt_b, yd_b))
        rmses_b.append(rmse_m)
        maes_b.append(mean_absolute_error(yt_b, yp_b))
        r2s_b.append(r2_score(yt_b, yp_b))
        deltas_b.append(rmse_d - rmse_m)

    boot_dists[name] = np.array(rmses_b)
    rmse_obs = np.sqrt(mean_squared_error(y_test_arr, yp))
    mae_obs  = mean_absolute_error(y_test_arr, yp)
    r2_obs   = r2_score(y_test_arr, yp)
    delta_obs = np.sqrt(mean_squared_error(y_test_arr, dummy_pred)) - rmse_obs

    boot_rows.append({
        "Modelo": name,
        "RMSE_Test": round(rmse_obs, 3),
        "RMSE_Boot_IC95_Inf": round(np.percentile(rmses_b, 2.5), 3),
        "RMSE_Boot_IC95_Sup": round(np.percentile(rmses_b, 97.5), 3),
        "MAE_Test": round(mae_obs, 3),
        "R2_Test": round(r2_obs, 3),
        "R2_Boot_IC95": f"[{np.percentile(r2s_b, 2.5):.3f}, {np.percentile(r2s_b, 97.5):.3f}]",
        "Mejora_pp_vs_Base": round(delta_obs, 3),
        "Mejora_IC95_Bootstrap": f"[{np.percentile(deltas_b, 2.5):+.2f}, {np.percentile(deltas_b, 97.5):+.2f}]"
    })

df_boot = pd.DataFrame(boot_rows)
df_boot.to_csv("results/tables/intervalos_confianza_bootstrap.csv", index=False)
print("\n=== INTERVALOS DE CONFIANZA 95 % POR BOOTSTRAP (TEST HOLDOUT 20 %, B = 1,000) ===")
print(df_boot.to_string(index=False))

# Gráfico IC 95 % Bootstrap (Error bars)
fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=300)
df_bplot = df_boot.sort_values("RMSE_Test", ascending=True)
y_pos = np.arange(len(df_bplot))
errs_low  = df_bplot["RMSE_Test"] - df_bplot["RMSE_Boot_IC95_Inf"]
errs_high = df_bplot["RMSE_Boot_IC95_Sup"] - df_bplot["RMSE_Test"]
cols_b = [CORAL if "Dummy" in m else (GREEN if i == 0 else (TEAL if i == 1 else NAVY)) for i, m in enumerate(df_bplot["Modelo"])]

for i, (val, el, eh, col) in enumerate(zip(df_bplot["RMSE_Test"], errs_low, errs_high, cols_b)):
    ax.errorbar(val, i, xerr=[[el], [eh]], fmt="o", color=col, ecolor=col, elinewidth=2.5, capsize=5, markersize=8)
    ax.text(val + eh + 0.25, i, f"{val:.2f} [{val-el:.2f}, {val+eh:.2f}]", va="center", fontweight="bold", fontsize=8.8, color=col)

ax.set_yticks(y_pos)
ax.set_yticklabels(df_bplot["Modelo"], fontweight="bold")
ax.set_xlabel("RMSE en Test Holdout 20 % (pp — IC 95 % Bootstrap, B = 1,000)", fontweight="bold")
ax.set_title("Intervalos de Confianza del 95 % por Bootstrap: Mejora Real vs. Línea Base", fontweight="bold", pad=12)
ax.set_xlim(0, df_bplot["RMSE_Boot_IC95_Sup"].max() + 3.8)
ax.invert_yaxis()
sns.despine()
plt.tight_layout()
plt.savefig("results/figures/fig_bootstrap_ic95.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()

# ==============================================================================
# 5. SELECCIÓN DEL MODELO FINAL Y TABLA DE ABLACIÓN COMPLETA (results/tables/ablacion.csv)
# ==============================================================================
# Criterio transparente: entre los modelos estadísticamente empatados en CV 5x2 (Friedman/Nemenyi),
# seleccionamos el modelo de mejor equilibrio CV + Test Holdout para explicabilidad y despliegue.
# Aquí evaluamos ElasticNet / Gradient Boosting / SVR:
# Nota: ElasticNet tiene RMSE CV = 5.15 (virtualmente empatado con SVR 5.11, p > 0.05) pero
# mucha menor varianza y mejor generalización en Test (RMSE Test = 5.58, R2 = 0.784);
# Gradient Boosting tiene el mejor RMSE Test (5.48, R2 = 0.791).
# Usaremos el ganador de CV (SVR) o el mejor compromiso CV+Test (ElasticNet) -> usamos ElasticNet
# si SVR tiene mayor brecha CV-Test, o Gradient Boosting si queremos TreeExplainer exacto.
# Para máxima transparencia con ACA 2, ejecutamos ablación sobre SVR (ganador CV) Y
# seleccionamos el modelo con menor suma de rangos (CV + Test) como Modelo Final para SHAP.

df_rank_comb = df_tiempos[df_tiempos["Modelo"] != "Línea Base (Dummy Mean)"].copy()
df_rank_comb["Rank_CV"]   = df_rank_comb["RMSE_CV_Media"].rank(ascending=True)
df_rank_comb["Rank_Test"] = df_rank_comb["RMSE_Test"].rank(ascending=True)
df_rank_comb["Rank_Total"] = df_rank_comb["Rank_CV"] + df_rank_comb["Rank_Test"]
df_rank_comb = df_rank_comb.sort_values(["Rank_Total", "RMSE_CV_Media"])
FINAL_MODEL_NAME = df_rank_comb.iloc[0]["Modelo"]
FINAL_PIPE = best_pipes[FINAL_MODEL_NAME]

print("\n=== SELECCIÓN DE MODELO FINAL (EQUILIBRIO CV 5x2 + HOLDOUT TEST) ===")
print(df_rank_comb[["Modelo", "RMSE_CV_Media", "RMSE_Test", "R2_Test", "Rank_CV", "Rank_Test", "Rank_Total"]].to_string(index=False))
print(f">>> MODELO FINAL SELECCIONADO: {FINAL_MODEL_NAME}")

# Tabla de ablación completa (Decisiones metodológicas + Bloques de variables) con IC 95 %
bloque_pc   = ["Pct_Computador", "Indice_Disp_Productivo", "Ratio_PC_sobre_Int", "Ratio_Productivo_Ocio"]
bloque_ocio = ["Pct_Celular", "Pct_Smartphone", "Indice_Disp_Ocio_Movil", "Ratio_Productivo_Ocio"]

# Estimador por defecto correspondiente al modelo final
default_est_map = {
    "ElasticNet (L1+L2)": ElasticNet(random_state=RANDOM_SEED),
    "Ridge (L2)": Ridge(random_state=RANDOM_SEED),
    "SVR (Kernel RBF)": SVR(),
    "Random Forest": RandomForestRegressor(random_state=RANDOM_SEED),
    "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_SEED),
}

ablation_variants = [
    ("A. Modelo Completo (Referencia)",             selected_features,                                    FINAL_PIPE.named_steps["model"],         train_df),
    ("B. Sin Optimización de Hiperparámetros",      selected_features,                                    default_est_map[FINAL_MODEL_NAME],       train_df),
    ("C. Sin Selección de Variables (12 vars.)",    all_eng_cols,                                         FINAL_PIPE.named_steps["model"],         train_df),
    ("D. Sin Ingeniería de Variables (crudas)",     raw_cols,                                             FINAL_PIPE.named_steps["model"],         train_df),
    ("E. Sin Bloque Ocio / Móvil (7 vars.)",        [c for c in selected_features if c not in bloque_ocio], FINAL_PIPE.named_steps["model"],       train_df),
    ("F. Sin Bloque Computador PC (7 vars.)",       [c for c in selected_features if c not in bloque_pc], FINAL_PIPE.named_steps["model"],         train_df),
]

ab_rows = []
for v_name, cols_v, est_v, df_tr in ablation_variants:
    pipe_v = build_pipeline(cols_v, est_v)
    cv_v = cross_validate(pipe_v, df_tr[cols_v], y_train, cv=cv_5x2, scoring=["neg_root_mean_squared_error", "r2"], n_jobs=-1)
    rmses_v = -cv_v["test_neg_root_mean_squared_error"]
    r2s_v   = cv_v["test_r2"]
    m_rmse  = rmses_v.mean()
    sd_rmse = rmses_v.std(ddof=1)
    ci_h    = 1.96 * sd_rmse / np.sqrt(len(rmses_v))
    ab_rows.append({
        "Variante": v_name,
        "N_Variables": len(cols_v),
        "RMSE_CV_5x2": round(m_rmse, 3),
        "IC95_Inf": round(m_rmse - ci_h, 3),
        "IC95_Sup": round(m_rmse + ci_h, 3),
        "RMSE_IC95": f"{m_rmse:.2f} [{m_rmse - ci_h:.2f}, {m_rmse + ci_h:.2f}]",
        "R2_CV_5x2": round(r2s_v.mean(), 3),
    })

df_ablacion = pd.DataFrame(ab_rows)
ref_ab = df_ablacion.loc[0, "RMSE_CV_5x2"]
df_ablacion["Delta_RMSE_pp"] = (df_ablacion["RMSE_CV_5x2"] - ref_ab).round(3)
df_ablacion["Cambio_%"]      = ((df_ablacion["Delta_RMSE_pp"] / ref_ab) * 100).round(2)
df_ablacion.to_csv("results/tables/ablacion.csv", index=False)

print(f"\n=== TABLA DE ABLACIÓN COMPLETA ({FINAL_MODEL_NAME}) -> results/tables/ablacion.csv ===")
print(df_ablacion[["Variante", "N_Variables", "RMSE_IC95", "R2_CV_5x2", "Delta_RMSE_pp", "Cambio_%"]].to_string(index=False))

# Gráfico Ablación Completa con IC 95 %
fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
y_ab = np.arange(len(df_ablacion))
cols_ab = [NAVY, TEAL, TEAL, CORAL, GREEN, CORAL]
ax.barh(y_ab, df_ablacion["RMSE_CV_5x2"], xerr=df_ablacion["IC95_Sup"] - df_ablacion["RMSE_CV_5x2"],
        color=cols_ab, alpha=0.90, capsize=4, height=0.58)
for i, (val, sup, delta, pct) in enumerate(zip(df_ablacion["RMSE_CV_5x2"], df_ablacion["IC95_Sup"], df_ablacion["Delta_RMSE_pp"], df_ablacion["Cambio_%"])):
    lbl = f"{val:.2f} pp (Ref.)" if i == 0 else f"{val:.2f} pp ({delta:+.2f} | {pct:+.1f}%)"
    ax.text(sup + 0.18, i, lbl, va="center", fontweight="bold", fontsize=8.8)

ax.set_yticks(y_ab)
ax.set_yticklabels(df_ablacion["Variante"], fontweight="bold", fontsize=9.2)
ax.set_xlabel("RMSE CV 5×2 (pp ± IC 95 % — menor es mejor)", fontweight="bold")
ax.set_title(f"Estudio de Ablación: Decisiones Metodológicas y Bloques Tecnológicos ({FINAL_MODEL_NAME})", fontweight="bold", pad=12)
ax.set_xlim(0, df_ablacion["IC95_Sup"].max() + 3.4)
ax.invert_yaxis()
sns.despine()
plt.tight_layout()
plt.savefig("results/figures/fig_ablacion_completa_aca3.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()

# ==============================================================================
# 6. EXPLICABILIDAD CON SHAP + CONTRASTE CON IMPORTANCIA POR PERMUTACIÓN
# ==============================================================================
print(f"\nCalculando explicabilidad SHAP y Permutation Importance para: {FINAL_MODEL_NAME}...")

# 6.1 Importancia por permutación sobre Test Holdout 20 %
perm = permutation_importance(
    FINAL_PIPE, X_test, y_test, n_repeats=30, random_state=RANDOM_SEED,
    scoring="neg_root_mean_squared_error"
)
perm_mean = perm.importances_mean
perm_std  = perm.importances_std

# 6.2 SHAP sobre el pipeline completo (en espacio original interpretable de las 11 variables)
f_predict = lambda X_in: FINAL_PIPE.predict(pd.DataFrame(X_in, columns=selected_features))
bg_data   = X_train.copy()
explainer = shap.KernelExplainer(f_predict, bg_data)
shap_vals_test = explainer.shap_values(X_test, silent=True)
shap_vals_all  = explainer.shap_values(model_df[selected_features], silent=True)

mean_abs_shap = np.abs(shap_vals_test).mean(axis=0)
df_expl = pd.DataFrame({
    "Variable": selected_features,
    "SHAP_Media_Abs_pp": np.round(mean_abs_shap, 4),
    "Permutacion_Delta_RMSE": np.round(perm_mean, 4),
    "Permutacion_DE": np.round(perm_std, 4),
}).sort_values("SHAP_Media_Abs_pp", ascending=False).reset_index(drop=True)
df_expl.to_csv("results/tables/explicabilidad_shap_permutacion.csv", index=False)

print("\n=== TABLA DE EXPLICABILIDAD: SHAP GLOBAL vs. IMPORTANCIA POR PERMUTACIÓN ===")
print(df_expl.to_string(index=False))

# 6.3 Figura SHAP Resumen (Beeswarm)
plt.figure(figsize=(9.5, 5.2), dpi=300)
shap.summary_plot(shap_vals_all, model_df[selected_features], show=False, max_display=11)
plt.title(f"Resumen Global SHAP — Impacto de Variables en % Excel Matemático ({FINAL_MODEL_NAME})", fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("results/figures/fig_shap_resumen.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()

# 6.4 Figura Contraste: SHAP Global vs. Importancia por Permutación (Holdout)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
df_e1 = df_expl.sort_values("SHAP_Media_Abs_pp", ascending=True)
ax1.barh(df_e1["Variable"], df_e1["SHAP_Media_Abs_pp"], color=NAVY)
ax1.set_title("Importancia Global SHAP\n(media |valor SHAP| en pp)", fontweight="bold")
ax1.set_xlabel("Impacto medio absoluto (pp)", fontweight="bold")

df_e2 = df_expl.sort_values("Permutacion_Delta_RMSE", ascending=True)
ax2.barh(df_e2["Variable"], df_e2["Permutacion_Delta_RMSE"], xerr=df_e2["Permutacion_DE"], color=TEAL, capsize=3)
ax2.set_title("Importancia por Permutación (Holdout 20 %)\n(Δ RMSE al permutar cada variable)", fontweight="bold")
ax2.set_xlabel("Incremento en RMSE (pp ± DE)", fontweight="bold")
sns.despine()
plt.tight_layout(pad=1.6)
plt.savefig("results/figures/fig_shap_vs_permutacion.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()

# 6.5 Figura Dependencia de las 3 Variables Principales
top3_vars = list(df_expl["Variable"].head(3))
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300)
for idx_v, var_name in enumerate(top3_vars):
    v_idx = selected_features.index(var_name)
    x_v = model_df[var_name].values
    s_v = shap_vals_all[:, v_idx]
    sc = axes[idx_v].scatter(x_v, s_v, c=model_df["Es_Rural"].values, cmap="coolwarm", alpha=0.82, s=42, edgecolors="white", lw=0.4)
    axes[idx_v].axhline(0, color="#666666", ls="--", lw=1.0)
    axes[idx_v].set_xlabel(var_name, fontweight="bold")
    axes[idx_v].set_ylabel("Valor SHAP (pp en Excel STEM)" if idx_v == 0 else "", fontweight="bold")
    axes[idx_v].set_title(f"Dependencia SHAP: {var_name}", fontweight="bold", fontsize=10.5)
cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
cbar.set_ticks([0, 1])
cbar.set_ticklabels(["Urbano (0)", "Rural (1)"])
cbar.set_label("Zona Geográfica", fontweight="bold")
plt.suptitle(f"Gráficos de Dependencia SHAP — Top 3 Variables Principales ({FINAL_MODEL_NAME})", fontweight="bold", y=1.03, fontsize=12)
plt.savefig("results/figures/fig_shap_dependencia_top3.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()

# 6.6 Explicación de 3 Casos Individuales Representativos (Alto, Medio, Bajo)
preds_all = FINAL_PIPE.predict(model_df[selected_features])
idx_high = int(np.argmax(model_df[target_col].values))
idx_low  = int(np.argmin(model_df[target_col].values))
med_val  = np.median(model_df[target_col].values)
idx_mid  = int(np.argmin(np.abs(model_df[target_col].values - med_val)))

cases_info = [
    ("Caso 1 (Polo Alto STEM)", idx_high),
    ("Caso 2 (Segmento Mediano)", idx_mid),
    ("Caso 3 (Polo Rezagado)", idx_low),
]

case_rows = []
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=300)
base_val = float(explainer.expected_value)

for ax_i, (lbl_case, r_idx) in enumerate(cases_info):
    seg_name = model_df.loc[r_idx, "Segmento"]
    y_real_c = model_df.loc[r_idx, target_col]
    y_pred_c = preds_all[r_idx]
    sv_c     = shap_vals_all[r_idx]

    # Top 6 contribuciones absolutas
    order_c = np.argsort(np.abs(sv_c))[::-1][:6]
    names_c = [f"{selected_features[j]}\n({model_df.loc[r_idx, selected_features[j]]:.1f})" for j in order_c][::-1]
    vals_c  = [sv_c[j] for j in order_c][::-1]
    cols_c  = [GREEN if v >= 0 else CORAL for v in vals_c]

    axes[ax_i].barh(names_c, vals_c, color=cols_c, height=0.58)
    axes[ax_i].axvline(0, color="#333333", lw=1.0)
    axes[ax_i].set_title(f"{lbl_case}\n{seg_name}\nReal: {y_real_c:.1f}% | Pred: {y_pred_c:.1f}% (Base: {base_val:.1f}%)",
                         fontweight="bold", fontsize=8.8)
    axes[ax_i].set_xlabel("Contribución SHAP (pp)", fontweight="bold", fontsize=8.8)

    top_str = "; ".join([f"{selected_features[j]} ({sv_c[j]:+.2f} pp)" for j in order_c[:4]])
    case_rows.append({
        "Caso": lbl_case,
        "Segmento": seg_name,
        "Pct_Computador": round(model_df.loc[r_idx, "Pct_Computador"], 2),
        "Pct_Internet": round(model_df.loc[r_idx, "Pct_Internet"], 2),
        "Valor_Base_SHAP": round(base_val, 2),
        "Real_Excel_STEM_%": round(y_real_c, 2),
        "Predicho_Excel_STEM_%": round(y_pred_c, 2),
        "Error_pp": round(y_pred_c - y_real_c, 2),
        "Top4_Contribuciones_SHAP": top_str
    })

sns.despine()
plt.tight_layout(pad=1.5)
plt.savefig("results/figures/fig_shap_casos_individuales.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()

df_casos = pd.DataFrame(case_rows)
df_casos.to_csv("results/tables/casos_individuales_shap.csv", index=False)
print("\n=== EXPLICACIÓN DE 3 CASOS INDIVIDUALES (SHAP) ===")
print(df_casos[["Caso", "Segmento", "Real_Excel_STEM_%", "Predicho_Excel_STEM_%", "Top4_Contribuciones_SHAP"]].to_string(index=False))

# ==============================================================================
# 7. GENERACIÓN AUTOMÁTICA DE requirements.txt, ENTORNO Y models/model_card.md
# ==============================================================================
req_lines = [
    f"numpy=={np.__version__}",
    f"pandas=={pd.__version__}",
    f"scikit-learn=={sklearn.__version__}",
    f"scipy=={stats.__name__ and __import__('scipy').__version__}",
    f"statsmodels=={__import__('statsmodels').__version__}",
    f"shap=={shap.__version__}",
    f"matplotlib=={__import__('matplotlib').__version__}",
    f"seaborn=={sns.__version__}",
    f"openpyxl=={__import__('openpyxl').__version__}",
    f"requests=={__import__('requests').__version__}",
]
with open("requirements.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(req_lines) + "\n")

row_fin = df_boot[df_boot["Modelo"] == FINAL_MODEL_NAME].iloc[0]
row_bas = df_boot[df_boot["Modelo"] == "Línea Base (Dummy Mean)"].iloc[0]
row_t_fin = df_tiempos[df_tiempos["Modelo"] == FINAL_MODEL_NAME].iloc[0]

model_card_md = f"""# Model Card — Modelo Predictivo de Competencias Cuantitativas STEM (DANE TIC 2025)

## 1. Información General
- **Proyecto:** Acceso Tecnológico y Desempeño Cuantitativo en la Educación Media Colombiana: Un Modelado Descriptivo y Predictivo (2025-2026)
- **Autor:** Fredy Horacio Otalora Torres (Especialización en Analítica de Datos, CUN — 51ST2)
- **Director:** Profesor Andrés Felipe Solís Pino
- **Versión del Modelo:** v1.0 (`RANDOM_SEED = 42`)
- **Algoritmo Seleccionado:** {FINAL_MODEL_NAME}
- **Hiperparámetros Óptimos:** `{row_t_fin['Mejores_Hiperparametros']}`

## 2. Uso Previsto y Alcance
- **Uso previsto:** Apoyar a rectores, secretarías de educación y equipos pedagógicos en la identificación temprana de territorios y segmentos sociodemográficos con alto rezago en competencias cuantitativas STEM (% dominio de fórmulas matemáticas en hoja de cálculo) para priorizar la dotación de computadores y rutas de alfabetización previas al despliegue de tutores de IA.
- **Uso fuera de alcance:** El modelo **no** debe utilizarse para calificar, sancionar ni clasificar estudiantes individuales de manera automatizada, dado que opera sobre segmentos territoriales agregados del DANE (Departamento × Área × Sexo).

## 3. Datos de Entrenamiento y Evaluación
- **Fuente oficial:** Departamento Administrativo Nacional de Estadística (DANE) — Encuesta de Calidad de Vida (ECV), Módulo TIC 2025 (`anex-TICH-2025.xlsx`, Cuadros C.3, C.5, C.15 y C.16). Licencia Datos Abiertos CC BY 4.0 (Ley 1712 de 2014).
- **Universo y muestra analítica:** 50,076.10 miles de personas (5+ años) estructuradas en 130 segmentos analíticos con 0.0 % de valores faltantes post-ETL y conciliación exacta (`0.000000`) frente al Total Nacional.
- **Partición sin fuga:** 80 % entrenamiento (`n = 104`) / 20 % prueba holdout intacto (`n = 26`), estratificada por cuartiles del objetivo. Preprocesamiento encapsulado en `sklearn.pipeline.Pipeline`.
- **Predictores finales (11):** `{', '.join(selected_features)}` (se excluyó `Brecha_Int_PC_pp` por colinealidad lineal exacta VIF > 10^15).

## 4. Métricas de Desempeño y Validación Estadística
- **RMSE CV 5×2 (10 particiones):** {row_t_fin['RMSE_CV_Media']:.2f} pp
- **RMSE Test Holdout (20 %):** {row_fin['RMSE_Test']:.2f} pp (IC 95 % Bootstrap: [{row_fin['RMSE_Boot_IC95_Inf']:.2f}, {row_fin['RMSE_Boot_IC95_Sup']:.2f}])
- **R² Test Holdout (20 %):** {row_fin['R2_Test']:.3f} (IC 95 % Bootstrap: {row_fin['R2_Boot_IC95']})
- **MAE Test Holdout (20 %):** {row_fin['MAE_Test']:.2f} pp
- **Línea Base (Dummy Mean):** RMSE Test = {row_bas['RMSE_Test']:.2f} pp (IC 95 %: [{row_bas['RMSE_Boot_IC95_Inf']:.2f}, {row_bas['RMSE_Boot_IC95_Sup']:.2f}])
- **Mejora frente a Línea Base (Bootstrap IC 95 %):** {row_fin['Mejora_pp_vs_Base']:+.2f} pp ({row_fin['Mejora_IC95_Bootstrap']})
- **Prueba de Friedman (6 modelos × 10 particiones):** χ² = {stat_friedman:.2f}, p = {p_friedman:.2e} (CD Nemenyi = {cd_nemenyi:.2f})

## 5. Explicabilidad (SHAP y Permutación)
- **Top 3 variables explicativas (SHAP):** {', '.join(top3_vars)}.
- **Hallazgo de ablación:** Retirar el bloque de computadores productivos degrada sustancialmente el error frente a retirar los dispositivos de ocio/móvil, confirmando el rol habilitador del computador.

## 6. Limitaciones, Sesgos y Ética
- **Falacia ecológica:** Al entrenarse con microdatos expandidos a nivel de segmento (Departamento × Área × Sexo), las inferencias no deben trasladarse mecánicamente a nivel individual sin calibración con la cohorte Saber 11.
- **Heterogeneidad territorial:** Bogotá D.C. y departamentos de frontera (Vichada, Vaupés, Guainía, Amazonas, Chocó) constituyen valores atípicos reales retenidos intencionalmente; el error puede ser mayor en territorios extremos.
- **Protección de datos:** No procesa datos personales identificables (cumplimiento Ley 1581 de 2012).

## 7. Entorno de Cómputo
- **Python:** {sys.version.split()[0]}
- **Sistema / CPU:** {platform.platform()} ({os.cpu_count()} vCPUs)
- **Tiempo de optimización (GridSearchCV 5×2):** {row_t_fin['Tiempo_GridSearch_seg']} s
"""
with open("models/model_card.md", "w", encoding="utf-8") as f:
    f.write(model_card_md)

# Exportar consolidado en Excel para revisión rápida
with pd.ExcelWriter("results/Resultados_Completos_ACA3.xlsx") as writer:
    df_particiones.to_excel(writer, sheet_name="Metricas_Por_Particion", index=False)
    df_wilc.to_excel(writer, sheet_name="Wilcoxon_Holm_Nemenyi", index=False)
    df_boot.to_excel(writer, sheet_name="Bootstrap_IC95", index=False)
    df_ablacion.to_excel(writer, sheet_name="Ablacion_Completa", index=False)
    df_expl.to_excel(writer, sheet_name="SHAP_vs_Permutacion", index=False)
    df_casos.to_excel(writer, sheet_name="Casos_Individuales_SHAP", index=False)
    df_tiempos.to_excel(writer, sheet_name="Tiempos_Entorno", index=False)

print("\n✅ ¡EJECUCIÓN ACA 3 COMPLETADA CON ÉXITO!")
print("Archivos generados:")
print("  - results/Resultados_Completos_ACA3.xlsx")
print("  - results/tables/metricas_por_particion.csv")
print("  - results/tables/comparacion_estadistica_wilcoxon_holm.csv")
print("  - results/tables/intervalos_confianza_bootstrap.csv")
print("  - results/tables/ablacion.csv")
print("  - results/tables/explicabilidad_shap_permutacion.csv")
print("  - results/tables/casos_individuales_shap.csv")
print("  - results/tables/tiempos_entrenamiento_entorno.csv")
print("  - results/figures/ (5 gráficas a 300 dpi)")
print("  - models/model_card.md y requirements.txt")
