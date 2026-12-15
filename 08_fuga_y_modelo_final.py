# %% [markdown]
# # Etapa 8 · Fuga de información y modelo final
# 1. **Fuga de información** (diapositiva 16): toda transformación que aprende de los
#    datos debe ajustarse **solo con los pliegues de entrenamiento**.
#    - Caso A: estandarizar (μ, σ) con todos los datos antes de partir.
#    - Caso B: usar la **tasa de pobreza del distrito** calculada con todos los hogares
#      (incluido el propio hogar que se quiere predecir).
# 2. **Flujo completo** (diapositiva 17): elegido el modelo, se reentrena con
#    **todos** los hogares y se guarda.

# %%
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeClassifier

from utils import (DISTRITO, GRIS, NARANJA, NUMERICAS, OBJETIVO, RESULTADOS,
                   SEMILLA, VERDE, cargar_limpio, guardar_figura, guardar_tabla,
                   modelo_logistico, preprocesador, separar_X_y)

df = cargar_limpio()
X, y, grupos = separar_X_y(df)
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)


def error_cv(modelo, datos):
    return -cross_val_score(modelo, datos, y, groups=grupos, cv=cv,
                            scoring="neg_brier_score").mean()


# %% Caso A: estandarizar antes de partir (μ, σ con todos los datos)
X_mal = X.copy()
X_mal[NUMERICAS] = StandardScaler().fit_transform(X_mal[NUMERICAS].fillna(X_mal[NUMERICAS].median()))
a_mal = error_cv(modelo_logistico(), X_mal)
a_bien = error_cv(modelo_logistico(), X)
print(f"Caso A  ✗ estandarizar fuera: {a_mal:.4f}   ✓ dentro del Pipeline: {a_bien:.4f}")

# %% Caso B: tasa de pobreza del distrito
# ✗ Mal: la tasa se calcula con TODOS los hogares, incluido el que se valida
X_b_mal = X.copy()
X_b_mal["tasa_distrito"] = df.groupby(DISTRITO)[OBJETIVO].transform("mean").to_numpy()


def logistica_con(columnas_extra, transformador_extra):
    prep = preprocesador()
    prep.transformers.append(("extra", transformador_extra, columnas_extra))
    return Pipeline([("prep", prep), ("modelo", LogisticRegression(max_iter=2000))])


b_mal = error_cv(logistica_con(["tasa_distrito"], "passthrough"), X_b_mal)

# ✓ Bien: TargetEncoder dentro del Pipeline → la tasa se aprende solo con el entrenamiento
X_b_bien = X.copy()
X_b_bien[DISTRITO] = df[DISTRITO].astype(str).to_numpy()
def codificador_distrito():
    """TargetEncoder reproducible (la forma de fijar la semilla cambió en scikit-learn 1.9)."""
    import sklearn
    version = tuple(int(v) for v in sklearn.__version__.split(".")[:2])
    if version >= (1, 9):
        return TargetEncoder(cv=KFold(5, shuffle=True, random_state=SEMILLA))
    return TargetEncoder(shuffle=True, random_state=SEMILLA)


b_bien = error_cv(logistica_con([DISTRITO], codificador_distrito()), X_b_bien)
print(f"Caso B  ✗ tasa del distrito con todos: {b_mal:.4f}   ✓ dentro del Pipeline: {b_bien:.4f}")

fuga = pd.DataFrame({
    "caso": ["A: estandarizar (μ, σ)", "B: tasa de pobreza del distrito"],
    "con_fuga": [a_mal, b_mal], "sin_fuga": [a_bien, b_bien]})
fuga["error_subestimado_%"] = (1 - fuga.con_fuga / fuga.sin_fuga) * 100
guardar_tabla(fuga, "12_fuga_de_informacion")
print(fuga.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(7.5, 3.6))
pos = np.arange(2)
ax.bar(pos - 0.18, fuga.con_fuga, 0.34, color=GRIS, label="✗ Con fuga (se ajusta con todos los datos)")
ax.bar(pos + 0.18, fuga.sin_fuga, 0.34, color=NARANJA, label="✓ Sin fuga (dentro del Pipeline)")
for i in range(2):
    ax.text(i - 0.18, fuga.con_fuga[i], f"{fuga.con_fuga[i]:.4f}", ha="center", va="bottom", fontsize=9)
    ax.text(i + 0.18, fuga.sin_fuga[i], f"{fuga.sin_fuga[i]:.4f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(pos, fuga.caso)
lo, hi = fuga[["con_fuga", "sin_fuga"]].values.min(), fuga[["con_fuga", "sin_fuga"]].values.max()
ax.set_ylim(lo * 0.85, hi * 1.12)
ax.set_ylabel("Error estimado (Brier)")
ax.set_title("La fuga hace que el error parezca más bajo de lo que es", loc="left", fontsize=11)
ax.legend(loc="upper left", fontsize=9)
ax.grid(axis="x", visible=False)
guardar_figura(fig, "11_fuga_de_informacion")

# %% Modelo final: el ganador de la etapa 7, reentrenado con TODOS los hogares
ganador = (RESULTADOS / "modelo_ganador.txt").read_text(encoding="utf-8").strip()
prof = int((RESULTADOS / "profundidad_arbol.txt").read_text(encoding="utf-8"))
comp = pd.read_csv(RESULTADOS / "10_comparacion_modelos.csv")
fila = comp[comp.modelo == ganador].iloc[0]

if ganador.startswith("Regresión"):
    final = modelo_logistico()
elif ganador.startswith("Árbol"):
    final = Pipeline([("prep", preprocesador()),
                      ("modelo", DecisionTreeClassifier(max_depth=prof, min_samples_leaf=5,
                                                        random_state=SEMILLA))])
else:
    final = Pipeline([("prep", preprocesador()),
                      ("modelo", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                        random_state=SEMILLA, n_jobs=-1))])
final.fit(X, y)
joblib.dump(final, RESULTADOS / "modelo_final.joblib")
print(f"\nModelo final: {ganador}, entrenado con los {len(y)} hogares.")
print(f"Desempeño esperado en hogares nuevos (validación cruzada): "
      f"Brier = {fila.brier_cv:.4f}, AUC = {fila.auc_cv:.3f}")
print("Guardado en resultados/modelo_final.joblib")
