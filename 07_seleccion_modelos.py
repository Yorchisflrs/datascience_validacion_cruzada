# %% [markdown]
# # Etapa 7 · Usar la validación cruzada para elegir el modelo
# 1. **Error y complejidad** (diapositivas 4 y 14): árbol de decisión con
#    profundidad 1 a 12. El error de entrenamiento baja siempre; el de validación no.
# 2. **Comparación de modelos** con los **mismos pliegues**: logística, árbol, bosque aleatorio.
# 3. **Validación anidada** (diapositiva 15): un ciclo interno elige hiperparámetros
#    y uno externo mide el error de todo el procedimiento.
#
# Desde aquí se usa la validación **estratificada y agrupada por conglomerado**
# (lo aprendido en la etapa 6).

# %%
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from utils import (GRIS, NARANJA, RESULTADOS, SEMILLA, VERDE, cargar_limpio,
                   guardar_figura, guardar_tabla, modelo_logistico, preprocesador,
                   separar_X_y)

df = cargar_limpio()
X, y, grupos = separar_X_y(df)
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)


def arbol(prof):
    return Pipeline([("prep", preprocesador()),
                     ("modelo", DecisionTreeClassifier(max_depth=prof, min_samples_leaf=5,
                                                       random_state=SEMILLA))])


def bosque(**kw):
    return Pipeline([("prep", preprocesador()),
                     ("modelo", RandomForestClassifier(n_estimators=300, random_state=SEMILLA,
                                                       n_jobs=-1, **kw))])


# %% 1) Error de entrenamiento y de validación según la complejidad
filas = []
for prof in range(1, 13):
    r = cross_validate(arbol(prof), X, y, groups=grupos, cv=cv,
                       scoring="neg_brier_score", return_train_score=True)
    filas.append({"profundidad": prof,
                  "error_entrenamiento": -r["train_score"].mean(),
                  "error_validacion": -r["test_score"].mean(),
                  "desv_validacion": r["test_score"].std()})
curva = pd.DataFrame(filas)
guardar_tabla(curva, "09_complejidad_arbol")
mejor_prof = int(curva.loc[curva.error_validacion.idxmin(), "profundidad"])
print(curva.round(4).to_string(index=False))
print(f"\nProfundidad con menor error de validación: {mejor_prof}")

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(curva.profundidad, curva.error_entrenamiento, "o-", color=VERDE, lw=2, ms=6)
ax.plot(curva.profundidad, curva.error_validacion, "o-", color=NARANJA, lw=2, ms=6)
fin = curva.iloc[-1]
ax.text(12.3, fin.error_entrenamiento, "entrenamiento", color=VERDE, va="center", fontweight="bold")
ax.text(12.3, fin.error_validacion, "validación", color=NARANJA, va="center", fontweight="bold")
mv = curva.loc[curva.profundidad == mejor_prof].iloc[0]
ax.scatter([mejor_prof], [mv.error_validacion], s=380, facecolors="none", edgecolors="#333", lw=1.5)
ax.annotate(f"mínimo: profundidad {mejor_prof}", (mejor_prof, mv.error_validacion),
            xytext=(0, -32), textcoords="offset points", ha="center", fontsize=9)
ax.set_xticks(range(1, 13))
ax.set_xlim(0.5, 14.3)
ax.set_xlabel("Profundidad del árbol (complejidad)")
ax.set_ylabel("Error (Brier) — más bajo es mejor")
ax.set_title("El error de entrenamiento engaña; el de validación dice la verdad",
             loc="left", fontsize=11)
guardar_figura(fig, "09_complejidad_arbol")

# %% 2) Comparar tres modelos con los mismos pliegues
candidatos = {
    "Regresión logística": modelo_logistico(),
    f"Árbol (profundidad {mejor_prof})": arbol(mejor_prof),
    "Bosque aleatorio": bosque(min_samples_leaf=5),
}
filas, por_pliegue = [], {}
for nombre, modelo in candidatos.items():
    r = cross_validate(modelo, X, y, groups=grupos, cv=cv,
                       scoring={"brier": "neg_brier_score", "auc": "roc_auc",
                                "bal_acc": "balanced_accuracy"})
    por_pliegue[nombre] = -r["test_brier"]
    filas.append({"modelo": nombre,
                  "brier_cv": -r["test_brier"].mean(), "brier_desv": r["test_brier"].std(),
                  "auc_cv": r["test_auc"].mean(), "exactitud_balanceada": r["test_bal_acc"].mean()})
comp = pd.DataFrame(filas).sort_values("brier_cv")
guardar_tabla(comp, "10_comparacion_modelos")
guardar_tabla(pd.DataFrame(por_pliegue).rename_axis("pliegue").reset_index()
              .assign(pliegue=lambda d: d.pliegue + 1), "10b_comparacion_por_pliegue")
print(comp.round(4).to_string(index=False))
ganador = comp.iloc[0]["modelo"]
print(f"\nGanador (menor error de validación cruzada): {ganador}")

fig, ax = plt.subplots(figsize=(7.5, 3.6))
nombres = list(comp.modelo)
x_texto = max(v.max() for v in por_pliegue.values()) * 1.01
for i, nom in enumerate(nombres):
    vals = por_pliegue[nom]
    ax.scatter(vals, np.full(len(vals), i), color=GRIS, s=30, zorder=2)
    ax.scatter([vals.mean()], [i], color=NARANJA, s=140, marker="D", zorder=3)
    ax.text(x_texto, i, f"promedio {vals.mean():.4f}", va="center", fontsize=9)
ax.set_yticks(range(len(nombres)), nombres)
ax.invert_yaxis()
ax.set_xlabel("Error (Brier) en cada pliegue (puntos) y promedio (rombo)")
ax.set_title("Comparación justa: mismos 5 pliegues para los tres modelos", loc="left", fontsize=11)
ax.set_xlim(ax.get_xlim()[0], x_texto * 1.12)
ax.grid(axis="y", visible=False)
guardar_figura(fig, "10_comparacion_modelos")

# %% 3) Validación anidada (ciclo interno elige, ciclo externo califica)
rejilla = {"modelo__max_depth": [4, 8, None], "modelo__min_samples_leaf": [1, 5, 20]}
externo = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
filas = []
for i, (ent, val) in enumerate(externo.split(X, y, grupos), start=1):
    interno = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA + i)
    busqueda = GridSearchCV(bosque(), rejilla, cv=interno, scoring="neg_brier_score")
    busqueda.fit(X.iloc[ent], y[ent], groups=grupos[ent])
    p = busqueda.predict_proba(X.iloc[val])[:, 1]
    filas.append({"pliegue_externo": i,
                  "mejores_hiperparametros": json.dumps(busqueda.best_params_),
                  "error_interno_del_ganador": -busqueda.best_score_,
                  "error_externo": brier_score_loss(y[val], p)})
    print(f"Pliegue externo {i}: λ* = {busqueda.best_params_} → "
          f"interno {-busqueda.best_score_:.4f}, externo {filas[-1]['error_externo']:.4f}")
anidada = pd.DataFrame(filas)
guardar_tabla(anidada, "11_validacion_anidada")
print(f"\nError que se 'pone a sí mismo' el ganador (interno): {anidada.error_interno_del_ganador.mean():.4f}")
print(f"Error honesto del procedimiento (externo):          {anidada.error_externo.mean():.4f}")

(RESULTADOS / "modelo_ganador.txt").write_text(ganador, encoding="utf-8")
(RESULTADOS / "profundidad_arbol.txt").write_text(str(mejor_prof), encoding="utf-8")
