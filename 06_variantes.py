# %% [markdown]
# # Etapa 6 · Variantes de la validación cruzada
# 1. **Estratificada** (diapositiva 11): cada pliegue conserva el % de hogares pobres.
# 2. **Agrupada** (diapositiva 12): los hogares de un mismo **conglomerado**
#    (vecinos encuestados juntos) quedan en un solo pliegue.
# 3. **Series de tiempo** (diapositiva 13): solo si hay más de un año de ENAHO.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from utils import (GRIS, NARANJA, SEMILLA, VERDE, cargar_limpio, guardar_figura,
                   guardar_tabla, modelo_logistico, preprocesador, separar_X_y)

df = cargar_limpio()
X, y, grupos = separar_X_y(df)
tasa = y.mean()

# %% 1) Estratificada: % de pobres en cada uno de 10 pliegues
k = 10
normal = [y[v].mean() for _, v in KFold(k, shuffle=True, random_state=SEMILLA).split(X)]
estrat = [y[v].mean() for _, v in StratifiedKFold(k, shuffle=True, random_state=SEMILLA).split(X, y)]
tabla = pd.DataFrame({"pliegue": range(1, k + 1), "kfold_normal": normal, "estratificada": estrat})
guardar_tabla(tabla, "06_estratificada_proporciones")
print(tabla.round(3).to_string(index=False))
print(f"\nRango del % de pobres por pliegue: normal {min(normal):.1%}–{max(normal):.1%}, "
      f"estratificada {min(estrat):.1%}–{max(estrat):.1%}  (total: {tasa:.1%})")

fig, ax = plt.subplots(figsize=(7, 3.6))
x = np.arange(1, k + 1)
ax.axhline(tasa, color="#555", lw=1, ls="--")
ax.text(k + 0.6, tasa, f"total\n{tasa:.0%}", va="center", fontsize=9, color="#555")
ax.plot(x - 0.12, normal, "o", color=GRIS, ms=8, label="k-fold normal")
ax.plot(x + 0.12, estrat, "o", color=NARANJA, ms=8, label="Estratificada")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xticks(x)
ax.set_xlim(0.4, k + 1.3)
ax.set_xlabel("Pliegue")
ax.set_ylabel("% de hogares pobres en el pliegue")
ax.set_title("Estratificada: todos los pliegues tienen la misma proporción", loc="left", fontsize=11)
ax.legend(loc="upper left", ncol=2)
guardar_figura(fig, "07_estratificada")

# %% 2) Agrupada por conglomerado
print(f"\n{len(np.unique(grupos))} conglomerados, "
      f"{len(y) / len(np.unique(grupos)):.1f} hogares por conglomerado en promedio")

bosque = Pipeline([("prep", preprocesador()),
                   ("modelo", RandomForestClassifier(n_estimators=300, min_samples_leaf=1,
                                                     random_state=SEMILLA, n_jobs=-1))])
filas = []
for nombre, modelo in [("Regresión logística", modelo_logistico()), ("Bosque aleatorio", bosque)]:
    for r in range(5):
        kf = KFold(5, shuffle=True, random_state=SEMILLA + r)
        normal_ = -cross_val_score(modelo, X, y, cv=kf, scoring="neg_brier_score").mean()
        # GroupKFold no baraja: se barajan los grupos cambiando sus etiquetas
        mapa = {g: i for i, g in enumerate(np.random.default_rng(SEMILLA + r).permutation(np.unique(grupos)))}
        g_r = np.array([mapa[g] for g in grupos])
        agrup_ = -cross_val_score(modelo, X, y, cv=GroupKFold(5), groups=g_r,
                                  scoring="neg_brier_score").mean()
        filas.append({"modelo": nombre, "repeticion": r + 1,
                      "kfold_normal": normal_, "agrupada": agrup_})
agr = pd.DataFrame(filas)
guardar_tabla(agr, "07_agrupada_vs_normal")
res = agr.groupby("modelo")[["kfold_normal", "agrupada"]].mean()
res["optimismo_%"] = (res.agrupada / res.kfold_normal - 1) * 100
print(res.round(4).to_string())

fig, ax = plt.subplots(figsize=(7, 3.6))
pos = np.arange(len(res))
ax.bar(pos - 0.18, res.kfold_normal, width=0.34, color=GRIS, label="k-fold normal (vecinos mezclados)")
ax.bar(pos + 0.18, res.agrupada, width=0.34, color=NARANJA, label="Agrupada por conglomerado")
for i, (a, b) in enumerate(zip(res.kfold_normal, res.agrupada)):
    ax.text(i - 0.18, a, f"{a:.4f}", ha="center", va="bottom", fontsize=9)
    ax.text(i + 0.18, b, f"{b:.4f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(pos, res.index)
ax.set_ylim(res.values[:, :2].min() * 0.9, res.values[:, :2].max() * 1.06)
ax.set_ylabel("Error estimado (Brier)")
ax.set_title("Si los vecinos se mezclan, el error sale más bajo de lo real", loc="left", fontsize=11)
ax.legend(loc="upper left", fontsize=9)
ax.grid(axis="x", visible=False)
guardar_figura(fig, "08_agrupada")


# %% 3) Series de tiempo: entrenar con el pasado, validar con el año siguiente
# Se usan los 9 años de ENAHO (2017-2025). Se compara con un k-fold que BARAJA
# los años (mezcla pasado y futuro), que es lo que NO se debe hacer.
todos = cargar_limpio(todos_los_anios=True)
Xt, yt, _ = separar_X_y(todos)
anios = sorted(todos["anio"].unique())
filas = []
for i in range(1, len(anios)):
    ent = todos["anio"].isin(anios[:i]).to_numpy()
    val = (todos["anio"] == anios[i]).to_numpy()
    m = modelo_logistico().fit(Xt[ent], yt[ent])
    filas.append({"entrena_con": f"{anios[0]}–{anios[i - 1]}", "valida_con": int(anios[i]),
                  "hogares_entrenamiento": int(ent.sum()), "hogares_validacion": int(val.sum()),
                  "brier": brier_score_loss(yt[val], m.predict_proba(Xt[val])[:, 1])})
serie = pd.DataFrame(filas)
barajado = -cross_val_score(modelo_logistico(), Xt, yt,
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA),
                            scoring="neg_brier_score").mean()
guardar_tabla(serie, "08_series_de_tiempo")
guardar_tabla(pd.DataFrame({"metodo": ["k-fold barajando años (5 pliegues)"],
                            "brier": [barajado]}), "08b_kfold_barajando_anios")
print(serie.round(4).to_string(index=False))
print(f"\nPromedio validando con el año siguiente: {serie.brier.mean():.4f}")
print(f"k-fold barajando los años (incorrecto):   {barajado:.4f}")

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(serie.valida_con, serie.brier, "o-", color=NARANJA, lw=2, ms=7,
        label="Entrena con el pasado, valida con el año siguiente")
ax.axhline(barajado, color=GRIS, lw=1.5, ls="--",
           label="k-fold barajando años (mezcla pasado y futuro)")
ax.set_xticks(serie.valida_con)
ax.set_xlabel("Año que se usa para validar")
ax.set_ylabel("Error (Brier)")
ax.set_title("Series de tiempo: se predice siempre hacia adelante", loc="left", fontsize=11)
ax.legend(loc="upper left", fontsize=9)
guardar_figura(fig, "08b_series_de_tiempo")
