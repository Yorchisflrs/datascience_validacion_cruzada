# %% [markdown]
# # Etapa 5 · Validación cruzada de k pliegues
# 1. **k = 5 desde cero**: cada pliegue sirve una vez para validar (diapositivas 7 y 8).
# 2. **¿Es más estable que el holdout?** Se repite 20 veces con distinto barajado.
# 3. **Elegir k**: k = 2, 5, 10, 20 y dejar uno fuera (LOOCV, k = n) (diapositivas 9 y 10).

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import (KFold, LeaveOneOut, StratifiedKFold,
                                     cross_val_score)

from utils import (GRIS, NARANJA, RESULTADOS, SEMILLA, VERDE, cargar_limpio,
                   guardar_figura, guardar_tabla, modelo_logistico, separar_X_y)

df = cargar_limpio()
X, y, _ = separar_X_y(df)
n = len(y)

# %% 1) Validación cruzada k = 5 escrita a mano (como en la guía)
k = 5
rng = np.random.default_rng(SEMILLA)
pliegues = np.array_split(rng.permutation(n), k)   # baraja y forma 5 pliegues
errores = []
for i, val in enumerate(pliegues, start=1):
    ent = np.setdiff1d(np.arange(n), val)          # el resto entrena
    modelo = modelo_logistico().fit(X.iloc[ent], y[ent])
    p = modelo.predict_proba(X.iloc[val])[:, 1]
    errores.append(brier_score_loss(y[val], p))
    print(f"Pliegue {i}: entrena con {len(ent)}, valida con {len(val)} → Brier = {errores[-1]:.4f}")
cv5 = np.mean(errores)
print(f"\nCV(5) = promedio de los 5 errores = {cv5:.4f}  (desv. estándar {np.std(errores):.4f})")
guardar_tabla(pd.DataFrame({"pliegue": range(1, k + 1), "brier": errores}),
              "03_cv5_por_pliegue")

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.bar(range(1, k + 1), errores, color=NARANJA, width=0.6)
for i, e in enumerate(errores, start=1):
    ax.text(i, e, f"{e:.3f}", ha="center", va="bottom", fontsize=9)
ax.axhline(cv5, color=VERDE, lw=2)
ax.text(k + 0.55, cv5, f"CV = {cv5:.3f}", color=VERDE, va="center", fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.set_xticks(range(1, k + 1))
ax.set_xlim(0.4, k + 1.9)
ax.set_xlabel("Pliegue que se usó para validar")
ax.set_ylabel("Error (Brier)")
ax.set_title("Validación cruzada k = 5: un error por pliegue y su promedio", loc="left", fontsize=11)
ax.grid(axis="x", visible=False)
guardar_figura(fig, "04_cv5_por_pliegue")

# %% 2) ¿Holdout o validación cruzada? 20 repeticiones de cada uno
holdout = pd.read_csv(RESULTADOS / "02_holdout_20_particiones.csv")
cv_rep = []
for r in range(20):
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA + r)
    cv_rep.append(-cross_val_score(modelo_logistico(), X, y, cv=kf,
                                   scoring="neg_brier_score", n_jobs=-1).mean())
cv_rep = np.array(cv_rep)
estab = pd.DataFrame({
    "metodo": ["Holdout 70/30", "Validación cruzada k=5"],
    "promedio": [holdout.brier.mean(), cv_rep.mean()],
    "desv_estandar": [holdout.brier.std(), cv_rep.std(ddof=1)],
    "minimo": [holdout.brier.min(), cv_rep.min()],
    "maximo": [holdout.brier.max(), cv_rep.max()],
})
guardar_tabla(estab, "04_holdout_vs_cv")
guardar_tabla(pd.DataFrame({"repeticion": range(1, 21), "brier_cv5": cv_rep}),
              "04b_cv5_20_repeticiones")
print(estab.round(4).to_string(index=False))
print(f"\nLa validación cruzada es {estab.desv_estandar[0] / estab.desv_estandar[1]:.1f} "
      "veces más estable (menor desviación estándar).")

fig, ax = plt.subplots(figsize=(7, 3.2))
jit = np.random.default_rng(1).uniform(-0.12, 0.12, 20)
ax.scatter(holdout.brier, 1 + jit, color=GRIS, s=40, label="Holdout 70/30")
ax.scatter(cv_rep, 0 + jit, color=NARANJA, s=40, label="Validación cruzada k = 5")
ax.set_yticks([0, 1], ["Validación\ncruzada k=5", "Holdout\n70/30"])
ax.set_ylim(-0.6, 1.6)
ax.set_xlabel("Error estimado (Brier) en 20 repeticiones")
ax.set_title("La validación cruzada depende mucho menos de la suerte", loc="left", fontsize=11)
ax.grid(axis="y", visible=False)
guardar_figura(fig, "05_holdout_vs_cv")

# %% 3) Elegir k: sesgo, variabilidad y costo
filas = []
for k_ in [2, 5, 10, 20]:
    t0 = time.perf_counter()
    estimaciones = []
    for r in range(10):
        kf = KFold(n_splits=k_, shuffle=True, random_state=SEMILLA + r)
        estimaciones.append(-cross_val_score(modelo_logistico(), X, y, cv=kf,
                                             scoring="neg_brier_score", n_jobs=-1).mean())
    seg = (time.perf_counter() - t0) / 10
    filas.append({"k": str(k_), "ajustes": k_, "error_cv": np.mean(estimaciones),
                  "desv_entre_repeticiones": np.std(estimaciones, ddof=1),
                  "segundos": seg})
    print(f"k = {k_:>3}: error {np.mean(estimaciones):.4f}  ± {np.std(estimaciones, ddof=1):.4f}  ({seg:.1f} s)")

print(f"Dejar uno fuera (k = n = {n}): {n} ajustes, puede tardar un poco...")
t0 = time.perf_counter()
loo = -cross_val_score(modelo_logistico(), X, y, cv=LeaveOneOut(),
                       scoring="neg_brier_score", n_jobs=-1).mean()
seg = time.perf_counter() - t0
filas.append({"k": f"n={n}", "ajustes": n, "error_cv": loo,
              "desv_entre_repeticiones": 0.0, "segundos": seg})
print(f"LOOCV: error {loo:.4f}  ({seg:.1f} s, una sola forma posible de partir)")
tabla_k = pd.DataFrame(filas)
guardar_tabla(tabla_k, "05_eleccion_de_k")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
a1.plot(tabla_k.k, tabla_k.error_cv, "o-", color=NARANJA, lw=2, ms=8)
a1.set_xlabel("k (número de pliegues)")
a1.set_ylabel("Error estimado (Brier)")
a1.set_title("Error estimado según k", loc="left", fontsize=11)
a2.bar(tabla_k.k, tabla_k.segundos, color=GRIS, width=0.55)
for i, s in enumerate(tabla_k.segundos):
    a2.text(i, s, f"{s:.1f} s", ha="center", va="bottom", fontsize=9)
a2.set_xlabel("k (número de pliegues)")
a2.set_ylabel("Tiempo de cómputo (segundos)")
a2.set_title("Costo: k = n entrena el modelo n veces", loc="left", fontsize=11)
a2.grid(axis="x", visible=False)
guardar_figura(fig, "06_eleccion_de_k")
