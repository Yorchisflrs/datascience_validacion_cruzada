# %% [markdown]
# # Etapa 4 · Partición simple (holdout 70/30) y su problema
# Se entrena con el 70 % de los hogares y se valida con el 30 %.
# Se repite con **20 particiones al azar** para ver cuánto cambia el error
# solo por la suerte de quién cae en cada parte (diapositivas 5 y 6).
#
# **Medida de error: puntaje de Brier** = promedio de (probabilidad predicha − realidad)².
# Es el MSE de la guía aplicado a probabilidades: **más bajo es mejor**.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from utils import (GRIS, NARANJA, SEMILLA, cargar_limpio, guardar_figura,
                   guardar_tabla, modelo_logistico, separar_X_y)

df = cargar_limpio()
X, y, _ = separar_X_y(df)
print(f"{len(y)} hogares, {y.mean():.1%} pobres")

# %% 20 particiones 70/30, cada una con una semilla distinta
rng = np.random.default_rng(SEMILLA)
semillas = rng.integers(0, 1_000_000, size=20)
filas = []
for i, s in enumerate(semillas, start=1):
    X_ent, X_val, y_ent, y_val = train_test_split(
        X, y, test_size=0.30, random_state=int(s), stratify=y)
    modelo = modelo_logistico().fit(X_ent, y_ent)
    p = modelo.predict_proba(X_val)[:, 1]
    filas.append({"particion": i,
                  "brier": brier_score_loss(y_val, p),
                  "auc": roc_auc_score(y_val, p)})
holdout = pd.DataFrame(filas)
guardar_tabla(holdout, "02_holdout_20_particiones")

print(holdout.round(4).to_string(index=False))
print(f"\nError (Brier): mínimo {holdout.brier.min():.4f}, "
      f"máximo {holdout.brier.max():.4f}  →  el máximo es "
      f"{holdout.brier.max() / holdout.brier.min():.2f} veces el mínimo")
print(f"AUC: de {holdout.auc.min():.3f} a {holdout.auc.max():.3f}")

# %% Figura: un error distinto por cada partición
fig, ax = plt.subplots(figsize=(7, 5))
orden = holdout.sort_values("particion")
ax.barh(orden["particion"], orden["brier"], color=NARANJA, height=0.7)
i_min, i_max = holdout.brier.idxmin(), holdout.brier.idxmax()
for idx in (i_min, i_max):
    r = holdout.loc[idx]
    ax.text(r.brier, r.particion, f" {r.brier:.3f}", va="center", fontsize=9, color="#333")
ax.axvline(holdout.brier.mean(), color=GRIS, lw=1.5, ls="--")
ax.text(holdout.brier.mean(), 21.2, " promedio", color=GRIS, fontsize=9)
ax.set_yticks(orden["particion"])
ax.invert_yaxis()
ax.set_xlim(holdout.brier.min() * 0.85, holdout.brier.max() * 1.08)
ax.set_xlabel("Error de validación (Brier) — más bajo es mejor")
ax.set_ylabel("Partición 70/30 al azar")
ax.set_title("Mismo modelo, mismos datos: el error cambia según la partición",
             loc="left", fontsize=11)
ax.grid(axis="y", visible=False)
guardar_figura(fig, "03_holdout_variabilidad")
