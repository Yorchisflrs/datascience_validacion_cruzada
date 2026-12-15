# %% [markdown]
# # Etapa 3 · Exploración de los datos
# Antes de validar un modelo hay que conocer los datos:
# cuántos hogares hay, cuántos son pobres y qué variables se relacionan con la pobreza.

# %%
import matplotlib.pyplot as plt
import pandas as pd

import numpy as np

from utils import (ANIO_PRINCIPAL, BINARIAS, GRIS, NARANJA, NUMERICAS, OBJETIVO,
                   VERDE, cargar_limpio, guardar_figura, guardar_tabla)

# %% Contexto: pobreza en Puno 2017-2025 (ponderada con el factor de expansión)
todos = cargar_limpio(todos_los_anios=True)
serie = (todos.groupby("anio")
         .apply(lambda g: pd.Series({
             "hogares_en_muestra": len(g),
             "pobreza_ponderada": np.average(g[OBJETIVO], weights=g["factor07"])}),
             include_groups=False)
         .reset_index())
guardar_tabla(serie, "00_pobreza_puno_por_anio")
print(serie.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.plot(serie.anio, serie.pobreza_ponderada, "o-", color=NARANJA, lw=2, ms=7)
for a, p in zip(serie.anio, serie.pobreza_ponderada):
    ax.annotate(f"{p:.0%}", (a, p), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=9)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylim(0, serie.pobreza_ponderada.max() * 1.25)
ax.set_xticks(serie.anio)
ax.set_xlabel("Año")
ax.set_ylabel("Hogares pobres (%)")
ax.set_title("Puno: porcentaje de hogares pobres, ENAHO 2017–2025", loc="left", fontsize=11)
guardar_figura(fig, "00_pobreza_puno_por_anio")

# %% Desde aquí: el año principal
df = cargar_limpio()
print(f"\nAño principal del análisis: {ANIO_PRINCIPAL}")
n, tasa = len(df), df[OBJETIVO].mean()
print(f"Hogares: {n}  |  pobres: {df[OBJETIVO].sum()} ({tasa:.1%})")
print(f"Conglomerados: {df['conglome'].nunique()}  |  distritos: {df['distrito'].nunique()}")
print(f"Hogares por conglomerado (promedio): {df.groupby('conglome').size().mean():.1f}")

# %% Figura 1: ¿cuántos hogares pobres hay?
conteo = df[OBJETIVO].map({0: "No pobre", 1: "Pobre"}).value_counts()
conteo = conteo.reindex(["No pobre", "Pobre"])
fig, ax = plt.subplots(figsize=(5.5, 3.6))
barras = ax.bar(conteo.index, conteo.values, color=[GRIS, NARANJA], width=0.55)
for b, v in zip(barras, conteo.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / n:.0%})",
            ha="center", va="bottom", fontsize=10)
ax.set_ylabel("Número de hogares")
ax.set_title(f"Hogares de Puno en la muestra ENAHO {ANIO_PRINCIPAL}", loc="left")
ax.set_ylim(0, conteo.max() * 1.25)
ax.grid(axis="x", visible=False)
guardar_figura(fig, "01_pobreza_puno")

# %% Figura 2: tasa de pobreza según características de la vivienda
filas = []
etiquetas = {"electricidad": "Electricidad", "telefono_fijo": "Teléfono fijo",
             "celular": "Celular", "tv_cable": "TV cable", "internet": "Internet",
             "rural": "Zona rural"}
for v in BINARIAS:
    for valor, texto in [(1, "Sí"), (0, "No")]:
        sub = df[df[v] == valor]
        if len(sub) >= 10:
            filas.append({"variable": etiquetas[v], "valor": texto,
                          "hogares": len(sub), "tasa_pobreza": sub[OBJETIVO].mean()})
tabla = pd.DataFrame(filas)
guardar_tabla(tabla, "01_pobreza_por_caracteristica")

piv = tabla.pivot(index="variable", columns="valor", values="tasa_pobreza").dropna()
piv = piv.reindex([etiquetas[v] for v in BINARIAS if etiquetas[v] in piv.index])
fig, ax = plt.subplots(figsize=(7, 3.8))
y = range(len(piv))
ax.barh([i + 0.2 for i in y], piv.get("Sí"), height=0.38, color=VERDE, label="Sí tiene / Sí es")
ax.barh([i - 0.2 for i in y], piv.get("No"), height=0.38, color=GRIS, label="No tiene / No es")
ax.set_yticks(list(y), piv.index)
ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
ax.set_xlabel("Porcentaje de hogares pobres")
ax.set_title("Pobreza según características del hogar", loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
ax.grid(axis="y", visible=False)
guardar_figura(fig, "02_pobreza_por_caracteristica")

# %% Resumen de variables numéricas
print(df[NUMERICAS].describe().round(2).to_string())
