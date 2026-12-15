# %% [markdown]
# # Etapa 2 · Limpieza y construcción de variables
# - **Objetivo** `pobre`: 1 si el hogar es pobre (extremo o no extremo), 0 si no.
#   En la sumaria, `pobreza` vale 1 = pobre extremo, 2 = pobre no extremo, 3 = no pobre.
# - **Predictores**: solo características de la vivienda y del hogar.
#   No se usa el gasto ni el ingreso, porque con ellos se *define* la pobreza
#   (usarlos sería hacer trampa).

# %%
import numpy as np
import pandas as pd

from utils import (ARCHIVO_LIMPIO, BINARIAS, CATEGORICAS, DATA_PROC,
                   DISTRITO, GRUPO, NUMERICAS, OBJETIVO)

crudo = pd.read_csv(DATA_PROC / "puno_crudo.csv", low_memory=False,
                    dtype={"ubigeo": str, "conglome": str})
print("Filas leídas:", len(crudo))


def num(serie):
    return pd.to_numeric(serie, errors="coerce")


def binaria(serie):
    """Convierte 1 = sí y 0/2 = no en 1/0 (lo demás queda como faltante)."""
    s = num(serie)
    return s.map({1: 1, 0: 0, 2: 0})


# %% Construir variables
df = pd.DataFrame()
df[GRUPO] = crudo["conglome"].astype(str)
df[DISTRITO] = crudo["ubigeo"].astype(str).str.zfill(6)
df["anio"] = crudo["anio"]
df["factor07"] = num(crudo["factor07"])  # factor de expansión (solo para describir)

for c in CATEGORICAS:
    df[c] = num(crudo[c]) if c in crudo.columns else np.nan

df["p104"] = num(crudo["p104"])
df["mieperho"] = num(crudo["mieperho"])
df["percepho"] = num(crudo["percepho"])
df["hab_por_persona"] = df["p104"] / df["mieperho"].replace(0, np.nan)

mapa_binarias = {"electricidad": "p1121", "telefono_fijo": "p1141",
                 "celular": "p1142", "tv_cable": "p1143", "internet": "p1144"}
for nueva, original in mapa_binarias.items():
    df[nueva] = binaria(crudo[original]) if original in crudo.columns else np.nan

# Estrato 1 a 5 = urbano; 6 a 8 = rural
df["rural"] = (num(crudo["estrato"]) >= 6).astype(int)

df[OBJETIVO] = num(crudo["pobreza"]).isin([1, 2]).astype(int)
df = df[num(crudo["pobreza"]).notna().to_numpy()]

# %% Revisar faltantes (se imputan después, dentro del Pipeline)
faltantes = df[CATEGORICAS + NUMERICAS + BINARIAS].isna().mean().mul(100).round(1)
print("\n% de faltantes por variable:")
print(faltantes[faltantes > 0].to_string() if (faltantes > 0).any() else "ninguno")

# %% Guardar
df.to_csv(ARCHIVO_LIMPIO, index=False)
print(f"\nBase limpia: {len(df)} hogares de Puno en {df['anio'].nunique()} años")
print(df.groupby("anio").agg(hogares=(OBJETIVO, "size"),
                             pobres=(OBJETIVO, "mean")).round(3).to_string())
print(f"Guardada en {ARCHIVO_LIMPIO}")
