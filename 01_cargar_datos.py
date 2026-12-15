# %% [markdown]
# # Etapa 1 · Cargar los datos de la ENAHO
# Se leen dos módulos de la Encuesta Nacional de Hogares (INEI):
# - **Módulo 01**: características de la vivienda y del hogar (archivo `...-100`)
# - **Módulo 34**: sumaria (pobreza, miembros del hogar, perceptores)
#
# Se filtran los hogares del **departamento de Puno** (ubigeo que empieza en 21)
# y se unen por las llaves `conglome`, `vivienda`, `hogar`.

# %%
import re

import pandas as pd

from utils import DATA_PROC, DATA_RAW, LLAVES

EXTENSIONES = (".csv", ".dta", ".sav")


def leer_archivo(ruta):
    """Lee CSV, STATA o SPSS y pasa los nombres de columna a minúsculas."""
    ext = ruta.suffix.lower()
    if ext == ".csv":
        with open(ruta, encoding="latin-1") as f:
            primera = f.readline()
        sep = ";" if primera.count(";") > primera.count(",") else ","
        df = pd.read_csv(ruta, sep=sep, encoding="latin-1", low_memory=False)
    elif ext == ".dta":
        df = pd.read_stata(ruta, convert_categoricals=False)
    else:  # .sav
        import pyreadstat
        df, _ = pyreadstat.read_sav(ruta)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def anio_de(nombre):
    m = re.search(r"(20\d{2})", nombre)
    return int(m.group(1)) if m else None


def buscar(patron):
    """Busca archivos de datos en data/raw (también dentro de subcarpetas)."""
    return sorted(
        p for p in DATA_RAW.rglob("*")
        if p.suffix.lower() in EXTENSIONES and re.search(patron, p.name.lower())
    )


def normalizar_llaves(df):
    for c in LLAVES:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64").astype(str)
    df["ubigeo"] = (pd.to_numeric(df["ubigeo"], errors="coerce")
                    .astype("Int64").astype(str).str.zfill(6))
    return df


# %% Buscar los archivos descargados del INEI
archivos_100 = buscar(r"enaho01.*-100\.")
archivos_sum = buscar(r"sumaria")
print("Módulo 01 :", [p.name for p in archivos_100])
print("Sumaria   :", [p.name for p in archivos_sum])
if not archivos_100 or not archivos_sum:
    raise FileNotFoundError(
        "Coloca en data/raw los archivos del Módulo 01 (enaho01-AAAA-100) y del "
        "Módulo 34 (sumaria-AAAA). Revisa el README."
    )

# %% Leer, filtrar Puno y unir por año
partes = []
for f100 in archivos_100:
    anio = anio_de(f100.name)
    fsum = next((s for s in archivos_sum if anio_de(s.name) == anio), None)
    if fsum is None:
        print(f"Sin sumaria para {anio}; se omite.")
        continue

    viv = normalizar_llaves(leer_archivo(f100))
    sum_ = normalizar_llaves(leer_archivo(fsum))

    viv = viv[viv["ubigeo"].str.startswith("21")]   # 21 = Puno
    sum_ = sum_[sum_["ubigeo"].str.startswith("21")]

    # Solo encuestas completas o incompletas (result 1 o 2)
    if "result" in viv.columns:
        viv = viv[pd.to_numeric(viv["result"], errors="coerce").isin([1, 2])]

    # Del Módulo 01 solo se guardan las columnas que se usarán
    col_viv = LLAVES + ["ubigeo", "estrato", "p101", "p102", "p103", "p103a", "p104",
                        "p110", "p111a", "p113a", "p1121", "p1141", "p1142", "p1143", "p1144"]
    viv = viv[[c for c in col_viv if c in viv.columns]]

    col_sum = LLAVES + ["mieperho", "percepho", "pobreza", "factor07"]
    col_sum = [c for c in col_sum if c in sum_.columns]
    unido = viv.merge(sum_[col_sum], on=LLAVES, how="inner").assign(anio=anio)
    print(f"{anio}: {len(viv)} viviendas-hogar de Puno, "
          f"{len(sum_)} en sumaria, {len(unido)} unidos")
    partes.append(unido)

datos = pd.concat(partes, ignore_index=True)

# %% Guardar la base cruda de Puno
salida = DATA_PROC / "puno_crudo.csv"
datos.to_csv(salida, index=False)
print(f"\nBase de Puno: {datos.shape[0]} hogares y {datos.shape[1]} columnas")
print(f"Guardada en {salida}")
