"""
utils.py
Configuración y funciones comunes del proyecto
"Validación cruzada aplicada a la pobreza de los hogares de Puno (ENAHO)".

Todos los scripts numerados (01_ ... 08_) importan desde aquí.
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------
# 1. Rutas
# ---------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent
DATA_RAW = RAIZ / "data" / "raw"
DATA_PROC = RAIZ / "data" / "processed"
FIGURAS = RAIZ / "figuras"
RESULTADOS = RAIZ / "resultados"
for carpeta in (DATA_PROC, FIGURAS, RESULTADOS):
    carpeta.mkdir(parents=True, exist_ok=True)

ARCHIVO_LIMPIO = DATA_PROC / "hogares_puno.csv"

# ---------------------------------------------------------------
# 2. Semilla: mi código de estudiante, para que todo sea reproducible
# ---------------------------------------------------------------
SEMILLA = 231218

# Año principal del análisis (el más reciente de la ENAHO).
# Los años anteriores (2017-2024) se usan en la validación de series de tiempo.
ANIO_PRINCIPAL = 2025

# ---------------------------------------------------------------
# 3. Variables del modelo
#    (nombres del Módulo 01 y del Módulo 34 - Sumaria de la ENAHO)
# ---------------------------------------------------------------
LLAVES = ["conglome", "vivienda", "hogar"]

# Variables categóricas de la vivienda (Módulo 01)
CATEGORICAS = [
    "p101",   # tipo de vivienda
    "p102",   # material predominante de las paredes
    "p103",   # material predominante de los pisos
    "p103a",  # material predominante de los techos
    "p110",   # procedencia del agua
    "p111a",  # desagüe (servicio higiénico)
    "p113a",  # combustible que más usa para cocinar
]

# Variables numéricas
NUMERICAS = [
    "p104",       # número de habitaciones
    "mieperho",   # miembros del hogar
    "percepho",   # perceptores de ingreso
    "hab_por_persona",  # p104 / mieperho (variable construida)
]

# Variables binarias (0 = no, 1 = sí)
BINARIAS = [
    "electricidad",  # p1121
    "telefono_fijo", # p1141
    "celular",       # p1142
    "tv_cable",      # p1143
    "internet",      # p1144
    "rural",         # a partir de estrato
]

OBJETIVO = "pobre"     # 1 = pobre (extremo o no extremo), 0 = no pobre
GRUPO = "conglome"     # conglomerado: hogares vecinos de la misma muestra
DISTRITO = "distrito"  # ubigeo de 6 dígitos (se usa en la fuga de información)

# ---------------------------------------------------------------
# 4. Colores (los mismos papeles que en las diapositivas)
# ---------------------------------------------------------------
VERDE = "#009A8C"    # entrenamiento
NARANJA = "#C97A10"  # validación
GRIS = "#8A8A8A"     # referencia / contexto
TINTA = "#333333"

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#BBBBBB",
    "axes.labelcolor": TINTA,
    "xtick.color": TINTA,
    "ytick.color": TINTA,
    "axes.grid": True,
    "grid.color": "#EEEEEE",
    "grid.linewidth": 0.8,
    "legend.frameon": False,
})


def guardar_figura(fig, nombre):
    """Guarda la figura en /figuras como PNG y la muestra en Positron."""
    ruta = FIGURAS / f"{nombre}.png"
    fig.savefig(ruta)
    print(f"Figura guardada: {ruta.relative_to(RAIZ)}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def guardar_tabla(df, nombre):
    """Guarda una tabla de resultados en /resultados como CSV."""
    ruta = RESULTADOS / f"{nombre}.csv"
    df.to_csv(ruta, index=False, encoding="utf-8")
    print(f"Tabla guardada: {ruta.relative_to(RAIZ)}")


def cargar_limpio(todos_los_anios=False):
    """
    Lee la base limpia generada por 02_limpieza.py.
    Por defecto devuelve solo el año principal; con todos_los_anios=True, 2017-2025.
    """
    if not ARCHIVO_LIMPIO.exists():
        raise FileNotFoundError(
            "No existe data/processed/hogares_puno.csv. "
            "Ejecuta primero 01_cargar_datos.py y 02_limpieza.py."
        )
    df = pd.read_csv(ARCHIVO_LIMPIO, dtype={DISTRITO: str, GRUPO: str})
    if not todos_los_anios:
        df = df[df["anio"] == ANIO_PRINCIPAL].reset_index(drop=True)
    return df


def separar_X_y(df):
    """Devuelve X (predictores), y (objetivo) y grupos (conglomerados)."""
    X = df[CATEGORICAS + NUMERICAS + BINARIAS].copy()
    for c in CATEGORICAS:
        X[c] = X[c].astype("Int64").astype(str).replace("<NA>", np.nan)
    y = df[OBJETIVO].astype(int).to_numpy()
    grupos = df[GRUPO].astype(str).to_numpy()
    return X, y, grupos


def preprocesador():
    """
    Preprocesamiento dentro de un ColumnTransformer:
    - categóricas: imputar la moda + one-hot
    - numéricas: imputar la mediana + estandarizar
    - binarias: imputar la moda
    Se usa SIEMPRE dentro de un Pipeline, para que se ajuste solo con
    los pliegues de entrenamiento (evita la fuga de información).
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    return ColumnTransformer([
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore",
                                            min_frequency=10)),
         CATEGORICAS),
        ("num", make_pipeline(SimpleImputer(strategy="median"),
                              StandardScaler()),
         NUMERICAS),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARIAS),
    ])


def modelo_logistico(C=1.0):
    """Pipeline: preprocesamiento + regresión logística."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    return Pipeline([
        ("prep", preprocesador()),
        ("modelo", LogisticRegression(C=C, max_iter=2000)),
    ])
