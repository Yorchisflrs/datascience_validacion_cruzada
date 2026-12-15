"""
Ejecuta todo el análisis en orden.

Uso:  python ejecutar_todo.py

- Si en data/raw/ están los microdatos de la ENAHO (.dta / .csv), corre las etapas 1 a 8.
- Si no están, pero ya existe data/processed/hogares_puno.csv (viene en el repositorio),
  salta la carga y la limpieza y corre las etapas 3 a 8.
(La etapa 0, descargar datos del INEI, se ejecuta aparte: python 00_descargar_datos.py)
"""
import os
import runpy
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")   # guarda las figuras sin abrir ventanas
warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parent
os.chdir(RAIZ)
sys.path.insert(0, str(RAIZ))

CARGA = ["01_cargar_datos.py", "02_limpieza.py"]
ANALISIS = [
    "03_exploracion.py",
    "04_holdout.py",
    "05_kfold.py",
    "06_variantes.py",
    "07_seleccion_modelos.py",
    "08_fuga_y_modelo_final.py",
]

hay_crudos = any(p.suffix.lower() in (".dta", ".csv", ".sav")
                 for p in (RAIZ / "data" / "raw").rglob("*"))
hay_procesados = (RAIZ / "data" / "processed" / "hogares_puno.csv").exists()

if hay_crudos:
    etapas = CARGA + ANALISIS
    print("Se encontraron microdatos en data/raw: se ejecutan las etapas 1 a 8.")
elif hay_procesados:
    etapas = ANALISIS
    print("No hay microdatos en data/raw; se usa data/processed/hogares_puno.csv "
          "(etapas 3 a 8).")
else:
    sys.exit("No hay datos. Ejecuta primero: python 00_descargar_datos.py  (ver README).")

inicio = time.perf_counter()
for etapa in etapas:
    print("\n" + "=" * 70 + f"\n{etapa}\n" + "=" * 70)
    t0 = time.perf_counter()
    runpy.run_path(etapa, run_name="__main__")
    print(f"[{etapa} terminó en {time.perf_counter() - t0:.0f} s]")
print(f"\nTodo listo en {(time.perf_counter() - inicio) / 60:.1f} minutos.")
print("Figuras en figuras/ y tablas en resultados/.")
