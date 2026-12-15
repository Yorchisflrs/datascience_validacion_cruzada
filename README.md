# Validación cruzada aplicada a la pobreza de los hogares de Puno (ENAHO 2017–2025)

- **Universidad:** Universidad Nacional del Altiplano – Puno · Facultad de Ingeniería Estadística e Informática (FINESI)
- **Curso:** Ciencia de Datos · 2026-II
- **Docente:** Fred Torres Cruz
- **Estudiante:** Jorge Luis Flores Turpo · Código 231218
- **Tema asignado:** Validación cruzada

---

## 1. Pregunta

> ¿Qué tan bien se puede predecir si un **hogar de Puno es pobre** usando solo las
> **características de su vivienda** (paredes, piso, agua, desagüe, combustible,
> electricidad, celular, internet, número de miembros…)? ¿Y cómo saber si ese
> desempeño es **real** y no un resultado de la suerte?

La segunda parte de la pregunta es la que responde la **validación cruzada**.

No se usan el gasto ni el ingreso como predictores, porque con ellos el INEI *define*
la pobreza: usarlos sería hacer trampa.

## 2. Datos

| Fuente | Módulo | Qué aporta |
|---|---|---|
| ENAHO (INEI), metodología actualizada, anual, 2017–2025 | Módulo 01 (`enaho01-AAAA-100.dta`) | Características de la vivienda y del hogar |
| | Módulo 34 (`sumaria-AAAA.dta`) | Condición de pobreza, miembros del hogar, perceptores, factor de expansión |

- Se filtran los hogares del **departamento de Puno** (ubigeo `21xxxx`), con encuesta completa o incompleta (`result` 1 o 2).
- **Año principal del análisis: 2025** (1 079 hogares, 185 conglomerados, 70 distritos, 30,8 % pobres en la muestra).
- Los años **2017–2024** se usan para la validación de **series de tiempo**.
- Objetivo: `pobre` = 1 si `pobreza` ∈ {1 pobre extremo, 2 pobre no extremo}; 0 si es no pobre.

Los microdatos originales del INEI pesan cerca de 500 MB, por eso no están en el repositorio.
Sí están las bases ya filtradas para Puno, en `data/processed/`:
- `puno_crudo.csv`: Módulo 01 + Sumaria unidos, solo Puno, 2017–2025.
- `hogares_puno.csv`: base limpia con la que se entrenan los modelos.

## 3. Cómo reproducir (Positron)

**Requisitos:** Python 3.10 o superior y Git. Se probó con Python 3.13 y scikit-learn 1.9.

### Inicio rápido

```bash
git clone https://github.com/TU_USUARIO/validacion-cruzada-puno.git
cd validacion-cruzada-puno
pip install -r requirements.txt
python ejecutar_todo.py
```

El repositorio ya trae la base de Puno procesada (`data/processed/`), así que **no hace falta descargar nada**: `ejecutar_todo.py` corre las etapas 3 a 8 en unos 3–4 minutos y regenera las figuras (`figuras/`) y las tablas (`resultados/`).

### Paso a paso en Positron

1. **Abrir la carpeta** del repositorio en Positron (*File → Open Folder*).
2. **Crear un entorno e instalar paquetes** (terminal de Positron):
   ```bash
   python -m venv .venv
   # Windows:  .venv\Scripts\activate      Linux/Mac:  source .venv/bin/activate
   pip install -r requirements.txt
   ```
   Luego elegir ese intérprete en Positron (esquina superior derecha → *.venv*).
3. **Ejecutar**: `python ejecutar_todo.py`, o abrir cada script en orden (`03_` … `08_`) y ejecutarlo **celda por celda** (`# %%`) con *Ctrl + Enter*.

### Desde los microdatos originales del INEI (opcional)

Para rehacer también la carga y la limpieza (etapas 1 y 2):
1. `python 00_descargar_datos.py`. Descarga los módulos 01 y 34 de 2017–2025 a `data/raw/ENAHO/`.
   También pueden descargarse a mano desde <https://proyectos.inei.gob.pe/microdatos/>: ENAHO Metodología actualizada → Condiciones de vida y pobreza → Anual → Módulos 01 y 34, formato STATA. Hay que dejarlos en cualquier subcarpeta de `data/raw/`.
2. `python ejecutar_todo.py`. Al detectar los microdatos, corre las etapas 1 a 8.

La semilla aleatoria es `231218` (mi código de estudiante), así que los resultados salen idénticos en cada ejecución.

## 4. Proceso de ciencia de datos (un script por etapa)

| Etapa | Script | Qué hace | Diapositivas |
|---|---|---|---|
| 0 | `00_descargar_datos.py` | Descarga los módulos 01 y 34 del INEI | — |
| 1 | `01_cargar_datos.py` | Lee los .dta, filtra Puno y une vivienda + sumaria | — |
| 2 | `02_limpieza.py` | Construye el objetivo `pobre` y los predictores | — |
| 3 | `03_exploracion.py` | Pobreza 2017–2025 y por característica del hogar | 2 |
| 4 | `04_holdout.py` | 20 particiones 70/30: el error depende de la suerte | 5–6 |
| 5 | `05_kfold.py` | k-fold desde cero, holdout vs CV, elección de k y LOOCV | 7–10 |
| 6 | `06_variantes.py` | Estratificada, agrupada por conglomerado, series de tiempo | 11–13 |
| 7 | `07_seleccion_modelos.py` | Curva de complejidad, comparación de modelos, validación anidada | 3–4, 14–15 |
| 8 | `08_fuga_y_modelo_final.py` | Fuga de información y modelo final reentrenado con todo | 16–17 |

Todo el preprocesamiento (imputar, one-hot, estandarizar) va **dentro de un `Pipeline`**, para que en cada pliegue se ajuste solo con los datos de entrenamiento.

**Medida de error: puntaje de Brier** = promedio de (probabilidad predicha − realidad)². Es el **MSE de la guía aplicado a probabilidades**. Más bajo es mejor. Como referencia, si se predijera siempre "31 % de probabilidad de ser pobre" para todos los hogares, el Brier sería **0,213**.

## 5. Resultados principales (ENAHO 2025, Puno)

| Pregunta | Resultado | Interpretación |
|---|---|---|
| ¿Una sola partición 70/30 es confiable? | El error va de **0,172 a 0,204** en 20 particiones | Depende de la suerte: un mismo modelo puede parecer bueno o malo. |
| ¿La validación cruzada es más estable? | Desv. estándar **0,0090** (holdout) vs **0,0013** (CV k = 5) | La CV es unas **7 veces más estable**. |
| ¿Qué k elegir? | k = 2: 0,1855 · k = 5: 0,1833 · k = 10: 0,1828 · LOOCV: 0,1828 | k = 2 exagera el error (sesgo). LOOCV da lo mismo que k = 10 pero en este equipo tardó **14,4 s frente a 0,17 s** (unas 80 veces más). **k = 5 o 10** es el equilibrio. |
| ¿Estratificar? | % de pobres por pliegue: **25–36 %** (normal) vs **30,6–31,5 %** (estratificada) | Con la estratificada todos los pliegues son comparables. |
| ¿Agrupar por conglomerado? | El k-fold normal da un error **1,3–1,7 % más bajo** que el agrupado | Los vecinos se parecen: si se mezclan, el modelo "ya conoce" a los vecinos y el error sale optimista. |
| ¿Series de tiempo? | Validar hacia adelante: **0,184** en promedio · barajar años: **0,179** | Mezclar años futuros con pasados subestima el error. |
| ¿Qué tan complejo debe ser el árbol? | Mínimo error de validación en **profundidad 4** (0,190); el de entrenamiento sigue bajando hasta 0,122 | Sobreajuste: después de 4 el árbol memoriza. |
| ¿Qué modelo elegir? | Bosque aleatorio **0,1826** (AUC 0,731) ≈ Logística **0,1826** (AUC 0,730) > Árbol 0,1896 | Empate técnico. El bosque gana por milésimas y es más estable entre pliegues. |
| ¿La búsqueda de hiperparámetros infla el resultado? | Interno 0,1844 vs externo 0,1837 (anidada) | Con una rejilla pequeña el optimismo es mínimo, pero el número honesto es el externo. |
| ¿Fuga de información? | Tasa de pobreza del distrito con todos los datos: **0,1677** vs dentro del Pipeline: **0,1829** | La fuga hace que el error parezca **8 % menor** de lo real. Con la estandarización casi no se nota. |

**Modelo final:** bosque aleatorio reentrenado con los 1 079 hogares (`resultados/modelo_final.joblib`).
Su error esperado en hogares nuevos es Brier ≈ 0,183 (AUC ≈ 0,73): un **14 % menos de error** que asignar a todos la misma probabilidad.

**Conclusión:** las características de la vivienda ayudan a identificar hogares pobres en Puno, pero no bastan para predecirlos con precisión (AUC 0,73). La validación cruzada permitió **medir ese desempeño de forma honesta**: sin depender de una partición con suerte, sin mezclar vecinos ni años y sin fugas de información.

**Limitaciones:** no se usan los factores de expansión en el entrenamiento; algunos códigos de la ENAHO cambian entre años (por ejemplo, el combustible para cocinar en 2025), lo que puede afectar la validación por años.

## 6. Estructura del repositorio

```
validacion-cruzada-puno/
├── README.md                     # este archivo
├── requirements.txt              # paquetes de Python
├── ejecutar_todo.py              # corre todo el análisis en orden
├── utils.py                      # rutas, semilla, variables, Pipeline, colores
├── 00_descargar_datos.py         # etapa 0: descarga ENAHO (opcional)
├── 01_cargar_datos.py            # etapa 1: lectura y unión de módulos
├── 02_limpieza.py                # etapa 2: objetivo y predictores
├── 03_exploracion.py             # etapa 3: análisis descriptivo
├── 04_holdout.py                 # etapa 4: partición simple 70/30
├── 05_kfold.py                   # etapa 5: k-fold, elección de k, LOOCV
├── 06_variantes.py               # etapa 6: estratificada, agrupada, temporal
├── 07_seleccion_modelos.py       # etapa 7: complejidad, comparación, anidada
├── 08_fuga_y_modelo_final.py     # etapa 8: fuga de información, modelo final
├── data/
│   ├── raw/                      # microdatos del INEI (no se suben a GitHub)
│   └── processed/                # bases de Puno ya filtradas (sí se suben)
├── figuras/                      # 13 gráficos PNG generados
├── resultados/                   # tablas CSV y modelo final
└── docs/
    ├── PASOS_GITHUB.md           # cómo subir el proyecto con un commit por etapa
    └── figuras_informe.py        # figuras del informe y de la presentación (opcional)
```

## 7. Fuente de los datos

Instituto Nacional de Estadística e Informática (INEI). *Encuesta Nacional de Hogares sobre Condiciones de Vida y Pobreza (ENAHO), 2017–2025.* Microdatos: <https://proyectos.inei.gob.pe/microdatos/>
