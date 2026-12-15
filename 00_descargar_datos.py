# %% [markdown]
# # Etapa 0 · Descargar los microdatos de la ENAHO (INEI)
# Descarga, para 2017-2025, el **Módulo 01** (vivienda y hogar) y el **Módulo 34**
# (sumaria) en formato STATA desde el portal de microdatos del INEI y los
# descomprime en `data/raw/ENAHO/<año>/`.
#
# Si la descarga automática falla (el portal del INEI a veces cambia o se cae),
# descárgalos a mano desde https://proyectos.inei.gob.pe/microdatos/ :
# Encuesta "ENAHO Metodología ACTUALIZADA" → "Condiciones de vida y pobreza - ENAHO"
# → periodo "Anual" → Módulo 01 y Módulo 34, formato STATA.
# Basta con dejar los archivos `enaho01-AAAA-100.dta` y `sumaria-AAAA.dta`
# en cualquier subcarpeta de `data/raw/`.

# %%
import io
import zipfile
from urllib.request import Request, urlopen

from utils import DATA_RAW

# Código de cada encuesta anual en el portal del INEI
CODIGOS = {2017: 603, 2018: 634, 2019: 687, 2020: 737, 2021: 759,
           2022: 784, 2023: 906, 2024: 966, 2025: 1031}
MODULOS = {"01": "-100.dta", "34": "sumaria-"}
URL = "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/STATA/{codigo}-Modulo{modulo}.zip"

# %%
for anio, codigo in CODIGOS.items():
    destino = DATA_RAW / "ENAHO" / str(anio)
    destino.mkdir(parents=True, exist_ok=True)
    for modulo, patron in MODULOS.items():
        if any(patron in p.name.lower() for p in destino.glob("*.dta")):
            print(f"{anio} módulo {modulo}: ya existe, se omite")
            continue
        url = URL.format(codigo=codigo, modulo=modulo)
        print(f"{anio} módulo {modulo}: descargando {url}")
        pedido = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(pedido, timeout=300) as r:
            contenido = r.read()
        with zipfile.ZipFile(io.BytesIO(contenido)) as z:
            for nombre in z.namelist():
                base = nombre.split("/")[-1]
                es_100 = modulo == "01" and base.lower().endswith("-100.dta")
                es_sum = (modulo == "34" and base.lower().startswith("sumaria-")
                          and base.lower().endswith(".dta") and "12g" not in base.lower())
                if es_100 or es_sum:
                    (destino / base).write_bytes(z.read(nombre))
                    print(f"   guardado {destino.name}/{base}")
print("Listo.")
