# Cómo subir el proyecto a GitHub con 10 commits (uno por etapa)

Estos pasos se hacen **una sola vez**, en la terminal de Positron, dentro de la carpeta
`validacion-cruzada-puno`. Funcionan igual en PowerShell (Windows) y en Linux/Mac.

## 0. Antes de empezar

1. Crea en GitHub un repositorio **público** llamado `validacion-cruzada-puno`,
   **vacío** (sin README, sin .gitignore, sin licencia).
2. Configura tu nombre y correo (solo la primera vez en tu PC):
   ```bash
   git config --global user.name "Jorge Luis Flores Turpo"
   git config --global user.email "tu_correo_de_github@ejemplo.com"
   ```

## 1. Iniciar el repositorio

```bash
git init
git branch -M main
```

## 2. Los commits, uno por etapa del proceso de ciencia de datos

```bash
# Commit 1 · Estructura del proyecto
git add .gitignore requirements.txt utils.py data/raw/.gitkeep data/processed/.gitkeep figuras/.gitkeep resultados/.gitkeep
git commit -m "1. Estructura del proyecto, dependencias y configuración"

# Commit 2 · Obtención de datos
git add 00_descargar_datos.py 01_cargar_datos.py data/processed/puno_crudo.csv
git commit -m "2. Obtención de datos: descarga ENAHO 2017-2025 y unión Módulo 01 + Sumaria para Puno"

# Commit 3 · Limpieza
git add 02_limpieza.py data/processed/hogares_puno.csv
git commit -m "3. Limpieza: variable objetivo pobre y predictores de la vivienda"

# Commit 4 · Exploración
git add 03_exploracion.py figuras/00_* figuras/01_* figuras/02_* resultados/00_* resultados/01_*
git commit -m "4. Exploración: pobreza en Puno 2017-2025 y por característica del hogar"

# Commit 5 · Partición simple
git add 04_holdout.py figuras/03_* resultados/02_*
git commit -m "5. Holdout 70/30: el error cambia según la partición"

# Commit 6 · Validación cruzada k-fold
git add 05_kfold.py figuras/04_* figuras/05_* figuras/06_* resultados/03_* resultados/04_* resultados/04b_* resultados/05_*
git commit -m "6. Validación cruzada k-fold desde cero, holdout vs CV, elección de k y LOOCV"

# Commit 7 · Variantes
git add 06_variantes.py figuras/07_* figuras/08_* figuras/08b_* resultados/06_* resultados/07_* resultados/08_* resultados/08b_*
git commit -m "7. Variantes: estratificada, agrupada por conglomerado y series de tiempo"

# Commit 8 · Selección de modelos
git add 07_seleccion_modelos.py figuras/09_* figuras/10_* resultados/09_* resultados/10_* resultados/10b_* resultados/11_* resultados/modelo_ganador.txt resultados/profundidad_arbol.txt
git commit -m "8. Selección de modelos: curva de complejidad, comparación y validación anidada"

# Commit 9 · Fuga de información y modelo final
git add 08_fuga_y_modelo_final.py ejecutar_todo.py figuras/11_* resultados/12_*
git commit -m "9. Fuga de información y modelo final reentrenado con todos los hogares"

# Commit 10 · Documentación
git add README.md docs/PASOS_GITHUB.md docs/figuras_informe.py
git commit -m "10. README con instrucciones de reproducción e interpretación de resultados"
```

Revisa que estén los 10:
```bash
git log --oneline
```

## 3. Subir a GitHub

```bash
# Cambia TU_USUARIO por tu usuario de GitHub (cópialo del botón verde "Code" de tu repositorio)
git remote add origin https://github.com/TU_USUARIO/validacion-cruzada-puno.git
git push -u origin main
```

Si te pide usuario y contraseña, usa tu usuario de GitHub y un **token personal**
(GitHub → Settings → Developer settings → Personal access tokens), no tu contraseña.

## 4. Verificar

Abre `https://github.com/TU_USUARIO/validacion-cruzada-puno`: debe verse el README,
y en *Commits* deben aparecer los 10.
