# Aplicación KMZ Hidrología de Cuencas — despliegue en GitHub

Esta carpeta está lista para subirse como repositorio GitHub y desplegarse como aplicación Streamlit.

## Estructura principal

```text
app.py                         # Entrada principal Streamlit
src/hidro_kmz_core.py          # Núcleo GIS/hidrología
src/hidro_report.py            # Generador de memoria Word
requirements.txt               # Dependencias Python
.streamlit/config.toml         # Configuración visual y subida de archivos
.github/workflows/smoke-test.yml # Prueba automática básica
smoke_test.py                  # Verifica lectura del KMZ demo
```

## Opción A: ejecutar local desde GitHub

```bash
git clone https://github.com/TU_USUARIO/TU_REPO.git
cd TU_REPO
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Opción B: publicar en Streamlit Community Cloud

1. Crea un repositorio nuevo en GitHub.
2. Sube todos los archivos de esta carpeta al repositorio.
3. Entra a `share.streamlit.io`.
4. Selecciona `Create app`.
5. Elige tu repositorio, rama `main` y archivo principal `app.py`.
6. En configuración avanzada selecciona Python 3.12 si está disponible.
7. Despliega la aplicación.

## Nota sobre GitHub Pages

GitHub Pages sirve para sitios estáticos. Esta aplicación es Python/Streamlit, por lo que debe ejecutarse en Streamlit Community Cloud, Render, Hugging Face Spaces, un servidor propio o Docker. GitHub igualmente sirve como repositorio fuente.

## Datos de prueba

Incluye un KMZ de demostración en:

```text
data/Quebrada_Las_Cardas_2_1.kmz
```

Para verificar que el núcleo funciona:

```bash
python smoke_test.py
```

## Versión corregida v1.1

La aplicación ahora inicia aunque el usuario no haya subido un KMZ:

- Si no se carga archivo, se activa por defecto el **KMZ demo de Quebrada Las Cardas**.
- También puede cargar datos hidrológicos demostrativos para verificar que las tablas, gráficos y métodos se ejecutan.
- Los coeficientes demostrativos de DGA-AC y Verni-King son solo para prueba funcional; antes de usar la memoria como diseño deben reemplazarse por parámetros oficiales/regionales o adoptados por especialista.

Para verificar la app dos veces:

```bash
python verify_app_twice.py
```

Resultado esperado:

```text
RUN 1: OK
RUN 2: OK
Verificación completa: la app inicia dos veces sin errores en modo demo.
```
