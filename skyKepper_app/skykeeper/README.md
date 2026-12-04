# SkyKeeper

SkyKeeper clasifica montajes de alertas astronómicas de ZTF en cinco categorías
(AGN, supernova, estrella variable, candidato a asteroide y artefacto). La
interfaz permite comparar el montaje original con un mapa Grad-CAM de las
regiones que apoyaron la predicción.

## Arquitectura

| Componente | Función |
| --- | --- |
| `frontend/streamlit_app.py` | Interfaz principal. Recibe los archivos, muestra la bitácora del lote y permite inspeccionar cada resultado. |
| `backend/preprocessing.py` | Valida el PNG y extrae las vistas Science, Reference y Difference. Las centra en una entrada de 63 × 63 × 3. |
| `backend/predictor.py` | Carga y verifica los pesos de ResNet18 una vez por proceso. Clasifica imágenes individuales y lotes en grupos de hasta ocho imágenes. |
| `backend/explanations.py` | Superpone el mapa Grad-CAM sobre el montaje. La red combina las tres vistas, por lo que se muestra el mismo mapa espacial en cada panel. |
| `modelos/resnet18_refinada/` | Contiene los pesos del modelo y su configuración. |
| `apps/classifications/` y `config/` | Interfaz alternativa en Django, con rutas web, API de clasificación y registro de solicitudes en SQLite. Sus plantillas y recursos están en `frontend/`. |

Streamlit y Django reutilizan el backend de inferencia. Las imágenes se procesan
localmente con el modelo guardado.

## Ejecución local

Desde la carpeta que contiene `manage.py` y `requirements.txt`, usa Python 3.14.
Si ya tienes el entorno `.venv-modelo`, actívalo y continúa con la instalación
de dependencias.

En macOS o Linux:

```sh
python3.14 -m venv .venv-modelo
source .venv-modelo/bin/activate
```

En Windows con PowerShell:

```powershell
py -3.14 -m venv .venv-modelo
.\.venv-modelo\Scripts\Activate.ps1
```

Con el entorno activo, instala las dependencias e inicia Streamlit:

```sh
python -m pip install -r requirements.txt
python -m streamlit run frontend/streamlit_app.py
```

Abre [SkyKeeper en el navegador](http://localhost:8501) y pulsa **Probar con el
ejemplo** para verificar que el modelo carga y devuelve una predicción.

Para ejecutar la interfaz de Django, usa el mismo entorno:

```sh
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
```

Abre [SkyKeeper en Django](http://127.0.0.1:8000).

## Estado actual

- **Clasificación en Streamlit.** La interfaz recibe montajes PNG de tres vistas. Admite hasta 50 archivos por lote, 1 MiB por archivo y 8 MiB en total. Un archivo inválido se marca como rechazado y las demás imágenes válidas se procesan.
- **Bitácora y Grad-CAM.** La bitácora muestra el archivo, la clase, la puntuación y el estado de cada elemento del último lote. Al seleccionar una fila, aparece el montaje original junto al mapa o el motivo del rechazo.
- **Almacenamiento.** En Streamlit, los montajes y los resultados se mantienen durante la sesión. Django registra las solicitudes en SQLite y conserva la imagen solo con autorización.
- **Funciones pendientes en Streamlit.** Registro persistente y exportable, monitoreo de uso y evaluación con imágenes etiquetadas.
