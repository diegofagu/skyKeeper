# SkyKeeper

SkyKeeper clasifica montajes de alertas astronómicas de ZTF en cinco categorías
(AGN, supernova, estrella variable, candidato a asteroide y artefacto). La
interfaz permite comparar el montaje original con un mapa Grad-CAM de las
regiones que apoyaron la predicción.

## Arquitectura

| Componente | Función |
| --- | --- |
| `frontend/streamlit_app.py` y `frontend/dashboard.py` | Carga de montajes, bitácora, monitoreo de uso y evaluación con etiquetas. |
| `backend/operations.py` | Coordina la inferencia y el registro técnico de cada lote. |
| `backend/monitoring.py` | Guarda las predicciones y errores en SQLite y exporta el registro a CSV. |
| `backend/evaluation.py` | Valida las etiquetas y calcula exactitud, métricas por clase y matriz de confusión. |
| `backend/preprocessing.py` | Valida el PNG y extrae las vistas Science, Reference y Difference. Las centra en una entrada de 63 × 63 × 3. |
| `backend/predictor.py` | Carga y verifica los pesos de ResNet18 una vez por proceso. Clasifica imágenes individuales y lotes en grupos de hasta ocho imágenes. |
| `backend/explanations.py` | Superpone el mapa Grad-CAM sobre el montaje. La red combina las tres vistas, por lo que se muestra el mismo mapa espacial en cada panel. |
| `modelos/resnet18_refinada/` | Pesos, configuración y métricas de referencia de la versión del modelo. |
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
- **Bitácora y Grad-CAM.** La bitácora muestra el archivo, la clase, la puntuación y el estado de cada elemento del último lote. Los menús del encabezado permiten filtrar y ordenar en español. Las puntuaciones se muestran siempre como porcentajes y los menús de Puntuación, Clase y Estado ofrecen estadísticas. Selecciona una fila para ver el montaje con Grad-CAM o el motivo del rechazo.
- **Monitoreo.** En **Uso del sistema** puedes consultar el volumen, los errores, el tiempo por lote, la distribución de clases y una alerta por puntuación media baja. El registro técnico se puede descargar como CSV.
- **Evaluación.** En **Desempeño**, carga los montajes y un CSV UTF-8 con las columnas `archivo,clase_real`. Usa una fila por imagen y las clases `AGN`, `SN`, `VS`, `asteroid` o `bogus`. La app muestra la exactitud, el F1 por clase y la matriz de confusión junto a la referencia del modelo. El macro-F1 se muestra cuando hay imágenes evaluadas de las cinco clases.
- **Almacenamiento.** Los montajes de Streamlit se mantienen en la sesión. El registro técnico se guarda en `runtime/db.sqlite3` y omite los nombres y el contenido de los archivos. Puedes configurar otra ubicación con `SKYKEEPER_LOG_PATH`. Django conserva su registro separado y guarda la imagen solo con autorización.
