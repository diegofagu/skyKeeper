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

Con el entorno activo, se deben instalar las dependencias e inicia Streamlit:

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

## Link de la aplicacion desplegada

https://skykeeper.onrender.com

## Pruebas con montajes ZTF

Descarga y descomprime [el ZIP de montajes ZTF](../../ztf_ultimas50_2026-12-04.zip)
que está en la raíz del repositorio. El lote contiene 50 recortes observados
el 30 de noviembre de 2026 y recopilados el 4 de diciembre mediante ALeRCE y Fink.
`manifiesto.csv` conserva la procedencia y los identificadores de cada alerta.

### Clasificar los 50 montajes

1. Abre **Clasificar** en SkyKeeper.
2. En **Montajes ZTF en PNG**, selecciona los 50 archivos PNG de la carpeta
   `montajes/` extraída del ZIP.
3. Pulsa **Clasificar montajes**. Selecciona una fila de la bitácora para ver
   la predicción y Grad-CAM. Este flujo solo necesita los PNG.

### Probar la vista Desempeño

1. Abre **Desempeño**.
2. En **Montajes ZTF para evaluar**, selecciona los 34 PNG de la carpeta
   `montajes_mpc/`. Esa carpeta reúne las imágenes del lote con una asociación
   catalogada al Minor Planet Center (MPC).
3. En **CSV de etiquetas**, carga `referencias_mpc_provisionales.csv` del mismo
   ZIP. El CSV contiene una fila `archivo,clase_real` por PNG. Conserva los
   nombres originales para que la app pueda emparejarlos.
4. Pulsa **Evaluar lote**. Revisa el resultado por imagen y la matriz de confusión.

Las 34 referencias se codifican como `asteroid` a partir de asociaciones
provisionales de catálogo. La exactitud de este lote mide la coincidencia
con esas asociaciones, y el macro-F1 queda sin calcular porque solo hay una
clase de referencia. Para evaluar las cinco clases, carga un lote etiquetado
que cubra las cinco categorías. La app valida que la lista de nombres del
CSV coincida con la de los PNG seleccionados.

## Estado actual

- **Clasificación en Streamlit.** La interfaz recibe montajes PNG de tres vistas. Admite hasta 50 archivos por lote, 1 MiB por archivo y 8 MiB en total. Un archivo inválido se marca como rechazado y las demás imágenes válidas se procesan.
- **Bitácora y Grad-CAM.** La bitácora muestra el archivo, la clase, la puntuación y el estado de cada elemento del último lote. Los menús del encabezado permiten filtrar y ordenar en español. Las puntuaciones se muestran siempre como porcentajes y los menús de Puntuación, Clase y Estado ofrecen estadísticas. Selecciona una fila para ver el montaje con Grad-CAM o el motivo del rechazo.
- **Monitoreo.** En **Uso del sistema** puedes consultar el volumen, los errores, el tiempo por lote, la distribución de clases y una alerta por puntuación media baja. El registro técnico se puede descargar como CSV.
- **Evaluación.** En **Desempeño**, carga los montajes y un CSV UTF-8 con las columnas `archivo,clase_real`. Usa una fila por imagen y las clases `AGN`, `SN`, `VS`, `asteroid` o `bogus`. La app muestra la exactitud, el F1 por clase y la matriz de confusión junto a la referencia del modelo. El macro-F1 se muestra cuando hay imágenes evaluadas de las cinco clases.
- **Almacenamiento.** Los montajes de Streamlit se mantienen en la sesión. El registro técnico se guarda en `runtime/db.sqlite3` y omite los nombres y el contenido de los archivos. Puedes configurar otra ubicación con `SKYKEEPER_LOG_PATH`. Django conserva su registro separado y guarda la imagen solo con autorización.
