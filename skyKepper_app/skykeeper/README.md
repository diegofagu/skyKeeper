# SkyKeeper

SkyKeeper clasifica montajes astronómicos de ZTF en AGN, SN, VS, asteroid y bogus.
La interfaz de la Entrega 2 está construida con Streamlit y utiliza la ResNet18
ajustada del notebook. Permite clasificar montajes ZTF en lote y consultar
Grad-CAM para el resultado seleccionado. La interfaz anterior en Django sirve
como referencia durante la migración.

## Estado actual

Streamlit acepta hasta 50 montajes simultáneos. La bitácora muestra el archivo,
la clase, la puntuación y el estado de cada fila del último lote. Selecciona
una fila para ver el montaje original con Grad-CAM o el motivo del rechazo. Los resultados de Streamlit son temporales y
el registro exportable, las vistas de monitoreo y la evaluación con imágenes
nuevas se incorporarán en la siguiente fase. Django conserva su registro en
SQLite y su flujo previo de consentimiento.

El [registro de la Entrega 2](docs/entrega_2.md) contiene la arquitectura, las
decisiones de despliegue, las mediciones iniciales y el estado de los requisitos.

## Archivos principales

```text
skykeeper/
├── manage.py
├── requirements.txt
├── iniciar.command
├── config/
├── backend/
│   ├── preprocessing.py     # Extracción de las tres vistas
│   ├── predictor.py         # Carga única, inferencia individual y en lote
│   └── explanations.py      # Superposición de Grad-CAM
├── apps/classifications/
│   ├── inference.py         # Adaptadores local y HTTP
│   ├── services.py          # Coordinación y registro de las solicitudes
│   ├── forms.py            # Validaciones del montaje
│   ├── views.py            # Respuestas HTML y JSON
│   └── test_local_model.py # Pruebas de procesamiento e integración real
├── modelos/resnet18_refinada/
│   ├── modelo.pt
│   └── configuracion.json
├── ejemplos/ZTF19abkexhe.png
└── frontend/
    ├── streamlit_app.py     # Interfaz de la Entrega 2
    ├── templates/
    └── static/
```

Las imágenes de entrenamiento y el notebook se mantienen en el repositorio del
modelo. No es necesario copiarlos completos para utilizar esta aplicación.

## Instalación local

Se utiliza Python 3.14. Las versiones de las dependencias están fijadas en
`requirements.txt`. El entorno anterior `.venv`, creado para la aplicación web,
no se sobrescribe; se crea uno nuevo llamado `.venv-modelo`.

### Streamlit

Desde la carpeta donde está `manage.py`, con el entorno activo:

```sh
python -m pip install -r requirements.txt
python -m streamlit run frontend/streamlit_app.py
```

Abre [SkyKeeper local](http://localhost:8501) y selecciona **Probar con el
ejemplo** para verificar la instalación. La interfaz admite archivos de hasta
1 MiB y 8 MiB acumulados por lote.

### Django

En macOS o Linux, desde la carpeta donde está `manage.py`:

```sh
python3.14 -m venv .venv-modelo
source .venv-modelo/bin/activate
python -m pip install -r requirements.txt
python manage.py migrate
python manage.py check
python manage.py runserver 127.0.0.1:8000
```

En Windows con PowerShell:

```powershell
py -3.14 -m venv .venv-modelo
.\.venv-modelo\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python manage.py migrate
python manage.py check
python manage.py runserver 127.0.0.1:8000
```

Abre <http://127.0.0.1:8000/>. En macOS también puedes ejecutar
`zsh iniciar.command` desde esta carpeta. La primera instalación descarga las
bibliotecas necesarias. No se vuelve a entrenar el modelo ni se descargan pesos
de ImageNet durante una predicción.

El entorno `.venv-modelo` es independiente del entorno de entrenamiento. No
necesita rutas hacia otras carpetas personales y no modifica el `.venv` anterior.

## Entrada admitida

Carga un **montaje PNG con Science, Reference y Difference**, del mismo formato
que los datos del proyecto. El tamaño habitual es 225 × 111 píxeles. Se admiten
las variantes recortadas del formato de entrenamiento, con paneles de entre
43 y 63 píxeles de ancho y entre 48 y 63 de alto. El archivo no debe superar
5 MiB. Una fotografía general del cielo, un JPEG o un panel aislado no son
entradas compatibles con este modelo.

`backend/preprocessing.py` elimina los títulos y márgenes, extrae las vistas en ese orden
y las centra en 63 × 63 píxeles con relleno de ceros. Comprueba que cada panel esté
en escala de grises. Las intensidades se dividen por 255 y la normalización de
ImageNet se aplica dentro de la red, una sola vez. El identificador, la fecha,
el instrumento y la procedencia no se utilizan para predecir.

Puedes probar la carga con `ejemplos/ZTF19abkexhe.png`. Es una imagen del conjunto
original, no un ejemplo nuevo para medir generalización.

## Modelo y categorías

`modelos/resnet18_refinada/modelo.pt` conserva el estado de la red seleccionada.
La configuración registra su huella SHA-256, versión, orden de clases,
procesamiento y resultados históricos. El archivo se verifica al cargarlo y el
modelo queda en memoria una vez por proceso, sin volver a entrenar.

El orden aprendido es `AGN`, `SN`, `VS`, `asteroid`, `bogus`. Para mantener la
compatibilidad con la base de datos de la aplicación, los dos últimos nombres
se muestran como `Asteroids` y `Bogus`. Esta traducción no cambia el orden de las
salidas ni sus puntuaciones.

Los valores de referencia del notebook son macro-F1 de validación 0,8398 y de
prueba 0,7972, con exactitud de prueba 0,7956. Son resultados históricos de la
muestra original con etiquetas automáticas. No deben interpretarse como una
confirmación física de los objetos ni como evaluación con imágenes nuevas.

## Conservación y consulta

Las solicitudes se guardan en `db.sqlite3`. Solo se conserva la imagen en `media/`
y sus metadatos si el usuario marca la autorización. El resultado técnico se
registra en ambos casos. Una solicitud solo puede consultarse desde la sesión
que la creó. Si esa sesión se pierde, actualmente no hay una vista de recuperación.

La aplicación valida el archivo, protege los formularios con CSRF y controla los
errores de carga del modelo. La configuración actual es local; antes de publicar
hay que definir la clave del servidor, desactivar DEBUG, configurar dominios,
HTTPS y almacenamiento, y completar las funciones de monitoreo.

## Opciones de configuración

| Variable | Uso |
| --- | --- |
| `SKYKEEPER_MODEL_BACKEND` | `local` por defecto; `http` conserva la integración con un servicio separado. |
| `SKYKEEPER_MODEL_DIR` | Carpeta del modelo. Por defecto se resuelve desde `manage.py`, sin rutas personales. |
| `SKYKEEPER_MODEL_URL` | Dirección del servicio externo, solo con backend `http`. |
| `SKYKEEPER_MODEL_TOKEN` | Token opcional del servicio HTTP. |
| `DJANGO_SECRET_KEY` | Clave del servidor para un futuro despliegue. |
| `DJANGO_DEBUG` | `1` para desarrollo y `0` al publicar. |

El servicio HTTP recibe `image`, `request_id` y `metadata` y debe devolver el mismo
identificador, `predicted_class`, `model_version` y `scores`. Sus nombres de clase
son los de la aplicación: `AGN`, `SN`, `VS`, `Asteroids` y `Bogus`. Las puntuaciones
deben ser finitas, estar entre 0 y 1 y sumar 1 con tolerancia de 0,001. Las URL
externas requieren HTTPS; HTTP solo se admite para localhost.

## Pruebas

Con el entorno activo:

```sh
python manage.py check
python manage.py makemigrations --check --dry-run
python manage.py test apps.classifications --verbosity 2
```

Las pruebas cubren el formulario, permisos de sesión, consentimiento, errores,
extracción y relleno de los paneles, correspondencia de categorías, carga única y
una solicitud web con el archivo real del modelo. La última compara una imagen
con una puntuación de referencia; comprueba la integración, no una nueva
validación científica.

Las rutas siguen siendo `/`, `/api/solicitudes/`, `/solicitudes/<uuid>/`,
`/api/solicitudes/<uuid>/` y `/solicitudes/<uuid>/imagen/`. Crear una solicitud
responde con HTTP 201; el campo `status` indica si la clasificación terminó,
falló o no estuvo disponible.


### Explicación visual en Django

Al cargar un montaje, puedes autorizar su conservación para consultar **Ver mapa
Grad-CAM** en el resultado. La aplicación muestra el montaje original y el
resaltado de las zonas que apoyaron la clase predicha. El mapa se calcula al
solicitarlo, con la misma versión de ResNet18 que registró la predicción. Se usa
la salida de `layer3`, que conserva una cuadrícula de 4 × 4. El mapa se amplía
para mostrar su posición en el recorte, con esa resolución como límite de
detalle. La red combina las tres vistas y el mismo mapa se superpone sobre cada
una. La aplicación genera el PNG en memoria durante la consulta.
