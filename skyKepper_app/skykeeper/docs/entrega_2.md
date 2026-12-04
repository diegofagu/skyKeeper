# SkyKeeper · Registro de la Entrega 2

## 1. Qué se evalúa en la aplicación

El correo pide una aplicación funcional con dos capas de código. El backend
carga el modelo una vez y se encarga de la predicción, los lotes, Grad-CAM,
el registro y las métricas. El frontend recibe los archivos y presenta
los resultados. El correo describe una interfaz en Streamlit y recomienda
Community Cloud. También permite publicar ambas capas en un solo lugar.
La rúbrica evalúa el funcionamiento y los requisitos del sistema sin
especificar un framework.

La rúbrica también conserva problemática, metodología y planificación,
comparación de técnicas, requisitos, selección y elaboración del modelo,
evaluación, propuestas de mejora, código fuente y presentación del informe.
Este registro cubre los cambios de la aplicación para integrarlos después
a esas secciones donde corresponda.

## 2. Decisión de arquitectura

| Candidata | Despliegue | Evaluación para SkyKeeper |
| --- | --- | --- |
| Streamlit y un backend Python dentro del mismo servicio | Render Web Service o Streamlit Community Cloud | Sigue directamente la interfaz descrita en el correo. La carga múltiple y los paneles se pueden resolver con componentes de Streamlit. Requiere adaptar la interfaz actual y medir el consumo del proceso completo. |
| Django y un backend Python dentro del mismo servicio | Render Web Service | Permite reutilizar la interfaz, el registro en SQLite y el aislamiento por sesión. Es la ruta de menor cambio. Si se elige para entregar, queda por confirmar la aceptación de Django como interfaz. |
| Sitio estático más API Django en otro servicio | Render Static Site y Render Web Service | Permite desplegar las capas por separado. Obliga a definir permisos entre dominios y a adaptar las sesiones. La API sigue asumiendo el costo de ejecutar PyTorch. |

La interfaz de entrega se implementará en **Streamlit** y se desplegará
junto con el paquete Python `backend` en un solo servicio. Esta decisión
sigue la arquitectura descrita en el correo y permite reutilizar la
predicción individual, los lotes y Grad-CAM. Django sigue siendo la
interfaz disponible para las pruebas de regresión durante la migración.

El punto de entrada `frontend/streamlit_app.py` ya carga archivos y
presenta predicciones y explicaciones. El registro SQLite se
desacoplará del ORM de Django para que el backend gestione el registro,
su exportación y las métricas. Luego se incorporarán las vistas de uso y
desempeño con etiquetas de referencia. El servicio se configurará para
arrancar Streamlit en el puerto que asigna Render y se volverán a medir
tiempos y memoria con la interfaz final.

Render admite tanto sitios estáticos como servicios web Python. El plan
gratuito ofrece 512 MB de RAM y 0,1 CPU. Puede suspenderse tras 15 minutos
sin tráfico y pierde archivos locales escritos por la aplicación cuando
se reinicia, se redepliega o se suspende. SQLite sirve para la demostración
local y se necesita una exportación del registro para conservar evidencia
en Render. La medición previa del usuario mostró alrededor de 400 MB de
uso. La memoria y los tiempos de la versión refactorizada en Render quedan
pendientes de medir.
[Planes de cómputo de Render](https://render.com/docs/compute-plans),
[servicios web](https://render.com/docs/web-services) y
[servicios gratuitos](https://render.com/docs/free).

## 3. Primera refactorización

```text
Navegador
    ↕
frontend/                     Plantillas y archivos estáticos de Django
    ↕
apps/classifications/         Formularios, rutas, sesión y registro SQLite
    ↕
backend/                      Preparación de imágenes, inferencia y Grad-CAM
    ↕
modelos/resnet18_refinada/      Checkpoint y configuración verificados
```

Se movieron los recursos visuales a `frontend/` y el procesamiento
astronómico a `backend/`. El backend puede importarse sin inicializar
Django. El registro actual queda en el adaptador de Django. El registro
reutilizable y el cálculo de métricas siguen pendientes. La versión del
modelo es `resnet18-refinada-df828e91860c`. La red se carga una vez por
proceso y carpeta, con una sola copia en la memoria del proceso. Se mantiene
un trabajador en el script de Render.

| Función actual | Entrada | Salida |
| --- | --- | --- |
| `get_predictor` | Directorio del checkpoint y su configuración | Instancia compartida del predictor tras verificar el archivo y su configuración |
| `prepare_montage` | Archivo PNG de tres vistas abierto en modo binario | Matriz de intensidades de 63 × 63 × 3 o un error de formato |
| `predict` | Un montaje PNG legible | Clase, cinco puntuaciones y versión del modelo |
| `predict_batch` | Secuencia de montajes PNG legibles | Una predicción por archivo, en el orden recibido. Si un montaje falla la validación, devuelve un error. |
| `predict_uploads` | Lista de archivos en bytes | Una predicción o un mensaje de validación por archivo, en el orden original |
| `grad_cam` | Montaje y clase objetivo | Mapa de apoyo normalizado de 63 × 63, interpolado desde una cuadrícula de 4 × 4. Puede devolver un resultado vacío si la capa carece de activación positiva. |
| `render_grad_cam` | Montaje original y mapa espacial | Montaje PNG con el mapa superpuesto en cada vista |

La inferencia por lotes procesa hasta ocho imágenes por pasada de la red.
Así se evita cargar en un solo tensor todos los montajes de una solicitud.
Streamlit calcula Grad-CAM para el montaje seleccionado. Usa la capa `layer3`
y representa el apoyo espacial a la clase para las tres vistas combinadas.

Pasaron 37 pruebas locales, incluida la comparación de resultados por lote
frente a la inferencia individual y la consulta de Grad-CAM desde la sesión
que creó la solicitud. Django también encontró ambas rutas de los archivos
estáticos tras moverlas. El repositorio y el despliegue público están
pendientes de actualizar.

### Interfaz de Streamlit

La primera versión organiza la carga y el ejemplo del formato en dos
columnas. El resultado muestra la clase en español, la puntuación
principal y el montaje original junto a Grad-CAM. Las demás puntuaciones
están disponibles en un panel desplegable. Se eligió un fondo claro con
acentos azul petróleo. El mapa se identifica con un pie descriptivo.

Cada lote admite hasta 50 archivos, 1 MiB por archivo y 8 MiB en total.
Los montajes y resultados se mantienen en la sesión de Streamlit. La
interfaz actual calcula el mapa para el montaje seleccionado y reutiliza
el mapa más reciente dentro de esa sesión.

Se comprobó con el archivo ZTF19abkexhe que Streamlit y el adaptador de
Django devuelven la misma clase y las cinco puntuaciones exactas. El
mapa PNG de Streamlit coincidió byte a byte con el generado por el
backend. Un lote mixto procesó los dos montajes válidos y mostró un error
para el archivo inválido. También se verificó la carga de 50 archivos y
el rechazo de un lote de 51. Se revisaron visualmente la carga y la
presentación de las imágenes en el navegador local.

### Bitácora y revisión del mapa

La bitácora muestra archivo, clase, puntuación y estado para cada entrada del
último lote. Al seleccionar una fila clasificada aparecen el montaje y
Grad-CAM. Las filas rechazadas muestran el motivo. Los resultados siguen
asociados a su fila, incluso si hay nombres de archivo repetidos. Al enviar
otro lote se selecciona su primera fila válida, o la primera si todas fueron
rechazadas. La bitácora muestra datos de la sesión. La persistencia y la
exportación siguen como requisitos del módulo de monitoreo.

Se probó un lote mixto con dos montajes válidos que tenían el mismo nombre
y un archivo inválido. Se comprobó que cada selección muestra su propio
resultado y que un lote nuevo restablece el detalle. También se revisó
la tabla con el ejemplo de la aplicación en el navegador.

**Caso ZTF26acigcwi.** El montaje de la captura coincide con el archivo
local `ZTF6.png`. La red predijo SN con 91,70 %. El mapa de la capa
`layer3` alcanzó su máximo en la parte superior del recorte, lejos del
punto brillante de Difference. Para examinar ese desplazamiento,
se sustituyeron bloques de 15 × 15 píxeles por la mediana de un anillo
circundante de tres píxeles, calculada por panel y limitada a la imagen.
Las coordenadas de la tabla indican la esquina superior izquierda del
bloque, con origen cero.

| Zona modificada | Coordenadas (x, y) | Vistas modificadas | Puntuación SN |
| --- | --- | --- | ---: |
| Montaje original | — | — | 91,70 % |
| Fuente brillante | (16, 16) | Difference | 93,07 % |
| Zona superior resaltada | (32, 0) | Science, Reference y Difference | 85,40 % |

La modificación de la zona superior en las tres vistas redujo la puntuación.
También se observó una reducción del valor de salida de SN previo a convertirlo
en puntuación al repetir esa intervención con bloques de 11, 15 y 19 píxeles.
El bloque central en Difference no produjo una caída en esas tres pruebas.
Los resultados muestran sensibilidad al contexto en este montaje. La
intervención también altera la textura local, por lo que es insuficiente para
identificar qué característica física utilizó la red o establecer un sesgo
general. El mapa tiene una resolución de 4 × 4 antes de ampliarse y representa
las vistas combinadas. [Referencia de Grad-CAM](https://arxiv.org/abs/1610.02391).

### Opciones visuales

| Opción | Enfoque |
| --- | --- |
| Mesa de observación | Diseño inicial. Fondo claro, acentos azul petróleo y comparación directa del original con el mapa. |
| Bitácora de alertas | Integrada en Mesa de observación. Permite pasar del resumen del lote al montaje, al mapa o al motivo de rechazo. |
| Sala de observación | Fondo azul noche, paneles grises y anotaciones en ámbar. Prioriza el contraste de los recortes y la presentación en pantalla. |

## 4. Medición preliminar del backend

Prueba local en macOS ARM64 con PyTorch 2.15.0 en CPU y un hilo. Se usaron
50 montajes distintos del conjunto de prueba, diez por clase, intercalados.
Para cada tamaño se tomaron las primeras 1, 10 y 50 imágenes de la misma
secuencia. Se hizo una pasada de calentamiento y siete repeticiones por
configuración. Todas las imágenes estaban en memoria. El tiempo incluye
decodificación y preparación del PNG, inferencia y armado de la respuesta
Python. Se excluyeron red, interfaz, SQLite y Grad-CAM. La carga del modelo
se midió aparte una vez y tomó 0,991 s.

| Imágenes por lote | Individual (ms/imagen) | Grupos de hasta 4 (ms/imagen) | Grupos de hasta 8 (ms/imagen) | Total con grupos de hasta 8 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,97 | 4,90 | 5,19 | 5,19 |
| 10 | 4,93 | 4,37 | 4,12 | 41,21 |
| 50 | 5,40 | 4,55 | 4,05 | 202,35 |

En el lote de 50, agrupar de a ocho redujo el tiempo total local de 269,77
a 202,35 ms, aproximadamente un 25 %. Es una comparación preliminar del
núcleo. Queda por repetirla desde la aplicación publicada, con memoria
máxima y tiempos en frío y en caliente. En la prueba pública conviene
informar aparte la latencia de Grad-CAM.

## 5. Requisitos y evidencia

| Atributo | Criterio de verificación | Evidencia y estado |
| --- | --- | --- |
| Usabilidad | Un PNG compatible muestra nombre de la clase y puntuaciones. Un formato incompatible presenta un mensaje accionable. | Verificado localmente en clasificación individual. Pendiente prueba del flujo final publicado. |
| Escalabilidad | Cargar y procesar lotes de 1, 10 y 50 archivos. Registrar tiempo total y tiempo por imagen. | Carga múltiple verificada localmente hasta 50 archivos. Faltan las mediciones desde la interfaz publicada. |
| Explicabilidad | Mostrar original y Grad-CAM. Analizar un acierto, un error y un caso dudoso. | Comparación original y Grad-CAM verificada en Streamlit. Figura de tres casos en `outputs/grad_cam/casos_grad_cam.png` del espacio de trabajo. Faltan las capturas de la interfaz final. |
| Seguridad | Rechazar montajes incompatibles, proteger las solicitudes por sesión y respetar el consentimiento para conservar archivos. | Controles cubiertos en Django. Deben volver a verificarse si cambia la interfaz y al publicar. |
| Confiabilidad | Repetir la predicción individual y en lote con la misma etiqueta y diferencias de puntuación menores a 0,00001. Informar fallos de entrada sin interrumpir el uso de la interfaz. | Paridad comprobada en nueve entradas alternando dos montajes. El lote mixto conservó las predicciones válidas y mostró el error del archivo inválido. |
| Monitoreabilidad | Mostrar volumen, latencia, errores y distribución. Exportar los registros. Calcular exactitud, F1 por clase y matriz de confusión para imágenes con etiquetas de referencia, con una alerta de puntuación media baja. | SQLite registra las solicitudes. Pendientes el panel, la exportación, la alerta y la evaluación con imágenes nuevas. |

La prueba original registra exactitud 0,7956 y macro-F1 0,7972. Para comparar
con imágenes nuevas también se debe recuperar la matriz y el F1 por clase
de la misma versión del modelo. Las alertas candidatas de Fink sirven para
demostrar el flujo y revisar casos. La evaluación del desempeño necesita
etiquetas independientes y debe excluir objetos presentes en cualquiera de
las tres particiones originales.

## 6. Evidencia por completar

| Orden | Actividad | Evidencia para el informe |
| --- | --- | --- |
| 1 | Completar la revisión visual de la interfaz de Streamlit | Diagrama final, contrato de funciones, capturas de carga y resultados |
| 2 | Agregar registro exportable, monitoreo de uso y evaluación con etiquetas | Capturas de ambas vistas, CSV descargado y ejemplo de alerta |
| 3 | Verificar la aplicación publicada | URL, validaciones, consumo máximo de memoria y tabla de tiempos |
| 4 | Evaluar imágenes recientes con etiquetas independientes | Procedencia, tabla comparativa, matriz de confusión e interpretación de errores |
| 5 | Integrar la evidencia al informe | Tabla de requisitos con resultado, análisis de los tres casos y pasos de instalación verificados |

Los plazos de esta secuencia se incorporarán a la planificación de
CRISP-DM con Diego Farías como responsable.
