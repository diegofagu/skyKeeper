# Interfaz de SkyKeeper para revisar alertas astronómicas ZTF.

from base64 import b64encode
from html import escape
import logging
import os
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from backend.explanations import render_grad_cam
from backend.monitoring import PredictionLog
from backend.operations import BatchError, run_batch
from frontend.dashboard import percent, show_evaluation, show_usage
from frontend.ledger_view import select_alert
from backend.predictor import MAX_IMAGE_BYTES, get_predictor

APP_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("SKYKEEPER_MODEL_DIR", APP_ROOT / "modelos" / "resnet18_refinada"))
EXAMPLE = APP_ROOT / "ejemplos" / "ZTF19abkexhe.png"
MAX_FILES = 50
MAX_TOTAL_BYTES = 8 * MAX_IMAGE_BYTES
LOG_PATH = Path(os.environ.get("SKYKEEPER_LOG_PATH", APP_ROOT / "runtime" / "db.sqlite3"))
CLASSES = {
    "AGN": ("AGN", "Núcleo galáctico activo"),
    "SN": ("SN", "Supernova"),
    "VS": ("VS", "Estrella variable"),
    "asteroid": ("Asteroid", "Candidato a asteroide"),
    "bogus": ("Bogus", "Artefacto o detección espuria"),
}
logger = logging.getLogger(__name__)


def show_montage(png, caption):
    with Image.open(BytesIO(png)) as image:
        display = image.convert("RGB").resize((image.width * 2, image.height * 2), Image.Resampling.NEAREST)
    # El navegador recibe el PNG en la vista de su sesión, sin una URL de medios.
    buffer = BytesIO()
    display.save(buffer, format="PNG")
    encoded = b64encode(buffer.getvalue()).decode("ascii")
    label = escape(caption)
    st.html(
        f'<figure style="margin:0">'
        f'<img src="data:image/png;base64,{encoded}" alt="{label}" '
        f'style="width:100%;display:block;border-radius:8px">'
        f'<figcaption style="margin-top:.45rem;font-size:.85rem">{label}</figcaption>'
        f'</figure>'
    )


def show_result(records, elapsed_ms):
    rows = []
    for index, ((name, _), result) in enumerate(records):
        rejected = isinstance(result, str)
        rows.append({
            "index": index,
            "file": name,
            "class": "—" if rejected else CLASSES[result.predicted_class][1],
            "score": None if rejected else result.scores[result.predicted_class],
            "status": "Rechazado" if rejected else "Clasificado",
        })

    st.header("Bitácora de alertas")
    valid, invalid, timing = st.columns(3)
    processed = sum(row["status"] == "Clasificado" for row in rows)
    valid.metric("Clasificados", processed)
    invalid.metric("Rechazados", len(rows) - processed)
    timing.metric("Procesamiento del lote", f"{elapsed_ms:.0f} ms")
    st.caption("Abre el menú de una columna para filtrar u ordenar. Selecciona una fila para revisar la alerta.")
    index = select_alert(rows, st.session_state.batch_revision)
    if index is None:
        return
    (name, png), prediction = records[index]
    if isinstance(prediction, str):
        with st.container(border=True):
            st.subheader("Archivo rechazado")
            st.text(name)
            st.error(prediction)
        return

    code, label = CLASSES[prediction.predicted_class]

    with st.container(border=True):
        st.subheader(f"{code} · {label}")
        st.text(name)
        st.write(f"**{percent(prediction.scores[prediction.predicted_class])}** de puntuación del modelo")
        st.caption("Resultado preliminar para orientar la revisión de la alerta.")

        original, explanation = st.columns(2)
        with original:
            show_montage(png, "Montaje original")
        with explanation:
            # Se calcula solo para el montaje inspeccionado, incluso en lotes grandes.
            key = (index, prediction.model_version)
            if st.session_state.get("grad_cam_key") != key:
                try:
                    predictor = get_predictor(MODEL_DIR)
                    heatmap = predictor.grad_cam(BytesIO(png), prediction.predicted_class)
                    overlay = None if heatmap is None else render_grad_cam(BytesIO(png), heatmap)
                    st.session_state.grad_cam_image = overlay
                    st.session_state.grad_cam_key = key
                except (OSError, RuntimeError, ValueError):
                    logger.exception("No fue posible generar Grad-CAM")
                    st.warning("No se pudo generar el mapa de este montaje. La predicción está disponible.")
            if st.session_state.get("grad_cam_key") == key:
                overlay = st.session_state.grad_cam_image
                if overlay is None:
                    st.info("Grad-CAM no encontró zonas de apoyo en la capa analizada.")
                else:
                    show_montage(overlay, "Grad-CAM · zonas de apoyo resaltadas en naranja")
        st.caption(
            "La red combina Science, Reference y Difference. El mapa se estima en una cuadrícula "
            "de 4 × 4 y se amplía sobre los tres paneles para indicar regiones aproximadas."
        )

        with st.expander("Puntuaciones de las cinco clases"):
            for target, score in sorted(prediction.scores.items(), key=lambda item: -item[1]):
                class_code, class_name = CLASSES[target]
                st.progress(score, text=f"{class_code} · {class_name} — {percent(score)}")
        st.caption(f"Modelo {prediction.model_version}")


def show_classification(log):
    with st.container(border=True):
        upload, guide = st.columns([3, 2], gap="large")
        with upload:
            st.header("Cargar montajes")
            files = st.file_uploader(
                "Montajes ZTF en PNG",
                type=["png"],
                accept_multiple_files=True,
                max_upload_size=MAX_IMAGE_BYTES // (1024 * 1024),
                help="Hasta 50 archivos, 1 MiB por imagen y 8 MiB por lote.",
            )
            classify = st.button("Clasificar montajes", type="primary", disabled=not files)
            st.caption("Los montajes quedan en la sesión. El registro guarda únicamente los datos técnicos de la predicción.")
        with guide:
            st.subheader("Formato de entrada")
            show_montage(EXAMPLE.read_bytes(), "Ejemplo del conjunto original")
            st.caption("Science es la observación, Reference es la vista de referencia y Difference muestra el cambio.")
            example = st.button("Probar con el ejemplo")

    if classify or example:
        st.session_state.batch_revision = st.session_state.get("batch_revision", 0) + 1
        st.session_state.pop("report", None)
        st.session_state.pop("grad_cam_key", None)
        st.session_state.pop("grad_cam_image", None)
        if not example and (len(files) > MAX_FILES or sum(file.size for file in files) > MAX_TOTAL_BYTES):
            st.error("Reduce el lote a un máximo de 50 archivos y 8 MiB en total.")
        else:
            inputs = [(EXAMPLE.name, EXAMPLE.read_bytes())] if example else [
                (file.name, file.getvalue()) for file in files
            ]
            try:
                with st.spinner("Analizando los montajes…"):
                    outcomes, elapsed_ms, recorded = run_batch(
                        MODEL_DIR, log, "ejemplo" if example else "usuario",
                        [payload for _, payload in inputs],
                    )
                st.session_state.report = (list(zip(inputs, outcomes, strict=True)), elapsed_ms)
                if not recorded:
                    st.warning("La clasificación está disponible, pero el registro técnico no se pudo guardar.")
            except BatchError as error:
                logger.exception("No fue posible clasificar el lote")
                st.error(str(error))

    if "report" in st.session_state:
        show_result(*st.session_state.report)


def main():
    st.set_page_config(page_title="SkyKeeper · Alertas ZTF", layout="wide")
    st.title("SkyKeeper")
    st.write("Clasifica recortes de alertas ZTF y revisa qué zonas de la imagen influyeron en el resultado.")
    view = st.radio(
        "Sección", ["Clasificar", "Uso del sistema", "Desempeño"], horizontal=True,
        label_visibility="collapsed",
    )
    log = PredictionLog(LOG_PATH)
    if view == "Clasificar":
        show_classification(log)
    elif view == "Uso del sistema":
        show_usage(log)
    else:
        show_evaluation(MODEL_DIR, log, MAX_FILES, MAX_TOTAL_BYTES)


if __name__ == "__main__":
    main()
