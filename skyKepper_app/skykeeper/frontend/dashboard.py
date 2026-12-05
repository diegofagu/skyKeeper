# Vistas de uso y desempeño de SkyKeeper.

import json
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from backend.evaluation import MAX_LABEL_BYTES, classification_metrics, read_reference_labels
from backend.monitoring import LOOKBACK_SIZE, LOW_SCORE_THRESHOLD, MAX_EXPORT_ROWS, MIN_ALERT_SAMPLE
from backend.operations import BatchError, run_batch
from backend.predictor import MAX_IMAGE_BYTES
from backend.preprocessing import CANONICAL_CLASSES


def percent(score):
    return "—" if score is None else f"{100 * score:.2f}".replace(".", ",") + " %"


def show_usage(log):
    st.header("Uso del sistema")
    st.caption("Registro técnico de esta instalación, sin nombres ni imágenes de las cargas.")
    try:
        summary = log.summary()
        csv_data = log.export_csv() if summary["inputs"] else None
    except (OSError, sqlite3.Error):
        st.error("El registro técnico no está disponible. Revisa la carpeta de almacenamiento.")
        return

    if not summary["inputs"]:
        st.info("Las predicciones aparecerán aquí después de procesar un montaje.")
        return

    predictions, errors, batches, latency = st.columns(4)
    predictions.metric("Predicciones", summary["predictions"])
    errors.metric("Errores o rechazos", summary["errors"])
    batches.metric("Lotes procesados", summary["batches"])
    latency.metric("Tiempo medio por lote", f"{summary['mean_batch_ms']:.0f} ms")
    st.caption("El tiempo del lote incluye la preparación, la predicción y la primera carga del modelo cuando corresponde.")

    st.subheader("Distribución de clases predichas")
    st.bar_chart(
        {"Clase": list(CANONICAL_CLASSES),
         "Predicciones": [summary["classes"].get(label, 0) for label in CANONICAL_CLASSES]},
        x="Clase", y="Predicciones", sort=False,
    )

    score = summary["recent"]["score"]
    samples = summary["recent"]["samples"]
    st.metric(f"Puntuación máxima media · {samples} alertas", percent(score))
    st.caption(
        f"Ventana de hasta {LOOKBACK_SIZE} predicciones de usuario, sin ejemplos ni evaluaciones. "
        f"Umbral de revisión {percent(LOW_SCORE_THRESHOLD)}."
    )
    if samples < MIN_ALERT_SAMPLE:
        st.info(f"La alerta se activa con al menos {MIN_ALERT_SAMPLE} predicciones de usuario.")
    elif score < LOW_SCORE_THRESHOLD:
        st.warning("La puntuación media bajó del umbral. Revisa los montajes y el formato de entrada.")

    st.download_button(
        "Descargar registro CSV", csv_data, file_name="skykeeper_registro.csv", mime="text/csv",
        help=f"Incluye hasta las últimas {MAX_EXPORT_ROWS:,} entradas técnicas.",
    )


def evaluate_uploads(files, labels_file, model_dir, log, max_files, max_total_bytes):
    if not files or labels_file is None:
        raise ValueError("Carga los montajes y el CSV con las clases reales.")
    if len(files) > max_files or sum(file.size for file in files) > max_total_bytes:
        raise ValueError("Reduce el lote a un máximo de 50 archivos y 8 MiB en total.")
    if labels_file.size > MAX_LABEL_BYTES:
        raise ValueError("El CSV de etiquetas supera el límite de 64 KiB.")

    uploads = [(file.name, file.getvalue()) for file in files]
    reference = read_reference_labels(labels_file.getvalue(), uploads)
    outcomes, elapsed_ms, recorded = run_batch(model_dir, log, "evaluacion", [content for _, content in uploads])
    rows = []
    expected = []
    predicted = []
    version = None
    for (name, _), outcome in zip(uploads, outcomes, strict=True):
        if isinstance(outcome, str):
            rows.append({"Archivo": name, "Clase real": reference[name], "Predicción": "—", "Estado": outcome})
        else:
            version = outcome.model_version
            expected.append(reference[name])
            predicted.append(outcome.predicted_class)
            rows.append({
                "Archivo": name, "Clase real": reference[name],
                "Predicción": outcome.predicted_class, "Estado": "Evaluado",
            })
    return rows, classification_metrics(expected, predicted), elapsed_ms, recorded, version


def show_evaluation(model_dir, log, max_files, max_total_bytes):
    st.header("Desempeño con imágenes etiquetadas")
    st.write("Carga los montajes y un CSV con las columnas `archivo` y `clase_real`. Usa una etiqueta de referencia por archivo.")
    st.caption("Clases admitidas: AGN, SN, VS, asteroid y bogus. La evaluación toma las etiquetas del CSV como referencia.")
    with st.form("evaluacion"):
        files = st.file_uploader(
            "Montajes ZTF para evaluar", type=["png"], accept_multiple_files=True,
            max_upload_size=MAX_IMAGE_BYTES // (1024 * 1024),
        )
        labels_file = st.file_uploader("CSV de etiquetas", type=["csv"], max_upload_size=1)
        submitted = st.form_submit_button("Evaluar lote", type="primary")

    if submitted:
        st.session_state.pop("evaluation_report", None)
        try:
            with st.spinner("Evaluando los montajes…"):
                st.session_state.evaluation_report = evaluate_uploads(
                    files, labels_file, model_dir, log, max_files, max_total_bytes,
                )
        except (ValueError, BatchError) as error:
            st.error(str(error))

    report = st.session_state.get("evaluation_report")
    if report is None:
        return
    records, metrics, elapsed_ms, recorded, version = report
    if not recorded:
        st.warning("El lote se procesó, pero el registro técnico no está disponible.")
    evaluated = metrics["total"]
    st.caption(f"Evaluados {evaluated} de {len(records)} · Procesamiento {elapsed_ms:.0f} ms")
    st.dataframe(records, hide_index=True)
    if not evaluated:
        st.warning("El lote no contiene imágenes válidas para calcular métricas.")
        return

    baseline = load_baseline(model_dir, version)
    st.subheader("Comparación")
    st.dataframe([
        {"Conjunto": "Prueba del modelo", "Imágenes": baseline.get("total"),
         "Exactitud": percent(baseline.get("accuracy")), "Macro-F1": percent(baseline.get("macro_f1"))},
        {"Conjunto": "Lote cargado", "Imágenes": evaluated,
         "Exactitud": percent(metrics["accuracy"]), "Macro-F1": percent(metrics["macro_f1"])},
    ], hide_index=True, placeholder="—")
    if baseline:
        st.caption(f"Referencia de prueba · {baseline['label_source']}")
    else:
        st.caption("No hay resultados de prueba para la versión de modelo utilizada.")
    if metrics["macro_f1"] is None:
        st.caption("El macro-F1 requiere ejemplos evaluados de las cinco clases en el lote.")
    st.caption("La exactitud depende de la mezcla de clases y de la calidad de las etiquetas de cada conjunto.")

    st.subheader("Desempeño por clase")
    reference = {item["class"]: item["f1"] for item in baseline.get("per_class", [])}
    st.dataframe([
        {"Clase": item["class"], "Ejemplos": item["support"],
         "Precisión": percent(item["precision"]), "Recall": percent(item["recall"]),
         "F1 del lote": percent(item["f1"]), "F1 de prueba": percent(reference.get(item["class"]))}
        for item in metrics["per_class"]
    ], hide_index=True)
    display_matrix(metrics, "Matriz de confusión del lote")
    if "matrix" in baseline:
        with st.expander("Matriz de confusión de prueba"):
            display_matrix(baseline, "Prueba del modelo")


def load_baseline(model_dir, version):
    try:
        baseline = json.loads((Path(model_dir) / "evaluacion_prueba.json").read_text(encoding="utf-8"))
        if baseline.get("model_version") == version and baseline.get("classes") == list(CANONICAL_CLASSES):
            return baseline
    except (OSError, ValueError):
        pass
    return {}


def display_matrix(metrics, caption):
    st.write(caption)
    st.caption("Las filas son las clases de referencia y las columnas son las predicciones.")
    matrix = pd.DataFrame(metrics["matrix"], index=metrics["classes"], columns=metrics["classes"])
    st.dataframe(matrix, column_config={"_index": "Clase real"})
