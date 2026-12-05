# Coordina inferencia y registro de cada lote.

import logging
import sqlite3
from time import perf_counter

from .predictor import get_predictor


class BatchError(RuntimeError):
    pass


def run_batch(model_dir, log, source, payloads):
    # La interfaz recibe los resultados en el orden de carga y puede avisar si falla el registro.
    started = perf_counter()
    failure = None
    try:
        results = get_predictor(model_dir).predict_uploads(payloads)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        failure = error
        results = [None] * len(payloads)
    elapsed_ms = (perf_counter() - started) * 1000
    log_available = True
    try:
        log.record_batch(source, elapsed_ms, results, failure="error_modelo" if failure else None)
    except (OSError, sqlite3.Error):
        # Si el registro falla, una predicción válida sigue disponible en la interfaz.
        log_available = False
        logging.getLogger(__name__).exception("Registro de predicciones no disponible")
    if failure:
        reason = "No se pudo ejecutar el modelo. Revisa su instalación o vuelve a intentar la carga."
        if not log_available:
            reason += " El registro técnico tampoco está disponible."
        raise BatchError(reason) from failure
    return results, elapsed_ms, log_available
