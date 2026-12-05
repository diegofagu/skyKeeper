# Registro técnico de inferencias, sin imágenes ni nombres de archivo.

import csv
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import sqlite3
from uuid import uuid4

MAX_EXPORT_ROWS = 10_000
LOW_SCORE_THRESHOLD = 0.65
LOOKBACK_SIZE = 100
MIN_ALERT_SAMPLE = 10


class PredictionLog:
    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5)) as connection, connection:
            connection.row_factory = sqlite3.Row
            connection.execute("""
                CREATE TABLE IF NOT EXISTS prediction_log (
                    id INTEGER PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    created_utc TEXT NOT NULL,
                    source TEXT NOT NULL,
                    elapsed_ms REAL NOT NULL,
                    status TEXT NOT NULL,
                    model_version TEXT,
                    predicted_class TEXT,
                    score REAL,
                    error_code TEXT,
                    UNIQUE (batch_id, position)
                )
            """)
            yield connection

    def record_batch(self, source, elapsed_ms, results, failure=None):
        # Cada entrada tiene su propio estado y comparte el identificador y la latencia del lote.
        batch_id = uuid4().hex
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        rows = []
        for position, result in enumerate(results, start=1):
            if failure:
                fields = ("error", None, None, None, failure)
            elif isinstance(result, str):
                fields = ("rechazado", None, None, None, "montaje_invalido")
            else:
                fields = (
                    "clasificado", result.model_version, result.predicted_class,
                    result.scores[result.predicted_class], None,
                )
            rows.append((batch_id, position, timestamp, source, elapsed_ms, *fields))

        with self.connect() as connection:
            connection.executemany("""
                INSERT INTO prediction_log (
                    batch_id, position, created_utc, source, elapsed_ms,
                    status, model_version, predicted_class, score, error_code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, rows)

    def summary(self):
        # La latencia se cuenta una vez por lote para que los lotes grandes no pesen más en el promedio.
        with self.connect() as connection:
            totals = connection.execute("""
                SELECT COUNT(*) AS inputs, COUNT(DISTINCT batch_id) AS batches,
                       COALESCE(SUM(status = 'clasificado'), 0) AS predictions,
                       COALESCE(SUM(status <> 'clasificado'), 0) AS errors
                FROM prediction_log
            """).fetchone()
            elapsed = connection.execute("""
                SELECT AVG(elapsed_ms) FROM (
                    SELECT MAX(elapsed_ms) AS elapsed_ms FROM prediction_log GROUP BY batch_id
                )
            """).fetchone()[0]
            distribution = connection.execute("""
                SELECT predicted_class, COUNT(*) FROM prediction_log
                WHERE status = 'clasificado' GROUP BY predicted_class
            """)
            counts = dict(distribution)
            # La alerta de puntuación solo considera cargas de usuarios, sin contar las demostraciones.
            recent = connection.execute("""
                SELECT COUNT(*) AS samples, AVG(score) AS score FROM (
                    SELECT score FROM prediction_log
                    WHERE status = 'clasificado' AND source = 'usuario'
                    ORDER BY id DESC LIMIT ?
                )
            """, (LOOKBACK_SIZE,)).fetchone()
        return {**dict(totals), "mean_batch_ms": elapsed, "classes": counts, "recent": dict(recent)}

    def export_csv(self):
        with self.connect() as connection:
            rows = connection.execute("""
                SELECT batch_id, position, created_utc, source, elapsed_ms AS batch_elapsed_ms,
                       status, model_version, predicted_class, score, error_code
                FROM prediction_log ORDER BY id DESC LIMIT ?
            """, (MAX_EXPORT_ROWS,))
            text = StringIO(newline="")
            writer = csv.writer(text)
            writer.writerow(column[0] for column in rows.description)
            writer.writerows(rows)
        return text.getvalue().encode("utf-8-sig")
