# Validación de etiquetas de referencia y métricas multiclase.

import csv
from hashlib import sha256
from io import StringIO

from .preprocessing import CANONICAL_CLASSES

ALIASES = {label.casefold(): label for label in CANONICAL_CLASSES}
ALIASES.update({"supernova": "SN", "asteroide": "asteroid", "artefacto": "bogus",
                "estrella variable": "VS", "núcleo galáctico activo": "AGN"})
MAX_LABEL_BYTES = 64 * 1024


def read_reference_labels(content, uploads):
    # El nombre del archivo vincula cada montaje con su etiqueta de referencia en el CSV.
    if len(content) > MAX_LABEL_BYTES:
        raise ValueError("El CSV de etiquetas supera el límite de 64 KiB.")
    names = [name for name, _ in uploads]
    if len(set(names)) != len(names):
        raise ValueError("Cada montaje del lote de evaluación debe tener un nombre único.")
    if len({sha256(payload).digest() for _, payload in uploads}) != len(uploads):
        raise ValueError("Hay montajes con contenido idéntico. Retira los duplicados antes de evaluar.")
    try:
        reader = csv.DictReader(StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        if len(reader.fieldnames or ()) != 2 or set(reader.fieldnames) != {"archivo", "clase_real"}:
            raise ValueError("El CSV debe tener exactamente las columnas archivo y clase_real.")
        labels = {}
        for line, row in enumerate(reader, start=2):
            name = (row.get("archivo") or "").strip()
            label = ALIASES.get((row.get("clase_real") or "").strip().casefold())
            if None in row or not name or label is None:
                raise ValueError(f"Revisa el nombre y la clase real en la fila {line} del CSV.")
            if name in labels:
                raise ValueError(f"El archivo {name} aparece más de una vez en el CSV.")
            labels[name] = label
    except (UnicodeError, csv.Error) as error:
        raise ValueError("Guarda las etiquetas como un CSV válido codificado en UTF-8.") from error

    if set(names) != labels.keys():
        missing = len(set(names) - labels.keys())
        extras = len(labels.keys() - set(names))
        raise ValueError(f"Los archivos y las etiquetas deben coincidir. Faltan {missing} y sobran {extras}.")
    return labels


def classification_metrics(expected, predicted):
    # Se mantiene el orden de las cinco clases del modelo aunque falte una clase en la muestra.
    classes = CANONICAL_CLASSES
    indices = {label: index for index, label in enumerate(classes)}
    matrix = [[0 for _ in classes] for _ in classes]
    for actual, prediction in zip(expected, predicted, strict=True):
        matrix[indices[actual]][indices[prediction]] += 1

    rows = []
    for i, label in enumerate(classes):
        true_positives = matrix[i][i]
        support = sum(matrix[i])
        predicted_count = sum(row[i] for row in matrix)
        rows.append({
            "class": label,
            "support": support,
            "precision": true_positives / predicted_count if predicted_count else None,
            "recall": true_positives / support if support else None,
            "f1": 2 * true_positives / (support + predicted_count) if support else None,
        })
    total = sum(row["support"] for row in rows)
    return {
        "classes": list(classes),
        "matrix": matrix,
        "per_class": rows,
        "total": total,
        "accuracy": sum(matrix[i][i] for i in range(len(classes))) / total if total else None,
        "macro_f1": sum(row["f1"] for row in rows) / len(classes) if all(row["support"] for row in rows) else None,
    }
