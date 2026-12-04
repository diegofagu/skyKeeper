from time import monotonic

from django.db import transaction

from .inference import HttpModelClient, InferenceError, get_model_client
from .models import ClassificationRequest, ClassificationScore


class ClassificationService:
    def __init__(self, client=None):
        self.client = client or get_model_client()

    def submit(self, cleaned_data):
        observed_on = cleaned_data.get("observed_on")
        metadata = {
            "observed_on": observed_on.isoformat() if observed_on else None,
            "instrument": cleaned_data.get("instrument", ""),
            "source": cleaned_data.get("source", ""),
        }
        classification = ClassificationRequest(
            retain_input=cleaned_data.get("retain_input", False),
        )

        # La imagen y sus metadatos sólo se guardan cuando el usuario lo autoriza.
        if classification.retain_input:
            classification.observed_on = observed_on
            classification.instrument = metadata["instrument"]
            classification.source = metadata["source"]

            image = cleaned_data["image"]
            image.seek(0)
            classification.image.save(image.name, image, save=False)

        classification.save()
        started_at = monotonic()

        try:
            result = self.client.classify(
                cleaned_data["image"],
                metadata,
                str(classification.id),
            )
        except InferenceError as error:
            if error.code == "model_not_configured":
                classification.status = ClassificationRequest.Status.UNAVAILABLE
            else:
                classification.status = ClassificationRequest.Status.FAILED

            classification.error_code = error.code
            classification.elapsed_ms = round((monotonic() - started_at) * 1000)
            classification.save()
            return classification

        # La respuesta se guarda junto con sus puntuaciones para que el resultado
        # no quede registrado de forma parcial en la base de datos.
        with transaction.atomic():
            classification.status = ClassificationRequest.Status.COMPLETED
            classification.predicted_class = result.predicted_class
            classification.model_version = result.model_version
            classification.elapsed_ms = round((monotonic() - started_at) * 1000)

            scores = [
                ClassificationScore(
                    request=classification,
                    label=label,
                    value=value,
                )
                for label, value in result.scores.items()
            ]
            ClassificationScore.objects.bulk_create(scores)
            classification.save()

        return classification
