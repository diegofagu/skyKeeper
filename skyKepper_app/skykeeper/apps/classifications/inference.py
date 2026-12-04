"""Comunicación entre SkyKeeper y el servicio que ejecuta el modelo entrenado."""

import json
import math
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from uuid import uuid4

from django.conf import settings

from .models import CLASSES


class InferenceError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class ModelResult:
    predicted_class: str
    model_version: str
    scores: dict


class HttpModelClient:
    def classify(self, image, metadata, request_id):
        url = settings.SKYKEEPER_MODEL_URL
        if not url:
            raise InferenceError("model_not_configured")

        parsed_url = urlparse(url)
        is_local = parsed_url.hostname in {"localhost", "127.0.0.1"}
        if parsed_url.scheme != "https" and not (
            parsed_url.scheme == "http" and is_local
        ):
            raise InferenceError("invalid_model_url")

        boundary = uuid4().hex
        body = self.build_multipart_body(image, metadata, request_id, boundary)
        headers = {
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Accept": "application/json",
        }
        if settings.SKYKEEPER_MODEL_TOKEN:
            headers["Authorization"] = f"Bearer {settings.SKYKEEPER_MODEL_TOKEN}"

        request = Request(url, data=body, headers=headers, method="POST")
        try:
            with urlopen(request, timeout=settings.SKYKEEPER_MODEL_TIMEOUT) as response:
                raw_response = response.read(1024 * 1024 + 1)
                if len(raw_response) > 1024 * 1024:
                    raise InferenceError("invalid_response")

                data = json.loads(raw_response)
        except TimeoutError as error:
            raise InferenceError("model_timeout") from error
        except (HTTPError, URLError, OSError) as error:
            raise InferenceError("model_unreachable") from error
        except (ValueError, UnicodeError) as error:
            raise InferenceError("invalid_response") from error

        return self.validate(data, request_id)

    @staticmethod
    def build_multipart_body(image, metadata, request_id, boundary):
        """Prepara la imagen y los datos que recibirá el servicio del modelo."""
        fields = {
            "request_id": request_id,
            "metadata": json.dumps(metadata, ensure_ascii=False),
        }
        parts = []
        for name, value in fields.items():
            field = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n'
                f"\r\n{value}\r\n"
            )
            parts.append(field.encode())

        extension = "png" if image.image.format == "PNG" else "jpg"
        content_type = "image/png" if extension == "png" else "image/jpeg"

        # Se utiliza un nombre fijo para que el nombre original del archivo
        # no se incorpore a las cabeceras de la petición.
        file_header = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="image"; '
            f'filename="input.{extension}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        )
        image.seek(0)
        parts.extend(
            [
                file_header.encode(),
                image.read(),
                f"\r\n--{boundary}--\r\n".encode(),
            ]
        )
        return b"".join(parts)

    @staticmethod
    def validate(data, request_id):
        """Comprueba que la respuesta corresponda a la solicitud y a las cinco clases."""
        if not isinstance(data, dict) or data.get("request_id") != str(request_id):
            raise InferenceError("invalid_response")

        scores = data.get("scores")
        predicted_class = data.get("predicted_class")
        model_version = data.get("model_version")

        if not isinstance(scores, dict) or set(scores) != set(CLASSES):
            raise InferenceError("invalid_response")

        for value in scores.values():
            if type(value) not in (int, float):
                raise InferenceError("invalid_response")
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise InferenceError("invalid_response")

        if not math.isclose(sum(scores.values()), 1, abs_tol=0.001):
            raise InferenceError("invalid_response")
        if predicted_class not in CLASSES:
            raise InferenceError("invalid_response")
        if scores[predicted_class] != max(scores.values()):
            raise InferenceError("invalid_response")
        if not isinstance(model_version, str):
            raise InferenceError("invalid_response")
        if not model_version.strip() or len(model_version) > 100:
            raise InferenceError("invalid_response")

        return ModelResult(predicted_class, model_version, scores)


LOCAL_LABELS = {"AGN": "AGN", "SN": "SN", "VS": "VS", "asteroid": "Asteroids", "bogus": "Bogus"}


class LocalModelClient:
    """Adapta las etiquetas del modelo a las etiquetas históricas de la aplicación."""
    def classify(self, image, metadata, request_id):
        import logging
        from backend.preprocessing import InvalidMontageError
        try:
            from backend.predictor import get_predictor
            result = get_predictor(settings.SKYKEEPER_MODEL_DIR).predict(image)
        except InvalidMontageError as error:
            raise InferenceError("invalid_model_input") from error
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            logging.getLogger(__name__).exception("No se pudo cargar o ejecutar el modelo local")
            raise InferenceError("model_load_failed") from error
        # Las entradas del modelo son solo píxeles; metadata no interviene.
        response = {
            "request_id": str(request_id),
            "predicted_class": LOCAL_LABELS[result.predicted_class],
            "model_version": result.model_version,
            "scores": {LOCAL_LABELS[k]: v for k, v in result.scores.items()},
        }
        return HttpModelClient.validate(response, request_id)


def get_model_client():
    backend = settings.SKYKEEPER_MODEL_BACKEND
    if backend == "local":
        return LocalModelClient()
    if backend == "http":
        return HttpModelClient()
    raise InferenceError("model_not_configured")
