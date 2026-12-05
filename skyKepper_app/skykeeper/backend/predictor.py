# Streamlit y Django comparten la misma ResNet18 y las mismas reglas de inferencia.

import hashlib
import json
import threading
from io import BytesIO
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

from .preprocessing import CANONICAL_CLASSES, InvalidMontageError, prepare_montage


class ModelLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Prediction:
    predicted_class: str
    model_version: str
    scores: dict


MAX_BATCH_SIZE = 8
MAX_IMAGE_BYTES = 1024 * 1024

_CACHE = {}
_CACHE_LOCK = threading.Lock()


def build_network():
    # Reconstruye la red sin descargar pesos de ImageNet ni volver a entrenar.
    import torch
    from torch import nn
    from torchvision.models import resnet18

    class RedTransferencia(nn.Module):
        def __init__(self):
            super().__init__()
            self.extractor = resnet18(weights=None)
            self.extractor.fc = nn.Identity()
            self.salida = nn.Linear(512, 5)
            self.register_buffer("media", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
            self.register_buffer("desviacion", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

        def spatial_features(self, x):
            backbone = self.extractor
            # La inferencia aplica la misma normalización por vista que el entrenamiento.
            x = (x - self.media) / self.desviacion
            x = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(x))))
            return backbone.layer3(backbone.layer2(backbone.layer1(x)))

        def classify_features(self, features):
            x = self.extractor.layer4(features)
            return self.salida(self.extractor.avgpool(x).flatten(1))

        def forward(self, x):
            return self.classify_features(self.spatial_features(x))

    return RedTransferencia()


class Predictor:
    def __init__(self, bundle_dir):
        import torch

        directory = Path(bundle_dir)
        try:
            config = json.loads((directory / "configuracion.json").read_text(encoding="utf-8"))
            if (config["architecture"] != "resnet18_refinada" or
                    tuple(config["classes"]) != CANONICAL_CLASSES or
                    config["input_shape"] != [3, 63, 63] or
                    config["panel_order"] != ["Science", "Reference", "Difference"]):
                raise ValueError("Configuración incompatible con el modelo.")
            checkpoint = directory / "modelo.pt"
            with checkpoint.open("rb") as artifact:
                digest = hashlib.file_digest(artifact, "sha256").hexdigest()
            if digest != config["checkpoint_sha256"]:
                raise ValueError("La huella del modelo no coincide con su configuración.")
            torch.set_num_threads(1)
            model = build_network()
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            # Los buffers del archivo también deben coincidir con el entrenamiento.
            expected_mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
            expected_std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
            if not (torch.equal(model.media, expected_mean) and
                    torch.equal(model.desviacion, expected_std)):
                raise ValueError("La normalización del modelo no es la esperada.")
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
            raise ModelLoadError("No fue posible cargar el modelo y su configuración.") from error
        self.model = model
        self.version = config["model_version"]
        self.config = config

    @staticmethod
    def prepare_input(image_file):
        import torch

        pixels = prepare_montage(image_file)
        return torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0).float() / 255.0

    def predict(self, image_file):
        return self.predict_batch((image_file,), chunk_size=1)[0]

    def predict_batch(self, image_files, *, chunk_size=MAX_BATCH_SIZE):
        # El límite por bloque acota la memoria que ocupa la red al clasificar un lote.
        if not 1 <= chunk_size <= MAX_BATCH_SIZE:
            raise ValueError(f"El tamaño de cada grupo debe estar entre 1 y {MAX_BATCH_SIZE}.")
        inputs = (self.prepare_input(file) for file in image_files)
        return [
            prediction
            for group in batched(inputs, chunk_size)
            for prediction in self._predict_group(group)
        ]

    def predict_uploads(self, payloads):
        # Cada archivo conserva su lugar en el lote, incluso si su formato se rechaza.
        results = [None] * len(payloads)

        def valid_inputs():
            for index, payload in enumerate(payloads):
                try:
                    if len(payload) > MAX_IMAGE_BYTES:
                        raise InvalidMontageError("El archivo supera el límite de 1 MiB.")
                    tensor = self.prepare_input(BytesIO(payload))
                except InvalidMontageError as error:
                    results[index] = str(error)
                else:
                    yield index, tensor

        for group in batched(valid_inputs(), MAX_BATCH_SIZE):
            indices, inputs = zip(*group)
            for index, prediction in zip(indices, self._predict_group(inputs)):
                results[index] = prediction
        return results

    def _predict_group(self, inputs):
        import numpy as np
        import torch

        batch = inputs[0] if len(inputs) == 1 else torch.cat(inputs, dim=0)
        with torch.inference_mode():
            scores = self.model(batch).softmax(dim=1).cpu().numpy()
        if not np.isfinite(scores).all():
            raise ModelLoadError("El modelo devolvió valores no válidos.")

        return [
            Prediction(
                CANONICAL_CLASSES[int(row.argmax())],
                self.version,
                {label: float(score) for label, score in zip(CANONICAL_CLASSES, row)},
            )
            for row in scores
        ]

    def grad_cam(self, image_file, target_class):
        # Devuelve un mapa espacial de apoyo a la clase indicada.
        import torch
        from torch.nn.functional import interpolate

        target_index = CANONICAL_CLASSES.index(target_class)
        with torch.no_grad():
            # layer3 conserva una cuadrícula de 4 × 4 para entradas de 63 × 63.
            features = self.model.spatial_features(self.prepare_input(image_file))

        # Solo se deriva desde layer3 hasta la salida. Los pesos siguen congelados.
        with torch.enable_grad():
            features.requires_grad_(True)
            logit = self.model.classify_features(features)[0, target_index]
            gradient, = torch.autograd.grad(logit, features)

        with torch.no_grad():
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            heatmap = (weights * features).sum(dim=1, keepdim=True).relu()
            heatmap = interpolate(heatmap, size=(63, 63), mode="bilinear", align_corners=False)
            maximum = heatmap.max()
            if not torch.isfinite(heatmap).all():
                raise ModelLoadError("Grad-CAM devolvió valores no válidos.")
            if maximum <= 0:
                return None
            return (heatmap[0, 0] / maximum).numpy()


def get_predictor(bundle_dir):
    # Las solicitudes reutilizan el modelo en memoria. El bloqueo evita cargarlo dos veces a la vez.
    key = str(Path(bundle_dir).resolve())
    with _CACHE_LOCK:
        if key not in _CACHE:
            _CACHE[key] = Predictor(key)
        return _CACHE[key]
