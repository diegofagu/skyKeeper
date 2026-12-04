"""Predicción local con ResNet18; este módulo no depende de Django ni de la interfaz."""

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path

from .preprocessing import CANONICAL_CLASSES, prepare_montage


class ModelLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Prediction:
    predicted_class: str
    model_version: str
    scores: dict


_CACHE = {}
_CACHE_LOCK = threading.Lock()


def build_network():
    """Reconstruye la red sin descargar pesos de ImageNet ni volver a entrenar."""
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

        def forward(self, x):
            return self.salida(self.extractor((x - self.media) / self.desviacion))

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

    def predict(self, image_file):
        import numpy as np
        import torch

        pixels = prepare_montage(image_file)
        batch = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0).float() / 255.0
        with torch.inference_mode():
            scores_array = self.model(batch).softmax(dim=1)[0].cpu().numpy()
        if not np.isfinite(scores_array).all():
            raise ModelLoadError("El modelo devolvió valores no válidos.")
        scores = {label: float(score) for label, score in zip(CANONICAL_CLASSES, scores_array)}
        return Prediction(CANONICAL_CLASSES[int(scores_array.argmax())], self.version, scores)


def get_predictor(bundle_dir):
    """Una carga por proceso y carpeta, incluso ante solicitudes simultáneas."""
    key = str(Path(bundle_dir).resolve())
    with _CACHE_LOCK:
        if key not in _CACHE:
            _CACHE[key] = Predictor(key)
        return _CACHE[key]
