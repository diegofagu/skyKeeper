# Pruebas de integración del modelo guardado, desde la carga del montaje hasta el resultado web.

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from .forms import ClassificationForm
from .inference import InferenceError, LocalModelClient
from backend.predictor import Prediction, get_predictor
from .models import ClassificationRequest
from backend.preprocessing import InvalidMontageError, prepare_montage


def montage(width=225, height=111, values=(20, 80, 200)):
    array = np.full((height, width, 3), 255, dtype=np.uint8)
    w, h = (width - 36) // 3, height - 48
    for channel, value in enumerate(values):
        x = 8 + channel * (w + 10)
        array[40:40 + h, x:x + w] = value
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return SimpleUploadedFile("montage.png", buffer.getvalue(), content_type="image/png")


class MontageTests(SimpleTestCase):
    def test_panels_keep_original_values_and_order_without_titles(self):
        result = prepare_montage(montage())
        self.assertEqual(result.shape, (63, 63, 3))
        self.assertEqual(result.dtype, np.uint8)
        for index, value in enumerate((20, 80, 200)):
            np.testing.assert_array_equal(result[:, :, index], value)

    def test_short_panels_are_centered_without_stretching(self):
        result = prepare_montage(montage(height=100))
        self.assertTrue((result[:5] == 0).all())
        self.assertTrue((result[57:] == 0).all())
        self.assertTrue((result[5:57, :, 1] == 80).all())

    def test_single_panel_is_rejected_before_inference(self):
        data = BytesIO()
        Image.new("RGB", (63, 63)).save(data, format="PNG")
        image = SimpleUploadedFile("panel.png", data.getvalue())
        form = ClassificationForm({}, {"image": image})
        self.assertFalse(form.is_valid())
        self.assertIn("image", form.errors)

    def test_colored_panels_are_rejected(self):
        image = montage(values=((0, 20, 90), 80, 200))
        with self.assertRaises(InvalidMontageError):
            prepare_montage(image)

    def test_local_client_maps_labels_and_never_uses_metadata_as_features(self):
        result = Prediction("asteroid", "test", {
            "AGN": .1, "SN": .1, "VS": .1, "asteroid": .6, "bogus": .1,
        })
        image = montage()
        with patch("backend.predictor.get_predictor") as getter:
            getter.return_value.predict.return_value = result
            response = LocalModelClient().classify(image, {"source": "ignored"}, "request-1")
            getter.return_value.predict.assert_called_once_with(image)
        self.assertEqual(response.predicted_class, "Asteroids")
        self.assertEqual(response.scores["Bogus"], .1)
        self.assertEqual(len(response.scores), 5)

    def test_predictor_is_loaded_once_with_concurrent_requests(self):
        with TemporaryDirectory() as folder:
            with patch("backend.predictor.Predictor") as constructor:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    objects = list(pool.map(get_predictor, [folder] * 8))
                constructor.assert_called_once()
                self.assertTrue(all(x is objects[0] for x in objects))

    def test_missing_bundle_returns_controlled_error(self):
        with TemporaryDirectory() as folder, override_settings(SKYKEEPER_MODEL_DIR=folder):
            with self.assertLogs("apps.classifications.inference", level="ERROR"):
                with self.assertRaises(InferenceError) as error:
                    LocalModelClient().classify(montage(), {}, "request-2")
        self.assertEqual(error.exception.code, "model_load_failed")


@override_settings(SKYKEEPER_MODEL_BACKEND="local")
class RealModelFlowTests(TestCase):
    def test_real_checkpoint_predicts_from_the_web_form_and_stores_result(self):
        # Regresión de integración; el ejemplo pertenece al dataset original.
        example = Path(settings.BASE_DIR) / "ejemplos" / "ZTF19abkexhe.png"
        image = SimpleUploadedFile("ZTF19abkexhe.png", example.read_bytes(), content_type="image/png")
        response = self.client.post(reverse("classifications:api-submit"), {"image": image})
        self.assertEqual(response.status_code, 201)
        payload = response.json()
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["predicted_class"], "AGN")
        self.assertAlmostEqual(sum(payload["scores"].values()), 1.0, places=5)
        self.assertAlmostEqual(payload["scores"]["AGN"], .9887397885322571, places=5)
        self.assertTrue(payload["model_version"].startswith("resnet18-refinada-"))
        record = ClassificationRequest.objects.get()
        self.assertEqual(record.scores.count(), 5)
        self.assertFalse(record.image)  # No se solicitó conservar la imagen.
        detail = self.client.get(payload["result_url"])
        self.assertContains(detail, payload["model_version"])
        self.assertContains(detail, "AGN")


    def test_grad_cam_is_generated_on_demand_for_the_original_session(self):
        with TemporaryDirectory() as folder, override_settings(MEDIA_ROOT=folder):
            example = Path(settings.BASE_DIR) / "ejemplos" / "ZTF19abkexhe.png"
            image = SimpleUploadedFile(example.name, example.read_bytes(), content_type="image/png")
            submission = self.client.post(reverse("classifications:api-submit"), {
                "image": image, "retain_input": "on",
            })
            detail_url = submission.json()["result_url"]
            explanation_url = f"{detail_url}?explicacion=gradcam"

            detail = self.client.get(detail_url)
            self.assertContains(detail, "Ver mapa Grad-CAM")
            self.assertNotContains(detail, "data:image/png;base64,")
            self.assertEqual(self.client_class().get(explanation_url).status_code, 404)

            explanation = self.client.get(explanation_url)
            self.assertContains(explanation, "Montaje original")
            self.assertContains(explanation, "data:image/png;base64,")
            self.assertEqual(explanation["Cache-Control"], "private, no-store")
            self.assertEqual(ClassificationRequest.objects.count(), 1)
            self.assertEqual(ClassificationRequest.objects.get().scores.count(), 5)

    def test_real_batch_matches_individual_results_across_chunk_boundary(self):
        example = (Path(settings.BASE_DIR) / "ejemplos" / "ZTF19abkexhe.png").read_bytes()
        alternative = montage().read()
        contents = [example, alternative] * 4 + [example]
        predictor = get_predictor(settings.SKYKEEPER_MODEL_DIR)

        batch = predictor.predict_batch(BytesIO(data) for data in contents)
        self.assertEqual(len(batch), len(contents))
        for data, result in zip(contents, batch):
            individual = predictor.predict(BytesIO(data))
            self.assertEqual(result.predicted_class, individual.predicted_class)
            self.assertEqual(result.model_version, individual.model_version)
            np.testing.assert_allclose(
                list(result.scores.values()), list(individual.scores.values()), atol=1e-5, rtol=0,
            )
