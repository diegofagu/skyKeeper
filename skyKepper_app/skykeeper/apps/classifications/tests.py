import json
from datetime import timedelta
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, MagicMock
from urllib.error import URLError
from uuid import uuid4

from PIL import Image

from django.test import TestCase, Client, override_settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse
from django.utils import timezone

from .forms import ClassificationForm
from .models import ClassificationRequest, ClassificationScore
from .inference import HttpModelClient, InferenceError, ModelResult

SCORES = {"AGN": 0.1, "SN": 0.1, "VS": 0.1, "Asteroids": 0.6, "Bogus": 0.1}


class WorkflowTests(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.override = override_settings(
            MEDIA_ROOT=self.tmp.name, SKYKEEPER_MODEL_URL="", SKYKEEPER_MODEL_BACKEND="http"
        )
        self.override.enable()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.override.disable)

    def image(self, name="test.png"):
        buffer = BytesIO()
        Image.new("RGB", (225, 111), "black").save(buffer, format="PNG")
        return SimpleUploadedFile(name, buffer.getvalue(), content_type="image/png")

    def data(self, **kwargs):
        data = {
            "image": self.image(),
            "instrument": "Instrumento de prueba",
            "source": "Entrada de prueba",
            "observed_on": "2026-01-01",
        }
        data.update(kwargs)
        return data

    def submit(self, **kwargs):
        return self.client.post(
            reverse("classifications:api-submit"), self.data(**kwargs)
        )

    def success(self):
        return patch(
            "apps.classifications.services.HttpModelClient.classify",
            return_value=ModelResult("Asteroids", "fixture-test-only", dict(SCORES)),
        )

    def test_home_has_preview_and_no_edit_delete_or_manual_category(self):
        response = self.client.get("/")
        self.assertContains(response, "SkyKeeper")
        self.assertContains(response, "Vista previa")
        for text in ["Editar observación", "Eliminar observación", "Categoría manual"]:
            self.assertNotContains(response, text)

    def test_without_model_never_invents_prediction(self):
        response = self.submit()
        self.assertEqual(response.status_code, 201)
        data = response.json()
        self.assertEqual(data["status"], "unavailable")
        self.assertIsNone(data["predicted_class"])
        self.assertEqual(data["scores"], {})
        self.assertIsNone(data["model_version"])

    def test_success_stores_five_model_scores(self):
        with self.success():
            response = self.submit()
        self.assertEqual(response.status_code, 201)
        record = ClassificationRequest.objects.get()
        self.assertEqual(record.predicted_class, "Asteroids")
        self.assertEqual(record.scores.count(), 5)

    def test_no_consent_never_stores_image_or_metadata(self):
        with self.success():
            self.submit()
        record = ClassificationRequest.objects.get()
        self.assertFalse(record.image)
        self.assertEqual(record.source, "")
        self.assertEqual(record.instrument, "")
        self.assertIsNone(record.observed_on)
        self.assertEqual(list(Path(self.tmp.name).rglob("*.png")), [])

    def test_consent_stores_input(self):
        with self.success():
            self.submit(retain_input="on")
        record = ClassificationRequest.objects.get()
        self.assertTrue(Path(record.image.path).is_file())
        self.assertEqual(record.source, "Entrada de prueba")

    def test_result_and_api_can_be_consulted_in_same_session(self):
        with self.success():
            response = self.submit()
        data = response.json()
        self.assertContains(self.client.get(data["result_url"]), "fixture-test-only")
        result = self.client.get(
            reverse("classifications:api-detail", args=[data["request_id"]])
        )
        self.assertEqual(result.json()["scores"], SCORES)

    def test_result_shows_the_full_name_beside_sn(self):
        scores = dict(SCORES, SN=0.6, Asteroids=0.1)
        with patch(
            "apps.classifications.services.HttpModelClient.classify",
            return_value=ModelResult("SN", "fixture-test-only", scores),
        ):
            response = self.submit()
        data = response.json()
        self.assertEqual(data["predicted_class"], "SN")
        self.assertContains(self.client.get(data["result_url"]), "SN · Supernova")

    def test_other_session_cannot_consult_request_or_image(self):
        with self.success():
            response = self.submit(retain_input="on")
        pk = response.json()["request_id"]
        other = Client()
        for action in ["detail", "api-detail", "image"]:
            self.assertEqual(
                other.get(reverse("classifications:" + action, args=[pk])).status_code,
                404,
            )

    def test_saved_image_is_visible_only_in_own_session(self):
        response = self.submit(retain_input="on")
        pk = response.json()["request_id"]
        response = self.client.get(reverse("classifications:image", args=[pk]))
        self.assertEqual(response.status_code, 200)
        response.close()

    def test_no_consent_image_returns_404(self):
        response = self.submit()
        self.assertEqual(
            self.client.get(
                reverse("classifications:image", args=[response.json()["request_id"]])
            ).status_code,
            404,
        )

    def test_fake_image_rejected_without_creating_request(self):
        response = self.submit(
            image=SimpleUploadedFile(
                "fake.png", b"not an image", content_type="image/png"
            )
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("image", response.json()["errors"])
        self.assertEqual(ClassificationRequest.objects.count(), 0)

    def test_missing_image_rejected(self):
        response = self.client.post(reverse("classifications:api-submit"), {})
        self.assertEqual(response.status_code, 400)
        self.assertFalse(ClassificationRequest.objects.exists())

    def test_oversize_image_rejected(self):
        image = self.image()
        image.size = 5 * 1024 * 1024 + 1
        form = ClassificationForm({}, {"image": image})
        self.assertFalse(form.is_valid())
        self.assertIn("image", form.errors)

    def test_future_date_rejected(self):
        response = self.submit(
            observed_on=(timezone.localdate() + timedelta(days=1)).isoformat()
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("observed_on", response.json()["errors"])

    def test_metadata_is_optional(self):
        with self.success():
            response = self.client.post(
                reverse("classifications:api-submit"), {"image": self.image()}
            )
        self.assertEqual(response.status_code, 201)

    def test_api_requires_csrf(self):
        response = Client(enforce_csrf_checks=True).post(
            reverse("classifications:api-submit"), self.data()
        )
        self.assertEqual(response.status_code, 403)
        self.assertFalse(ClassificationRequest.objects.exists())

    def test_update_and_delete_routes_do_not_exist(self):
        response = self.submit()
        pk = response.json()["request_id"]
        for suffix in ["editar", "eliminar", "actualizar", "borrar"]:
            for method in ["get", "post", "put", "patch", "delete"]:
                self.assertEqual(
                    getattr(self.client, method)(
                        f"/solicitudes/{pk}/{suffix}/"
                    ).status_code,
                    404,
                )
        for method in ["post", "put", "patch", "delete"]:
            self.assertEqual(
                getattr(self.client, method)(f"/solicitudes/{pk}/").status_code, 405
            )

    def test_api_disallows_mutation_on_detail(self):
        response = self.submit()
        url = reverse(
            "classifications:api-detail", args=[response.json()["request_id"]]
        )
        for method in ["post", "put", "patch", "delete"]:
            self.assertEqual(getattr(self.client, method)(url).status_code, 405)

    def test_failure_is_presented_without_scores(self):
        with patch(
            "apps.classifications.services.HttpModelClient.classify",
            side_effect=InferenceError("model_timeout"),
        ):
            response = self.submit()
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["error_code"], "model_timeout")
        self.assertEqual(ClassificationScore.objects.count(), 0)

    def test_non_jpeg_png_extension_rejected(self):
        response = self.submit(image=self.image("image.gif"))
        self.assertEqual(response.status_code, 400)

    def test_missing_request_returns_404(self):
        self.assertEqual(
            self.client.get(
                reverse("classifications:api-detail", args=[uuid4()])
            ).status_code,
            404,
        )

    def test_form_fallback_without_javascript(self):
        with self.success():
            response = self.client.post("/", self.data())
        self.assertEqual(response.status_code, 302)
        self.assertEqual(ClassificationRequest.objects.count(), 1)


class AdapterTests(TestCase):
    def response_data(self, pk):
        return {
            "request_id": str(pk),
            "predicted_class": "Asteroids",
            "model_version": "fixture-v1",
            "scores": dict(SCORES),
        }

    def test_valid_response_contract(self):
        pk = uuid4()
        self.assertEqual(
            HttpModelClient.validate(self.response_data(pk), pk).predicted_class,
            "Asteroids",
        )

    def test_invalid_contracts_rejected(self):
        pk = uuid4()
        changes = [
            {"request_id": str(uuid4())},
            {"model_version": ""},
            {"predicted_class": "SN"},
            {"scores": {"AGN": 1}},
            {"scores": dict(SCORES, AGN=float("nan"))},
            {"scores": dict(SCORES, AGN=True)},
            {"scores": dict(SCORES, AGN=0.2)},
        ]
        for change in changes:
            data = self.response_data(pk)
            data.update(change)
            with self.subTest(change=change), self.assertRaises(InferenceError):
                HttpModelClient.validate(data, pk)

    @override_settings(SKYKEEPER_MODEL_URL="https://model.example/predict")
    def test_http_payload_and_response(self):
        pk = uuid4()
        buffer = BytesIO()
        Image.new("RGB", (225, 111)).save(buffer, format="PNG")
        image = SimpleUploadedFile(
            "campo.png", buffer.getvalue(), content_type="image/png"
        )
        form = ClassificationForm({}, {"image": image})
        self.assertTrue(form.is_valid())
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            self.response_data(pk)
        ).encode()
        with patch(
            "apps.classifications.inference.urlopen", return_value=response
        ) as opener:
            result = HttpModelClient().classify(
                form.cleaned_data["image"], {"source": "test"}, str(pk)
            )
        request = opener.call_args.args[0]
        self.assertEqual(request.method, "POST")
        self.assertIn(b'Content-Disposition: form-data; name="image"', request.data)
        self.assertIn(b"\r\n", request.data)
        self.assertEqual(result.model_version, "fixture-v1")

    @override_settings(SKYKEEPER_MODEL_URL="https://model.example/predict")
    def test_network_error_is_controlled(self):
        image = MagicMock()
        image.image.format = "PNG"
        image.read.return_value = b"bytes"
        with patch(
            "apps.classifications.inference.urlopen", side_effect=URLError("offline")
        ), self.assertRaises(InferenceError) as error:
            HttpModelClient().classify(image, {}, str(uuid4()))
        self.assertEqual(error.exception.code, "model_unreachable")

    @override_settings(SKYKEEPER_MODEL_URL="http://public.example/predict")
    def test_plain_http_external_endpoint_rejected(self):
        with self.assertRaises(InferenceError) as error:
            HttpModelClient().classify(None, {}, str(uuid4()))
        self.assertEqual(error.exception.code, "invalid_model_url")
