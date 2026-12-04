import base64
import logging
from django.conf import settings
from django.http import FileResponse, Http404, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_GET, require_http_methods, require_POST
from .forms import ClassificationForm
from .inference import LOCAL_LABELS
from .models import ClassificationRequest
from .services import ClassificationService

logger = logging.getLogger(__name__)

CLASS_NAMES = {
    "AGN": "Núcleo galáctico activo",
    "SN": "Supernova",
    "VS": "Estrella variable",
    "Asteroids": "Candidato a asteroide",
    "Bogus": "Artefacto o detección espuria",
}

ERROR_MESSAGES = {
    "model_load_failed": (
        "No fue posible cargar el modelo entrenado. Revisa su instalación "
        "y los archivos de la carpeta modelos antes de volver a intentarlo."
    ),
    "invalid_model_input": (
        "La imagen no corresponde a un montaje ZTF de tres paneles en escala "
        "de grises. Utiliza un montaje PNG del mismo formato que los datos del proyecto."
    ),
    "model_not_configured": (
        "El servicio de clasificación todavía no está configurado. "
        "Por este motivo, no se ha generado una predicción."
    ),
    "invalid_model_url": "La dirección configurada para el servicio de clasificación no es válida.",
    "model_timeout": (
        "El modelo no respondió dentro del tiempo de espera. "
        "Puedes volver a intentar la carga."
    ),
    "model_unreachable": (
        "No fue posible conectar con el modelo. " "Puedes volver a intentar la carga."
    ),
    "invalid_response": (
        "La respuesta del modelo no tiene el formato esperado. "
        "Por este motivo, no se puede presentar una clasificación."
    ),
}


def submit_request(request, form):
    """Procesa la carga y vincula su resultado con la sesión del navegador."""
    classification = ClassificationService().submit(form.cleaned_data)
    request_ids = request.session.get("classification_ids", [])
    request_ids.append(str(classification.id))
    request.session["classification_ids"] = request_ids
    return classification


def get_session_request(request, request_id):
    request_ids = request.session.get("classification_ids", [])
    if str(request_id) not in request_ids:
        raise Http404("La solicitud no está disponible en esta sesión.")

    return get_object_or_404(ClassificationRequest, pk=request_id)


def serialize_request(classification):
    return {
        "request_id": str(classification.id),
        "status": classification.status,
        "predicted_class": classification.predicted_class or None,
        "model_version": classification.model_version or None,
        "scores": {score.label: score.value for score in classification.scores.all()},
        "elapsed_ms": classification.elapsed_ms,
        "error_code": classification.error_code or None,
        "message": ERROR_MESSAGES.get(classification.error_code, ""),
        "result_url": reverse(
            "classifications:detail",
            args=[classification.id],
        ),
    }


@require_http_methods(["GET", "POST"])
def upload(request):
    form = ClassificationForm(
        request.POST if request.method == "POST" else None,
        request.FILES if request.method == "POST" else None,
    )

    if request.method == "POST" and form.is_valid():
        classification = submit_request(request, form)
        return redirect("classifications:detail", pk=classification.id)

    return render(request, "classifications/upload.html", {"form": form})


@require_POST
def api_submit(request):
    form = ClassificationForm(request.POST, request.FILES)
    if not form.is_valid():
        return JsonResponse({"errors": form.errors.get_json_data()}, status=400)

    classification = submit_request(request, form)

    # El código 201 confirma que la solicitud fue creada. El campo status
    # indica si el modelo pudo completar la clasificación.
    return JsonResponse(serialize_request(classification), status=201)


@require_GET
def api_detail(request, pk):
    classification = get_session_request(request, pk)
    return JsonResponse(serialize_request(classification))


def explain_prediction(classification):
    try:
        from backend.explanations import render_grad_cam
        from backend.predictor import get_predictor

        predictor = get_predictor(settings.SKYKEEPER_MODEL_DIR)
        if predictor.version != classification.model_version:
            return {"grad_cam_message": "Carga el montaje de nuevo para explicarlo con la versión actual del modelo."}

        target = next(label for label, public in LOCAL_LABELS.items() if public == classification.predicted_class)
        with classification.image.open("rb") as image_file:
            heatmap = predictor.grad_cam(image_file, target)
            if heatmap is None:
                return {"grad_cam_message": "Grad-CAM no encontró regiones que apoyen la clase en la capa analizada."}
            overlay = render_grad_cam(image_file, heatmap)
    except (ImportError, OSError, RuntimeError, ValueError, StopIteration):
        logger.exception("No fue posible generar Grad-CAM para %s", classification.pk)
        return {"grad_cam_message": "No fue posible generar el mapa para esta solicitud."}

    return {"grad_cam_png": base64.b64encode(overlay).decode("ascii")}


@require_GET
def detail(request, pk):
    classification = get_session_request(request, pk)
    scores = [
        (score.label, round(score.value * 100, 2))
        for score in classification.scores.all()
    ]
    context = {
        "record": classification,
        "predicted_class_name": CLASS_NAMES.get(classification.predicted_class),
        "error_message": ERROR_MESSAGES.get(classification.error_code, ""),
        "scores": scores,
    }
    can_explain = (
        settings.SKYKEEPER_MODEL_BACKEND == "local"
        and classification.status == ClassificationRequest.Status.COMPLETED
        and classification.retain_input
        and bool(classification.image)
    )
    context["can_explain"] = can_explain
    if can_explain and request.GET.get("explicacion") == "gradcam":
        context.update(explain_prediction(classification))
    response = render(request, "classifications/detail.html", context)
    response["Cache-Control"] = "private, no-store"
    return response


@require_GET
def image(request, pk):
    classification = get_session_request(request, pk)
    if not classification.image:
        raise Http404("La imagen no fue conservada.")

    try:
        image_file = classification.image.open("rb")
    except FileNotFoundError as error:
        raise Http404("La imagen no está disponible.") from error

    response = FileResponse(image_file)
    response["Cache-Control"] = "private, no-store"
    return response
