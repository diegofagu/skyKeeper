from pathlib import Path

from django import forms
from django.utils import timezone

from backend.preprocessing import montage_geometry, InvalidMontageError


class ClassificationForm(forms.Form):
    """Valida la imagen y los metadatos antes de solicitar la clasificación."""

    image = forms.ImageField(
        label="Montaje astronómico ZTF",
        help_text="Selecciona un montaje PNG con Science, Reference y Difference, de hasta 5 MiB.",
    )
    observed_on = forms.DateField(
        label="Fecha de observación",
        required=False,
        widget=forms.DateInput(attrs={"type": "date"}),
    )
    instrument = forms.CharField(label="Instrumento", max_length=150, required=False)
    source = forms.CharField(label="Procedencia", max_length=150, required=False)
    retain_input = forms.BooleanField(
        label="Autorizo conservar la imagen y los metadatos junto con el resultado.",
        help_text="Conservar el montaje permite consultar el mapa Grad-CAM de la predicción.",
        required=False,
    )

    def clean_image(self):
        image = self.cleaned_data["image"]

        if image.size > 5 * 1024 * 1024:
            raise forms.ValidationError("La imagen no debe superar 5 MiB.")
        extension = Path(image.name).suffix.lower()
        if extension != ".png" or image.image.format != "PNG":
            raise forms.ValidationError("Selecciona un montaje ZTF en formato PNG.")
        try:
            montage_geometry(*image.image.size)
        except InvalidMontageError as error:
            raise forms.ValidationError(str(error)) from error

        return image

    def clean_observed_on(self):
        value = self.cleaned_data.get("observed_on")

        if value and value > timezone.localdate():
            raise forms.ValidationError(
                "La fecha de observación no puede estar en el futuro."
            )

        return value
