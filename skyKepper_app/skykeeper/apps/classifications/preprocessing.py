"""Lectura de montajes ZTF con la misma geometría utilizada en el notebook."""

from PIL import Image, UnidentifiedImageError

CANONICAL_CLASSES = ("AGN", "SN", "VS", "asteroid", "bogus")
PANEL_ORDER = ("Science", "Reference", "Difference")


class InvalidMontageError(ValueError):
    pass


def montage_geometry(width, height):
    """Valida el dominio de tamaños observado y devuelve ancho y alto por panel."""
    if (width - 36) % 3:
        raise InvalidMontageError("El ancho no corresponde al montaje de tres vistas.")
    panel_width, panel_height = (width - 36) // 3, height - 48
    if not (43 <= panel_width <= 63 and 48 <= panel_height <= 63):
        raise InvalidMontageError(
            "Carga un montaje ZTF PNG de tres vistas como los del conjunto de datos "
            "(normalmente 225 × 111 píxeles), no una fotografía o un panel aislado."
        )
    return panel_width, panel_height


def prepare_montage(image_file):
    """Devuelve uint8 63×63×3, con ceros de relleno y sin normalizar dos veces."""
    import numpy as np

    try:
        image_file.seek(0)
        with Image.open(image_file) as image:
            if image.format != "PNG":
                raise InvalidMontageError("El modelo recibe montajes PNG, no JPEG.")
            panel_width, panel_height = montage_geometry(*image.size)
            rgb = np.array(image.convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError) as error:
        if isinstance(error, InvalidMontageError):
            raise
        raise InvalidMontageError("No fue posible leer el montaje PNG.") from error
    finally:
        image_file.seek(0)

    result = np.zeros((63, 63, 3), dtype=np.uint8)
    dy, dx = (63 - panel_height) // 2, (63 - panel_width) // 2
    for channel in range(3):
        x = 8 + channel * (panel_width + 10)
        panel = rgb[40:40 + panel_height, x:x + panel_width]
        if panel.shape != (panel_height, panel_width, 3):
            raise InvalidMontageError("El montaje no contiene los tres paneles completos.")
        if not (np.array_equal(panel[:, :, 0], panel[:, :, 1]) and
                np.array_equal(panel[:, :, 1], panel[:, :, 2])):
            raise InvalidMontageError(
                "Los paneles deben ser vistas en escala de grises del formato ZTF."
            )
        result[dy:dy + panel_height, dx:dx + panel_width, channel] = panel[:, :, 0]
    return result
