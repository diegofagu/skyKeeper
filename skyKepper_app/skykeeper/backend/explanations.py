# Superpone el mapa espacial de Grad-CAM sobre el montaje ZTF.

from io import BytesIO

import numpy as np
from PIL import Image

from .preprocessing import panel_bounds


def render_grad_cam(image_file, heatmap):
    # La red combina las tres vistas. El mismo mapa espacial se alinea con cada panel.
    image_file.seek(0)
    with Image.open(image_file) as source:
        image = source.convert("RGB")

    for left, top, right, bottom in panel_bounds(*image.size):
        width, height = right - left, bottom - top
        dx, dy = (63 - width) // 2, (63 - height) // 2
        visible_heatmap = heatmap[dy:dy + height, dx:dx + width]
        opacity = Image.fromarray(np.uint8(visible_heatmap * 190))
        bounds = (left, top, right, bottom)
        color = Image.new("RGB", (width, height), (255, 160, 30))
        image.paste(color, bounds, opacity)

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
