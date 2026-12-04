const form = document.getElementById("classification-form");
const fileInput = document.getElementById("id_image");
const preview = document.getElementById("preview");
const previewMessage = document.getElementById("preview-empty");
const requestStatus = document.getElementById("request-status");
const errorList = document.getElementById("api-errors");
const submitButton = document.getElementById("submit-button");

let previewUrl;

fileInput.accept = "image/png";
fileInput.addEventListener("change", updatePreview);
form.addEventListener("submit", submitClassification);

function updatePreview() {
    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
    }

    preview.hidden = true;
    previewMessage.hidden = false;

    const file = fileInput.files[0];
    if (!file) {
        return;
    }

    const allowedTypes = ["image/png"];
    const maxFileSize = 5 * 1024 * 1024;
    if (!allowedTypes.includes(file.type) || file.size > maxFileSize) {
        return;
    }

    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.hidden = false;
    previewMessage.hidden = true;
}

function showFormErrors(errors) {
    for (const [fieldName, messages] of Object.entries(errors)) {
        const field = form.elements.namedItem(fieldName);
        const label = field?.labels?.[0]?.textContent.replace(/:$/, "") || "Solicitud";

        for (const message of messages) {
            const item = document.createElement("li");
            item.textContent = `${label}: ${message.message}`;
            errorList.append(item);
        }
    }
}

async function submitClassification(event) {
    event.preventDefault();
    errorList.replaceChildren();
    submitButton.disabled = true;
    requestStatus.textContent = "Enviando la imagen y esperando la respuesta del modelo…";

    try {
        const response = await fetch(form.dataset.api, {
            method: "POST",
            body: new FormData(form),
            credentials: "same-origin",
        });
        const result = await response.json();

        if (result.result_url) {
            window.location.assign(result.result_url);
            return;
        }

        showFormErrors(result.errors || {});
        requestStatus.textContent = "Revisa los datos antes de volver a enviar la solicitud.";
    } catch (error) {
        requestStatus.textContent = (
            "No fue posible completar la comunicación. " +
            "Puedes volver a intentar la carga."
        );
    } finally {
        submitButton.disabled = false;
    }
}
