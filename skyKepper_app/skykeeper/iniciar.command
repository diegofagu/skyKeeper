#!/bin/zsh
set -e
cd "$(dirname "$0")"

# Se utiliza un entorno nuevo: el .venv anterior de la web era de Python 3.11.
PYTHON_BIN="${SKYKEEPER_PYTHON:-python3.14}"
if [ ! -x .venv-modelo/bin/python ]; then
    if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
        echo "Se necesita Python 3.14. Instálalo o indica su ejecutable con SKYKEEPER_PYTHON."
        exit 1
    fi
    "$PYTHON_BIN" -m venv .venv-modelo
fi
source .venv-modelo/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
python manage.py migrate
python manage.py check
python manage.py runserver 127.0.0.1:8000
