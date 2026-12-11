"""Punto de entrada para el despliegue (Railway): expone la app FastAPI de ArquiDatos desde src/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agente_arquitecturas.api.main import app  # noqa: E402,F401
