"""Aplicación FastAPI de ArquiDatos (equivalente a main.py de la Sesión 5).

Ejecutar desde la carpeta del proyecto:
    python -m uvicorn agente_arquitecturas.api.main:app --port 8000
Documentación interactiva: http://localhost:8000/docs
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .core.servicio import servicio
from .models.schemas import HealthResponse
from .routes import chat, evaluacion, mockup

app = FastAPI(
    title="ArquiDatos API",
    description="Evaluación AHP-TOPSIS de arquitecturas de datos y agente conversacional.",
    version="0.1.0",
)

# El mockup se abre desde el disco (origen "null") o desde localhost; se permite cualquier origen
# porque la API es local y no maneja credenciales de usuario.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

app.include_router(evaluacion.router)
app.include_router(chat.router)
app.include_router(mockup.router)

# Carpeta prototipo/ en la raíz del repositorio (src/agente_arquitecturas/api/main.py -> raíz).
PROTOTIPO_DIR = Path(__file__).resolve().parents[3] / "prototipo"
app.mount("/prototipo", StaticFiles(directory=PROTOTIPO_DIR, html=False), name="prototipo")


@app.get("/health", response_model=HealthResponse, tags=["sistema"])
def health():
    return HealthResponse(status="ok", estado="ok", indice_rag=servicio.indice_disponible())


PAGINA_ESTADO = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>ArquiDatos API</title>
<style>
body { font-family: system-ui, sans-serif; max-width: 640px; margin: 4rem auto; padding: 0 1rem; color: #10233F; }
h1 { margin-bottom: .25rem; }
.ok { color: #15803d; font-weight: 600; }
ul { line-height: 1.8; }
</style>
</head>
<body>
<h1>ArquiDatos API</h1>
<p>Servicio en línea: <span class="ok">activo</span></p>
<ul>
<li><a href="/docs">Documentación interactiva (Swagger)</a></li>
<li><a href="/health">Estado del servicio (JSON)</a></li>
</ul>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def inicio():
    return PAGINA_ESTADO


@app.get("/prototipo", include_in_schema=False)
def prototipo():
    return RedirectResponse("/prototipo/mockup_solucion_madsi.html")
