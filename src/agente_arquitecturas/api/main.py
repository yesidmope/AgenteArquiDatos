"""Aplicación FastAPI de ArquiDatos (equivalente a main.py de la Sesión 5).

Ejecutar desde la carpeta del proyecto:
    python -m uvicorn agente_arquitecturas.api.main:app --port 8000
Documentación interactiva: http://localhost:8000/docs
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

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


@app.get("/health", response_model=HealthResponse, tags=["sistema"])
def health():
    return HealthResponse(status="ok", estado="ok", indice_rag=servicio.indice_disponible())
