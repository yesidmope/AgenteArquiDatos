"""Modelos de entrada y salida de la API (equivalente a models/schemas.py de la Sesión 5)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ...caracterizacion.ficha import FichaCasoUso


class EscenarioResumen(BaseModel):
    id: str
    nombre: str


class ChatRequest(BaseModel):
    ficha: FichaCasoUso
    pregunta: str = Field(min_length=1)
    id_sesion: str | None = Field(default=None, description="Omitir para iniciar una conversación nueva")


class ChatResponse(BaseModel):
    id_sesion: str
    turno: int
    respuesta: str
    fuentes: list[dict]
    herramientas: list[dict]
    verificacion: dict
    tiempo_s: float


class HealthResponse(BaseModel):
    status: str
    estado: str
    indice_rag: bool
