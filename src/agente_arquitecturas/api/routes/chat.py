"""Rutas del agente conversacional ArquiDatos (equivalente a routes/chat.py de la Sesión 5)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool

from ..core.servicio import servicio
from ..models.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["agente"])
log = logging.getLogger(__name__)


@router.post("", response_model=ChatResponse)
async def conversar(solicitud: ChatRequest):
    try:
        r = await run_in_threadpool(servicio.preguntar, solicitud.ficha, solicitud.pregunta, solicitud.id_sesion)
    except RuntimeError as e:  # p. ej. falta GROQ_API_KEY o el proveedor no está configurado
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:  # errores del proveedor LLM (p. ej. Groq 400/429): se responde 503 con CORS
        log.exception("Fallo al invocar el LLM")
        raise HTTPException(status_code=503, detail="El modelo de lenguaje no respondió correctamente. "
                                                    "Intente de nuevo en unos segundos.") from e
    return ChatResponse(id_sesion=r.id_sesion, turno=r.turno, respuesta=r.respuesta, fuentes=r.fuentes,
                        herramientas=r.herramientas, verificacion=r.verificacion, tiempo_s=r.tiempo_s)


@router.delete("/{id_sesion}")
def cerrar_conversacion(id_sesion: str):
    if not servicio.cerrar_sesion(id_sesion):
        raise HTTPException(status_code=404, detail="La sesión no existe o ya fue cerrada.")
    return {"cerrada": id_sesion}
